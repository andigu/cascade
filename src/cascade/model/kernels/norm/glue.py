"""Small Triton kernels for the per-channel math around a fused step (`fused`).

Each kernel takes one launch in place of many small PyTorch kernels:

- `forward_params` reduces the per-program (sum, sum of squares) of dw to the
  batch mean and biased variance. It also forms the vector and scalar inputs
  of the row kernels.
- `row_params` forms the same vectors from saved statistics.
- `backward_params` reduces the per-program partial sums of the backward row
  kernel (pvec, pmat). It forms every parameter gradient of the row part,
  and alpha and beta, the gradient of the batch statistics.
- `post_norm_stats` reduces the per-program (sum, sum of squares) of the
  residual sum y = x + m to its batch mean and variance. It also forms
  qvec = (k, h) with out = round(y * k + h).
- `post_norm_params` reduces the partial sums of `post_norm.sums`.
  It forms the gradients of the post-norm affine terms and of the grid
  scale, and the vector of the backward row kernel with post: the vector of
  `row_params`, then (k, h, gain2, alpha2, beta2).

Widths. A Triton block has a power-of-two size, so each kernel runs CP =
next_power_of_2(C) channel lanes (EP for E) and masks the lanes at C and
above. At C = 32 and 64 every lane is a channel.

Each reduction splits over many programs. Every program stores its partial
sums and increments a counter. The program that finishes last sums the
partials in a fixed order and computes the per-channel results. The results
are therefore deterministic. Sums across programs run in fp64, and the results
equal the PyTorch code up to the order of the fp32 sums.
"""

import torch
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton

pow2 = triton.next_power_of_2

# Rows of the statistics per program of the forward kernel.
FWD_ROWS = 128
# Columns per program of the backward kernel, and rows per load.
BWD_COLS, BWD_ROWS = 32, 128
# Channels per program of the post-norm backward kernel, and rows per load. The rows of part sum
# in fp64. Long loads suit the few programs of a narrow C.
POST_COLS, POST_ROWS = 16, 512


@triton.jit
def _affine(
    mean, var, eps, c, bn_w_ptr, bn_b_ptr, be_ptr, s1_ptr, s2_ptr, s_in_ptr, s_out_ptr,
    vec_ptr, scal_ptr, C: tl.constexpr, E: tl.constexpr, EP: tl.constexpr,
):  # fmt: skip
    """Store vec = (gain, shift, be) and scal = (s1, s2, s_in, s_out) as fp32."""
    cm = c < C
    gain = tl.load(bn_w_ptr + c, mask=cm, other=1.0) / tl.sqrt(var + eps)
    tl.store(vec_ptr + c, gain, mask=cm)
    tl.store(vec_ptr + C + c, tl.load(bn_b_ptr + c, mask=cm, other=0.0) - mean * gain, mask=cm)
    e = tl.arange(0, EP)
    em = e < E
    tl.store(vec_ptr + 2 * C + e, tl.load(be_ptr + e, mask=em, other=0.0).to(tl.float32), mask=em)
    tl.store(scal_ptr, tl.load(s1_ptr).to(tl.float32))
    tl.store(scal_ptr + 1, tl.load(s2_ptr).to(tl.float32))
    tl.store(scal_ptr + 2, tl.load(s_in_ptr).to(tl.float32))
    tl.store(scal_ptr + 3, tl.load(s_out_ptr).to(tl.float32))


@triton.jit
def _qvec(mean, var, eps, c, bn_w_ptr, bn_b_ptr, s_ptr, qvec_ptr, C: tl.constexpr):
    """Store qvec = (k, h) = (gain / s, shift / s) of the post-norm with the grid scale s."""
    cm = c < C
    gain = tl.load(bn_w_ptr + c, mask=cm, other=1.0) / tl.sqrt(var + eps)
    s = tl.load(s_ptr).to(tl.float32)
    tl.store(qvec_ptr + c, gain / s, mask=cm)
    tl.store(
        qvec_ptr + C + c, (tl.load(bn_b_ptr + c, mask=cm, other=0.0) - mean * gain) / s, mask=cm
    )


@triton.jit
def _glue_fwd_kernel(
    stats_ptr,
    part_ptr,
    count_ptr,
    R,
    inv_n,
    eps,
    bn_w_ptr,
    bn_b_ptr,
    be_ptr,
    s1_ptr,
    s2_ptr,
    s_in_ptr,
    s_out_ptr,
    mean_ptr,
    var_ptr,
    vec_ptr,
    scal_ptr,
    C: tl.constexpr,
    E: tl.constexpr,
    CP: tl.constexpr,
    EP: tl.constexpr,
    BR: tl.constexpr,
    STATS: tl.constexpr,
    OUT: tl.constexpr,
    IDENT: tl.constexpr,
):
    """With STATS, reduce stats (R, 2C) to mean and var and store them; else load them.

    OUT 1 stores vec and scal (`_affine`). OUT 2 stores the post-norm qvec
    (`_qvec`, with bn_w, bn_b, s_out) in vec. CP and EP are C and E padded to powers of two.
    IDENT (without STATS) appends the identity post vector (0, 0, 1, 0, 0) to vec.
    """
    c = tl.arange(0, CP)
    cm = c < C
    if STATS:
        pid = tl.program_id(0)
        npr = tl.num_programs(0)
        r = pid * BR + tl.arange(0, BR)
        base = stats_ptr + r[:, None] * (2 * C) + c[None, :]
        m = (r < R)[:, None] & cm[None, :]
        tl.store(part_ptr + pid * 2 * C + c, tl.sum(tl.load(base, mask=m, other=0.0), 0), mask=cm)
        tl.store(
            part_ptr + pid * 2 * C + C + c,
            tl.sum(tl.load(base + C, mask=m, other=0.0), 0),
            mask=cm,
        )
        # The last program to finish sums the partials in program order.
        if tl.atomic_add(count_ptr, 1) == npr - 1:
            s1 = tl.zeros((CP,), tl.float64)
            s2 = tl.zeros((CP,), tl.float64)
            for q in range(npr):
                s1 += tl.load(part_ptr + q * 2 * C + c, mask=cm, other=0.0, volatile=True).to(
                    tl.float64
                )
                s2 += tl.load(part_ptr + q * 2 * C + C + c, mask=cm, other=0.0, volatile=True).to(
                    tl.float64
                )
            mean64 = s1 * inv_n
            var64 = tl.maximum(s2 * inv_n - mean64 * mean64, 0.0)
            mean = mean64.to(tl.float32)
            var = var64.to(tl.float32)
            tl.store(mean_ptr + c, mean, mask=cm)
            tl.store(var_ptr + c, var, mask=cm)
            if OUT == 1:
                _affine(
                    mean, var, eps, c, bn_w_ptr, bn_b_ptr, be_ptr, s1_ptr, s2_ptr, s_in_ptr,
                    s_out_ptr, vec_ptr, scal_ptr, C, E, EP,
                )  # fmt: skip
            else:
                _qvec(mean, var, eps, c, bn_w_ptr, bn_b_ptr, s_out_ptr, vec_ptr, C)
    else:
        mean = tl.load(mean_ptr + c, mask=cm, other=0.0)
        var = tl.load(var_ptr + c, mask=cm, other=1.0)
        _affine(
            mean, var, eps, c, bn_w_ptr, bn_b_ptr, be_ptr, s1_ptr, s2_ptr, s_in_ptr,
            s_out_ptr, vec_ptr, scal_ptr, C, E, EP,
        )  # fmt: skip
        if IDENT:
            for k in tl.static_range(5):
                one = tl.full((CP,), k == 2, tl.float32)
                tl.store(vec_ptr + 2 * C + E + k * C + c, one, mask=cm)


@triton_op("cascade::forward_params", mutates_args={})
def forward_params(
    stats: torch.Tensor,
    n: int,
    eps: float,
    bn_w: torch.Tensor,
    bn_b: torch.Tensor,
    be: torch.Tensor,
    s1: torch.Tensor,
    s2: torch.Tensor,
    s_in: torch.Tensor,
    s_out: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """(mean, var, vec, scal) from stats (R, 2, C) of n values per channel.

    vec = (gain, shift, be) and scal = (s1, s2, s_in, s_out), as `row_params` gives them.
    """
    c, e = stats.shape[-1], be.shape[0]
    rows = stats.numel() // (2 * c)
    grid = triton.cdiv(rows, FWD_ROWS)
    f32 = {"device": stats.device, "dtype": torch.float32}
    mean, var = torch.empty(c, **f32), torch.empty(c, **f32)
    vec, scal = torch.empty(2 * c + e, **f32), torch.empty(4, **f32)
    part = torch.empty(grid, 2 * c, **f32)
    count = torch.zeros(1, device=stats.device, dtype=torch.int32)
    wrap_triton(_glue_fwd_kernel)[(grid,)](
        stats, part, count, rows, 1.0 / n, eps, bn_w, bn_b, be, s1, s2, s_in, s_out,
        mean, var, vec, scal, C=c, E=e, CP=pow2(c), EP=pow2(e), BR=FWD_ROWS, STATS=True,
        OUT=1, IDENT=False, num_warps=4,
    )  # fmt: skip
    return mean, var, vec, scal


@triton_op("cascade::post_norm_stats", mutates_args={})
def post_norm_stats(
    stats: torch.Tensor,
    n: int,
    eps: float,
    bn_w: torch.Tensor,
    bn_b: torch.Tensor,
    s: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(mean, var, qvec) of the post-norm from stats (R, 2, C) of n values per channel."""
    c = stats.shape[-1]
    rows = stats.numel() // (2 * c)
    grid = triton.cdiv(rows, FWD_ROWS)
    f32 = {"device": stats.device, "dtype": torch.float32}
    mean, var = torch.empty(c, **f32), torch.empty(c, **f32)
    qvec = torch.empty(2 * c, **f32)
    part = torch.empty(grid, 2 * c, **f32)
    count = torch.zeros(1, device=stats.device, dtype=torch.int32)
    # The kernel reads be, s1, s2, s_in, and scal only with OUT 1.
    d = stats
    wrap_triton(_glue_fwd_kernel)[(grid,)](
        stats, part, count, rows, 1.0 / n, eps, bn_w, bn_b, d, d, d, d, s,
        mean, var, qvec, d, C=c, E=c, CP=pow2(c), EP=pow2(c), BR=FWD_ROWS, STATS=True, OUT=2,
        IDENT=False, num_warps=4,
    )  # fmt: skip
    return mean, var, qvec


@triton_op("cascade::row_params", mutates_args={})
def row_params(
    mean: torch.Tensor,
    var: torch.Tensor,
    eps: float,
    bn_w: torch.Tensor,
    bn_b: torch.Tensor,
    be: torch.Tensor,
    s1: torch.Tensor,
    s2: torch.Tensor,
    s_in: torch.Tensor,
    s_out: torch.Tensor,
    ident: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """(vec, scal) of `forward_params` from saved batch statistics, in one kernel.

    With ident, vec ends with the identity post vector (k, h, gain2, alpha2, beta2) =
    (0, 0, 1, 0, 0). With it, the factored backward row kernel passes gy unchanged to m:
    k = h = 0 keeps every code inside the clamp, and g_y = 1 * gy + 0 + 0 * y.
    """
    c, e = mean.shape[0], be.shape[0]
    vec = mean.new_empty(2 * c + e + (5 * c if ident else 0))
    scal = mean.new_empty(4)
    wrap_triton(_glue_fwd_kernel)[(1,)](
        mean, mean, mean, 0, 1.0, eps, bn_w, bn_b, be, s1, s2, s_in, s_out,
        mean, var, vec, scal, C=c, E=e, CP=pow2(c), EP=pow2(e), BR=FWD_ROWS, STATS=False,
        OUT=1, IDENT=ident, num_warps=4,
    )  # fmt: skip
    return vec, scal


@triton.jit
def _glue_bwd_kernel(
    pvec_ptr,
    pmat_ptr,
    sums_ptr,
    count_ptr,
    P,
    mean_ptr,
    var_ptr,
    bn_w_ptr,
    eps,
    inv_n,
    g_bn_w_ptr,
    g_bn_b_ptr,
    g_be_ptr,
    g_sout_ptr,
    g_s1_ptr,
    g_s2_ptr,
    alpha_ptr,
    beta_ptr,
    g_de_ptr,
    g_dc_ptr,
    C: tl.constexpr,
    E: tl.constexpr,
    CP: tl.constexpr,
    EP: tl.constexpr,
    BC: tl.constexpr,
    BP: tl.constexpr,
    NPM: tl.constexpr,
    NDE: tl.constexpr,
):
    """Sum columns of pvec (P, W) and pmat (P, NPM), BC columns per program.

    Programs [0, NPM/BC) cover pmat and store its first NDE columns to g_de and the rest
    to g_dc: De, then Dc (NPM = 2CE, NDE = CE), or the Monarch factors into one buffer
    (NDE = NPM). The other programs
    cover pvec and store its column sums (fp64) to sums. The last program to
    finish forms the BatchNorm gradients from those sums. pvec rows hold the
    partial sums of (gain, shift, be, s_out, s1, s2): C, C, E, C, C, E.
    CP and EP are C and E padded to powers of two.
    """
    W: tl.constexpr = 4 * C + 2 * E
    NB: tl.constexpr = NPM // BC
    pid = tl.program_id(0)
    rr = tl.arange(0, BP)
    if pid < NB:
        cols = pid * BC + tl.arange(0, BC)
        acc = tl.zeros((BC,), tl.float64)
        for r0 in range(0, P, BP):
            m = (r0 + rr < P)[:, None]
            v = tl.load(pmat_ptr + (r0 + rr)[:, None] * NPM + cols[None, :], mask=m, other=0.0)
            acc += tl.sum(v, 0).to(tl.float64)
        # A block of columns lies within De (C x E) or within Dc (E x C). With NDE = NPM
        # (the factors), every column goes to g_de, and g_dc is None.
        if NDE == NPM or pid * BC < NDE:
            tl.store(g_de_ptr + cols, acc.to(g_de_ptr.dtype.element_ty))
        else:
            tl.store(g_dc_ptr + cols - NDE, acc.to(g_dc_ptr.dtype.element_ty))
    else:
        cols = (pid - NB) * BC + tl.arange(0, BC)
        acc = tl.zeros((BC,), tl.float64)
        for r0 in range(0, P, BP):
            m = (r0 + rr < P)[:, None]
            v = tl.load(pvec_ptr + (r0 + rr)[:, None] * W + cols[None, :], mask=m, other=0.0)
            acc += tl.sum(v, 0).to(tl.float64)
        tl.store(sums_ptr + cols, acc)
    # The last program to finish forms the per-channel gradients.
    if tl.atomic_add(count_ptr, 1) == tl.num_programs(0) - 1:
        c = tl.arange(0, CP)
        e = tl.arange(0, EP)
        cm, em = c < C, e < E
        g_gain = tl.load(sums_ptr + c, mask=cm, other=0.0, volatile=True).to(tl.float32)
        g_shift = tl.load(sums_ptr + C + c, mask=cm, other=0.0, volatile=True).to(tl.float32)
        g_be = tl.load(sums_ptr + 2 * C + e, mask=em, other=0.0, volatile=True)
        g_sout = tl.sum(tl.load(sums_ptr + 2 * C + E + c, mask=cm, other=0.0, volatile=True), 0)
        g_s1 = tl.sum(tl.load(sums_ptr + 3 * C + E + c, mask=cm, other=0.0, volatile=True), 0)
        g_s2 = tl.sum(tl.load(sums_ptr + 4 * C + E + e, mask=em, other=0.0, volatile=True), 0)
        mean = tl.load(mean_ptr + c, mask=cm, other=0.0)
        var = tl.load(var_ptr + c, mask=cm, other=1.0)
        bn_w = tl.load(bn_w_ptr + c, mask=cm, other=0.0)
        std = tl.sqrt(var + eps)
        # gain = bn_w / sqrt(var + eps), shift = bn_b - mean * gain.
        g_gain_all = g_gain - g_shift * mean
        g_mean = -g_shift * (bn_w / std)
        g_var = -0.5 * g_gain_all * bn_w / (std * (var + eps))
        # The statistics pass their gradient to dw: g_mean / n + g_var * 2 (dw - mean) / n.
        beta = 2.0 * g_var * inv_n
        tl.store(g_bn_w_ptr + c, g_gain_all / std, mask=cm)
        tl.store(g_bn_b_ptr + c, g_shift, mask=cm)
        tl.store(g_be_ptr + e, g_be.to(tl.float32), mask=em)
        tl.store(beta_ptr + c, beta, mask=cm)
        tl.store(alpha_ptr + c, g_mean * inv_n - beta * mean, mask=cm)
        tl.store(g_sout_ptr, g_sout.to(tl.float32))
        tl.store(g_s1_ptr, g_s1.to(tl.float32))
        tl.store(g_s2_ptr, g_s2.to(tl.float32))


@triton_op("cascade::backward_params", mutates_args={})
def backward_params(
    pvec: torch.Tensor,
    pmat: torch.Tensor,
    mean: torch.Tensor,
    var: torch.Tensor,
    bn_w: torch.Tensor,
    de: torch.Tensor,
    dc: torch.Tensor,
    eps: float,
    n: int,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """(g_bn_w, g_bn_b, g_s1, g_de, g_be, g_s2, g_dc, g_s_out, alpha, beta) from the partial
    sums of the backward row kernel. g_de and g_dc take the dtypes of de and dc; the rest
    are fp32. de and dc supply only their shapes and dtypes.
    """
    c, e = de.shape
    w, npm = 4 * c + 2 * e, 2 * c * e
    assert (c * e) % BWD_COLS == 0 and w % BWD_COLS == 0
    f32 = {"device": mean.device, "dtype": torch.float32}
    g_bn_w, g_bn_b, alpha, beta = (torch.empty(c, **f32) for _ in range(4))
    g_be = torch.empty(e, **f32)
    g_sout, g_s1, g_s2 = (torch.empty((), **f32) for _ in range(3))
    # Contiguous, whatever the strides of de and dc.
    g_de = torch.empty(de.shape, device=de.device, dtype=de.dtype)
    g_dc = torch.empty(dc.shape, device=dc.device, dtype=dc.dtype)
    sums = torch.empty(w, device=mean.device, dtype=torch.float64)
    count = torch.zeros(1, device=mean.device, dtype=torch.int32)
    wrap_triton(_glue_bwd_kernel)[((npm + w) // BWD_COLS,)](
        pvec, pmat, sums, count, pvec.shape[-2], mean, var, bn_w, eps, 1.0 / n,
        g_bn_w, g_bn_b, g_be, g_sout, g_s1, g_s2, alpha, beta, g_de, g_dc,
        C=c, E=e, CP=pow2(c), EP=pow2(e), BC=BWD_COLS, BP=BWD_ROWS, NPM=npm, NDE=c * e,
        num_warps=4,
    )  # fmt: skip
    return g_bn_w, g_bn_b, g_s1, g_de, g_be, g_s2, g_dc, g_sout, alpha, beta


@triton.jit
def _post_norm_glue_kernel(
    part_ptr, P, vec_ptr, qvec_ptr, mean_ptr, var_ptr, bn_w_ptr, eps, inv_n, out_ptr, g_bn_w_ptr,
    g_bn_b_ptr, g_s_ptr, s_part_ptr, count_ptr, C: tl.constexpr, W: tl.constexpr,
    BC: tl.constexpr, BP: tl.constexpr,
):  # fmt: skip
    """Sum part (P, 3, C) of `post_norm.sums` in fp64 and form the post-norm gradients.

    part holds per program the sums of g_z * y, g_z, and the LSQ term of the
    grid scale: the BatchNorm backward on batch statistics. out = (k, h, gain2,
    alpha2, beta2): the gradient of y is where(in range, g, 0) * gain2 +
    alpha2 + beta2 * y. Each program owns BC channels. The grid scale gradient
    sums over every channel: each program stores the sum of its channels in
    s_part, and the program that finishes last adds them in program order.
    out starts with a copy of the W values of vec, so out = (vec, k, h, gain2, alpha2, beta2).
    """
    pid = tl.program_id(0)
    npr = tl.num_programs(0)
    v = tl.arange(0, BC)
    for i0 in range(pid * BC, W, npr * BC):
        tl.store(out_ptr + i0 + v, tl.load(vec_ptr + i0 + v, mask=i0 + v < W), mask=i0 + v < W)
    out_ptr += W
    c = pid * BC + tl.arange(0, BC)
    cm = c < C
    rr = tl.arange(0, BP)
    s_gy = tl.zeros((BC,), tl.float64)
    s_g = tl.zeros((BC,), tl.float64)
    s_s = tl.zeros((BC,), tl.float64)
    for r0 in range(0, P, BP):
        m = (r0 + rr < P)[:, None] & cm[None, :]
        base = part_ptr + (r0 + rr)[:, None] * (3 * C) + c[None, :]
        s_gy += tl.sum(tl.load(base, mask=m, other=0.0).to(tl.float64), 0)
        s_g += tl.sum(tl.load(base + C, mask=m, other=0.0).to(tl.float64), 0)
        s_s += tl.sum(tl.load(base + 2 * C, mask=m, other=0.0).to(tl.float64), 0)
    mean = tl.load(mean_ptr + c, mask=cm, other=0.0)
    var = tl.load(var_ptr + c, mask=cm, other=1.0)
    bn_w = tl.load(bn_w_ptr + c, mask=cm, other=0.0)
    std = tl.sqrt(var + eps)
    gain = bn_w / std
    # g_gain_all = g_gain - g_shift * mean, in fp64 before it rounds.
    g_gain_all = (s_gy - s_g * mean.to(tl.float64)).to(tl.float32)
    g_shift = s_g.to(tl.float32)
    g_var = -0.5 * g_gain_all * bn_w / (std * (var + eps))
    beta = 2.0 * g_var * inv_n
    for k in tl.static_range(2):
        tl.store(out_ptr + k * C + c, tl.load(qvec_ptr + k * C + c, mask=cm), mask=cm)
    tl.store(out_ptr + 2 * C + c, gain, mask=cm)
    tl.store(out_ptr + 3 * C + c, -g_shift * gain * inv_n - beta * mean, mask=cm)
    tl.store(out_ptr + 4 * C + c, beta, mask=cm)
    tl.store(g_bn_w_ptr + c, g_gain_all / std, mask=cm)
    tl.store(g_bn_b_ptr + c, g_shift, mask=cm)
    tl.store(s_part_ptr + pid, tl.sum(s_s, 0))
    if tl.atomic_add(count_ptr, 1) == npr - 1:
        g_s = tl.zeros((), tl.float64)
        for q in range(npr):
            g_s += tl.load(s_part_ptr + q, volatile=True)
        tl.store(g_s_ptr, g_s.to(tl.float32))


@triton_op("cascade::post_norm_params", mutates_args={})
def post_norm_params(
    part: torch.Tensor,
    vec: torch.Tensor,
    qvec: torch.Tensor,
    mean: torch.Tensor,
    var: torch.Tensor,
    bn_w: torch.Tensor,
    eps: float,
    n: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """(vec with the post vector appended, g_bn_w, g_bn_b, g_s) from the partial sums
    (P, 3, C) of `post_norm.sums`.

    The post vector is (k, h, gain2, alpha2, beta2) (see `_post_norm_glue_kernel`).
    g_s is the gradient of the grid scale.
    """
    c, w = part.shape[-1], vec.numel()
    f32 = {"device": part.device, "dtype": torch.float32}
    out = torch.empty(w + 5 * c, **f32)
    g_bn_w, g_bn_b = torch.empty(c, **f32), torch.empty(c, **f32)
    g_s = torch.empty((), **f32)
    grid = triton.cdiv(c, POST_COLS)
    s_part = torch.empty(grid, device=part.device, dtype=torch.float64)
    count = torch.zeros(1, device=part.device, dtype=torch.int32)
    wrap_triton(_post_norm_glue_kernel)[(grid,)](
        part, part.shape[-3], vec, qvec, mean, var, bn_w, eps, 1.0 / n, out, g_bn_w, g_bn_b, g_s,
        s_part, count, C=c, W=w, BC=POST_COLS, BP=POST_ROWS, num_warps=4,
    )  # fmt: skip
    return out, g_bn_w, g_bn_b, g_s
