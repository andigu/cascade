"""Training-mode BatchNorm over the last axis, fused with SiLU or with the residual, in Triton.

`bn_act(y, norm, silu)` is `act(norm(y))` and `residual_bn(x, m, gamma, norm)` is
`norm(x + gamma * m)`, for a BatchNorm1d `norm` in training mode. Both update the running
statistics as `norm` does, and both differentiate with respect to their tensor inputs and the
affine of `norm`.

Each runs two passes over the rows forward and two backward. The first pass of each direction
writes per-program partials (P, 2, C) in fp32: the mean and the centered sum of squares of each
program's rows forward, the sums of the BatchNorm backward otherwise. Torch combines them in
fp64. The second pass applies the result. A program owns a fixed range of rows and sums it in a
fixed order, so the results do not depend on the run.

The arithmetic follows the PyTorch BatchNorm decomposition: out = (v - mean) * invstd * weight
+ bias, and the input gradient ((g - (v - mean) * proj) - g_mean) * invstd * weight. Values round
to the input dtype where the reference rounds them: the BatchNorm output before the SiLU, and
the SiLU gradient.
"""

import torch
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton

from cascade.model.kernels.runtime import num_sms

# fp32 values per row tile, warps, and programs per SM of every kernel.
TILE = 4096
WARPS = 4
PROGRAMS_PER_SM = 4


@triton.jit
def _rows(x_ptr, m_ptr, gamma, rows, cols, mask, C: tl.constexpr, HAS_M: tl.constexpr):
    """The fp32 tile v of the rows: x, or x + gamma * m with HAS_M."""
    ofs = rows.to(tl.int64)[:, None] * C + cols[None, :]
    v = tl.load(x_ptr + ofs, mask=mask, other=0.0).to(tl.float32)
    if HAS_M:
        v += gamma[None, :] * tl.load(m_ptr + ofs, mask=mask, other=0.0).to(tl.float32)
    return v


@triton.jit
def _stats(
    x_ptr, m_ptr, gamma_ptr, part_ptr, N, per_prog,
    C: tl.constexpr, CL: tl.constexpr, BM: tl.constexpr, HAS_M: tl.constexpr,
):  # fmt: skip
    """part[p] = (mean, centered sum of squares) of v over rows [p per_prog, (p + 1) per_prog).

    The sums run on v - shift, with shift the mean of the first tile, so that the centered sum
    of squares loses no precision to cancellation.
    """
    cols = tl.arange(0, CL)
    cm = cols < C
    gamma = tl.load(gamma_ptr + cols, mask=cm, other=0.0) if HAS_M else None
    start = tl.program_id(0) * per_prog
    end = tl.minimum(start + per_prog, N)
    rows = start + tl.arange(0, BM)
    rm = rows < end
    v = _rows(x_ptr, m_ptr, gamma, rows, cols, rm[:, None] & cm[None, :], C, HAS_M)
    shift = tl.sum(v, 0) / tl.sum(rm.to(tl.float32), 0)
    s1 = tl.zeros((BM, CL), tl.float32)
    s2 = tl.zeros((BM, CL), tl.float32)
    for r0 in range(start, end, BM):
        rows = r0 + tl.arange(0, BM)
        mask = (rows < end)[:, None] & cm[None, :]
        v = _rows(x_ptr, m_ptr, gamma, rows, cols, mask, C, HAS_M)
        dev = tl.where(mask, v - shift[None, :], 0.0)
        s1 += dev
        s2 += dev * dev
    n = (end - start).to(tl.float32)
    d1 = tl.sum(s1, 0)
    pp = part_ptr + tl.program_id(0) * 2 * C
    tl.store(pp + cols, shift + d1 / n, mask=cm)
    tl.store(pp + C + cols, tl.sum(s2, 0) - d1 * d1 / n, mask=cm)


@triton.jit
def _normalize(v, mean, invstd, w, b):
    return (v - mean[None, :]) * invstd[None, :] * w[None, :] + b[None, :]


@triton.jit
def _apply(
    x_ptr, m_ptr, gamma_ptr, stat_ptr, w_ptr, b_ptr, out_ptr, N,
    C: tl.constexpr, CL: tl.constexpr, BM: tl.constexpr, HAS_M: tl.constexpr,
    SILU: tl.constexpr,
):  # fmt: skip
    """out = act(BatchNorm(v)); stat = (mean, invstd)."""
    cols = tl.arange(0, CL)
    cm = cols < C
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    mask = (rows < N)[:, None] & cm[None, :]
    gamma = tl.load(gamma_ptr + cols, mask=cm, other=0.0) if HAS_M else None
    mean, invstd = tl.load(stat_ptr + cols, mask=cm), tl.load(stat_ptr + C + cols, mask=cm)
    w, b = tl.load(w_ptr + cols, mask=cm), tl.load(b_ptr + cols, mask=cm)
    z = _normalize(_rows(x_ptr, m_ptr, gamma, rows, cols, mask, C, HAS_M), mean, invstd, w, b)
    if SILU:
        z = z.to(out_ptr.dtype.element_ty).to(tl.float32)
        z = z * tl.sigmoid(z)
    ofs = rows.to(tl.int64)[:, None] * C + cols[None, :]
    tl.store(out_ptr + ofs, z, mask=mask)


@triton.jit
def _grad_z(g_ptr, v, mean, invstd, w, b, ofs, mask, SILU: tl.constexpr):
    """The gradient at the BatchNorm output: g, or g through the SiLU."""
    g = tl.load(g_ptr + ofs, mask=mask, other=0.0)
    if SILU:
        z = _normalize(v, mean, invstd, w, b).to(g.dtype).to(tl.float32)
        s = tl.sigmoid(z)
        g = (g.to(tl.float32) * (s * (1.0 + z * (1.0 - s)))).to(g.dtype)
    return tl.where(mask, g.to(tl.float32), 0.0)


@triton.jit
def _grad_sums(
    g_ptr, x_ptr, m_ptr, gamma_ptr, stat_ptr, w_ptr, b_ptr, part_ptr, N,
    C: tl.constexpr, CL: tl.constexpr, BM: tl.constexpr, HAS_M: tl.constexpr,
    SILU: tl.constexpr,
):  # fmt: skip
    """part[p] = (sum gz, sum gz (v - mean)) over the row tiles p, p + P, ..., P = num_programs."""
    cols = tl.arange(0, CL)
    cm = cols < C
    gamma = tl.load(gamma_ptr + cols, mask=cm, other=0.0) if HAS_M else None
    mean, invstd = tl.load(stat_ptr + cols, mask=cm), tl.load(stat_ptr + C + cols, mask=cm)
    w, b = tl.load(w_ptr + cols, mask=cm), tl.load(b_ptr + cols, mask=cm)
    s_g = tl.zeros((BM, CL), tl.float32)
    s_gv = tl.zeros((BM, CL), tl.float32)
    for tile in range(tl.program_id(0), tl.cdiv(N, BM), tl.num_programs(0)):
        rows = tile * BM + tl.arange(0, BM)
        mask = (rows < N)[:, None] & cm[None, :]
        v = _rows(x_ptr, m_ptr, gamma, rows, cols, mask, C, HAS_M)
        ofs = rows.to(tl.int64)[:, None] * C + cols[None, :]
        g = _grad_z(g_ptr, v, mean, invstd, w, b, ofs, mask, SILU)
        s_g += g
        s_gv += g * tl.where(mask, v - mean[None, :], 0.0)
    pp = part_ptr + tl.program_id(0) * 2 * C
    tl.store(pp + cols, tl.sum(s_g, 0), mask=cm)
    tl.store(pp + C + cols, tl.sum(s_gv, 0), mask=cm)


@triton.jit
def _grad_apply(
    g_ptr, x_ptr, m_ptr, gamma_ptr, stat_ptr, w_ptr, b_ptr, coef_ptr, dx_ptr, dm_ptr, part_ptr,
    N, C: tl.constexpr, CL: tl.constexpr, BM: tl.constexpr, HAS_M: tl.constexpr,
    SILU: tl.constexpr,
):  # fmt: skip
    """dx = ((gz - (v - mean) proj) - g_mean) invstd w, with coef = (g_mean, proj).

    With HAS_M, dm = gamma dx, and part[program] = sum m dx over the tile: the gamma gradient.
    """
    cols = tl.arange(0, CL)
    cm = cols < C
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    mask = (rows < N)[:, None] & cm[None, :]
    gamma = tl.load(gamma_ptr + cols, mask=cm, other=0.0) if HAS_M else None
    mean, invstd = tl.load(stat_ptr + cols, mask=cm), tl.load(stat_ptr + C + cols, mask=cm)
    w, b = tl.load(w_ptr + cols, mask=cm), tl.load(b_ptr + cols, mask=cm)
    g_mean, proj = tl.load(coef_ptr + cols, mask=cm), tl.load(coef_ptr + C + cols, mask=cm)
    ofs = rows.to(tl.int64)[:, None] * C + cols[None, :]
    v = _rows(x_ptr, m_ptr, gamma, rows, cols, mask, C, HAS_M)
    g = _grad_z(g_ptr, v, mean, invstd, w, b, ofs, mask, SILU)
    dx = ((g - (v - mean[None, :]) * proj[None, :]) - g_mean[None, :]) * (invstd * w)[None, :]
    tl.store(dx_ptr + ofs, dx, mask=mask)
    if HAS_M:
        tl.store(dm_ptr + ofs, gamma[None, :] * dx, mask=mask)
        m = tl.load(m_ptr + ofs, mask=mask, other=0.0).to(tl.float32)
        tl.store(part_ptr + tl.program_id(0) * C + cols, tl.sum(m * dx, 0), mask=cm)


def _shape(x: torch.Tensor) -> tuple[int, int, int, int]:
    """(N, C, CL, BM): rows, channels, channel lanes and rows per tile."""
    c = x.shape[-1]
    cl = triton.next_power_of_2(c)
    return x.numel() // c, c, cl, max(1, TILE // cl)


def _programs(x: torch.Tensor, tiles: int) -> int:
    return max(1, min(tiles, PROGRAMS_PER_SM * num_sms(x.device)))


def _batch_stats(x, m, gamma, eps):
    """(mean, invstd, var) of v over the rows, in fp32; var is the biased variance."""
    n, c, cl, bm = _shape(x)
    tiles = triton.cdiv(n, bm)
    per_prog = triton.cdiv(tiles, _programs(x, tiles)) * bm
    progs = triton.cdiv(n, per_prog)
    part = x.new_empty((progs, 2, c), dtype=torch.float32)
    wrap_triton(_stats)[(progs,)](
        x, x if m is None else m, x if gamma is None else gamma, part, n, per_prog,
        C=c, CL=cl, BM=bm, HAS_M=m is not None, num_warps=WARPS,
    )  # fmt: skip
    count = (n - torch.arange(progs, device=x.device, dtype=torch.float64) * per_prog).clamp(
        max=per_prog
    )[:, None]
    part = part.double()
    mean = (count * part[:, 0]).sum(0) / n
    m2 = part[:, 1].sum(0) + (count * (part[:, 0] - mean) ** 2).sum(0)
    var = (m2 / n).float()
    return mean.float(), torch.rsqrt(var + eps), var


def _forward(x, m, gamma, weight, bias, eps, silu, out_dtype):
    mean, invstd, var = _batch_stats(x, m, gamma, eps)
    stat = torch.stack([mean, invstd])
    n, c, cl, bm = _shape(x)
    out = torch.empty(x.shape, device=x.device, dtype=out_dtype)
    wrap_triton(_apply)[(triton.cdiv(n, bm),)](
        x, x if m is None else m, x if gamma is None else gamma, stat, weight, bias, out, n,
        C=c, CL=cl, BM=bm, HAS_M=m is not None, SILU=silu, num_warps=WARPS,
    )  # fmt: skip
    return out, mean, var


def _backward(g, x, m, gamma, weight, bias, mean, var, eps, silu):
    """(dx, dm, d gamma, d weight, d bias); dm and d gamma are None without m."""
    n, c, cl, bm = _shape(x)
    stat = torch.stack([mean, torch.rsqrt(var + eps)])
    has_m = m is not None
    m_, gamma_ = (m, gamma) if has_m else (x, x)
    g = g.contiguous()
    tiles = triton.cdiv(n, bm)
    progs = _programs(x, tiles)
    part = x.new_empty((progs, 2, c), dtype=torch.float32)
    wrap_triton(_grad_sums)[(progs,)](
        g, x, m_, gamma_, stat, weight, bias, part, n,
        C=c, CL=cl, BM=bm, HAS_M=has_m, SILU=silu, num_warps=WARPS,
    )  # fmt: skip
    sums = part.double().sum(0).float()  # (sum gz, sum gz (v - mean))
    dx, dm, dgamma = _grad_input(g, x, m, gamma, weight, bias, stat, sums, silu)
    return dx, dm, dgamma, (sums[1] * stat[1]).to(weight.dtype), sums[0].to(bias.dtype)


def _grad_input(g, x, m, gamma, weight, bias, stat, sums, silu):
    """(dx, dm, d gamma) from stat = (mean, invstd) and sums = (sum gz, sum gz (v - mean))."""
    n, c, cl, bm = _shape(x)
    has_m = m is not None
    m_, gamma_ = (m, gamma) if has_m else (x, x)
    tiles = triton.cdiv(n, bm)
    coef = torch.stack([sums[0] / n, sums[1] / n * stat[1] * stat[1]])
    dx = torch.empty_like(x)
    dm = torch.empty_like(m) if has_m else None
    gpart = x.new_empty((tiles if has_m else 1, c), dtype=torch.float32)
    wrap_triton(_grad_apply)[(tiles,)](
        g, x, m_, gamma_, stat, weight, bias, coef, dx, dx if dm is None else dm, gpart, n,
        C=c, CL=cl, BM=bm, HAS_M=has_m, SILU=silu, num_warps=WARPS,
    )  # fmt: skip
    dgamma = gpart.double().sum(0).to(gamma.dtype) if has_m else None
    return dx, dm, dgamma


@triton_op("cascade::bn_act", mutates_args={})
def _bn_act(
    y: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float, silu: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(act(BatchNorm(y)), batch mean, biased batch variance) of contiguous y (..., C)."""
    return _forward(y, None, None, weight, bias, eps, silu, y.dtype)


@triton_op("cascade::bn_act_backward", mutates_args={})
def _bn_act_backward(
    g: torch.Tensor, y: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor,
    mean: torch.Tensor, var: torch.Tensor, eps: float, silu: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:  # fmt: skip
    dy, _, _, dw, db = _backward(g, y, None, None, weight, bias, mean, var, eps, silu)
    return dy, dw, db


def _bn_act_setup(ctx, inputs, output):
    y, weight, bias, eps, silu = inputs
    ctx.save_for_backward(y, weight, bias, output[1], output[2])
    ctx.eps, ctx.silu = eps, silu


def _bn_act_grad(ctx, g, *_):
    y, weight, bias, mean, var = ctx.saved_tensors
    dy, dw, db = _bn_act_backward(g, y, weight, bias, mean, var, ctx.eps, ctx.silu)
    return dy, dw, db, None, None


_bn_act.register_autograd(_bn_act_grad, setup_context=_bn_act_setup)


@triton_op("cascade::residual_bn", mutates_args={})
def _residual_bn(
    x: torch.Tensor, m: torch.Tensor, gamma: torch.Tensor, weight: torch.Tensor,
    bias: torch.Tensor, eps: float, out_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:  # fmt: skip
    """(BatchNorm(x + gamma m) in out_dtype, batch mean, biased batch variance); x and m
    contiguous (..., C)."""
    return _forward(x, m, gamma, weight, bias, eps, False, out_dtype)


@triton_op("cascade::residual_bn_backward", mutates_args={})
def _residual_bn_backward(
    g: torch.Tensor, x: torch.Tensor, m: torch.Tensor, gamma: torch.Tensor, weight: torch.Tensor,
    bias: torch.Tensor, mean: torch.Tensor, var: torch.Tensor, eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:  # fmt: skip
    return _backward(g, x, m, gamma, weight, bias, mean, var, eps, False)


def _residual_setup(ctx, inputs, output):
    x, m, gamma, weight, bias, eps, _ = inputs
    ctx.save_for_backward(x, m, gamma, weight, bias, output[1], output[2])
    ctx.eps = eps


def _residual_grad(ctx, g, *_):
    x, m, gamma, weight, bias, mean, var = ctx.saved_tensors
    grads = _residual_bn_backward(g, x, m, gamma, weight, bias, mean, var, ctx.eps)
    return (*grads, None, None)


_residual_bn.register_autograd(_residual_grad, setup_context=_residual_setup)


def _update_running(norm: torch.nn.BatchNorm1d, mean, var, n: int) -> None:
    """Update the running statistics of `norm` as its training-mode forward does."""
    with torch.no_grad():
        norm.num_batches_tracked.add_(1)
        mom = norm.momentum
        norm.running_mean.copy_(mom * mean + (1 - mom) * norm.running_mean)
        norm.running_var.copy_(mom * (var * (n / (n - 1))) + (1 - mom) * norm.running_var)


def bn_act(y: torch.Tensor, norm: torch.nn.BatchNorm1d, silu: bool) -> torch.Tensor:
    """act(norm(y)) over the last axis of y for a training-mode `norm`; act is SiLU or none."""
    out, mean, var = _bn_act(y.contiguous(), norm.weight, norm.bias, norm.eps, silu)
    _update_running(norm, mean, var, y.numel() // y.shape[-1])
    return out


def residual_bn(
    x: torch.Tensor,
    m: torch.Tensor,
    gamma: torch.Tensor,
    norm: torch.nn.BatchNorm1d,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """norm(x + gamma * m) over the last axis for a training-mode `norm`.

    The sum and the norm run in fp32; out_dtype defaults to the promoted dtype of the inputs.
    """
    if out_dtype is None:
        out_dtype = torch.promote_types(torch.promote_types(x.dtype, m.dtype), gamma.dtype)
    out, mean, var = _residual_bn(
        x.contiguous(), m.contiguous(), gamma, norm.weight, norm.bias, norm.eps, out_dtype
    )
    _update_running(norm, mean, var, x.numel() // x.shape[-1])
    return out
