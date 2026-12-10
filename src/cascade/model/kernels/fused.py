"""Fused training ops of the rapids preset on CUDA under bf16 autocast.

`forward(decoder, x)` runs `Decoder.forward` in training when `applies(decoder, x)`: every trunk
step, the head step with its pool, and the BB tail run as fused ops. The GRU of the other tails
runs the scan kernel (`tail.gru_scan`). The PyTorch code of the decoder is the reference; the
fused ops compute the same values and gradients.

`fused_step` computes `Step.forward` in training mode. The input x = codes * s_in has shape
(B, T_in, S, C), channel-last:

    dw         = stencil convolution of x            (the kernels read the INT8 codes)
    mean, var  = batch statistics of dw per channel
    gain       = bn_w / sqrt(var + eps),  shift = bn_b - mean * gain
    z          = q(dw * gain; s1, -128) + shift
    e          = qleaky(z @ De + be; s2)
    m          = e @ Dc

Without a residual, the output codes are out = clamp(round(m / s_out)). With the post-norm
residual (pn_w, pn_b), the step adds m to the skip input xs = skip_codes * s_skip and normalizes
the sum:

    y           = xs + m                     (fp32, one fma: skip_codes * s_skip + m)
    mean2, var2 = batch statistics of y per channel
    out         = clamp(round(y * k + h)),   k = gain2 / s_out, h = shift2 / s_out

Here q(v; s, lo) = clamp(round(v / s), lo, 127) * s, round is half to even. The output value is
out * s_out. qleaky is the leaky quantizer of `quant.qat.ActQuant`: r = clamp(round(v / s),
-1024, 127), and a negative r becomes floor(r / 8). Its gradient is 1/8 where v < 0. Dc holds
gamma in its rows.

The ops compose the primitives of `kernels`:
- `conv`: the convolution and its adjoint with the weight gradient on the surface grid, the BB
  torus or the color tiles. Each also sums dw and dw^2 per channel.
- `pointwise`: the row part, at the widths (C, E) of `pointwise.rows_supported`. A step of a
  width in `PAD` runs the kernels of a wider width on zero-padded channels (`_pad`).
- `norm`: the per-channel math between them (`glue`), and the post-norm output codes and the
  sums of its backward (`post_norm`). Linked BB blocks form the sums in the next block's
  adjoint convolution (`fused_block`).
- `conv.head`: the head step of the surface and color codes and its pool (`fused_head`).
- `tail.bb_head`: the BB pool and tail.

The gradients are those that autograd computes through `Step.forward`: rounding passes the
gradient unchanged (straight-through), a clamp passes it inside its range, and each scale gets
the LSQ-style gradient of round(v / s) * s. dw, the matmul inputs and outputs, and their
gradients are bf16, as in the PyTorch code under autocast. The gradients between steps are fp32.

The stencil travels as `conv.geom`.

y_nw = -1 writes every output value; y_nw = 0 writes none, for a consumer that reads only the
codes. The codes always cover every site.
"""

import torch
from torch.library import triton_op

from cascade.model.kernels import TRITON, conv, pointwise, runtime
from cascade.model.quant.qat import update_running_stats
from cascade.model.stencil import Grid, Hex, Torus

if TRITON:
    from cascade.model.kernels.conv import head
    from cascade.model.kernels.conv.tanner import post_rows
    from cascade.model.kernels.norm import glue, post_norm
    from cascade.model.kernels.tail import bb_head

TANNER = conv.TANNER

# Widths (C, E) that run the kernels of a wider width on zero-padded channels.
PAD = {(24, 48): (32, 64)}


def supports(c: int, e: int, st=None) -> bool:
    """Return True when the kernels handle a step of C channels and E expand channels on the
    stencil `st` (None checks the row kernels alone). The BB block (`fused_block`) does not pad
    the widths of `PAD`.
    """
    if (c, e) in PAD and st is not None and isinstance(st.geometry, Torus):
        return False
    cp, ep = PAD.get((c, e), (c, e))
    if not runtime.available() or not pointwise.rows_supported(cp, ep):
        return False
    return st is None or conv.depthwise_supports(st, cp)


# A step of a width in `PAD` runs on zero-padded channels. A padded channel has zero
# codes, kernel, BatchNorm weight and bias, and De and Dc rows and columns, so it stays zero and
# adds nothing to the sums of the other channels; the step slices its outputs and gradients back.
def _pad(t: torch.Tensor, *sizes: int) -> torch.Tensor:
    """t with zeros appended to its last len(sizes) dimensions, up to sizes; an empty t stays."""
    if not t.numel():
        return t
    pads = []
    for dim, size in enumerate(reversed(sizes)):
        pads += [0, size - t.shape[-1 - dim]]
    return torch.nn.functional.pad(t, pads)


def _cut(t: torch.Tensor, *sizes: int) -> torch.Tensor:
    """A contiguous copy of the leading sizes of the last len(sizes) dimensions of t."""
    if not t.numel():
        return t
    idx = (...,) + tuple(slice(0, n) for n in sizes)
    return t[idx].clone(memory_format=torch.contiguous_format)


def _half_forward(
    codes, skip_codes, kernel, s_in, s_skip, bn_w, bn_b, s1, de, be, s2, dc, s_out,
    eps, geom, y_nw, norm=None,
):  # fmt: skip
    """One step forward: (y, out codes, batch mean, biased batch variance, dw, post).

    Without norm, post = (m,): the backward needs m at a WIDE width of `pointwise.row_fwd`;
    elsewhere m is empty. With norm = (pn_w, pn_b), post = (m, mean2, var2, qvec) holds what
    the backward needs.
    """
    dw, stats = conv.conv_stats(codes, (kernel * s_in).float().contiguous(), geom)
    c = dw.shape[-1]
    n = dw.numel() // c  # values per channel
    mean, var, vec, scal = glue.forward_params(stats, n, eps, bn_w, bn_b, be, s1, s2, s_skip, s_out)
    de, dc = de.contiguous(), dc.contiguous()
    if norm is None:
        y, out, m = pointwise.row_forward(dw, vec, scal, de, dc, y_nw != 0)
        return y, out, mean, var, dw, (m,)
    m, post_stats = pointwise.row_post(dw, skip_codes, vec, scal, de, dc)
    mean2, var2, qvec = glue.post_norm_stats(post_stats, n, eps, *norm, s_out)
    y, out = post_norm.quant(m, skip_codes, qvec, scal, y_nw != 0)
    return y, out, mean, var, dw, (m, mean2, var2, qvec)


def _half_backward(
    gy, codes, skip_codes, kernel, s_in, s_skip, bn_w, bn_b, s1, de, be, s2, dc, s_out,
    mean, var, dw, eps, geom, add=None, post=None, pn_w=None, self_skip=False, m=None,
    part=None, prev=None,
):  # fmt: skip
    """One step backward: [dx, dskip, then the gradients of (kernel, bn_w, bn_b, s1, de, be, s2,
    dc, s_out)]. With `add`, dx includes it (the other gradient of the same input). Without post,
    m is the m of `_half_forward`.

    BB block link (`fused_block`): part is the post-norm sums (P, 3, C) of this step that the
    next block's backward formed, or None. With prev = [m, skip codes, qvec, s_skip] of the
    previous block (a torus step with add), the adjoint convolution also forms that block's
    post-norm sums, and the list ends with them.

    With post = (m, mean2, var2, qvec) of `_half_forward` and the post-norm weight pn_w, gy is
    the gradient of the post-norm output. The row kernel forms the gradient of y = xs + m as it
    loads gy, passes it to m, and writes it as dskip. The s_out gradient is that of the
    post-norm, and the list ends with the gradients of (pn_w, pn_b).
    """
    c = dw.shape[-1]
    n = dw.numel() // c  # values per channel
    gy = gy.contiguous()
    de, dc = de.contiguous(), dc.contiguous()
    vec, scal = glue.row_params(mean, var, eps, bn_w, bn_b, be, s1, s2, s_skip, s_out)
    is_post = post is not None
    if is_post:
        m, mean2, var2, qvec = post
        if part is None:
            part = post_norm.sums(gy, m, skip_codes, qvec, scal)
        vec, g_pn_w, g_pn_b, g_s = glue.post_norm_params(part, vec, qvec, mean2, var2, pn_w, eps, n)
    g_dw, dskip, pvec, pmat = pointwise.row_backward(
        dw, skip_codes, gy, vec, scal, de, dc, is_post, m
    )
    g_bn_w, g_shift, g_s1, g_de, g_be, g_s2, g_dc, g_sout, alpha, beta = glue.backward_params(
        pvec, pmat, mean, var, bn_w, de, dc, eps, n
    )
    if self_skip:
        add, dskip = dskip, torch.empty(0, device=dw.device)
    elif add is None and geom[0] == conv.GRID:
        add = torch.zeros(codes.shape, device=codes.device, dtype=torch.float32)
    add = None if add is None else add.contiguous()
    res = conv.conv_backward(
        g_dw, kernel.float().contiguous(), dw, alpha, beta, codes, add, geom, prev
    )
    dx, g_kernel = res[:2]
    g_kernel = (g_kernel * s_in).to(kernel.dtype)
    grads = [dx, dskip, g_kernel, g_bn_w, g_shift, g_s1, g_de, g_be, g_s2, g_dc, g_sout]
    if is_post:
        grads[-1] = g_s
        grads += [g_pn_w, g_pn_b]
    if prev is not None:
        grads.append(res[2])
    return grads


@triton_op("cascade::fused_step", mutates_args={})
def fused_step(
    x: torch.Tensor,
    codes: torch.Tensor,
    skip: torch.Tensor,
    skip_codes: torch.Tensor,
    kernel: torch.Tensor,
    s_in: torch.Tensor,
    s_skip: torch.Tensor,
    bn_w: torch.Tensor,
    bn_b: torch.Tensor,
    s1: torch.Tensor,
    de: torch.Tensor,
    be: torch.Tensor,
    s2: torch.Tensor,
    dc: torch.Tensor,
    s_out: torch.Tensor,
    pn_w: torch.Tensor | None,
    pn_b: torch.Tensor | None,
    eps: float,
    geom: list[int],
    y_nw: int,
    self_skip: bool,
) -> list[torch.Tensor]:
    """Return [y, out codes, batch mean, biased batch variance, dw, m, mean2, var2, qvec].

    x = codes * s_in and skip = skip_codes * s_skip carry only the gradient. kernel is the
    stencil's kernel layout (`kernel_rows`). With the post-norm (pn_w, pn_b), m is the contract
    output and (mean2, var2) are the batch statistics of the sum y = xs + m. Without it, those
    three are empty, and so is m except at a WIDE width of `pointwise.row_fwd`. self_skip says
    that skip is x (the surface and color trunks); see `fused_step_backward`.
    """
    c, e = codes.shape[-1], be.shape[0]
    cp, ep = PAD.get((c, e), (c, e))
    if cp != c:
        codes, skip_codes, kernel, bn_w, bn_b = (
            _pad(t, cp) for t in (codes, skip_codes, kernel, bn_w, bn_b)
        )
        de, be, dc = _pad(de, cp, ep), _pad(be, ep), _pad(dc, ep, cp)
        pn_w, pn_b = (None if t is None else _pad(t, cp) for t in (pn_w, pn_b))
    norm = None if pn_w is None else (pn_w, pn_b)
    y, out, mean, var, dw, post = _half_forward(
        codes, skip_codes, kernel, s_in, s_skip, bn_w, bn_b, s1, de, be, s2, dc,
        s_out, eps, geom, y_nw, norm,
    )  # fmt: skip
    if norm is None:
        post = [post[0], *(mean.new_empty(0) for _ in range(3))]
    res = [y, out, mean, var, dw, *post]
    if cp != c:
        # dw, m, and qvec stay padded: only the backward reads them.
        for i in (0, 1, 2, 3, 6, 7):
            res[i] = _cut(res[i], c)
    return res


@triton_op("cascade::fused_step_backward", mutates_args={})
def fused_step_backward(
    gy: torch.Tensor,
    codes: torch.Tensor,
    skip_codes: torch.Tensor,
    kernel: torch.Tensor,
    s_in: torch.Tensor,
    s_skip: torch.Tensor,
    bn_w: torch.Tensor,
    bn_b: torch.Tensor,
    s1: torch.Tensor,
    de: torch.Tensor,
    be: torch.Tensor,
    s2: torch.Tensor,
    dc: torch.Tensor,
    s_out: torch.Tensor,
    pn_w: torch.Tensor | None,
    mean: torch.Tensor,
    var: torch.Tensor,
    dw: torch.Tensor,
    post: list[torch.Tensor],
    eps: float,
    geom: list[int],
    self_skip: bool,
) -> list[torch.Tensor]:
    """Gradients of (x, skip, kernel, bn_w, bn_b, s1, de, be, s2, dc, s_out), then of
    (pn_w, pn_b) with the post-norm. post = [m, mean2, var2, qvec] of `fused_step`.

    With self_skip (the skip input is x), the adjoint convolution adds the skip gradient as it
    writes dx, so dx is the whole gradient of x.
    """
    c, e = codes.shape[-1], be.shape[0]
    cp, ep = PAD.get((c, e), (c, e))
    if cp != c:
        gy, codes, skip_codes, kernel, bn_w, bn_b, mean, var = (
            _pad(t, cp) for t in (gy, codes, skip_codes, kernel, bn_w, bn_b, mean, var)
        )
        de, be, dc = _pad(de, cp, ep), _pad(be, ep), _pad(dc, ep, cp)
        pn_w = None if pn_w is None else _pad(pn_w, cp)
        post = [post[0], _pad(post[1], cp), _pad(post[2], cp), post[3]]
    grads = _half_backward(
        gy, codes, skip_codes, kernel, s_in, s_skip, bn_w, bn_b, s1, de,
        be, s2, dc, s_out, mean, var, dw, eps, geom,
        post=None if pn_w is None else post, pn_w=pn_w, self_skip=self_skip, m=post[0],
    )  # fmt: skip
    if cp != c:
        for i in (0, 1, 2, 3, 4, *range(11, len(grads))):
            grads[i] = _cut(grads[i], c)
        grads[6], grads[7], grads[9] = _cut(grads[6], c, e), _cut(grads[7], e), _cut(grads[9], e, c)
    return grads


def _setup_context(ctx, inputs, output):
    (_, codes, _, skip_codes, kernel, s_in, s_skip, bn_w, bn_b,
     s1, de, be, s2, dc, s_out, pn_w, _, eps, geom, _, self_skip) = inputs  # fmt: skip
    _, _, mean, var, dw, *post = output
    ctx.post = pn_w is not None
    ctx.save_for_backward(
        codes, skip_codes, kernel, s_in, s_skip,
        bn_w, bn_b, s1, de, be, s2, dc, s_out, pn_w, mean, var, dw, *post,
    )  # fmt: skip
    ctx.eps, ctx.geom, ctx.self_skip = eps, geom, self_skip


def _backward(ctx, grads):
    # The op returns a list, so its gradients come as one list; only y's is used.
    *saved, main, mean2, var2, qvec = ctx.saved_tensors
    g = fused_step_backward(
        grads[0], *saved, [main, mean2, var2, qvec], ctx.eps, ctx.geom, ctx.self_skip
    )
    dx, dskip, g_kernel, g_bn_w, g_bn_b, g_s1, g_de, g_be, g_s2, g_dc, g_sout = g[:11]
    g_pn_w, g_pn_b = g[11:] if ctx.post else (None, None)
    dskip = dskip if ctx.post and not ctx.self_skip else None
    return (dx, None, dskip, None, g_kernel, None, None, g_bn_w, g_bn_b,
            g_s1, g_de, g_be, g_s2, g_dc, g_sout, g_pn_w, g_pn_b, *[None] * 4)  # fmt: skip


fused_step.register_autograd(_backward, setup_context=_setup_context)

# The parameters of one step inside `fused_block`, in order.
STEP_PARAMS = ("kernel", "bn_w", "bn_b", "s1", "de", "be", "s2", "dc", "s_out")


@triton_op("cascade::fused_block", mutates_args={})
def fused_block(
    x: torch.Tensor,
    codes: torch.Tensor,
    s_in: torch.Tensor,
    params_c2d: list[torch.Tensor],
    params_d2c: list[torch.Tensor],
    params_norm: list[torch.Tensor],
    eps: float,
    l: int,
    m: int,
    write_y: bool,
    prev: list[torch.Tensor],
    link: bool,
) -> list[torch.Tensor]:
    """One BB block in training: check to data, then data to check with the post-norm residual.

    x = codes * s_in carries only the gradient. params_* = the tensors of `STEP_PARAMS`; the
    s_out of the check-to-data step is the grid of the data frame. params_norm = [pn_w, pn_b] of
    the post-norm. Returns [y, out codes, mean and variance of each step, mean and variance of
    the sum, data-frame codes, dw of each step, m, qvec, m of the check-to-data step]. The last is
    empty except at a WIDE width of `pointwise.row_fwd`. With write_y False, y is left
    unwritten: the next fused step reads only the codes. The list ends with the link token.

    Link. The post-norm backward of a block needs sums over the gradient of its output y
    (`post_norm.sums`). The check-to-data adjoint convolution of the next block writes that
    gradient, so it forms the sums too (`conv.tanner.conv_backward_post`), and the separate pass
    drops out. With link, the token is an unwritten tensor of the shape of the sums. The next
    block takes prev = [m, input codes, qvec, s_in, token] of this block, and its backward
    returns the sums as the gradient of the token. Without link, the token is empty. prev is
    empty for no link. The caller links two blocks only when the next one reads y alone, as x
    and as the skip input.
    """
    k1, bw1, bb1, a1, de1, be1, e1, dc1, s_u = params_c2d
    k2, bw2, bb2, a2, de2, be2, e2, dc2, s_out = params_d2c
    _, u_codes, mean1, var1, dw1, (m1,) = _half_forward(
        codes, codes, k1, s_in, s_in, bw1, bb1, a1, de1, be1, e1, dc1, s_u,
        eps, [TANNER, l, m, 0], 0, None,
    )  # fmt: skip
    y, out, mean2, var2, dw2, (main, p_mean, p_var, qvec) = _half_forward(
        u_codes, codes, k2, s_u, s_in, bw2, bb2, a2, de2, be2, e2, dc2, s_out,
        eps, [TANNER, l, m, -1], -1 if write_y else 0, params_norm,
    )  # fmt: skip
    if link:
        b, t, s, c = codes.shape
        token = dw1.new_empty((post_rows(b, t, c, s, dw1.device), 3, c), dtype=torch.float32)
    else:
        token = dw1.new_empty(0, dtype=torch.float32)
    return [y, out, mean1, var1, mean2, var2, p_mean, p_var, u_codes, dw1, dw2, main, qvec, m1,
            token]  # fmt: skip


def _block_setup_context(ctx, inputs, output):
    _, codes, s_in, params_c2d, params_d2c, params_norm, eps, l, m, _, prev, link = inputs
    _, _, mean1, var1, mean2, var2, p_mean, p_var, u_codes, dw1, dw2, main, qvec, m1, _ = output
    ctx.save_for_backward(
        codes, s_in, *params_c2d, *params_d2c, *params_norm,
        mean1, var1, mean2, var2, u_codes, dw1, dw2, main, p_mean, p_var, qvec, m1, *prev[:4],
    )  # fmt: skip
    ctx.eps, ctx.l, ctx.m, ctx.prev, ctx.link = eps, l, m, 4 if prev else 0, link


@triton_op("cascade::fused_block_backward", mutates_args={})
def fused_block_backward(
    gy: torch.Tensor,
    saved: list[torch.Tensor],
    eps: float,
    l: int,
    m: int,
    part: torch.Tensor | None,
    n_prev: int,
) -> list[torch.Tensor]:
    """[dx, then the gradients of params_c2d, params_d2c, and params_norm] of `fused_block`.

    part: the post-norm sums of this block from the next block's backward (the link), or None.
    The last n_prev (4 or 0) saved tensors are prev[:4] of `fused_block`; with them, the list
    ends with the post-norm sums of the previous block.
    """
    codes, s_in, *rest = saved
    n = len(STEP_PARAMS)
    p1, p2, pn = rest[:n], rest[n : 2 * n], rest[2 * n : 2 * n + 2]
    rest = rest[2 * n + 2 :]
    prev = rest[len(rest) - n_prev :] if n_prev else None
    mean1, var1, mean2, var2, u_codes, dw1, dw2, *post, m1 = rest[: len(rest) - n_prev]
    k1, bw1, bb1, a1, de1, be1, e1, dc1, s_u = p1
    k2, bw2, bb2, a2, de2, be2, e2, dc2, s_out = p2
    g_u, dskip, *g2 = _half_backward(
        gy, u_codes, codes, k2, s_u, s_in, bw2, bb2, a2, de2, be2, e2, dc2,
        s_out, mean2, var2, dw2, eps, [TANNER, l, m, -1], post=post, pn_w=pn[0], part=part,
    )  # fmt: skip
    dx, _, *g1 = _half_backward(
        g_u, codes, codes, k1, s_in, s_in, bw1, bb1, a1, de1, be1, e1, dc1,
        s_u, mean1, var1, dw1, eps, [TANNER, l, m, 0], add=dskip, m=m1, prev=prev,
    )  # fmt: skip
    # g2 ends with the gradients of params_norm; with prev, g1 ends with the previous block's sums.
    ppart = [g1.pop()] if prev is not None else []
    return [dx, *g1, *g2, *ppart]


def _block_backward(ctx, grads):
    # The op returns a list, so its gradients come as one list; the used ones are y's and, with
    # the link, the token's (the post-norm sums of this block).
    part = grads[-1] if ctx.link and grads[-1] is not None else None
    g = fused_block_backward(
        grads[0], list(ctx.saved_tensors), ctx.eps, ctx.l, ctx.m, part, ctx.prev
    )
    g_prev = []
    if ctx.prev:
        g_prev = [None] * 4 + [g[-1]]
        g = g[:-1]
    n = len(STEP_PARAMS)
    g1, g2, g_norm = g[1 : 1 + n], g[1 + n : 1 + 2 * n], g[1 + 2 * n :]
    return g[0], None, None, g1, g2, g_norm, None, None, None, None, g_prev, None


fused_block.register_autograd(_block_backward, setup_context=_block_setup_context)


@triton_op("cascade::fused_head", mutates_args={})
def fused_head(
    y: torch.Tensor,
    codes: torch.Tensor,
    kernel: torch.Tensor,
    s_in: torch.Tensor,
    bn_w: torch.Tensor,
    bn_b: torch.Tensor,
    s1: torch.Tensor,
    de: torch.Tensor,
    be: torch.Tensor,
    s2: torch.Tensor,
    dc: torch.Tensor,
    s_out: torch.Tensor,
    tables: list[torch.Tensor],
    eps: float,
    weight: int,
) -> list[torch.Tensor]:
    """The head step and its pool (surface and color codes), in training.

    y = codes * s_in is the trunk output (B, T, N, C) and carries only the gradient. The head
    reads the codes of its tiles through `tables` (`head.conv_backward`). The row part
    runs `pointwise.row_post` with the Monarch maps De and Dc, without a residual: its skip
    codes only enter the statistics of y = codes * s_in + m, which the head discards, so they
    stay unset. Returns [pool (B, T - 1, 1, C), batch mean, biased batch variance, dw, m].
    """
    nbr, types = tables[0], tables[1]
    c = codes.shape[-1]
    scaled = (kernel * s_in).float().contiguous()
    dw, stats = head.conv_stats(codes, scaled, nbr, types, codes.shape[1] - kernel.shape[1] + 1)
    n = dw.numel() // c
    mean, var, vec, scal = glue.forward_params(stats, n, eps, bn_w, bn_b, be, s1, s2, s_in, s_out)
    unset = torch.empty(dw.shape, device=dw.device, dtype=torch.int8)
    m, _ = pointwise.row_post(dw, unset, vec, scal, de.contiguous(), dc.contiguous())
    return [head.pool(m, s_out, weight), mean, var, dw, m]


@triton_op("cascade::fused_head_backward", mutates_args={})
def fused_head_backward(
    g_pool: torch.Tensor,
    codes: torch.Tensor,
    kernel: torch.Tensor,
    s_in: torch.Tensor,
    bn_w: torch.Tensor,
    bn_b: torch.Tensor,
    s1: torch.Tensor,
    de: torch.Tensor,
    be: torch.Tensor,
    s2: torch.Tensor,
    dc: torch.Tensor,
    s_out: torch.Tensor,
    mean: torch.Tensor,
    var: torch.Tensor,
    dw: torch.Tensor,
    m: torch.Tensor,
    tables: list[torch.Tensor],
    eps: float,
    weight: int,
) -> list[torch.Tensor]:
    """Gradients of (y, kernel, bn_w, bn_b, s1, de, be, s2, dc, s_out) of `fused_head`.

    The row kernel runs with the identity post vector (`glue.row_params` with ident), so it
    passes the gradient of the pool unchanged to m.
    """
    c = dw.shape[-1]
    n = dw.numel() // c
    gy, g_sout = head.pool_backward(g_pool, m, s_out, weight)
    vec, scal = glue.row_params(mean, var, eps, bn_w, bn_b, be, s1, s2, s_in, s_out, ident=True)
    de, dc = de.contiguous(), dc.contiguous()
    unset = torch.empty(dw.shape, device=dw.device, dtype=torch.int8)
    g_dw, _, pvec, pmat = pointwise.row_backward(dw, unset, gy, vec, scal, de, dc, True, m)
    g_bn_w, g_shift, g_s1, g_de, g_be, g_s2, g_dc, _, alpha, beta = glue.backward_params(
        pvec, pmat, mean, var, bn_w, de, dc, eps, n
    )
    dx, g_kernel = head.conv_backward(
        g_dw, dw, alpha, beta, kernel.float().contiguous(), codes, tables
    )
    g_kernel = (g_kernel * s_in).to(kernel.dtype)
    return [dx, g_kernel, g_bn_w, g_shift, g_s1, g_de, g_be, g_s2, g_dc, g_sout]


def _head_setup_context(ctx, inputs, output):
    (_, codes, kernel, s_in, bn_w, bn_b, s1, de, be, s2, dc, s_out, tables, eps, weight) = inputs
    _, mean, var, dw, m = output
    ctx.save_for_backward(
        codes, kernel, s_in, bn_w, bn_b, s1, de, be, s2, dc, s_out, mean, var, dw, m, *tables
    )
    ctx.eps, ctx.weight = eps, weight


def _head_backward(ctx, grads):
    (codes, kernel, s_in, bn_w, bn_b, s1, de, be, s2, dc, s_out, mean, var, dw, m,
     *tables) = ctx.saved_tensors  # fmt: skip
    g = fused_head_backward(
        grads[0], codes, kernel, s_in, bn_w, bn_b, s1, de, be, s2, dc, s_out,
        mean, var, dw, m, list(tables), ctx.eps, ctx.weight,
    )  # fmt: skip
    dx, g_kernel, g_bn_w, g_bn_b, g_s1, g_de, g_be, g_s2, g_dc, g_sout = g
    return (dx, None, g_kernel, None, g_bn_w, g_bn_b, g_s1, g_de, g_be, g_s2, g_dc, g_sout,
            [None] * len(tables), None, None)  # fmt: skip


fused_head.register_autograd(_head_backward, setup_context=_head_setup_context)


# ---------------------------------------------------------------------------------------------
# The decoder on the fused ops
# ---------------------------------------------------------------------------------------------


def kernel_rows(p, s_in: torch.Tensor) -> torch.Tensor:
    """The quantized depthwise kernel of the step `p` (`StepParams`) for the input grid s_in, in
    the layout of the fused convolution.

    Grid: (2, kt * k, C), the X kernel then the Z kernel. Torus and color tiles: (types * k, kt,
    C), weight row k * (target type) + tap.
    """
    w = p.kernel(s_in)
    c = w.shape[0]
    if isinstance(p.stencil.geometry, Grid):
        return w.permute(1, 2, 3, 0).reshape(2, -1, c)
    return w.permute(1, 3, 2, 0).reshape(-1, w.shape[2], c)


def step_params(p, s_in: torch.Tensor, s_skip: torch.Tensor | None) -> list[torch.Tensor]:
    """The tensors of `STEP_PARAMS` of the step `p` (`StepParams`) for the input grid s_in and
    the skip grid s_skip.

    They are the kernel, BatchNorm, requant scales, Monarch matrices (with gamma and the
    power-of-two snaps folded in), and output scale.
    """
    f_e, f_c = p.factors(s_skip)
    return [
        kernel_rows(p, s_in).float().contiguous(),
        p.norm.weight,
        p.norm.bias,
        p.dw_quant.scale,
        p.expand.dense(factor=f_e),
        p.expand_bias,
        p.expand_quant.scale,
        p.contract.dense(p.gamma, f_c),
        p.out_quant.scale,
    ]


def _autocast_bf16() -> bool:
    return torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16


def applies(decoder, x: torch.Tensor) -> bool:
    """Return True when `forward` runs: the rapids preset in training on CUDA under bf16 autocast,
    with rounding activation scales, a tail without `down` and a trunk width that the kernels
    handle.
    """
    if not (TRITON and x.is_cuda and decoder.training and _autocast_bf16()):
        return False
    if not decoder.config.is_preset("rapids"):
        return False
    p = decoder.params()
    if not p.embed_quant.rounding or p.tail.down_weight is not None:
        return False
    step = p.trunk[0][-1]
    return supports(step.weight.shape[0], step.expand_bias.shape[0], step.stencil)


class _EmbedGrad(torch.autograd.Function):
    """The embedding (B, T, S, C) of the codes idx, as a tensor that carries only the gradient.

    The first fused step reads only the codes, so the forward leaves the values unwritten. The
    backward sums the gradient of each table row (`pointwise.table_grad`).
    """

    @staticmethod
    def forward(ctx, table, idx):
        ctx.save_for_backward(idx)
        ctx.rows = table.shape[0]
        return table.new_empty(*idx.shape, table.shape[1])

    @staticmethod
    def backward(ctx, g):
        (idx,) = ctx.saved_tensors
        return pointwise.table_grad(idx, g.float(), ctx.rows), None


def _embed(p, idx: torch.Tensor):
    """(values that carry the gradient, scale, INT8 codes) of the embedding of the site codes
    idx (B, T, S); p is the `DecoderParams`."""
    with torch.autocast(device_type="cuda", enabled=False):
        table, codes = p.embed_table()
    return _EmbedGrad.apply(table, idx), p.embed_quant.scale, codes[idx].contiguous()


def _step(p, x, s, codes, y_nw: int):
    """A trunk step `p` (`StepParams`) with its own input as the skip input (surface, color), or
    a head step."""
    params = step_params(p, s, s if p.residual else None)
    pn = p.post_norm
    s32 = s.float()
    y, out, mean, var, _, _, p_mean, p_var, _ = fused_step(
        x, codes, x, codes, params[0], s32, s32, *params[1:],
        None if pn is None else pn.weight, None if pn is None else pn.bias,
        p.norm.eps, conv.geom(p.stencil), y_nw, p.residual,
    )  # fmt: skip
    n = out.numel() / mean.numel()
    update_running_stats(p.norm, mean, var, n)
    if pn is not None:
        update_running_stats(pn, p_mean, p_var, n)
    return y, params[-1], out


def _block(c2d, d2c, x, s, codes, write_y: bool, link: dict):
    """A BB block of the steps c2d and d2c (`StepParams`) as one `fused_block` op. link carries
    prev between consecutive blocks."""
    p1 = step_params(c2d, s, None)
    p2 = step_params(d2c, p1[-1], s)
    pn = d2c.post_norm
    _, l, m, _ = conv.geom(c2d.stencil)
    prev, nxt = link.get("prev", []), link.get("next", False)
    s_in = s.float()
    y, out, mean1, var1, mean2, var2, p_mean, p_var, *rest = fused_block(
        x, codes, s_in, p1, p2, [pn.weight, pn.bias], c2d.norm.eps, l, m, write_y, prev, nxt,
    )  # fmt: skip
    # rest = [u codes, dw1, dw2, m, qvec, m1, token].
    link["prev"] = [rest[3], codes, rest[4], s_in, rest[6]] if nxt else []
    n = out.numel() / mean1.numel()
    t = out.shape[1]
    update_running_stats(c2d.norm, mean1, var1, (t - 1) * n / t)
    update_running_stats(d2c.norm, mean2, var2, n)
    update_running_stats(pn, p_mean, p_var, n)
    return y, p2[-1], out


def _head_kind(p) -> str | None:
    """ "bb" (`bb_head`) or "head" (`fused_head`) when the head of the decoder `p`
    (`DecoderParams`) runs a fused op with its pool, else None (reference head).
    """
    head, trunk = p.head, p.trunk[0][0]
    c, e = head.weight.shape[0], head.expand_bias.shape[0]
    geometry = trunk.stencil.geometry
    if isinstance(geometry, (Grid, Hex)):
        return "head" if (c, e) not in PAD and supports(c, e) else None
    if isinstance(geometry, Torus) and supports(c, e, trunk.stencil):
        pre, h = p.tail.pre_weight.shape[0], p.tail.gru_weight_hh.shape[1]
        w = _support(p.pool_weight)[0].shape[1]
        if bb_head.supports(pre, h, len(head.stencil.neighbors), w):
            return "bb"
    return None


# Host-side tables, built once per stencil or pool buffer and device. torch.compile does not
# trace their construction.
_TABLES: dict = {}


@torch.compiler.disable
def _head_tables(st, n_tiles: int, device) -> list[torch.Tensor]:
    """The int32 tables of the `head` kernels for the head stencil `st` on n_tiles tiles.

    (nbr, types, inv, tiles, other): the head taps as tile indices (-1: no tile), the target
    types, inv[h, p] = s K + j for the taps (s, j) that read tile tiles[h] (-1 pads), the tiles
    that the head reads, and the tiles that no tap reads.
    """
    import numpy as np

    key = ("head", id(st), n_tiles, device)
    if key not in _TABLES:
        nbr, k = st.neighbors, st.taps
        used = np.unique(nbr[nbr >= 0])
        taps = [[s * k + j for s, j in zip(*np.nonzero(nbr == u))] for u in used]
        inv = np.full((len(used), max(map(len, taps))), -1)
        for h, t in enumerate(taps):
            inv[h, : len(t)] = t
        other = np.setdiff1d(np.arange(n_tiles), used)
        tables = (nbr, st.target_type, inv, used, other)
        _TABLES[key] = [
            torch.from_numpy(np.ascontiguousarray(t, dtype=np.int32)).to(device) for t in tables
        ]
    return _TABLES[key]


@torch.compiler.disable
def _support(pool_weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float]:
    """(idx (K, w) int32, its bf16 fragments of `bb_head.support_t_frags`, 1 / sqrt(w)) of the
    pool weights.
    """
    key = ("pool", pool_weight.data_ptr(), pool_weight.device)
    if key not in _TABLES:
        k, s = pool_weight.shape
        idx = torch.nonzero(pool_weight)[:, 1].view(k, -1).to(torch.int32)
        scale = float(pool_weight[0, idx[0, 0]])
        _TABLES[key] = idx, bb_head.support_t_frags(idx, s), scale
    return _TABLES[key]


def _bb_tail(p, u: torch.Tensor) -> torch.Tensor:
    """Pool, pre, GRU and readout of the BB decoder `p` (`DecoderParams`) as one op: the logits
    (B, K) of the last round. u: (B, T, S, C). The op writes a logit per round, and the gradient
    of the earlier rounds is zero.
    """
    t = p.tail
    idx, supt, scale = _support(p.pool_weight)
    with torch.autocast(device_type="cuda", enabled=False):
        # The pool and pre commute: pre(pool(u)) = pool(u @ W^T) + b, every weight 1 / sqrt(w).
        v = (u.float() @ t.pre_weight.T) * scale
        return bb_head.fused_bb_head(
            v.contiguous(), idx, supt, t.pre_bias, t.gru_weight_ih, t.gru_bias_ih,
            t.gru_weight_hh, t.gru_bias_hh, t.readout_weight[0], t.readout_bias, t.sig_table,
            t.tanh_table,
        )[0][:, -1]  # fmt: skip


def forward(decoder, x: torch.Tensor) -> torch.Tensor | None:
    """`Decoder.forward` of a rapids decoder in training on the fused ops: logits (B, K), or
    None where `applies` is False.

    The ops read the decoder's parameters through `Decoder.params`. The head and the tail run
    the decoder's own modules where the fused head does not apply.
    """
    if not applies(decoder, x):
        return None
    p = decoder.params()
    h, s, codes = _embed(p, decoder.sites(x))
    kind = _head_kind(p)
    link = {}
    for i, steps in enumerate(p.trunk):
        last = i + 1 == len(p.trunk)
        # A fused consumer reads only the codes; the reference head reads the values.
        y_nw = -1 if last and kind is None else 0
        if len(steps) == 2:
            link["next"] = not last
            h, s, codes = _block(*steps, h, s, codes, y_nw != 0, link)
        else:
            h, s, codes = _step(steps[0], h, s, codes, y_nw)
    if kind == "bb":
        u, _, _ = _step(p.head, h, s, codes, -1)
        return _bb_tail(p, u)
    if kind == "head":
        params = step_params(p.head, s, None)
        tables = _head_tables(p.head.stencil, codes.shape[2], codes.device)
        pooled, mean, var, dw, _ = fused_head(
            h, codes, params[0], s.float(), *params[1:], tables, p.head.norm.eps,
            p.pool_weight.shape[1],
        )  # fmt: skip
        update_running_stats(p.head.norm, mean, var, dw.numel() / mean.numel())
        return decoder.tail(pooled)[0]
    from cascade.model.blocks import Features

    u = decoder.head(Features(h, s, codes)).values
    return decoder.tail(u, p.pool_weight)[0]
