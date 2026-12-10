"""The dense pointwise maps of an inverted step, fused with their BatchNorm and SiLU.

For a training-mode BatchNorm1d `norm`, `bn_mlp(x, norm, w1, b1, w2, gamma, skip)` computes

    y = skip + gamma * (silu(norm(x) @ w1.T + b1) @ w2.T)

over the last axis of x (..., C), with w1 (E, C) and w2 (C, E). Without skip and gamma, y is the
contract output. The E-wide intermediate never reaches memory: the forward keeps it on chip, and
the backward recomputes it. The op differentiates with respect to x, skip, w1, b1, w2, gamma
and the affine of `norm`, and it updates the running statistics as `norm` does.

x is bf16; `supports` is false for any other dtype, and callers then take the PyTorch path.
The forward runs the BatchNorm statistics pass of `batchnorm`, then `_fwd`, which walks the
hidden channels in chunks of EB, or of 16 where EB does not divide E. The backward runs the CUDA kernel of `mlp_bwd`,
which computes the gradient at the BatchNorm output (in bf16), the BatchNorm sums and the
weight gradients in one pass, then the BatchNorm input-gradient pass of `batchnorm`. The CUDA
kernel writes per-block partial sums, and torch adds them in fp64, so the results do not depend
on the run.

The products run in bf16 on the tensor cores and sum in fp32. The normalized input, the SiLU
output and the gradients that enter a product round to bf16, as in the PyTorch path. The expand
output, the bias, the SiLU and the residual sum stay fp32, and y rounds once. The PyTorch path
under autocast also rounds the expand and contract outputs and gamma * w2 to bf16, so the two
paths differ by bf16 rounding.
"""

import torch
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton

from cascade.model.kernels import runtime
from cascade.model.kernels.norm import batchnorm
from cascade.model.kernels.pointwise import mlp_bwd

EB = 32  # hidden channels per chunk of `_fwd` where EB divides E
BM = 64  # rows per tile of `_fwd`
WARPS = 4
GRADS = tuple[(torch.Tensor,) * 7]  # the gradients that the backward op returns


def supports(channels: int, hidden: int, dtype: torch.dtype) -> bool:
    """Whether the kernels run bf16 x with C channels and E hidden channels: `runtime.available`,
    a power of two C (the forward's row tile), and the limits of `mlp_bwd.supports`."""
    return (
        dtype == torch.bfloat16
        and runtime.available()
        and channels & (channels - 1) == 0
        and mlp_bwd.supports(channels, hidden)
    )


@triton.jit
def _norm(x_ptr, ofs, mask, stat_ptr, nw_ptr, nb_ptr, cols, C: tl.constexpr, dtype: tl.constexpr):
    """(v, mean, z): the input tile, the batch mean and the BatchNorm output in dtype."""
    mean, invstd = tl.load(stat_ptr + cols), tl.load(stat_ptr + C + cols)
    nw, nb = tl.load(nw_ptr + cols).to(tl.float32), tl.load(nb_ptr + cols).to(tl.float32)
    v = tl.load(x_ptr + ofs, mask=mask, other=0.0).to(tl.float32)
    z = ((v - mean[None, :]) * invstd[None, :] * nw[None, :] + nb[None, :]).to(dtype)
    return v, mean, z


@triton.jit
def _expand(z, w1_ptr, b1_ptr, hid, cols, C: tl.constexpr):
    """(w1 chunk (EB, C), expand output with the bias (BM, EB)) of hidden channels hid."""
    w1 = tl.load(w1_ptr + hid[:, None] * C + cols[None, :])
    u = tl.dot(z, tl.trans(w1))
    return w1, u + tl.load(b1_ptr + hid).to(tl.float32)[None, :]


@triton.jit
def _fwd(
    x_ptr, skip_ptr, stat_ptr, nw_ptr, nb_ptr, w1_ptr, b1_ptr, w2_ptr, gamma_ptr, y_ptr, N,
    C: tl.constexpr, E: tl.constexpr, EB: tl.constexpr, BM: tl.constexpr, SKIP: tl.constexpr,
):  # fmt: skip
    """y = skip + gamma * (silu(BN(x) w1^T + b1) w2^T) of one row tile."""
    cols = tl.arange(0, C)
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    mask = (rows < N)[:, None]
    ofs = rows.to(tl.int64)[:, None] * C + cols[None, :]
    _, _, z = _norm(x_ptr, ofs, mask, stat_ptr, nw_ptr, nb_ptr, cols, C, w1_ptr.dtype.element_ty)
    m = tl.zeros((BM, C), tl.float32)
    for c in tl.static_range(E // EB):
        hid = c * EB + tl.arange(0, EB)
        w1, u = _expand(z, w1_ptr, b1_ptr, hid, cols, C)
        w2t = tl.load(w2_ptr + cols[None, :] * E + hid[:, None])  # (EB, C)
        m = tl.dot((u * tl.sigmoid(u)).to(w1.dtype), w2t, m)
    y = tl.load(gamma_ptr + cols).to(tl.float32)[None, :] * m
    if SKIP:
        y += tl.load(skip_ptr + ofs, mask=mask, other=0.0).to(tl.float32)
    tl.store(y_ptr + ofs, y, mask=mask)


@triton_op("cascade::bn_mlp", mutates_args={})
def _bn_mlp(
    x: torch.Tensor, skip: torch.Tensor | None, nw: torch.Tensor, nb: torch.Tensor, eps: float,
    w1: torch.Tensor, b1: torch.Tensor, w2: torch.Tensor, gamma: torch.Tensor,
    out_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:  # fmt: skip
    """(y in out_dtype, batch mean, biased batch variance) of contiguous x (..., C)."""
    mean, invstd, var = batchnorm._batch_stats(x, None, None, eps)
    stat = torch.stack([mean, invstd])
    c, e = x.shape[-1], w1.shape[0]
    n = x.numel() // c
    y = torch.empty(x.shape, device=x.device, dtype=out_dtype)
    wrap_triton(_fwd)[(triton.cdiv(n, BM),)](
        x, x if skip is None else skip, stat, nw, nb, w1.to(x.dtype), b1, w2.to(x.dtype), gamma,
        y, n, C=c, E=e, EB=EB if e % EB == 0 else 16, BM=BM, SKIP=skip is not None, num_warps=WARPS,
    )  # fmt: skip
    return y, mean, var


@triton_op("cascade::bn_mlp_backward", mutates_args={})
def _bn_mlp_backward(
    dy: torch.Tensor, x: torch.Tensor, nw: torch.Tensor, nb: torch.Tensor, mean: torch.Tensor,
    var: torch.Tensor, eps: float, w1: torch.Tensor, b1: torch.Tensor, w2: torch.Tensor,
    gamma: torch.Tensor,
) -> GRADS:  # fmt: skip
    """(dx, d nw, d nb, d w1, d b1, d w2, d gamma) from the gradient dy of y."""
    c, e = x.shape[-1], w1.shape[0]
    stat = torch.stack([mean, torch.rsqrt(var + eps)])
    gz, part = mlp_bwd.backward(
        dy.to(x.dtype), x, stat, nw, nb, w1.to(x.dtype), b1, w2.to(x.dtype), gamma
    )
    p = part.double().sum(0)
    sums = p[2 * c * e + e :].view(2, c).float()
    d, dw1 = p[: c * e].view(c, e), p[c * e : 2 * c * e].view(e, c)
    db1 = p[2 * c * e : 2 * c * e + e]
    dx, _, _ = batchnorm._grad_input(gz, x, None, None, nw, nb, stat, sums, False)
    return (
        dx,
        (sums[1] * stat[1]).to(nw.dtype),
        sums[0].to(nb.dtype),
        dw1.to(w1.dtype),
        db1.to(b1.dtype),
        (gamma.double()[:, None] * d).to(w2.dtype),
        (w2.double() * d).sum(1).to(gamma.dtype),
    )


def _setup(ctx, inputs, output):
    x, skip, nw, nb, eps, w1, b1, w2, gamma, _ = inputs
    ctx.save_for_backward(x, nw, nb, w1, b1, w2, gamma, output[1], output[2])
    ctx.eps, ctx.skip_dtype = eps, None if skip is None else skip.dtype


def _grad(ctx, dy, *_):
    x, nw, nb, w1, b1, w2, gamma, mean, var = ctx.saved_tensors
    dy = dy.contiguous()
    dx, dnw, dnb, dw1, db1, dw2, dgamma = _bn_mlp_backward(
        dy, x, nw, nb, mean, var, ctx.eps, w1, b1, w2, gamma
    )
    dskip = None if ctx.skip_dtype is None else dy.to(ctx.skip_dtype)
    return dx, dskip, dnw, dnb, None, dw1, db1, dw2, dgamma, None


_bn_mlp.register_autograd(_grad, setup_context=_setup)


def bn_mlp(
    x: torch.Tensor,
    norm: torch.nn.BatchNorm1d,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    gamma: torch.Tensor | None = None,
    skip: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """skip + gamma * (silu(norm(x) @ w1.T + b1) @ w2.T) for a training-mode `norm`.

    Without skip, gamma defaults to ones and y is the contract output. out_dtype defaults to the
    dtype of x.
    """
    gamma = torch.ones_like(norm.weight) if gamma is None else gamma
    y, mean, var = _bn_mlp(
        x.contiguous(),
        None if skip is None else skip.contiguous(),
        norm.weight,
        norm.bias,
        norm.eps,
        w1,
        b1,
        w2,
        gamma,
        x.dtype if out_dtype is None else out_dtype,
    )
    batchnorm._update_running(norm, mean, var, x.numel() // x.shape[-1])
    return y
