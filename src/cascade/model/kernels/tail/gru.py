"""The GRU of the SiLU tail on CUDA, forward and backward, one round at a time.

`last_state(gru, x)` returns the state after the last round, (N, H), of the exact `GRU` on
inputs x (N, T, P), as `GRU.forward` computes it:

    r   = sigmoid(x_t W_ir^T + b_ir + h W_hr^T + b_hr)
    z   = sigmoid(x_t W_iz^T + b_iz + h W_hz^T + b_hz)
    n   = tanh(x_t W_in^T + b_in + r * (h W_hn^T + b_hn))
    h_t = n + z * (h_{t-1} - n),  h_{-1} = 0

The rounds run in order. Per round `_cell_kernel` forms the gates and the new state in one pass:
each program owns BN rows (one per shot and logical) and BH hidden units of all three gates, so
the gate inputs never leave the chip. The forward keeps h of every round, (T, N, H).

The backward walks the rounds in reverse. Per round `_cell_kernel` recomputes the gates from
x_t and h_{t-1} and writes their gradients D, (N, 4 H): d(r), d(z), d(n) and
d(c_n) = d(n) * r, all with respect to the gate inputs before the nonlinearity. Matrix products
then give the gradients of x_t, h_{t-1} and the weights.

Precision. The weights round to the dtype of x; the products accumulate in fp32. bf16 operands
use the tensor cores. fp32 operands use TF32 where torch.backends.cuda.matmul.allow_tf32 is
set, as the matrix products of the PyTorch GRU do, and exact fp32 products elsewhere. The gates
and the state update run in fp32, with exact sigmoid and tanh; the state is stored in the dtype
of x. The weight gradients sum in fp32 and keep the weights' dtype.

`_cell_kernel` autotunes on its first call for a shape; under CUDA graphs that call belongs to
the eager warmup. Its configs sum the products in different orders. In deterministic mode
(`triton_util.deterministic`) it runs one fixed config instead. The kernel has no atomics.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from cascade.model.kernels.triton_util import deterministic, dot

# The hidden size and the GRU input size must be multiples of this.
ALIGN = 64


def _config(bn: int, bh: int, bk: int, warps: int, stages: int):
    return triton.Config({"BN": bn, "BH": bh, "BK": bk}, num_warps=warps, num_stages=stages)


_CONFIGS = [
    _config(64, 64, 32, 4, 3),
    _config(128, 64, 32, 8, 3),
    _config(64, 32, 64, 4, 3),
    _config(128, 32, 32, 4, 4),
    _config(64, 64, 64, 4, 2),
    _config(128, 64, 64, 8, 2),
]


@triton.jit
def _bias(ptr, g, j, H: tl.constexpr):
    """The bias of gate g at hidden units j, as a (1, BH) fp32 row."""
    return tl.load(ptr + g * H + j).to(tl.float32)[None, :]


@triton.autotune(_CONFIGS, key=["P", "H", "HAS_H", "BACKWARD", "IEEE"])
@triton.jit
def _cell_kernel(
    x_ptr,  # (N, P) at row stride sx: x_t
    hp_ptr,  # (N, H): h_{t-1}; unread without HAS_H
    wi_ptr,  # (3 H, P): W_ih, gate rows r, z, n
    bi_ptr,  # (3 H,): b_ih
    wh_ptr,  # (3 H, H): W_hh
    bh_ptr,  # (3 H,): b_hh
    dh_ptr,  # (N, H): gradient of h_t; read in the backward only
    out_ptr,  # (N, H): h_t in the forward, d(h_t) * z in the backward
    d_ptr,  # (N, 4 H): gate gradients; written in the backward only
    N,
    sx,
    P: tl.constexpr,
    H: tl.constexpr,
    HAS_H: tl.constexpr,
    BACKWARD: tl.constexpr,
    IEEE: tl.constexpr,
    BN: tl.constexpr,
    BH: tl.constexpr,
    BK: tl.constexpr,
):
    """One round of the GRU for rows (BN) x hidden units (BH). The H // BH programs of a row
    block are adjacent, so they read its x and h rows while those sit in L2.
    """
    pid = tl.program_id(0)
    nj: tl.constexpr = H // BH
    rows = (pid // nj) * BN + tl.arange(0, BN)
    rm = rows < N
    rows = rows.to(tl.int64)
    j = (pid % nj) * BH + tl.arange(0, BH)
    kk = tl.arange(0, BK)
    dt = wi_ptr.dtype.element_ty
    ar = tl.zeros((BN, BH), tl.float32)
    az = tl.zeros((BN, BH), tl.float32)
    an = tl.zeros((BN, BH), tl.float32)
    cn = tl.zeros((BN, BH), tl.float32)
    for k0 in range(0, P, BK):
        k = k0 + kk
        x = tl.load(x_ptr + rows[:, None] * sx + k[None, :], mask=rm[:, None], other=0.0)
        # W_g^T[k, j] = W[g H + j, k]
        wt = j[None, :] * P + k[:, None]
        ar = dot(x, tl.load(wi_ptr + wt), ar, IEEE)
        az = dot(x, tl.load(wi_ptr + H * P + wt), az, IEEE)
        an = dot(x, tl.load(wi_ptr + 2 * H * P + wt), an, IEEE)
    if HAS_H:
        for k0 in range(0, H, BK):
            k = k0 + kk
            hk = tl.load(hp_ptr + rows[:, None] * H + k[None, :], mask=rm[:, None], other=0.0)
            wt = j[None, :] * H + k[:, None]
            ar = dot(hk, tl.load(wh_ptr + wt), ar, IEEE)
            az = dot(hk, tl.load(wh_ptr + H * H + wt), az, IEEE)
            cn = dot(hk, tl.load(wh_ptr + 2 * H * H + wt), cn, IEEE)
        hp = tl.load(hp_ptr + rows[:, None] * H + j[None, :], mask=rm[:, None], other=0.0)
        hp = hp.to(tl.float32)
    else:
        hp = tl.zeros((BN, BH), tl.float32)
    r = tl.sigmoid(ar + _bias(bi_ptr, 0, j, H) + _bias(bh_ptr, 0, j, H))
    z = tl.sigmoid(az + _bias(bi_ptr, 1, j, H) + _bias(bh_ptr, 1, j, H))
    cn = cn + _bias(bh_ptr, 2, j, H)
    n = libdevice.tanh(an + _bias(bi_ptr, 2, j, H) + r * cn)
    at = rows[:, None] * H + j[None, :]
    if BACKWARD:
        dh = tl.load(dh_ptr + at, mask=rm[:, None], other=0.0).to(tl.float32)
        tl.store(out_ptr + at, (dh * z).to(dt), mask=rm[:, None])
        dan = dh * (1.0 - z) * (1.0 - n * n)
        dar = dan * cn * r * (1.0 - r)
        daz = dh * (hp - n) * z * (1.0 - z)
        at = rows[:, None] * (4 * H) + j[None, :]
        tl.store(d_ptr + at, dar.to(dt), mask=rm[:, None])
        tl.store(d_ptr + H + at, daz.to(dt), mask=rm[:, None])
        tl.store(d_ptr + 2 * H + at, dan.to(dt), mask=rm[:, None])
        tl.store(d_ptr + 3 * H + at, (dan * r).to(dt), mask=rm[:, None])
    else:
        tl.store(out_ptr + at, (n + z * (hp - n)).to(dt), mask=rm[:, None])


def _cell(x, hp, w_ih, b_ih, w_hh, b_hh, out, dh=None, d=None) -> None:
    """Launch `_cell_kernel` on one round: the forward without dh, the backward with it. x is
    (N, P) with unit column stride."""
    n, width = x.shape
    hidden = w_hh.shape[1]
    meta = {"P": width, "H": hidden, "HAS_H": hp is not None, "BACKWARD": dh is not None}
    meta["IEEE"] = x.dtype == torch.float32 and not torch.backends.cuda.matmul.allow_tf32
    args = (x, x if hp is None else hp, w_ih, b_ih, w_hh, b_hh)
    args += (out if dh is None else dh, out, out if d is None else d, n, x.stride(0))
    grid = lambda c: (triton.cdiv(n, c["BN"]) * (hidden // c["BH"]),)
    if not deterministic():
        _cell_kernel[grid](*args, **meta)
        return
    c = _CONFIGS[0]
    _cell_kernel.fn[grid(c.kwargs)](
        *args, **meta, **c.kwargs, num_warps=c.num_warps, num_stages=c.num_stages
    )


def _mm32(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """a @ b in fp32."""
    return a @ b if a.dtype == torch.float32 else torch.mm(a, b, out_dtype=torch.float32)


@torch.library.custom_op("cascade::gru_tail_fwd", mutates_args=())
def gru_tail_fwd(
    x: torch.Tensor,
    w_ih: torch.Tensor,
    b_ih: torch.Tensor,
    w_hh: torch.Tensor,
    b_hh: torch.Tensor,
) -> torch.Tensor:
    """The states hs (T, N, H) of every round of the inputs x (N, T, P)."""
    n, t, _ = x.shape
    w_ih, w_hh = w_ih.to(x.dtype), w_hh.to(x.dtype)
    hs = x.new_empty(t, n, w_hh.shape[1])
    for i in range(t):
        _cell(x[:, i], hs[i - 1] if i else None, w_ih, b_ih, w_hh, b_hh, hs[i])
    return hs


@gru_tail_fwd.register_fake
def _(x, w_ih, b_ih, w_hh, b_hh):
    return x.new_empty(x.shape[1], x.shape[0], w_hh.shape[1])


@torch.library.custom_op("cascade::gru_tail_bwd", mutates_args=())
def gru_tail_bwd(
    g: torch.Tensor,
    x: torch.Tensor,
    w_ih: torch.Tensor,
    b_ih: torch.Tensor,
    w_hh: torch.Tensor,
    b_hh: torch.Tensor,
    hs: torch.Tensor,
) -> list[torch.Tensor]:
    """The gradients (x, W_ih, b_ih, W_hh, b_hh) of the gradient g (N, H) of the last state.
    The gradient of x is (T, N, P); the weight and bias gradients sum in fp32.
    """
    n, t, _ = x.shape
    hidden = w_hh.shape[1]
    h2 = 2 * hidden
    ref = (w_ih, b_ih, w_hh, b_hh)
    f32 = lambda w: torch.zeros_like(w, dtype=torch.float32)
    dw_ih, db_ih, dw_hh, db_hh = (f32(w) for w in ref)
    w_ih, w_hh = w_ih.to(x.dtype), w_hh.to(x.dtype)
    dx = x.new_empty(t, n, x.shape[2])
    dh = g.to(x.dtype).contiguous()
    dhz = torch.empty_like(dh)
    d = x.new_empty(n, 4 * hidden)
    da, dc_rz, dc_n = d[:, : 3 * hidden], d[:, :h2], d[:, 3 * hidden :]
    for i in reversed(range(t)):
        hp = hs[i - 1] if i else None
        _cell(x[:, i], hp, w_ih, b_ih, w_hh, b_hh, dhz, dh, d)
        dw_ih += _mm32(da.T, x[:, i])
        db = d.sum(0, dtype=torch.float32)
        db_ih += db[: 3 * hidden]
        db_hh[:h2] += db[:h2]
        db_hh[h2:] += db[3 * hidden :]
        if hp is not None:
            dw_hh[:h2] += _mm32(dc_rz.T, hp)
            dw_hh[h2:] += _mm32(dc_n.T, hp)
            dh = torch.addmm(dhz, dc_rz, w_hh[:h2]).addmm_(dc_n, w_hh[h2:])
        torch.matmul(da, w_ih, out=dx[i])
    return [dx, *(gr.to(w.dtype) for gr, w in zip((dw_ih, db_ih, dw_hh, db_hh), ref))]


@gru_tail_bwd.register_fake
def _(g, x, w_ih, b_ih, w_hh, b_hh, hs):
    dx = x.new_empty(x.shape[1], x.shape[0], x.shape[2])
    return [dx, *(torch.empty_like(t) for t in (w_ih, b_ih, w_hh, b_hh))]


class _LastState(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w_ih, b_ih, w_hh, b_hh):
        hs = gru_tail_fwd(x, w_ih, b_ih, w_hh, b_hh)
        ctx.save_for_backward(x, w_ih, b_ih, w_hh, b_hh, hs)
        return hs[-1].clone()

    @staticmethod
    def backward(ctx, g):
        x, *weights, hs = ctx.saved_tensors
        dx, *grads = gru_tail_bwd(g, x, *weights, hs)
        return dx.transpose(0, 1), *grads


def applies(gru, x: torch.Tensor) -> bool:
    """Return True when `last_state` runs `gru` on x (N, T, P), a CUDA tensor: exact gates,
    fp32 or bf16, and sizes that are multiples of ALIGN.
    """
    return (
        not gru.lut
        and x.dtype in (torch.float32, torch.bfloat16)
        and x.shape[-1] % ALIGN == 0
        and gru.hidden_size % ALIGN == 0
    )


def last_state(gru, x: torch.Tensor) -> torch.Tensor:
    """The state (N, H) of `gru` after the last round of the inputs x (N, T, P). The backward
    gives the gradients of x and of the weights.
    """
    return _LastState.apply(x.contiguous(), gru.weight_ih, gru.bias_ih, gru.weight_hh, gru.bias_hh)
