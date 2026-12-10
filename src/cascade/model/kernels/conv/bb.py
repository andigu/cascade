"""Triton dense stencil convolution on BB codes, forward and backward, for training.

`bb_conv(x, weight, deltas, l, m, src, pad)` computes `stencil.stencil_conv` for a BB stencil
with time kernel 2 on any CUDA GPU that Triton supports. The weight has the layout of
`Bottleneck`: (2, C_out, 2, taps, C_in). The lattice geometry comes from
`stencil.conv_geometry`: tap d of type tp reads source type (src >> (taps tp + d)) & 1 at
lattice offset (dl, dm) = deltas[:, taps tp + d]. Sites follow the BB stencils: type, then
lattice site x * m + y.

The three kernels accumulate in fp32. bf16 inputs use the tensor cores; fp32 inputs use exact
fp32 products. The convolutions read the weight rounded to the dtype of x, and the weight
gradient stays fp32. Each kernel autotunes on its first call for a new shape; under CUDA graphs
that call belongs to the eager warmup. The autotuner picks the fastest config by timing, and the
configs sum in different orders, so a rerun may differ in its last bits. In deterministic mode
(`triton_util.deterministic`) each kernel runs one fixed config per shape instead.
"""

import math

import torch
import triton
import triton.language as tl
from torch.library import triton_op

from cascade.model.kernels.triton_util import _launch, _prune, _slices, dot


def _conv_config(bm: int, bk: int, bn: int, k_stages: int, warps: int, stages: int):
    meta = {"BLOCK_M": bm, "BLOCK_K": bk, "BLOCK_N": bn, "K_STAGES": k_stages}
    return triton.Config(meta, num_warps=warps, num_stages=stages)


def _wgrad_config(bs: int, bk: int, bn: int, warps: int, stages: int):
    meta = {"BLOCK_S": bs, "BLOCK_K": bk, "BLOCK_N": bn}
    return triton.Config(meta, num_warps=warps, num_stages=stages)


# Autotuner configs; in deterministic mode the first that `_prune` keeps runs.
_CONV_CONFIGS = [
    _conv_config(64, 32, 64, 2, 4, 2),
    _conv_config(128, 32, 64, 2, 4, 2),
    _conv_config(128, 64, 64, 1, 4, 2),
    _conv_config(128, 32, 128, 3, 4, 1),
    _conv_config(128, 64, 128, 1, 8, 2),
]

_WGRAD_CONFIGS = [
    _wgrad_config(32, 64, 128, 4, 3),
    _wgrad_config(64, 64, 64, 4, 2),
    _wgrad_config(64, 64, 128, 8, 2),
    _wgrad_config(128, 64, 64, 4, 1),
    _wgrad_config(256, 64, 64, 8, 1),
]


@triton.autotune(
    _CONV_CONFIGS,
    key=["CI", "CO", "L", "M", "ND", "PAD", "BACKWARD"],
    prune_configs_by={"early_config_prune": _prune},
)
@triton.jit
def _conv_kernel(
    x_ptr,  # (B, T_IN, 2, L, M, CI)
    w_ptr,
    y_ptr,  # (B, T_OUT, 2, L, M, CO)
    deltas_ptr,  # (2, 2 ND) int32: dl, then dm
    n_rows,  # B * T_OUT * L * M
    s_wt,  # weight strides: type, time tap, tap, reduced channel, output channel
    s_wkt,
    s_wd,
    s_wk,
    s_wn,
    T_IN: tl.constexpr,
    T_OUT: tl.constexpr,
    L: tl.constexpr,
    M: tl.constexpr,
    CI: tl.constexpr,
    CO: tl.constexpr,
    ND: tl.constexpr,
    SRC: tl.constexpr,
    PAD: tl.constexpr,
    BACKWARD: tl.constexpr,
    IEEE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    K_STAGES: tl.constexpr,
):
    """y[b, t, tp, x, y] = sum over (time tap, tap) of x at the source site @ the tap's weight.

    Program axis 2 is the row type tp. Forward: x is the input and y the output; entry e = (tp,
    d) reads type (SRC >> e) & 1 at (x - dl, y - dm), frame t + kt - PAD. Backward: x is the
    output gradient and y the input gradient of type tp; every forward entry e = (tp', d) that
    reads type tp contributes from (x + dl, y + dm) of type tp', frame t - kt + PAD, through the
    transposed weight.
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    tp = tl.program_id(2)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    row_ok = rm < n_rows
    mi = rm % M
    li = (rm // M) % L
    ti = (rm // (L * M)) % T_OUT
    bi = (rm // (L * M * T_OUT)).to(tl.int64)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_ok = rn < CO
    NJ: tl.constexpr = 2 * ND if BACKWARD else ND
    SIGN: tl.constexpr = 1 if BACKWARD else -1
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for kt in tl.static_range(2):
        if BACKWARD:
            ts = ti - kt + PAD
        else:
            ts = ti + kt - PAD
        t_ok = row_ok & (ts >= 0) & (ts < T_IN)
        for j in tl.range(0, NJ):
            if BACKWARD:
                e = j
                layer = j // ND
                hit = ((SRC >> e) & 1) == tp
            else:
                e = tp * ND + j
                layer = (SRC >> e) & 1
                hit = j >= 0
            if hit:
                dl = tl.load(deltas_ptr + e)
                dm = tl.load(deltas_ptr + 2 * ND + e)
                sl = (li + SIGN * dl + L) % L
                sm = (mi + SIGN * dm + M) % M
                base = (((bi * T_IN + ts) * 2 + layer) * L + sl) * M + sm
                w_base = w_ptr + (e // ND) * s_wt + kt * s_wkt + (e % ND) * s_wd
                for k0 in tl.range(0, CI, BLOCK_K, num_stages=K_STAGES):
                    rk = k0 + tl.arange(0, BLOCK_K)
                    k_ok = rk < CI
                    a = tl.load(
                        x_ptr + base[:, None] * CI + rk[None, :],
                        mask=t_ok[:, None] & k_ok[None, :],
                        other=0.0,
                    )
                    w = tl.load(
                        w_base + rk[:, None] * s_wk + rn[None, :] * s_wn,
                        mask=k_ok[:, None] & n_ok[None, :],
                        other=0.0,
                    )
                    acc = dot(a, w.to(a.dtype), acc, IEEE)
    out = (((bi * T_OUT + ti) * 2 + tp) * L + li) * M + mi
    tl.store(y_ptr + out[:, None] * CO + rn[None, :], acc, mask=row_ok[:, None] & n_ok[None, :])


@triton.autotune(
    _WGRAD_CONFIGS,
    key=["CI", "CO", "L", "M", "ND", "PAD"],
    prune_configs_by={"early_config_prune": _prune},
)
@triton.jit
def _wgrad_kernel(
    x_ptr,  # (B, T_IN, 2, L, M, CI)
    g_ptr,  # (B, T_OUT, 2, L, M, CO)
    ws_ptr,  # (slices, 2, CO, 2, ND, CI) fp32
    deltas_ptr,
    n_rows,  # B * T_OUT * L * M
    per_slice,
    T_IN: tl.constexpr,
    T_OUT: tl.constexpr,
    L: tl.constexpr,
    M: tl.constexpr,
    CI: tl.constexpr,
    CO: tl.constexpr,
    ND: tl.constexpr,
    SRC: tl.constexpr,
    PAD: tl.constexpr,
    IEEE: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """dW[tp, o, kt, d, i] over the rows of one slice: sum of x_src[i] g[o].

    The source of entry e = (tp, d) at time tap kt is the forward source: type (SRC >> e) & 1 at
    (x - dl, y - dm), frame t + kt - PAD. Each slice writes its own workspace slot.
    """
    pid_k = tl.program_id(0)
    n_tiles: tl.constexpr = (CO + BLOCK_N - 1) // BLOCK_N
    e = tl.program_id(1) // n_tiles
    pid_n = tl.program_id(1) % n_tiles
    pid_s = tl.program_id(2)
    tp = e // ND
    layer = (SRC >> e) & 1
    dl = tl.load(deltas_ptr + e)
    dm = tl.load(deltas_ptr + 2 * ND + e)
    rk = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    k_ok = rk < CI
    n_ok = rn < CO
    acc0 = tl.zeros((BLOCK_K, BLOCK_N), dtype=tl.float32)
    acc1 = tl.zeros((BLOCK_K, BLOCK_N), dtype=tl.float32)
    start = pid_s * per_slice
    end = tl.minimum(start + per_slice, n_rows)
    for s0 in tl.range(start, end, BLOCK_S):
        rs = s0 + tl.arange(0, BLOCK_S)
        ok = rs < end
        mi = rs % M
        li = (rs // M) % L
        ti = (rs // (L * M)) % T_OUT
        bi = (rs // (L * M * T_OUT)).to(tl.int64)
        out = (((bi * T_OUT + ti) * 2 + tp) * L + li) * M + mi
        g = tl.load(g_ptr + out[:, None] * CO + rn[None, :], mask=ok[:, None] & n_ok[None, :])
        site = (layer * L + (li - dl + L) % L) * M + (mi - dm + M) % M
        ts = ti - PAD
        t_ok = ok & (ts >= 0) & (ts < T_IN)
        base = (bi * T_IN + ts) * 2 * L * M + site
        a = tl.load(
            x_ptr + base[None, :] * CI + rk[:, None], mask=t_ok[None, :] & k_ok[:, None], other=0.0
        )
        acc0 = dot(a, g.to(a.dtype), acc0, IEEE)
        ts = ti + 1 - PAD
        t_ok = ok & (ts >= 0) & (ts < T_IN)
        base = (bi * T_IN + ts) * 2 * L * M + site
        a = tl.load(
            x_ptr + base[None, :] * CI + rk[:, None], mask=t_ok[None, :] & k_ok[:, None], other=0.0
        )
        acc1 = dot(a, g.to(a.dtype), acc1, IEEE)
    # Workspace slot (tp, o, kt, d, i) in the weight layout.
    dst = ws_ptr + pid_s * (2 * CO * 2 * ND * CI) + tp * (CO * 2 * ND * CI) + (e % ND) * CI
    dst = dst + rn[None, :] * (2 * ND * CI) + rk[:, None]
    mask = k_ok[:, None] & n_ok[None, :]
    tl.store(dst, acc0, mask=mask)
    tl.store(dst + ND * CI, acc1, mask=mask)


def _check(x: torch.Tensor, l: int, m: int, pad: int) -> int:
    if x.dim() != 4 or x.shape[2] != 2 * l * m:
        raise ValueError(f"x must be (B, T, {2 * l * m}, C), got {tuple(x.shape)}")
    return x.shape[1] + 2 * pad - 1


def _conv(x, w, y, deltas, l, m, src, pad, backward):
    """Launch `_conv_kernel`; x and y are contiguous (B, T, 2 l m, C)."""
    w = w.to(x.dtype)  # one cast here, not one per tile load
    b, t_out, _, co = y.shape
    s = w.stride()
    s_wk, s_wn = (s[1], s[4]) if backward else (s[4], s[1])
    n_rows = b * t_out * l * m

    def grid(meta):
        return (triton.cdiv(n_rows, meta["BLOCK_M"]), triton.cdiv(co, meta["BLOCK_N"]), 2)

    _launch(
        _conv_kernel, _CONV_CONFIGS, grid, x, w, y, deltas, n_rows, s[0], s[2], s[3], s_wk, s_wn,
        T_IN=x.shape[1], T_OUT=t_out, L=l, M=m, CI=x.shape[3], CO=co, ND=w.shape[3], SRC=src,
        PAD=pad, BACKWARD=backward, IEEE=x.dtype == torch.float32,
    )  # fmt: skip


@triton_op("cascade::bb_conv", mutates_args={})
def bb_conv(
    x: torch.Tensor, w: torch.Tensor, deltas: torch.Tensor, l: int, m: int, src: int, pad: int
) -> torch.Tensor:
    """The stencil convolution of x (B, T, 2 l m, C_in) by w (2, C_out, 2, taps, C_in).

    Returns (B, T + 2 pad - 1, 2 l m, C_out) in the dtype of x. `lattice` gives l, m, src and
    deltas.
    """
    t_out = _check(x, l, m, pad)
    x = x.contiguous()
    y = x.new_empty((x.shape[0], t_out, x.shape[2], w.shape[1]))
    _conv(x, w, y, deltas, l, m, src, pad, False)
    return y


@triton_op("cascade::bb_conv_grad_x", mutates_args={})
def bb_conv_grad_x(
    g: torch.Tensor, w: torch.Tensor, deltas: torch.Tensor, l: int, m: int, src: int, pad: int,
    t_in: int,
) -> torch.Tensor:  # fmt: skip
    """The gradient of `bb_conv` with respect to x, from its output gradient g, in g's dtype."""
    g = g.contiguous()
    dx = g.new_empty((g.shape[0], t_in, g.shape[2], w.shape[4]))
    _conv(g, w, dx, deltas, l, m, src, pad, True)
    return dx


@triton_op("cascade::bb_conv_grad_w", mutates_args={})
def bb_conv_grad_w(
    x: torch.Tensor, g: torch.Tensor, deltas: torch.Tensor, l: int, m: int, src: int, pad: int,
    taps: int,
) -> torch.Tensor:  # fmt: skip
    """The fp32 gradient (2, C_out, 2, taps, C_in) of `bb_conv` with respect to w."""
    x = x.contiguous()
    g = g.to(x.dtype).contiguous()
    b, t_out, _, co = g.shape
    ci = x.shape[3]
    n_rows = b * t_out * l * m
    slices = _slices(n_rows, 2 * co * 2 * taps * ci * 4)
    per_slice = math.ceil(n_rows / slices)
    ws = x.new_empty((slices, 2, co, 2, taps, ci), dtype=torch.float32)

    def grid(meta):
        return (
            triton.cdiv(ci, meta["BLOCK_K"]),
            2 * taps * triton.cdiv(co, meta["BLOCK_N"]),
            slices,
        )

    _launch(
        _wgrad_kernel, _WGRAD_CONFIGS, grid, x, g, ws, deltas, n_rows, per_slice,
        T_IN=x.shape[1], T_OUT=t_out, L=l, M=m, CI=ci, CO=co, ND=taps, SRC=src, PAD=pad,
        IEEE=x.dtype == torch.float32,
    )  # fmt: skip
    return ws.sum(0)


def _setup_context(ctx, inputs, output):
    x, w, deltas, l, m, src, pad = inputs
    ctx.save_for_backward(x, w, deltas)
    ctx.geometry = (l, m, src, pad)


def _backward(ctx, g):
    x, w, deltas = ctx.saved_tensors
    l, m, src, pad = ctx.geometry
    dx = dw = None
    if ctx.needs_input_grad[0]:
        dx = bb_conv_grad_x(g, w, deltas, l, m, src, pad, x.shape[1])
    if ctx.needs_input_grad[1]:
        dw = bb_conv_grad_w(x, g, deltas, l, m, src, pad, w.shape[3]).to(w.dtype)
    return dx, dw, None, None, None, None, None


bb_conv.register_autograd(_backward, setup_context=_setup_context)
