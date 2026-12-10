"""Triton dense stencil convolution, forward and backward, for training on any stencil.

`stencil_conv(x, w, plan)` computes `stencil.stencil_conv` with g = C_in: output site s in frame
t sums x[neighbors[s, k], t + kt - pad] @ w[target_type[s], :, kt, k, :] over the taps. Each
output site uses the kernel of its own type only.

A `Plan` holds the stencil as index tables. Rows of one class share one weight per slot, so a
tile of rows is one matrix product per slot. Forward, a class is a target type and a slot a
tap. Backward, the input gradient reads the transposed stencil: slot (k, rep) of input site s
holds an output site o with neighbors[o, k] = s, and a class is a set of input sites whose
slots see the same target type.

The kernels accumulate in fp32. bf16 inputs use the tensor cores; fp32 inputs use exact fp32
products. The weight casts to the dtype of x once per call; its gradient stays fp32. The weight
gradient sums fixed row slices into a workspace, then over the slices. Autotuning and
deterministic mode follow `bb`.
"""

import numpy as np
import torch
import triton
import triton.language as tl
from torch import nn
from torch.library import triton_op

from cascade.model.kernels.triton_util import _launch, _prune, _slices, dot
from cascade.model.stencil import Stencil


class Plan(nn.Module):
    """The index tables of one stencil, forward (f_) and backward (b_), as int32 buffers.

    sites (n): the site of each class row, classes in order; starts (classes + 1): the first
    row of each class; nb (n, slots): the site each slot reads, -1 for none; sel (classes,
    slots): type * taps + tap of each slot's weight. f_sizes and b_sizes hold the class sizes.
    """

    def __init__(self, stencil: Stencil):
        super().__init__()
        nb, types, taps = stencil.neighbors, stencil.target_type, stencil.taps
        self.time_taps, self.pad = stencil.time_taps, stencil.pad
        fwd_sel = np.where(nb >= 0, types[:, None] * taps + np.arange(taps), -1)
        groups = [list(np.flatnonzero(types == t)) for t in range(stencil.types)]
        self.f_sizes = self._tables("f", nb, fwd_sel, groups)
        # Slot k * rep + j of input site s holds the j-th output site that reads s on tap k.
        sites_in = int(nb.max()) + 1
        readers = [[[] for _ in range(taps)] for _ in range(sites_in)]
        for o, k in zip(*np.nonzero(nb >= 0)):
            readers[nb[o, k]][k].append(o)
        rep = max(len(r) for row in readers for r in row)
        inv = np.full((sites_in, taps * rep), -1)
        for s, row in enumerate(readers):
            for k, outs in enumerate(row):
                inv[s, k * rep : k * rep + len(outs)] = outs
        bwd_sel = np.where(inv >= 0, types[inv] * taps + np.repeat(np.arange(taps), rep), -1)
        self.b_sizes = self._tables("b", inv, bwd_sel, _classes(np.where(inv >= 0, types[inv], -1)))

    def _tables(self, prefix: str, nb, sel, groups: list[list[int]]) -> list[int]:
        """Register the tables of one direction; sel (n, slots) per row, -1 free."""
        sites = np.concatenate(groups)
        sizes = [len(g) for g in groups]
        cls = np.stack([np.max(sel[g], axis=0) for g in groups])  # each slot's one value, or -1
        tables = {
            "sites": sites,
            "starts": np.concatenate([[0], np.cumsum(sizes)]),
            "nb": nb[sites],
            "sel": np.maximum(cls, 0),
        }
        for k, t in tables.items():
            t = torch.from_numpy(np.ascontiguousarray(t, dtype=np.int32))
            self.register_buffer(f"{prefix}_{k}", t, persistent=False)
        return sizes


def _classes(keys: np.ndarray) -> list[list[int]]:
    """Group the rows of keys (n, slots) so that within a group every slot holds one value.

    -1 matches any value. Rows join the first compatible group, most constrained rows first.
    """
    groups: list[tuple[np.ndarray, list[int]]] = []
    for r in sorted(range(len(keys)), key=lambda r: (-(keys[r] >= 0).sum(), r)):
        k = keys[r]
        for key, rows in groups:
            if np.all((key == k) | (key < 0) | (k < 0)):
                key[k >= 0] = k[k >= 0]
                rows.append(r)
                break
        else:
            groups.append((k.copy(), [r]))
    return [sorted(rows) for _, rows in groups]


def _conv_config(bm: int, bt: int, bn: int, warps: int, stages: int):
    meta = {"BLOCK_M": bm, "BLOCK_T": bt, "BLOCK_K": 64, "BLOCK_N": bn}
    return triton.Config(meta, num_warps=warps, num_stages=stages)


def _wgrad_config(bs: int, bn: int, warps: int, stages: int):
    meta = {"BLOCK_S": bs, "BLOCK_K": 64, "BLOCK_N": bn}
    return triton.Config(meta, num_warps=warps, num_stages=stages)


# Autotuner configs; in deterministic mode the first that `_prune` keeps runs.
CONV_CONFIGS = [
    _conv_config(128, 4, 64, 4, 2),
    _conv_config(256, 4, 64, 4, 2),
    _conv_config(256, 8, 64, 4, 2),
    _conv_config(128, 1, 64, 4, 3),
    _conv_config(128, 4, 128, 8, 2),
]
WGRAD_CONFIGS = [
    _wgrad_config(32, 64, 4, 2),
    _wgrad_config(32, 64, 4, 3),
    _wgrad_config(128, 64, 4, 2),
]


@triton.autotune(
    CONV_CONFIGS,
    key=["CI", "CO", "KT", "SLOTS", "TAPS", "BACKWARD"],
    prune_configs_by={"early_config_prune": _prune},
)
@triton.jit
def _conv_kernel(
    x_ptr,  # (B, T_in, S_in, CI)
    w_ptr,  # in the dtype of x
    y_ptr,  # (B, T_out, S_out, CO)
    sites_ptr,
    starts_ptr,
    nb_ptr,
    sel_ptr,
    t_in,
    t_out,
    s_in,
    s_out,
    max_size,  # the largest class
    s_wt,  # weight strides: type, time tap, tap, reduced channel, output channel
    s_wkt,
    s_wd,
    s_wk,
    s_wn,
    CI: tl.constexpr,
    CO: tl.constexpr,
    KT: tl.constexpr,
    SLOTS: tl.constexpr,
    TAPS: tl.constexpr,
    PAD: tl.constexpr,
    BACKWARD: tl.constexpr,
    IEEE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """y[b, t, site] = sum over (time tap, slot) of x at the slot's site @ the slot's weight.

    Program axis 2 is the class. A program's rows are BLOCK_T frames of BLOCK_M // BLOCK_T
    class rows of one shot, so its time taps reread rows that it has just read. Forward, time
    tap kt reads frame t + kt - PAD; backward, frame t - kt + PAD through the transposed weight.
    The loop over (time tap, slot, input-channel chunk) is software-pipelined, so a pipeline
    stage holds one chunk whatever the channel count.
    """
    c = tl.program_id(2)
    start = tl.load(starts_ptr + c)
    n_c = tl.load(starts_ptr + c + 1) - start
    BLOCK_S: tl.constexpr = BLOCK_M // BLOCK_T
    s_chunks = tl.cdiv(max_size, BLOCK_S)
    sc = tl.program_id(0) % s_chunks
    if sc * BLOCK_S >= n_c:
        return
    tc = (tl.program_id(0) // s_chunks) % tl.cdiv(t_out, BLOCK_T)
    bi = (tl.program_id(0) // s_chunks // tl.cdiv(t_out, BLOCK_T)).to(tl.int64)
    r = tl.arange(0, BLOCK_M)
    ls = sc * BLOCK_S + r % BLOCK_S
    ti = tc * BLOCK_T + r // BLOCK_S
    row_ok = (ls < n_c) & (ti < t_out)
    i = start + ls
    rn = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    n_ok = rn < CO
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    K_CHUNKS: tl.constexpr = (CI + BLOCK_K - 1) // BLOCK_K
    for e in tl.range(0, KT * SLOTS * K_CHUNKS):
        kt = e // (SLOTS * K_CHUNKS)
        j = e // K_CHUNKS % SLOTS
        if BACKWARD:
            ts = ti - kt + PAD
        else:
            ts = ti + kt - PAD
        src = tl.load(nb_ptr + i * SLOTS + j, mask=row_ok, other=-1)
        ok = row_ok & (ts >= 0) & (ts < t_in) & (src >= 0)
        sel = tl.load(sel_ptr + c * SLOTS + j)
        base = (bi * t_in + ts) * s_in + src
        w_base = w_ptr + (sel // TAPS) * s_wt + kt * s_wkt + (sel % TAPS) * s_wd
        rk = e % K_CHUNKS * BLOCK_K + tl.arange(0, BLOCK_K)
        k_ok = rk < CI
        a = tl.load(
            x_ptr + base[:, None] * CI + rk[None, :], mask=ok[:, None] & k_ok[None, :], other=0.0
        )
        w = tl.load(
            w_base + rk[:, None] * s_wk + rn[None, :] * s_wn,
            mask=k_ok[:, None] & n_ok[None, :],
            other=0.0,
        )
        acc = dot(a, w, acc, IEEE)
    site = tl.load(sites_ptr + i, mask=row_ok, other=0)
    out = (bi * t_out + ti) * s_out + site
    tl.store(y_ptr + out[:, None] * CO + rn[None, :], acc, mask=row_ok[:, None] & n_ok[None, :])


@triton.jit
def _wgrad_tap(x_ptr, bi, ti, src, ok, rk, k_ok, t_in, s_in, kt, g, acc, CI, PAD, IEEE):
    """acc += x_src^T g for time tap kt."""
    ts = ti + kt - PAD
    src_ok = ok & (src >= 0) & (ts >= 0) & (ts < t_in)
    base = (bi * t_in + ts) * s_in + src
    a = tl.load(
        x_ptr + base[None, :] * CI + rk[:, None], mask=src_ok[None, :] & k_ok[:, None], other=0.0
    )
    return dot(a, g, acc, IEEE)


@triton.autotune(
    WGRAD_CONFIGS,
    key=["CI", "CO", "KT", "TAPS"],
    prune_configs_by={"early_config_prune": _prune},
)
@triton.jit
def _wgrad_kernel(
    x_ptr,  # (B, T_in, S_in, CI)
    g_ptr,  # (B, T_out, S_out, CO), in the dtype of x
    ws_ptr,  # (slices, types, CO, KT, TAPS, CI) fp32
    sites_ptr,
    starts_ptr,
    nb_ptr,
    t_in,
    t_out,
    s_in,
    s_out,
    n_batch,
    CI: tl.constexpr,
    CO: tl.constexpr,
    KT: tl.constexpr,
    TAPS: tl.constexpr,
    PAD: tl.constexpr,
    IEEE: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """dW[tp, o, kt, k, i] over one row slice of type tp: sum of x_src[i] g[o], KT <= 3.

    A program sums every time tap of one tap, so it loads each tile of g once. Program axis 0
    runs over (tap, CI tile, CO tile), fastest, so programs that run together read the same rows.
    """
    k_tiles: tl.constexpr = (CI + BLOCK_K - 1) // BLOCK_K
    n_tiles: tl.constexpr = (CO + BLOCK_N - 1) // BLOCK_N
    pid = tl.program_id(0)
    pid_n = pid % n_tiles
    pid_k = (pid // n_tiles) % k_tiles
    k = pid // (n_tiles * k_tiles)
    tp = tl.program_id(1)
    start = tl.load(starts_ptr + tp)
    n_c = tl.load(starts_ptr + tp + 1) - start
    n_rows = n_batch * t_out * n_c
    per_slice = tl.cdiv(n_rows, tl.num_programs(2))
    lo = tl.program_id(2) * per_slice
    hi = tl.minimum(lo + per_slice, n_rows)
    rk = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    k_ok = rk < CI
    n_ok = rn < CO
    acc0 = tl.zeros((BLOCK_K, BLOCK_N), dtype=tl.float32)
    acc1 = tl.zeros((BLOCK_K, BLOCK_N), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK_K, BLOCK_N), dtype=tl.float32)
    for s0 in tl.range(lo, hi, BLOCK_S):
        rs = s0 + tl.arange(0, BLOCK_S)
        ok = rs < hi
        i = start + rs % n_c
        bt = (rs // n_c).to(tl.int64)
        ti = bt % t_out
        bi = bt // t_out
        site = tl.load(sites_ptr + i, mask=ok, other=0)
        out = (bi * t_out + ti) * s_out + site
        g = tl.load(g_ptr + out[:, None] * CO + rn[None, :], mask=ok[:, None] & n_ok[None, :])
        src = tl.load(nb_ptr + i * TAPS + k, mask=ok, other=-1)
        acc0 = _wgrad_tap(x_ptr, bi, ti, src, ok, rk, k_ok, t_in, s_in, 0, g, acc0, CI, PAD, IEEE)
        if KT > 1:
            acc1 = _wgrad_tap(
                x_ptr, bi, ti, src, ok, rk, k_ok, t_in, s_in, 1, g, acc1, CI, PAD, IEEE
            )
        if KT > 2:
            acc2 = _wgrad_tap(
                x_ptr, bi, ti, src, ok, rk, k_ok, t_in, s_in, 2, g, acc2, CI, PAD, IEEE
            )
    types = tl.num_programs(1)
    dst = ws_ptr + ((tl.program_id(2) * types + tp) * CO * KT * TAPS + k) * CI
    dst = dst + rn[None, :] * (KT * TAPS * CI) + rk[:, None]
    mask = k_ok[:, None] & n_ok[None, :]
    tl.store(dst, acc0, mask=mask)
    if KT > 1:
        tl.store(dst + TAPS * CI, acc1, mask=mask)
    if KT > 2:
        tl.store(dst + 2 * TAPS * CI, acc2, mask=mask)


def _conv(x, w, y, sites, starts, nb, sel, sizes, pad, backward):
    """Launch `_conv_kernel`; x and y are contiguous (B, T, S, C)."""
    w = w.to(x.dtype)
    b, t_out, s_out, co = y.shape
    s = w.stride()
    s_wk, s_wn = (s[1], s[4]) if backward else (s[4], s[1])

    def grid(meta):
        chunks = triton.cdiv(max(sizes), meta["BLOCK_M"] // meta["BLOCK_T"])
        tiles = b * triton.cdiv(t_out, meta["BLOCK_T"]) * chunks
        return (tiles, triton.cdiv(co, meta["BLOCK_N"]), len(sizes))

    _launch(
        _conv_kernel, CONV_CONFIGS, grid, x, w, y, sites, starts, nb, sel, x.shape[1], t_out,
        x.shape[2], s_out, max(sizes), s[0], s[2], s[3], s_wk, s_wn,
        CI=x.shape[3], CO=co, KT=w.shape[2], SLOTS=nb.shape[1], TAPS=w.shape[3], PAD=pad,
        BACKWARD=backward, IEEE=x.dtype == torch.float32,
    )  # fmt: skip


@triton_op("cascade::stencil_conv", mutates_args={})
def _stencil_conv(
    x: torch.Tensor, w: torch.Tensor, f_sites: torch.Tensor, f_starts: torch.Tensor,
    f_nb: torch.Tensor, f_sel: torch.Tensor, f_sizes: list[int], b_sites: torch.Tensor,
    b_starts: torch.Tensor, b_nb: torch.Tensor, b_sel: torch.Tensor, b_sizes: list[int],
    pad: int,
) -> torch.Tensor:  # fmt: skip
    """The convolution of x by w from the f_ tables; the b_ tables serve the backward."""
    x = x.contiguous()
    t_out = x.shape[1] + 2 * pad - w.shape[2] + 1
    y = x.new_empty((x.shape[0], t_out, f_sites.shape[0], w.shape[1]))
    _conv(x, w, y, f_sites, f_starts, f_nb, f_sel, f_sizes, pad, False)
    return y


@triton_op("cascade::stencil_conv_grad_x", mutates_args={})
def _stencil_conv_grad_x(
    g: torch.Tensor, w: torch.Tensor, sites: torch.Tensor, starts: torch.Tensor,
    nb: torch.Tensor, sel: torch.Tensor, sizes: list[int], pad: int, t_in: int, s_in: int,
) -> torch.Tensor:  # fmt: skip
    """The gradient (B, t_in, s_in, C_in) of the convolution with respect to x, in g's dtype,
    from the b_ tables. Input sites past the tables are read by no tap: their gradient is 0."""
    g = g.contiguous()
    shape = (g.shape[0], t_in, s_in, w.shape[4])
    dx = g.new_empty(shape) if s_in == sites.shape[0] else g.new_zeros(shape)
    _conv(g, w, dx, sites, starts, nb, sel, sizes, pad, True)
    return dx


@triton_op("cascade::stencil_conv_grad_w", mutates_args={})
def _stencil_conv_grad_w(
    x: torch.Tensor, g: torch.Tensor, sites: torch.Tensor, starts: torch.Tensor,
    nb: torch.Tensor, sizes: list[int], time_taps: int, pad: int,
) -> torch.Tensor:  # fmt: skip
    """The fp32 gradient (types, C_out, time_taps, taps, C_in) of the convolution with respect
    to w, from the f_ tables."""
    if time_taps > 3:
        raise ValueError(f"the weight gradient takes at most 3 time taps, not {time_taps}")
    x = x.contiguous()
    g = g.to(x.dtype).contiguous()
    b, t_out, _, co = g.shape
    ci, taps, types = x.shape[3], nb.shape[1], len(sizes)
    rows = b * t_out * max(sizes)
    slices = _slices(rows, types * co * time_taps * taps * ci * 4)
    ws = x.new_empty((slices, types, co, time_taps, taps, ci), dtype=torch.float32)

    def grid(meta):
        tiles = triton.cdiv(ci, meta["BLOCK_K"]) * triton.cdiv(co, meta["BLOCK_N"])
        return (taps * tiles, types, slices)

    _launch(
        _wgrad_kernel, WGRAD_CONFIGS, grid, x, g, ws, sites, starts, nb, x.shape[1], t_out,
        x.shape[2], g.shape[2], b,
        CI=ci, CO=co, KT=time_taps, TAPS=taps, PAD=pad, IEEE=x.dtype == torch.float32,
    )  # fmt: skip
    return ws.sum(0)


def _setup_context(ctx, inputs, output):
    x, w, *tables = inputs
    ctx.save_for_backward(x, w)
    ctx.tables = tables


def _backward(ctx, g):
    x, w = ctx.saved_tensors
    f_sites, f_starts, f_nb, _, f_sizes, b_sites, b_starts, b_nb, b_sel, b_sizes, pad = ctx.tables
    dx = dw = None
    if ctx.needs_input_grad[0]:
        dx = _stencil_conv_grad_x(
            g, w, b_sites, b_starts, b_nb, b_sel, b_sizes, pad, x.shape[1], x.shape[2]
        )
    if ctx.needs_input_grad[1]:
        dw = _stencil_conv_grad_w(x, g, f_sites, f_starts, f_nb, f_sizes, w.shape[2], pad)
        dw = dw.to(w.dtype)
    return dx, dw, *([None] * 11)


_stencil_conv.register_autograd(_backward, setup_context=_setup_context)


def stencil_conv(x: torch.Tensor, w: torch.Tensor, p: Plan) -> torch.Tensor:
    """The stencil convolution of x (B, T, S_in, C_in) by w (types, C_out, time_taps, taps, C_in).

    Returns (B, T + 2 pad - time_taps + 1, S_out, C_out) in the dtype of x.
    """
    if x.dim() != 4 or x.shape[2] < p.b_sites.shape[0] or x.shape[3] != w.shape[4]:
        raise ValueError(f"x must be (B, T, S_in, {w.shape[4]}), got {tuple(x.shape)}")
    return _stencil_conv(
        x, w, p.f_sites, p.f_starts, p.f_nb, p.f_sel, p.f_sizes, p.b_sites, p.b_starts, p.b_nb,
        p.b_sel, p.b_sizes, p.pad,
    )  # fmt: skip
