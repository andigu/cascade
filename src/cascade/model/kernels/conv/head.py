"""Triton kernels around the row kernels of the head step of the surface and color codes.

The head is a step without a residual onto the data qubits of the logical (the head stencils of
`stencil.surface_stencils` and `stencil.color_stencils`): K spatial taps (surface 4, color 3) and
KT = 2 time taps from the trunk codes (B, T, N, C), with one kernel per target type.
`fused.fused_head` runs its row part on the row kernels of `row_fwd` and these kernels for the
rest:

- `conv_stats`: the stencil convolution dw (B, T - 1, S, C) of the trunk codes, gathered
  straight from all N tiles, and per-program (sum, sum of squares) of dw per channel.
- `pool`: the output codes out = clamp(round(m / s_out)) and the pool sum over the S sites of
  out * s_out, divided by sqrt(S).
- `pool_backward`: the gradient of m, g = g_pool / sqrt(S) where the clamp passes it, and the
  per-program sums of the LSQ term of s_out, g * (out - m / s_out where the clamp passes, else
  out).
- `conv_backward`: the adjoint convolution of g_dw + alpha + beta * dw onto all N tiles of the
  trunk frame (zero on the tiles that the head does not read), and the per-program kernel
  gradient.

The math is that of `Step.forward` with the head stencil: the sums run in fp32 in the order of
`stencil.stencil_conv`, dw rounds to bf16, and the divisions by s_out round as IEEE divisions do
(`libdevice.div_rn`), so the output codes are those of the PyTorch code.

Each program walks ROWS frames (b, t) and BC channels. A row tile holds the S sites (or the head
tiles) in SP lanes, padded to a power of two and masked.
"""

import torch
import triton
import triton.language as tl
from torch.library import wrap_triton
from triton.language.extra import libdevice

pow2 = triton.next_power_of_2

# (frames (b, t) per program, warps, channels per program: the second grid axis) of each kernel.
CONFIG = {
    "fwd": (32, 4, 64),
    "pool": (2, 1, 64),
    "pool_bwd": (8, 8, 64),
    "dx": (2, 4, 64),
    "dw": (32, 1, 32),
}
# Per (kind, C): entries that replace those of CONFIG.
CONFIG_WIDTH = {
    ("fwd", 40): (8, 1, 16), ("pool", 40): (4, 1, 8), ("pool_bwd", 40): (16, 2, 8), ("dw", 40): (32, 1, 8),
    ("dx", 40): (1, 2, 64),
}  # fmt: skip


def _cfg(kind: str, c: int) -> tuple[int, int, int]:
    rows, warps, bc = CONFIG_WIDTH.get((kind, c), CONFIG[kind])
    return rows, warps, min(bc, pow2(c))


@triton.jit
def _fwd_tap(
    acc, x_ptr, nb, m, w, b, t, kt: tl.constexpr, T_IN, N: tl.constexpr, C: tl.constexpr, c
):
    """acc + w * the codes of time tap kt at the tiles nb."""
    row = (b * T_IN + t + kt) * N + nb
    x = tl.load(x_ptr + row.to(tl.int64)[:, None] * C + c[None, :], mask=m, other=0)
    return acc + x.to(tl.float32) * w


@triton.jit
def _conv_fwd(
    codes_ptr, w_ptr, nbr_ptr, type_ptr, dw_ptr, stats_ptr, R, T_IN, T_OUT,
    N: tl.constexpr, S: tl.constexpr, C: tl.constexpr, K: tl.constexpr, KT: tl.constexpr,
    SP: tl.constexpr, BC: tl.constexpr, ROWS: tl.constexpr,
):  # fmt: skip
    """dw[r, s] = sum_j sum_kt w[type(s) K + j, kt] * codes[b, t + kt, nbr[s, j]], r = b T_OUT + t."""
    pid = tl.program_id(0)
    s = tl.arange(0, SP)
    c = tl.program_id(1) * BC + tl.arange(0, BC)
    sm, cm = s < S, c < C
    om = sm[:, None] & cm[None, :]
    ty = tl.load(type_ptr + s, mask=sm, other=0)
    wb = w_ptr + (ty * K * KT)[:, None] * C + c[None, :]
    acc1 = tl.zeros((SP, BC), tl.float32)
    acc2 = tl.zeros((SP, BC), tl.float32)
    for i in range(ROWS):
        r = pid * ROWS + i
        if r < R:
            b = r // T_OUT
            t = r % T_OUT
            # The order of `stencil.stencil_conv`: taps j, then time taps kt.
            acc = tl.zeros((SP, BC), tl.float32)
            for j in tl.static_range(K):
                nb = tl.load(nbr_ptr + s * K + j, mask=sm, other=-1)
                mj = (nb >= 0)[:, None] & cm[None, :]
                for kt in tl.static_range(KT):
                    w = tl.load(wb + (j * KT + kt) * C, mask=mj, other=0.0)
                    acc = _fwd_tap(acc, codes_ptr, nb, mj, w, b, t, kt, T_IN, N, C, c)
            dw = acc.to(tl.bfloat16)
            tl.store(dw_ptr + (r.to(tl.int64) * S + s)[:, None] * C + c[None, :], dw, mask=om)
            v = dw.to(tl.float32)
            acc1 += v
            acc2 += v * v
    tl.store(stats_ptr + pid * 2 * C + c, tl.sum(acc1, 0), mask=cm)
    tl.store(stats_ptr + pid * 2 * C + C + c, tl.sum(acc2, 0), mask=cm)


def conv_stats(codes, w, nbr, types, t_out):
    """(dw (B, t_out, S, C) bf16, stats (P, 2, C)) of the head convolution of codes (B, T, N, C).

    w (types K, KT, C) fp32 holds the kernel times s_in; nbr (S, K) holds tile indices or -1.
    """
    b, t_in, n, c = codes.shape
    s, k = nbr.shape
    r = b * t_out
    rows, warps, bc = _cfg("fwd", c)
    nprog = triton.cdiv(r, rows)
    dw = torch.empty((b, t_out, s, c), device=codes.device, dtype=torch.bfloat16)
    stats = torch.empty((nprog, 2, c), device=codes.device, dtype=torch.float32)
    wrap_triton(_conv_fwd)[(nprog, triton.cdiv(c, bc))](
        codes, w, nbr, types, dw, stats, r, t_in, t_out,
        N=n, S=s, C=c, K=k, KT=w.shape[1], SP=pow2(s), BC=bc, ROWS=rows, num_warps=warps,
    )  # fmt: skip
    return dw, stats


@triton.jit
def _pool_fwd(m_ptr, s_ptr, out_ptr, R, root, S: tl.constexpr, C: tl.constexpr,
              SP: tl.constexpr, BC: tl.constexpr, ROWS: tl.constexpr):  # fmt: skip
    """out[r] = sum_s clamp(round(m[r, s] / s_out)) * s_out / sqrt(S)."""
    pid = tl.program_id(0)
    s = tl.arange(0, SP)
    c = tl.program_id(1) * BC + tl.arange(0, BC)
    cm = c < C
    om = (s < S)[:, None] & cm[None, :]
    so = tl.load(s_ptr).to(tl.float32)
    for i in range(ROWS):
        r = pid * ROWS + i
        if r < R:
            mv = tl.load(
                m_ptr + (r.to(tl.int64) * S + s)[:, None] * C + c[None, :], mask=om, other=0.0
            )
            q = tl.minimum(
                tl.maximum(libdevice.rint(libdevice.div_rn(mv.to(tl.float32), so)), -128.0), 127.0
            )
            y = tl.where(om, q * so, 0.0)
            tl.store(
                out_ptr + r.to(tl.int64) * C + c, libdevice.div_rn(tl.sum(y, 0), root), mask=cm
            )


def pool(m, s_out, weight):
    """(B, T, 1, C) fp32: the pool of the head output codes of m (B, T, S, C) bf16."""
    b, t, s, c = m.shape
    r = b * t
    out = torch.empty((b, t, 1, c), device=m.device, dtype=torch.float32)
    rows, warps, bc = _cfg("pool", c)
    wrap_triton(_pool_fwd)[(triton.cdiv(r, rows), triton.cdiv(c, bc))](
        m, s_out, out, r, weight**0.5, S=s, C=c, SP=pow2(s), BC=bc, ROWS=rows, num_warps=warps
    )
    return out


@triton.jit
def _pool_bwd(gp_ptr, m_ptr, s_ptr, gy_ptr, part_ptr, R, root, S: tl.constexpr, C: tl.constexpr,
              SP: tl.constexpr, BC: tl.constexpr, ROWS: tl.constexpr):  # fmt: skip
    """gy[r, s] = g where the clamp passes, else 0 (g = gp[r] / sqrt(S)), and the LSQ sum of s_out."""
    pid = tl.program_id(0)
    s = tl.arange(0, SP)
    c = tl.program_id(1) * BC + tl.arange(0, BC)
    cm = c < C
    om = (s < S)[:, None] & cm[None, :]
    so = tl.load(s_ptr).to(tl.float32)
    acc = tl.zeros((SP, BC), tl.float32)
    for i in range(ROWS):
        r = pid * ROWS + i
        if r < R:
            g = libdevice.div_rn(tl.load(gp_ptr + r.to(tl.int64) * C + c, mask=cm, other=0.0), root)
            off = (r.to(tl.int64) * S + s)[:, None] * C + c[None, :]
            mv = tl.load(m_ptr + off, mask=om, other=0.0).to(tl.float32)
            v = libdevice.div_rn(mv, so)
            q = libdevice.rint(v)
            inside = (q >= -128.0) & (q <= 127.0)
            tl.store(gy_ptr + off, tl.where(inside, g[None, :], 0.0), mask=om)
            qc = tl.minimum(tl.maximum(q, -128.0), 127.0)
            acc += tl.where(om, g[None, :] * (qc - tl.where(inside, v, 0.0)), 0.0)
    tl.store(part_ptr + pid * tl.num_programs(1) + tl.program_id(1), tl.sum(tl.sum(acc, 1), 0))


def pool_backward(g_pool, m, s_out, weight):
    """(gy (B, T, S, C) fp32, g_s_out) for the gradient g_pool (B, T, 1, C) of `pool`."""
    b, t, s, c = m.shape
    r = b * t
    rows, warps, bc = _cfg("pool_bwd", c)
    grid = (triton.cdiv(r, rows), triton.cdiv(c, bc))
    gy = torch.empty(m.shape, device=m.device, dtype=torch.float32)
    part = torch.empty(grid, device=m.device, dtype=torch.float32)
    wrap_triton(_pool_bwd)[grid](
        g_pool.contiguous(), m, s_out, gy, part, r, weight**0.5,
        S=s, C=c, SP=pow2(s), BC=bc, ROWS=rows, num_warps=warps,
    )  # fmt: skip
    return gy, part.double().sum().float()


@triton.jit
def _conv_dx(
    g_ptr, dw_ptr, alpha_ptr, beta_ptr, w_ptr, inv_ptr, type_ptr, head_ptr, other_ptr, dx_ptr,
    R, T_IN, T_OUT, N: tl.constexpr, S: tl.constexpr, C: tl.constexpr, K: tl.constexpr,
    KT: tl.constexpr, NH: tl.constexpr, NO: tl.constexpr, P: tl.constexpr, HP: tl.constexpr,
    OP: tl.constexpr, BC: tl.constexpr, ROWS: tl.constexpr,
):  # fmt: skip
    """dx[b, t, tile] = sum over the taps (s, j) of the tile, and kt, of w[type(s) K + j, kt] *
    gin[b, t - kt, s], with gin = g + alpha + beta * dw; zero on the NO other tiles.
    """
    pid = tl.program_id(0)
    h = tl.arange(0, HP)
    o = tl.arange(0, OP)
    c = tl.program_id(1) * BC + tl.arange(0, BC)
    hm, cm = h < NH, c < C
    alpha = tl.load(alpha_ptr + c, mask=cm, other=0.0)
    beta = tl.load(beta_ptr + c, mask=cm, other=0.0)
    tiles = tl.load(head_ptr + h, mask=hm, other=0)
    others = tl.load(other_ptr + o, mask=o < NO, other=0)
    zm = (o < NO)[:, None] & cm[None, :]
    hcm = hm[:, None] & cm[None, :]
    for i in range(ROWS):
        r = pid * ROWS + i
        if r < R:
            b = r // T_IN
            t = r % T_IN
            acc = tl.zeros((HP, BC), tl.float32)
            for p in tl.static_range(P):
                sj = tl.load(inv_ptr + h * P + p, mask=hm, other=-1)
                site = tl.where(sj >= 0, sj // K, 0)
                j = tl.where(sj >= 0, sj % K, 0)
                ty = tl.load(type_ptr + site)
                for kt in tl.static_range(KT):
                    to = t - kt
                    ok = (sj >= 0) & (to >= 0) & (to < T_OUT)
                    m = ok[:, None] & cm[None, :]
                    off = ((b * T_OUT + to).to(tl.int64) * S + site)[:, None] * C + c[None, :]
                    gv = tl.load(g_ptr + off, mask=m, other=0.0).to(tl.float32)
                    dv = tl.load(dw_ptr + off, mask=m, other=0.0).to(tl.float32)
                    gin = tl.where(m, gv + alpha[None, :] + beta[None, :] * dv, 0.0)
                    w = tl.load(
                        w_ptr + ((ty * K + j) * KT + kt)[:, None] * C + c[None, :],
                        mask=m,
                        other=0.0,
                    )
                    acc += w * gin
            base = r.to(tl.int64) * N
            hoff = (base + tiles)[:, None] * C + c[None, :]
            tl.store(dx_ptr + hoff, acc, mask=hcm)
            tl.store(
                dx_ptr + (base + others)[:, None] * C + c[None, :],
                tl.zeros((OP, BC), tl.float32),
                mask=zm,
            )


@triton.jit
def _conv_dw(
    g_ptr, dw_ptr, alpha_ptr, beta_ptr, codes_ptr, nbr_ptr, type_ptr, part_ptr, R, T_IN, T_OUT,
    N: tl.constexpr, S: tl.constexpr, C: tl.constexpr, K: tl.constexpr, KT: tl.constexpr,
    TYPES: tl.constexpr, TP: tl.constexpr, SP: tl.constexpr, BC: tl.constexpr, ROWS: tl.constexpr,
):  # fmt: skip
    """part[pid, (ty K + j) KT + kt] = sum over this program's frames and the sites s of type ty
    of gin[b, t, s] * codes[b, t + kt, nbr[s, j]]. Lane u < K KT of the tap axis (TP lanes) is
    the tap (j, kt) = divmod(u, KT).
    """
    pid = tl.program_id(0)
    u = tl.arange(0, TP)
    s = tl.arange(0, SP)
    c = tl.program_id(1) * BC + tl.arange(0, BC)
    sm, cm = s < S, c < C
    om = sm[:, None] & cm[None, :]
    ty = tl.load(type_ptr + s, mask=sm, other=-1)
    alpha = tl.load(alpha_ptr + c, mask=cm, other=0.0)
    beta = tl.load(beta_ptr + c, mask=cm, other=0.0)
    um = u < K * KT
    nb = tl.load(
        nbr_ptr + s[None, :] * K + (u // KT)[:, None], mask=um[:, None] & sm[None, :], other=-1
    )
    xm = (nb >= 0)[:, :, None] & cm[None, None, :]
    kt = (u % KT)[:, None]
    acc = tl.zeros((TP, SP, BC), tl.float32)
    for i in range(ROWS):
        r = pid * ROWS + i
        if r < R:
            b = r // T_OUT
            t = r % T_OUT
            off = (r.to(tl.int64) * S + s)[:, None] * C + c[None, :]
            gv = tl.load(g_ptr + off, mask=om, other=0.0).to(tl.float32)
            dv = tl.load(dw_ptr + off, mask=om, other=0.0).to(tl.float32)
            gin = tl.where(om, gv + alpha[None, :] + beta[None, :] * dv, 0.0)
            row = ((b * T_IN + t + kt) * N + nb).to(tl.int64)
            x = tl.load(codes_ptr + row[:, :, None] * C + c[None, None, :], mask=xm, other=0)
            acc = acc + gin[None, :, :] * x.to(tl.float32)
    # The sum over the sites of each type goes to row (type K + j) KT + kt = type K KT + u.
    pp = part_ptr + pid * TYPES * K * KT * C
    for q in tl.static_range(TYPES):
        v = tl.sum(tl.where((ty == q)[None, :, None], acc, 0.0), 1)
        tl.store(pp + (q * K * KT + u)[:, None] * C + c[None, :], v, mask=um[:, None] & cm[None, :])


def conv_backward(g_dw, dw, alpha, beta, w, codes, tables):
    """(dx (B, T, N, C) fp32, g_w): the adjoint head convolution of g_dw + alpha + beta * dw, and
    the gradient of the kernel w (types K, KT, C) for the codes (not yet times s_in).

    tables = (nbr (S, K), types (S,), inv (NH, P), head (NH,), other (NO,)): inv[h, p] = s K + j
    for the taps (s, j) that read head tile head[h], or -1; other holds the tiles that no tap reads.
    The codes cover all N = len(head) + len(other) tiles. dx covers all N tiles and is zero on the
    other tiles.
    """
    nbr, types, inv, head, other = tables
    b, t_in, nc, c = codes.shape
    n = head.numel() + other.numel()
    t_out, s = dw.shape[1], dw.shape[2]
    k, kt = nbr.shape[1], w.shape[1]
    nty = w.shape[0] // k
    dx = torch.empty((b, t_in, n, c), device=codes.device, dtype=torch.float32)
    r_in = b * t_in
    rows, warps, bc = _cfg("dx", c)
    nprog = triton.cdiv(r_in, rows)
    wrap_triton(_conv_dx)[(nprog, triton.cdiv(c, bc))](
        g_dw, dw, alpha, beta, w, inv, types, head, other, dx,
        r_in, t_in, t_out,
        N=n, S=s, C=c, K=k, KT=kt, NH=head.numel(), NO=other.numel(), P=inv.shape[1],
        HP=pow2(head.numel()), OP=pow2(max(other.numel(), 1)), BC=bc, ROWS=rows,
        num_warps=warps,
    )  # fmt: skip
    r_out = b * t_out
    rows, warps, bc = _cfg("dw", c)
    nprog = triton.cdiv(r_out, rows)
    gpart = torch.empty((nprog, nty * k * kt, c), device=codes.device, dtype=torch.float32)
    tp, sp = pow2(k * kt), pow2(s)
    # The accumulator has tp sp bc lanes; at most 64 fp32 values per thread.
    warps = max(warps, tp * sp * bc // (64 * 32))
    wrap_triton(_conv_dw)[(nprog, triton.cdiv(c, bc))](
        g_dw, dw, alpha, beta, codes, nbr, types, gpart, r_out, t_in, t_out,
        N=nc, S=s, C=c, K=k, KT=kt, TYPES=nty, TP=tp, SP=sp, BC=bc, ROWS=rows, num_warps=warps,
    )  # fmt: skip
    return dx, gpart.sum(0).view(nty * k, kt, c)
