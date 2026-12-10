"""Fused Muon updates of many matrices.

`fused_muon` runs `cascade.train.optim.normuon_update` (the momentum, the Newton-Schulz
steps, the normalizations, and the parameter update) for every matrix in a few launches. It sorts the matrices into buckets, and each bucket launch runs
on its own side stream, so the launches overlap.

- Small matrices (a tile of TILES holds them) take `_muon_kernel`, one
  program per matrix. A program holds its matrix, in its wide orientation, in
  a tile padded with zeros. Zero rows and columns stay zero through the
  Newton-Schulz iteration, so the padding does not change the result. It
  rounds to bf16 wherever `normuon_update` holds a bf16 tensor, so the update
  equals `normuon_update` up to the order of the fp32 sums inside the products.
- The other matrices form one bucket per wide shape. A bucket with a short
  side under BMM_MIN takes `_split_muon`: P programs per matrix, with the
  matrices in global memory and counter barriers between the phases. The
  rest take `_batched_muon`: batched cuBLAS products and Triton kernels for
  the elementwise parts. Both paths keep the products in fp32 until a bf16
  operand. Both add their partial sums in a fixed order: the update does not depend
  on the timing.

All the kernels scale the gradient by `gscale` (the clip factor, see
`clip_scale`) as they load it. The pointer tables of the matrices are built
on the first call and reused while the tensors keep their addresses and
shapes, so a CUDA graph can capture the call.
"""

import torch
import triton
import triton.language as tl

from cascade.model.kernels import runtime
from cascade.model.kernels.optim import NORMUON_EPS, NS_COEFFS, NS_EPS, NS_STEPS

# The Newton-Schulz constants as Triton compile-time constants.
_A, _B, _C = (tl.constexpr(v) for v in NS_COEFFS)
_STEPS, _NS_EPS, _EPS = tl.constexpr(NS_STEPS), tl.constexpr(NS_EPS), tl.constexpr(NORMUON_EPS)

# Tile shapes (short side, long side) of the tile kernel, smallest first. Matrices without a tile
# take the batched paths.
TILES = ((32, 32), (16, 128), (32, 64))
_tables = {}


def _tile(m: int, n: int):
    """Return the first tile that holds an m x n matrix in its wide orientation, or None."""
    short, long = min(m, n), max(m, n)
    return next((t for t in TILES if short <= t[0] and long <= t[1]), None)


@triton.jit
def _lerp(s, e, w: tl.constexpr):
    """torch.lerp(s, e, w) as the CUDA kernel computes it."""
    if w < 0.5:
        return s + w * (e - s)
    return e - (e - s) * (1.0 - w)


@triton.jit
def _bf(x):
    """x rounded to bf16, back in fp32."""
    return x.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _muon_kernel(
    ptr_ptr,
    dim_ptr,
    decay_ptr,
    neg_lr_ptr,
    gs_ptr,
    B1: tl.constexpr,
    B2: tl.constexpr,
    TM: tl.constexpr,
    TN: tl.constexpr,
):
    """Muon-update matrix program_id of the table. The tile holds the wide orientation:
    tile (a, b) is entry (a, b) of an m x n matrix with m <= n, else entry (b, a).
    """
    i = tl.program_id(0)
    g_ptr = tl.load(ptr_ptr + 4 * i).to(tl.pointer_type(tl.float32))
    m_ptr = tl.load(ptr_ptr + 4 * i + 1).to(tl.pointer_type(tl.float32))
    s_ptr = tl.load(ptr_ptr + 4 * i + 2).to(tl.pointer_type(tl.float32))
    p_ptr = tl.load(ptr_ptr + 4 * i + 3).to(tl.pointer_type(tl.float32))
    m = tl.load(dim_ptr + 2 * i)
    n = tl.load(dim_ptr + 2 * i + 1)
    tall = m > n
    a = tl.arange(0, TM)[:, None]
    b = tl.arange(0, TN)[None, :]
    row = tl.where(tall, b, a)  # the row and column of the stored matrix
    col = tl.where(tall, a, b)
    mask = (row < m) & (col < n)
    ofs = row * n + col
    g = tl.load(g_ptr + ofs, mask=mask, other=0.0) * tl.load(gs_ptr)
    mom = _lerp(tl.load(m_ptr + ofs, mask=mask, other=0.0), g, 1.0 - B1)
    tl.store(m_ptr + ofs, mom, mask=mask)
    # Nesterov: update = grad.lerp(momentum, beta1).
    u = tl.where(mask, _lerp(g, mom, B1), 0.0)

    # Newton-Schulz on the wide orientation, in bf16 as normuon_update runs it.
    xf = _bf(u)
    nrm = _bf(tl.sqrt(tl.sum(tl.sum(xf * xf, 1), 0)))
    x = (xf / _bf(nrm + _NS_EPS)).to(tl.bfloat16)
    for _ in tl.static_range(_STEPS):
        a_ = tl.dot(x, tl.trans(x)).to(tl.bfloat16)
        aa = tl.dot(a_, a_).to(tl.float32)
        bm = _bf(_bf(_B * a_.to(tl.float32)) + _bf(_C * _bf(aa))).to(tl.bfloat16)
        bx = _bf(tl.dot(bm, x).to(tl.float32))
        x = (_bf(_A * x.to(tl.float32)) + bx).to(tl.bfloat16)
    uf = x.to(tl.float32)

    # NorMuon: a second moment per row of the stored matrix, then restore the norm.
    vnorm = _bf(tl.sqrt(tl.sum(tl.sum(uf * uf, 1), 0)))
    sq = _bf(uf * uf)
    inv_n = 1.0 / n.to(tl.float32)
    # Rows of the stored matrix: tile rows (wide) or tile columns (tall).
    v_rows = _bf(tl.sum(sq, 1) * inv_n)  # (TM,)
    v_cols = _bf(tl.sum(sq, 0) * inv_n)  # (TN,)
    ra = tl.arange(0, TM)
    rb = tl.arange(0, TN)
    sec_a = _lerp(tl.load(s_ptr + ra, mask=(ra < m) & (not tall), other=0.0), v_rows, 1.0 - B2)
    sec_b = _lerp(tl.load(s_ptr + rb, mask=(rb < m) & tall, other=0.0), v_cols, 1.0 - B2)
    tl.store(s_ptr + ra, sec_a, mask=(ra < m) & (not tall))
    tl.store(s_ptr + rb, sec_b, mask=(rb < m) & tall)
    step_a = 1.0 / (tl.sqrt(sec_a) + _EPS)
    step_b = 1.0 / (tl.sqrt(sec_b) + _EPS)
    uf = _bf(uf * tl.where(tall, step_b[None, :], step_a[:, None]))
    vnew = _bf(_bf(tl.sqrt(tl.sum(tl.sum(uf * uf, 1), 0))) + _EPS)
    uf = _bf(uf * _bf(vnorm / vnew))
    scale = tl.sqrt(tl.maximum(1.0, m.to(tl.float32) / n.to(tl.float32)))
    uf = _bf(uf * scale)
    uf = uf * tl.load(neg_lr_ptr)  # fp32: -lr times the bf16 update, rounded once
    p = tl.load(p_ptr + ofs, mask=mask, other=0.0)
    tl.store(p_ptr + ofs, p * tl.load(decay_ptr) + uf, mask=mask)


def _table(items, device):
    """(pointers, dims) of every matrix: grad, momentum, second moment, and parameter."""
    ptrs, dims = [], []
    for p, grad, mom, second in items:
        k, m, n = grad.shape
        for j in range(k):
            ptrs += [
                grad[j].data_ptr(),
                mom[j].data_ptr(),
                second[j].data_ptr(),
                p.data_ptr() + j * m * n * p.element_size(),
            ]
            dims += [m, n]
    return (
        torch.tensor(ptrs, dtype=torch.int64).to(device),
        torch.tensor(dims, dtype=torch.int32).to(device),
    )


def _route(m: int, n: int):
    """Return (tile short side, tile long side, batched) for an m x n matrix. A matrix without a
    tile takes a batched path at its own wide shape.
    """
    t = _tile(m, n)
    if t is None:
        return (min(m, n), max(m, n), True)
    return (*t, False)


def supported(*tensors: torch.Tensor) -> bool:
    """Return True when the kernels handle these tensors: CUDA, fp32, and contiguous, on a device
    of `runtime.available`."""
    return runtime.available() and all(
        t.is_cuda and t.dtype == torch.float32 and t.is_contiguous() for t in tensors
    )


@triton.jit
def _sync(cnt_ptr, target):
    """Wait until the P programs of one matrix have all reached this point (a counter barrier)."""
    tl.debug_barrier()
    tl.atomic_add(cnt_ptr, 1.0, sem="release")
    while tl.atomic_add(cnt_ptr, 0.0, sem="acquire") < target:
        pass
    tl.debug_barrier()


@triton.jit
def _split_muon(ptr_ptr, dim_ptr, x0_ptr, x1_ptr, a_ptr, b_ptr, st_ptr, decay_ptr, neg_lr_ptr, gs_ptr,
                B1: tl.constexpr, B2: tl.constexpr, P: tl.constexpr,
                R: tl.constexpr, MW: tl.constexpr, MWP: tl.constexpr, NW: tl.constexpr,
                BN: tl.constexpr, BC: tl.constexpr, ST: tl.constexpr, TS: tl.constexpr):  # fmt: skip
    """The whole Muon update of one MW x NW matrix (wide orientation) on P programs.

    Program j of matrix i owns rows [j R, j R + R) of the wide matrix. The matrices X, A = X X^T,
    and B = a I + b A + c A A live in global memory (x0/x1, a, b), so every program reads them
    whole; counter barriers (_sync) order the phases. st[i] holds the counter (entry 0), then from
    entry 8: each program's partial sums (P each: |U|^2, |X|^2, |X scaled|^2), the column steps
    of a tall matrix (NW), and each program's column sums of squares (P x NW). Every program
    adds the partials in program order, so the update does not depend on the timing.
    """
    Q_U: tl.constexpr = 8
    Q_VS: tl.constexpr = 8 + P
    Q_VN: tl.constexpr = 8 + 2 * P
    Q_STEP: tl.constexpr = 8 + 3 * P
    Q_COL: tl.constexpr = 8 + 3 * P + NW
    qs = tl.arange(0, P)
    pid = tl.program_id(0)
    i = pid // P
    j = pid % P
    g_ptr = tl.load(ptr_ptr + 4 * i).to(tl.pointer_type(tl.float32))
    m_ptr = tl.load(ptr_ptr + 4 * i + 1).to(tl.pointer_type(tl.float32))
    s_ptr = tl.load(ptr_ptr + 4 * i + 2).to(tl.pointer_type(tl.float32))
    p_ptr = tl.load(ptr_ptr + 4 * i + 3).to(tl.pointer_type(tl.float32))
    tall = tl.load(dim_ptr + 2 * i) > tl.load(dim_ptr + 2 * i + 1)
    st_ptr += i * ST
    cnt = st_ptr
    x0_ptr += i.to(tl.int64) * MW * NW
    x1_ptr += i.to(tl.int64) * MW * NW
    a_ptr += i.to(tl.int64) * MW * MW
    b_ptr += i.to(tl.int64) * MW * MW
    ra = j * R + tl.arange(0, R)[:, None]  # my rows
    rmask = ra < MW
    ka = tl.arange(0, MWP)[:, None]  # all rows
    kmask = ka < MW
    cb = tl.arange(0, BN)[None, :]
    cm = tl.arange(0, MWP)[None, :]
    # The wide entry (a, b) sits at a * NW + b of a wide stored matrix, b * MW + a of a tall one.

    # Momentum, Nesterov, and the update U in bf16. X0 = U / |U| is never stored: the first
    # iteration takes the scale.
    gs = tl.load(gs_ptr)
    # A tall matrix takes the tile transposed (BN stored rows x R stored columns), so that the
    # fp32 accesses run along the stored rows.
    if tall:
        ssq_t = tl.zeros((BN, R), tl.float32)
        rt = j * R + tl.arange(0, R)[None, :]
        for b0 in range(0, NW, BN):
            bt = b0 + tl.arange(0, BN)[:, None]
            mask = (rt < MW) & (bt < NW)
            ofs = bt * MW + rt
            g = tl.load(g_ptr + ofs, mask=mask, other=0.0) * gs
            mom = _lerp(tl.load(m_ptr + ofs, mask=mask, other=0.0), g, 1.0 - B1)
            tl.store(m_ptr + ofs, mom, mask=mask)
            u = _bf(_lerp(g, mom, B1))
            ssq_t += u * u
            tl.store(x0_ptr + rt * NW + bt, u.to(tl.bfloat16), mask=mask)
        part = tl.sum(tl.sum(ssq_t, 1), 0)
    else:
        ssq = tl.zeros((R, BN), tl.float32)
        for b0 in range(0, NW, BN):
            b = b0 + cb
            mask = rmask & (b < NW)
            ofs = ra * NW + b
            g = tl.load(g_ptr + ofs, mask=mask, other=0.0) * gs
            mom = _lerp(tl.load(m_ptr + ofs, mask=mask, other=0.0), g, 1.0 - B1)
            tl.store(m_ptr + ofs, mom, mask=mask)
            u = _bf(_lerp(g, mom, B1))
            ssq += u * u
            tl.store(x0_ptr + ra * NW + b, u.to(tl.bfloat16), mask=mask)
        part = tl.sum(tl.sum(ssq, 1), 0)
    tl.store(st_ptr + Q_U + j, part)
    _sync(cnt, 1.0 * P)
    inv = 1.0 / (
        _bf(tl.sqrt(tl.sum(tl.load(st_ptr + Q_U + qs, cache_modifier=".cg"), 0))) + _NS_EPS
    )

    for k in tl.static_range(_STEPS):
        if k % 2 == 0:
            xc, xn = x0_ptr, x1_ptr
        else:
            xc, xn = x1_ptr, x0_ptr
        # A rows = X rows X^T.
        acc = tl.zeros((R, MWP), tl.float32)
        for b0 in range(0, NW, BN):
            b = b0 + cb
            xr = tl.load(xc + ra * NW + b, mask=rmask & (b < NW), other=0.0, cache_modifier=".cg")
            xa = tl.load(xc + ka * NW + b, mask=kmask & (b < NW), other=0.0, cache_modifier=".cg")
            acc = tl.dot(xr, tl.trans(xa), acc)
        if k == 0:
            acc = acc * (inv * inv)
        tl.store(a_ptr + ra * MW + cm, acc.to(tl.bfloat16), mask=rmask & (cm < MW))
        _sync(cnt, (2.0 + 2 * k) * P)
        # B rows = a I + b A rows + c A rows A, in column chunks of BC.
        ar = tl.load(a_ptr + ra * MW + cm, mask=rmask & (cm < MW), other=0.0, cache_modifier=".cg")
        for c0 in tl.static_range(0, MWP, BC):
            c = c0 + tl.arange(0, BC)[None, :]
            cmask = rmask & (c < MW)
            ac = tl.load(
                a_ptr + ka * MW + c, mask=kmask & (c < MW), other=0.0, cache_modifier=".cg"
            )
            aa = _bf(tl.dot(ar, ac))
            a_rc = tl.load(a_ptr + ra * MW + c, mask=cmask, other=0.0, cache_modifier=".cg").to(
                tl.float32
            )
            bm = _C * aa + _B * a_rc + tl.where(ra == c, _A, 0.0)
            tl.store(b_ptr + ra * MW + c, bm.to(tl.bfloat16), mask=cmask)
        tl.debug_barrier()
        br = tl.load(b_ptr + ra * MW + cm, mask=rmask & (cm < MW), other=0.0, cache_modifier=".cg")
        # X next rows = B rows X.
        for b0 in range(0, NW, BN):
            b = b0 + cb
            xa = tl.load(xc + ka * NW + b, mask=kmask & (b < NW), other=0.0, cache_modifier=".cg")
            xr = tl.dot(br, xa)
            if k == 0:
                xr = xr * inv
            tl.store(xn + ra * NW + b, xr.to(tl.bfloat16), mask=rmask & (b < NW))
        _sync(cnt, (3.0 + 2 * k) * P)

    # NorMuon: a second moment per stored row, then the norm of the update restored.
    if _STEPS % 2 == 0:
        xf = x0_ptr
    else:
        xf = x1_ptr
    decay = tl.load(decay_ptr)
    if tall:
        # Stored rows are wide columns: their sums of squares gather over the P programs.
        for b0 in range(0, NW, BN):
            b = b0 + cb
            x = tl.load(
                xf + ra * NW + b, mask=rmask & (b < NW), other=0.0, cache_modifier=".cg"
            ).to(tl.float32)
            bv = b0 + tl.arange(0, BN)
            tl.store(st_ptr + Q_COL + j * NW + bv, tl.sum(x * x, 0), mask=bv < NW)
        _sync(cnt, (2.0 + 2 * _STEPS) * P)
        # Program j owns the columns [lo, hi).
        vs = tl.zeros((BN,), tl.float32)
        vn = tl.zeros((BN,), tl.float32)
        lo = j * tl.cdiv(NW, P)
        hi = tl.minimum(lo + tl.cdiv(NW, P), NW)
        for b0 in range(lo, hi, BN):
            bv = b0 + tl.arange(0, BN)
            bm_ = bv < hi
            cs = tl.zeros((BN,), tl.float32)
            for q in range(P):
                cs += tl.load(
                    st_ptr + Q_COL + q * NW + bv, mask=bm_, other=0.0, cache_modifier=".cg"
                )
            sec = _lerp(tl.load(s_ptr + bv, mask=bm_, other=0.0), cs * (1.0 / MW), 1.0 - B2)
            tl.store(s_ptr + bv, sec, mask=bm_)
            step = 1.0 / (tl.sqrt(sec) + _EPS)
            tl.store(st_ptr + Q_STEP + bv, step, mask=bm_)
            vs += cs
            vn += tl.where(bm_, cs * step * step, 0.0)
        tl.store(st_ptr + Q_VS + j, tl.sum(vs, 0))
        tl.store(st_ptr + Q_VN + j, tl.sum(vn, 0))
        _sync(cnt, (3.0 + 2 * _STEPS) * P)
        vs_ = tl.sum(tl.load(st_ptr + Q_VS + qs, cache_modifier=".cg"), 0)
        vn_ = tl.sum(tl.load(st_ptr + Q_VN + qs, cache_modifier=".cg"), 0)
        f = tl.sqrt(vs_) / (tl.sqrt(vn_) + _EPS)
        f = f * TS * tl.load(neg_lr_ptr)
        rt = j * R + tl.arange(0, R)[None, :]
        for b0 in range(0, NW, BN):
            bt = b0 + tl.arange(0, BN)[:, None]
            mask = (rt < MW) & (bt < NW)
            x = tl.load(xf + rt * NW + bt, mask=mask, other=0.0, cache_modifier=".cg").to(
                tl.float32
            )
            step = tl.load(st_ptr + Q_STEP + bt, mask=bt < NW, other=0.0, cache_modifier=".cg")
            ofs = bt * MW + rt
            p = tl.load(p_ptr + ofs, mask=mask, other=0.0)
            tl.store(p_ptr + ofs, p * decay + x * (step * f), mask=mask)
    else:
        rs = tl.zeros((R, 1), tl.float32)
        for b0 in range(0, NW, BN):
            b = b0 + cb
            x = tl.load(
                xf + ra * NW + b, mask=rmask & (b < NW), other=0.0, cache_modifier=".cg"
            ).to(tl.float32)
            rs += tl.sum(x * x, 1, keep_dims=True)
        sec = _lerp(tl.load(s_ptr + ra, mask=rmask, other=0.0), rs * (1.0 / NW), 1.0 - B2)
        tl.store(s_ptr + ra, sec, mask=rmask)
        step = 1.0 / (tl.sqrt(sec) + _EPS)
        tl.store(st_ptr + Q_VS + j, tl.sum(tl.sum(rs, 1), 0))
        tl.store(st_ptr + Q_VN + j, tl.sum(tl.sum(rs * step * step, 1), 0))
        _sync(cnt, (2.0 + 2 * _STEPS) * P)
        vs_ = tl.sum(tl.load(st_ptr + Q_VS + qs, cache_modifier=".cg"), 0)
        vn_ = tl.sum(tl.load(st_ptr + Q_VN + qs, cache_modifier=".cg"), 0)
        f = tl.sqrt(vs_) / (tl.sqrt(vn_) + _EPS)
        step = step * (f * tl.load(neg_lr_ptr))
        for b0 in range(0, NW, BN):
            b = b0 + cb
            mask = rmask & (b < NW)
            x = tl.load(xf + ra * NW + b, mask=mask, other=0.0, cache_modifier=".cg").to(tl.float32)
            ofs = ra * NW + b
            p = tl.load(p_ptr + ofs, mask=mask, other=0.0)
            tl.store(p_ptr + ofs, p * decay + x * step, mask=mask)


SPLIT_WARPS = 4
# Batched shapes with a short side of at least BMM_MIN take the cuBLAS path (_batched_muon). So do
# buckets that need more than SPLIT_MAX_PROGRAMS programs of the split kernel.
BMM_MIN = 256
SPLIT_MAX_PROGRAMS = 216


def _workspace(tag: str, k: int, mw: int, nw: int, st: int, device) -> tuple:
    """The work tensors of a batched path for k matrices of mw x nw, allocated once: two bf16
    (k, mw, nw), two bf16 (k, mw, mw), and fp32 stats (k, st).
    """
    key = (tag, mw, nw, k, device)
    if key not in _work:
        bf16 = {"device": device, "dtype": torch.bfloat16}
        _work[key] = (
            torch.empty(k, mw, nw, **bf16),
            torch.empty(k, mw, nw, **bf16),
            torch.empty(k, mw, mw, **bf16),
            torch.empty(k, mw, mw, **bf16),
            torch.empty(k, st, device=device, dtype=torch.float32),
        )
    return _work[key]


def _split_programs(mw: int) -> int:
    """Programs P per matrix of the split path for matrices with short side mw."""
    return max(16, triton.next_power_of_2(mw)) // 16


def _split_muon_call(group, betas, decay, neg_lr, gscale, key):
    """Muon-update the matrices of `group` (one wide shape) with _split_muon."""
    ptrs, dims = _tables[key]
    k = dims.numel() // 2
    m, n = group[0][1].shape[-2:]
    mw, nw = min(m, n), max(m, n)
    mwp = max(16, triton.next_power_of_2(mw))
    P = _split_programs(mw)
    st = 8 + 3 * P + nw + P * nw
    x0, x1, a, b, stats = _workspace("split", k, mw, nw, st, group[0][0].device)
    stats.zero_()
    _split_muon[(k * P,)](
        ptrs, dims, x0, x1, a, b, stats, decay, neg_lr, gscale, B1=betas[0], B2=betas[1], P=P,
        R=16, MW=mw, MWP=mwp, NW=nw, BN=64, BC=min(64, mwp), ST=st, TS=(nw / mw) ** 0.5,
        num_warps=SPLIT_WARPS,
    )  # fmt: skip


@triton.jit
def _bm_pre(ptr_ptr, dim_ptr, x_ptr, st_ptr, gs_ptr, B1: tl.constexpr, MW: tl.constexpr, NW: tl.constexpr,
            ST: tl.constexpr, BR: tl.constexpr, BC: tl.constexpr):  # fmt: skip
    """Momentum and Nesterov update of the stored rows [j BR, j BR + BR) of matrix
    i = program_id(0) (j = program_id(1)). Writes the update U in bf16 to x[i] in the wide
    orientation and its partial |U|^2 to st[i, 8 + 2 NW + j].
    """
    i = tl.program_id(0)
    g_ptr = tl.load(ptr_ptr + 4 * i).to(tl.pointer_type(tl.float32))
    m_ptr = tl.load(ptr_ptr + 4 * i + 1).to(tl.pointer_type(tl.float32))
    m = tl.load(dim_ptr + 2 * i)
    n = tl.load(dim_ptr + 2 * i + 1)
    tall = m > n
    x_ptr += i.to(tl.int64) * MW * NW
    r = tl.program_id(1) * BR + tl.arange(0, BR)[:, None]
    ssq = tl.zeros((BR, BC), tl.float32)
    gs = tl.load(gs_ptr)
    for c0 in range(0, n, BC):
        c = c0 + tl.arange(0, BC)[None, :]
        mask = (r < m) & (c < n)
        ofs = r * n + c
        g = tl.load(g_ptr + ofs, mask=mask, other=0.0) * gs
        mom = _lerp(tl.load(m_ptr + ofs, mask=mask, other=0.0), g, 1.0 - B1)
        tl.store(m_ptr + ofs, mom, mask=mask)
        u = _bf(_lerp(g, mom, B1))
        ssq += u * u
        tl.store(x_ptr + tl.where(tall, c * NW + r, r * NW + c), u.to(tl.bfloat16), mask=mask)
    tl.store(st_ptr + i * ST + 8 + 2 * NW + tl.program_id(1), tl.sum(tl.sum(ssq, 1), 0))


@triton.jit
def _bm_poly(a_ptr, b_ptr, st_ptr, MW: tl.constexpr, NW: tl.constexpr, ST: tl.constexpr,
             NRB: tl.constexpr, FIRST: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr):  # fmt: skip
    """b[i] = a I + b A + c A A for i = program_id(0), on the BM x BM tile program_id(1) (the
    quintic Newton-Schulz step). A A rounds to bf16 first, as a bf16 product does.

    On the FIRST step, A = U U^T of the unscaled update: the kernel scales A by s^2 and A A by
    s^4, s = 1 / |U|, and the result by s, so that the next product B U gives X1 = B X0.
    """
    i = tl.program_id(0)
    T: tl.constexpr = (MW + BM - 1) // BM
    r = (tl.program_id(1) // T) * BM + tl.arange(0, BM)[:, None]
    c = (tl.program_id(1) % T) * BM + tl.arange(0, BM)[None, :]
    a_ptr += i.to(tl.int64) * MW * MW
    kk = tl.arange(0, BK)
    acc = tl.zeros((BM, BM), tl.float32)
    for k0 in range(0, MW, BK):
        x = tl.load(
            a_ptr + r * MW + k0 + kk[None, :], mask=(r < MW) & (k0 + kk[None, :] < MW), other=0.0
        )
        y = tl.load(
            a_ptr + (k0 + kk[:, None]) * MW + c, mask=(k0 + kk[:, None] < MW) & (c < MW), other=0.0
        )
        acc = tl.dot(x, y, acc)
    aa = _bf(acc)
    a = tl.load(a_ptr + r * MW + c, mask=(r < MW) & (c < MW), other=0.0).to(tl.float32)
    diag = tl.where(r == c, _A, 0.0)
    if FIRST:
        ssq = 0.0
        for q in range(NRB):
            ssq += tl.load(st_ptr + i * ST + 8 + 2 * NW + q)
        s = 1.0 / (_bf(tl.sqrt(ssq)) + _NS_EPS)
        out = (diag + _B * (s * s) * a + _C * (s * s) * (s * s) * aa) * s
    else:
        out = diag + _B * a + _C * aa
    tl.store(
        b_ptr + i.to(tl.int64) * MW * MW + r * MW + c, out.to(tl.bfloat16), mask=(r < MW) & (c < MW)
    )


@triton.jit
def _bm_post1(ptr_ptr, dim_ptr, x_ptr, st_ptr, neg_lr_ptr, B2: tl.constexpr, MW: tl.constexpr,
              NW: tl.constexpr, ST: tl.constexpr, BR: tl.constexpr, BC: tl.constexpr):  # fmt: skip
    """NorMuon statistics of the orthogonalized x[i]: the sums of squares of the stored rows
    [j BR, j BR + BR) (i, j = program ids) to st[i, 8:8 + NW]. The last program of matrix i then
    updates the second moment, and writes the row steps to st[i, 8 + NW:8 + 2 NW] and the update
    scale (times -lr) to st[i, 2]. It adds the row sums in row order.
    """
    i = tl.program_id(0)
    s_ptr = tl.load(ptr_ptr + 4 * i + 2).to(tl.pointer_type(tl.float32))
    m = tl.load(dim_ptr + 2 * i)
    n = tl.load(dim_ptr + 2 * i + 1)
    tall = m > n
    st_ptr += i * ST
    x_ptr += i.to(tl.int64) * MW * NW
    r = tl.program_id(1) * BR + tl.arange(0, BR)[:, None]
    rs = tl.zeros((BR, 1), tl.float32)
    for c0 in range(0, n, BC):
        c = c0 + tl.arange(0, BC)[None, :]
        x = tl.load(
            x_ptr + tl.where(tall, c * NW + r, r * NW + c), mask=(r < m) & (c < n), other=0.0
        )
        x = x.to(tl.float32)
        rs += tl.sum(x * x, 1, keep_dims=True)
    tl.store(st_ptr + 8 + r, rs, mask=r < m)
    tl.debug_barrier()
    if tl.atomic_add(st_ptr + 1, 1.0, sem="acq_rel") == tl.num_programs(1) - 1:
        vs = tl.zeros((BC,), tl.float32)
        vn = tl.zeros((BC,), tl.float32)
        inv_n = 1.0 / n.to(tl.float32)
        for r0 in range(0, m, BC):
            rv = r0 + tl.arange(0, BC)
            rm = rv < m
            rss = tl.load(st_ptr + 8 + rv, mask=rm, other=0.0, cache_modifier=".cg")
            sec = _lerp(tl.load(s_ptr + rv, mask=rm, other=0.0), rss * inv_n, 1.0 - B2)
            tl.store(s_ptr + rv, sec, mask=rm)
            step = 1.0 / (tl.sqrt(sec) + _EPS)
            tl.store(st_ptr + 8 + NW + rv, step, mask=rm)
            vs += rss
            vn += tl.where(rm, rss * step * step, 0.0)
        scale = tl.sqrt(tl.maximum(1.0, m.to(tl.float32) * inv_n))
        f = tl.sqrt(tl.sum(vs, 0)) / (tl.sqrt(tl.sum(vn, 0)) + _EPS) * scale * tl.load(neg_lr_ptr)
        tl.store(st_ptr + 2, f)


@triton.jit
def _bm_post2(ptr_ptr, dim_ptr, x_ptr, st_ptr, decay_ptr, MW: tl.constexpr, NW: tl.constexpr,
              ST: tl.constexpr, BR: tl.constexpr, BC: tl.constexpr):  # fmt: skip
    """param = param * decay + x * step * scale for the stored rows [j BR, j BR + BR) of matrix i
    (see _bm_post1).
    """
    i = tl.program_id(0)
    p_ptr = tl.load(ptr_ptr + 4 * i + 3).to(tl.pointer_type(tl.float32))
    m = tl.load(dim_ptr + 2 * i)
    n = tl.load(dim_ptr + 2 * i + 1)
    tall = m > n
    st_ptr += i * ST
    x_ptr += i.to(tl.int64) * MW * NW
    r = tl.program_id(1) * BR + tl.arange(0, BR)[:, None]
    step = tl.load(st_ptr + 8 + NW + r, mask=r < m, other=0.0) * tl.load(st_ptr + 2)
    decay = tl.load(decay_ptr)
    for c0 in range(0, n, BC):
        c = c0 + tl.arange(0, BC)[None, :]
        mask = (r < m) & (c < n)
        x = tl.load(x_ptr + tl.where(tall, c * NW + r, r * NW + c), mask=mask, other=0.0).to(
            tl.float32
        )
        ofs = r * n + c
        p = tl.load(p_ptr + ofs, mask=mask, other=0.0)
        tl.store(p_ptr + ofs, p * decay + x * step, mask=mask)


# Workspaces of the batched paths, by path, wide shape, count, and device.
_work = {}


def _batched_muon(group, betas, decay, neg_lr, gscale, key):
    """Muon-update the matrices of `group`, which share one wide shape (mw, nw), with batched
    cuBLAS products for X X^T, A A, and B X; Triton kernels run the elementwise parts.
    """
    ptrs, dims = _tables[key]
    k = dims.numel() // 2
    m, n = group[0][1].shape[-2:]
    mw, nw = min(m, n), max(m, n)
    br, bc, bm = 16, 128, min(64, max(16, triton.next_power_of_2(mw)))
    nrb = triton.cdiv(nw, br)
    st = 8 + 2 * nw + nrb
    x, x2, a, aa, stats = _workspace("bmm", k, mw, nw, st, group[0][0].device)
    stats.zero_()
    rows = (k, nrb)
    _bm_pre[rows](
        ptrs, dims, x, stats, gscale, B1=betas[0], MW=mw, NW=nw, ST=st, BR=br, BC=bc, num_warps=4
    )
    for i in range(NS_STEPS):
        torch.bmm(x, x.mT, out=a)
        _bm_poly[(k, triton.cdiv(mw, bm) ** 2)](
            a, aa, stats, MW=mw, NW=nw, ST=st, NRB=nrb, FIRST=i == 0, BM=bm, BK=32, num_warps=4
        )
        torch.bmm(aa, x, out=x2)
        x, x2 = x2, x
    _bm_post1[rows](
        ptrs, dims, x, stats, neg_lr, B2=betas[1], MW=mw, NW=nw, ST=st, BR=br, BC=bc, num_warps=4
    )
    _bm_post2[rows](ptrs, dims, x, stats, decay, MW=mw, NW=nw, ST=st, BR=br, BC=bc, num_warps=4)


def _stream(i: int):
    """Side stream i of the bucket launches (created on first use)."""
    while len(_streams) <= i:
        _streams.append(torch.cuda.Stream())
    return _streams[i]


_streams = []


def fused_muon(items, betas, decay: torch.Tensor, neg_lr: torch.Tensor, joins: list,
               gscale: torch.Tensor | None = None):  # fmt: skip
    """Muon-update every matrix of `items` = [(param, grad (k, m, n), momentum, second)].

    Equivalent to normuon_update on each matrix of grad * gscale (a GPU scalar, default 1: the
    gradient clip), then param = param * decay + update * neg_lr.
    One launch runs every matrix of one tile shape. Each launch runs on its own side stream, so
    the launches overlap. The call appends the side streams to `joins`; the caller makes the
    current stream wait on them.
    """
    by_tile = {}
    for it in items:
        by_tile.setdefault(_route(*it[1].shape[-2:]), []).append(it)
    main = torch.cuda.current_stream()
    if gscale is None:
        gscale = torch.ones((), device=decay.device)
    side = []
    # The launch with the most Newton-Schulz work first: it takes the SMs first.
    work = {
        t: sum(it[1].numel() * min(it[1].shape[-2:]) for it in group)
        for t, group in by_tile.items()
    }
    for (tm, tn, batched), group in sorted(by_tile.items(), key=lambda kv: -work[kv[0]]):
        # The shapes too: a freed tensor's address can come back with another shape.
        key = tuple(v for it in group for t in it for v in (t.data_ptr(), t.shape))
        if key not in _tables:
            _tables[key] = _table(group, group[0][0].device)
        stream = _stream(len(side) + len(joins))
        stream.wait_stream(main)
        side.append(stream)
        with torch.cuda.stream(stream):
            if batched:
                count = sum(it[1].shape[0] for it in group)
                split_programs = count * _split_programs(tm)
                cublas = tm >= BMM_MIN or split_programs > SPLIT_MAX_PROGRAMS
                path = _batched_muon if cublas else _split_muon_call
                path(group, betas, decay, neg_lr, gscale, key)
                continue
            ptrs, dims = _tables[key]
            _muon_kernel[(dims.numel() // 2,)](
                ptrs, dims, decay, neg_lr, gscale, B1=betas[0], B2=betas[1], TM=tm, TN=tn,
                num_warps=8 if tm * tn > 4096 else 4,
            )  # fmt: skip
    joins += side


@triton.jit
def _clip_kernel(tab_ptr, part_ptr, cnt_ptr, out_ptr, max_norm, BLOCK: tl.constexpr):
    """Sum of squares of one chunk (pointer, length) of the table into part[program_id]. The last
    program adds the parts in program order and writes min(1, max_norm / (|g| + 1e-6)) to out.
    """
    i = tl.program_id(0)
    ptr = tl.load(tab_ptr + 2 * i).to(tl.pointer_type(tl.float32))
    n = tl.load(tab_ptr + 2 * i + 1).to(tl.int32)
    k = tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK,), tl.float32)
    for o in range(0, n, BLOCK):
        x = tl.load(ptr + o + k, mask=o + k < n, other=0.0)
        acc += x * x
    tl.store(part_ptr + i, tl.sum(acc, 0))
    tl.debug_barrier()
    if tl.atomic_add(cnt_ptr, 1, sem="acq_rel") == tl.num_programs(0) - 1:
        tot = tl.zeros((BLOCK,), tl.float32)
        for o in range(0, tl.num_programs(0), BLOCK):
            tot += tl.load(
                part_ptr + o + k, mask=o + k < tl.num_programs(0), other=0.0, cache_modifier=".cg"
            )
        norm = tl.sqrt(tl.sum(tot, 0))
        tl.store(out_ptr, tl.minimum(max_norm / (norm + 1e-6), 1.0))
        tl.atomic_xchg(cnt_ptr, 0)


# Elements per chunk of the clip kernel.
CLIP_CHUNK = 1 << 13
_clip_tables = {}


def clip_scale(grads, max_norm: float) -> torch.Tensor:
    """Return min(1, max_norm / (|g| + 1e-6)) of the fp32 CUDA tensors `grads` as a GPU scalar
    (the factor of clip_grad_norm_), from one kernel launch.
    """
    key = tuple((g.data_ptr(), g.numel()) for g in grads)
    if key not in _clip_tables:
        tab = []
        for g in grads:
            for o in range(0, g.numel(), CLIP_CHUNK):
                tab += [g.data_ptr() + 4 * o, min(CLIP_CHUNK, g.numel() - o)]
        dev = grads[0].device
        _clip_tables[key] = (
            torch.tensor(tab, dtype=torch.int64).to(dev),
            torch.empty(len(tab) // 2, device=dev),
            torch.zeros((), dtype=torch.int32, device=dev),
            torch.empty((), device=dev),
        )
    tab, part, cnt, out = _clip_tables[key]
    _clip_kernel[(part.numel(),)](tab, part, cnt, out, max_norm, BLOCK=1024, num_warps=4)
    return out
