"""Output codes and backward sums of the post-norm stage of `fused` for any channel count C.

`_flat_quant` treats the values as one flat array, so its blocks have no padded lanes at any
C; `quant` runs it when C is not a power of two. `_sums` and `_quant` split the C channels of a
row into C // CB chunks of CB channels, CB the largest power of two that divides C (at most
128). A program handles one chunk of a tile of rows. When CB < 64 (C = 40, 48, 72), the
kernels pad to next_power_of_2(C) lanes in one chunk.

The output codes are bit-identical at every C, and the sums differ only in the fp32 summation
order.
"""

import torch
import triton
import triton.language as tl
from torch.library import wrap_triton
from triton.language.extra import libdevice

from cascade.model.kernels.runtime import num_sms

# Values per block of `_flat_quant`, rows per tile of `_quant`, and their warps.
FLAT_BLOCK = 1024
QUANT_ROWS = 64
QUANT_WARPS = 4
# fp32 values per accumulator tile of `_sums` (three tiles), its warps, and programs per SM.
SUMS_TILE = 2048
SUMS_WARPS = 4
PROGRAMS_PER_SM = 4


def chunk(c: int) -> tuple[int, int]:
    """(CB, lanes): the channels per chunk and the channel lanes of a chunk tile.

    lanes = CB unless C is padded to next_power_of_2(C) lanes in one chunk.
    """
    cb = min(c & -c, 128)
    if cb >= 64:
        return cb, cb
    return c, triton.next_power_of_2(c)


@triton.jit
def _round_clamp(v, lo: tl.constexpr):
    """(round(v), round(v) clamped to [lo, 127])."""
    r = libdevice.nearbyint(v)
    return r, tl.minimum(tl.maximum(r, lo), 127.0)


@triton.jit
def _flat_quant(
    m_ptr, codes_ptr, qvec_ptr, scal_ptr, out_ptr, y_ptr, N,
    C: tl.constexpr, BLOCK: tl.constexpr, WRITE_Y: tl.constexpr,
):  # fmt: skip
    """out = clamp(round(y * k + h), -128, 127) of the N = M * C values; y_ptr receives
    out * s_out when WRITE_Y. The value at flat index i has channel i % C.
    """
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = i < N
    ch = (i % C).to(tl.int32)
    k, h = tl.load(qvec_ptr + ch), tl.load(qvec_ptr + C + ch)
    s_skip, s_out = tl.load(scal_ptr + 2), tl.load(scal_ptr + 3)
    y = tl.load(m_ptr + i, mask=mask, other=0.0).to(tl.float32)
    y = tl.fma(tl.load(codes_ptr + i, mask=mask, other=0).to(tl.float32), s_skip, y)
    out = _round_clamp(y * k + h, -128.0)[1]
    if WRITE_Y:
        tl.store(y_ptr + i, out * s_out, mask=mask)
    tl.store(out_ptr + i, out.to(tl.int8), mask=mask)


@triton.jit
def _quant(
    m_ptr, codes_ptr, qvec_ptr, scal_ptr, out_ptr, y_ptr, M,
    C: tl.constexpr, CB: tl.constexpr, CL: tl.constexpr, BM: tl.constexpr, WRITE_Y: tl.constexpr,
):  # fmt: skip
    """out = clamp(round(y * k + h), -128, 127) of the channels [CB * j, CB * j + CB), j = program_id(1).

    y = codes * s_skip + m; qvec = (k, h). With WRITE_Y, y_ptr receives out * s_out. A tile has
    CL lanes; lanes at CB and above are masked.
    """
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    c = tl.arange(0, CL) if CB == C else tl.program_id(1) * CB + tl.arange(0, CL)
    cm = tl.arange(0, CL) < CB
    rmask = (rows < M)[:, None] & cm[None, :]
    ofs = rows.to(tl.int64)[:, None] * C + c[None, :]
    k, h = tl.load(qvec_ptr + c, mask=cm), tl.load(qvec_ptr + C + c, mask=cm)
    s_skip, s_out = tl.load(scal_ptr + 2), tl.load(scal_ptr + 3)
    y = tl.load(m_ptr + ofs, mask=rmask, other=0.0).to(tl.float32)
    y = tl.fma(tl.load(codes_ptr + ofs, mask=rmask, other=0).to(tl.float32), s_skip, y)
    out = _round_clamp(y * k[None, :] + h[None, :], -128.0)[1]
    if WRITE_Y:
        tl.store(y_ptr + ofs, out * s_out, mask=rmask)
    tl.store(out_ptr + ofs, out.to(tl.int8), mask=rmask)


@triton.jit
def _sums(
    g_ptr, m_ptr, codes_ptr, qvec_ptr, scal_ptr, part_ptr, M,
    C: tl.constexpr, CB: tl.constexpr, CL: tl.constexpr, BM: tl.constexpr,
):  # fmt: skip
    """The post-norm sums of `glue.post_norm_params` over the channels [CB * j, CB * j + CB),
    j = program_id(1).

    Program (i, j) walks the row tiles i, i + P, ... (P = num_programs(0)) and writes
    part[i] = (sum g_z * y, sum g_z, sum g * out - g_z * v) of its channels.
    """
    c = tl.arange(0, CL) if CB == C else tl.program_id(1) * CB + tl.arange(0, CL)
    cm = tl.arange(0, CL) < CB
    k, h = tl.load(qvec_ptr + c, mask=cm), tl.load(qvec_ptr + C + c, mask=cm)
    s_skip = tl.load(scal_ptr + 2)
    g_gain = tl.zeros((BM, CL), tl.float32)
    g_shift = tl.zeros((BM, CL), tl.float32)
    g_sout = tl.zeros((BM, CL), tl.float32)
    for tile in range(tl.program_id(0), tl.cdiv(M, BM), tl.num_programs(0)):
        rows = tile * BM + tl.arange(0, BM)
        rmask = (rows < M)[:, None] & cm[None, :]
        ofs = rows.to(tl.int64)[:, None] * C + c[None, :]
        g = tl.load(g_ptr + ofs, mask=rmask, other=0.0)
        y = tl.load(m_ptr + ofs, mask=rmask, other=0.0).to(tl.float32)
        y = tl.fma(tl.load(codes_ptr + ofs, mask=rmask, other=0).to(tl.float32), s_skip, y)
        v = y * k[None, :] + h[None, :]
        r, out = _round_clamp(v, -128.0)
        g_z = tl.where((r >= -128.0) & (r <= 127.0), g, 0.0)
        g_gain += g_z * y
        g_shift += g_z
        g_sout += g * out - g_z * v
    pp = part_ptr + tl.program_id(0) * 3 * C
    tl.store(pp + c, tl.sum(g_gain, 0), mask=cm)
    tl.store(pp + C + c, tl.sum(g_shift, 0), mask=cm)
    tl.store(pp + 2 * C + c, tl.sum(g_sout, 0), mask=cm)


def quant(m, skip_codes, qvec, scal, write_y: bool):
    """(y, out) of the post-norm stage for m (B, T, S, C) bf16. out holds the INT8 codes of every
    site. With write_y, y (fp32) holds out * s_out; otherwise y stays unwritten.

    It launches through `wrap_triton`, so a `triton_op` body (as in `fused`) can call it.
    """
    c = m.shape[-1]
    n = m.numel() // c
    y = torch.empty(m.shape, device=m.device, dtype=torch.float32)
    out = torch.empty(m.shape, device=m.device, dtype=torch.int8)
    if c & (c - 1):
        wrap_triton(_flat_quant)[(triton.cdiv(m.numel(), FLAT_BLOCK),)](
            m, skip_codes, qvec, scal, out, y, m.numel(),
            C=c, BLOCK=FLAT_BLOCK, WRITE_Y=write_y, num_warps=QUANT_WARPS,
        )  # fmt: skip
        return y, out
    cb, cl = chunk(c)
    wrap_triton(_quant)[(triton.cdiv(n, QUANT_ROWS), c // cb)](
        m, skip_codes, qvec, scal, out, y, n,
        C=c, CB=cb, CL=cl, BM=QUANT_ROWS, WRITE_Y=write_y, num_warps=QUANT_WARPS,
    )  # fmt: skip
    return y, out


def sums(gy, m, skip_codes, qvec, scal):
    """The partial sums part (P, 3, C) of the post-norm backward (`glue.post_norm_params`).

    gy is the gradient of y.
    It launches through `wrap_triton`, so a `triton_op` body (as in `fused`) can call it.
    """
    c = m.shape[-1]
    ng = gy.numel() // c
    cb, cl = chunk(c)
    nchunk = c // cb
    bm = SUMS_TILE // cl
    sms = num_sms(m.device)
    nprog = max(1, min(triton.cdiv(ng, bm), PROGRAMS_PER_SM * sms // nchunk))
    part = torch.empty((nprog, 3, c), device=m.device, dtype=torch.float32)
    wrap_triton(_sums)[(nprog, nchunk)](
        gy, m, skip_codes, qvec, scal, part, ng,
        C=c, CB=cb, CL=cl, BM=bm, num_warps=SUMS_WARPS,
    )  # fmt: skip
    return part
