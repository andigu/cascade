"""CUDA kernels of the integer color decoder, equal to `integer.QuantizedDecoder` (color) bit
for bit.

`color_step` runs one step on a neighbor-table stencil in one launch: the
depthwise, its requant, the Monarch expand, its leaky requant, the Monarch
contract, and then either the post-norm residual stage (a trunk step) or the
contract requant and the pool (POOL, the head). The kernel follows
`surface.surface_step`.

A block owns one shot and a span of output frames. It works in passes of F
output frames. A pass reads F + KT - 1 input frames from a ring of slots in
shared memory. With PREF 1, the ring has 2F + KT - 1 slots, and cp.async loads
the next pass's F frames meanwhile. With PREF 0, the ring has F + KT - 1
slots, and the frames load after the epilogue. With PREF 2, the ring
has 2F + KT - 2 slots: the next pass's frames load during the epilogue, into
the slots of frames that only the depthwise read. A step that does not fit one
block with PREF 1 takes PREF 2 and then a smaller F. A slot holds the S_IN
input sites of one frame and one zero site. Each output row has a table of
the staged offsets of its taps (`tap`); a missing neighbor and a padding tap
read the zero site, so every tap reads a valid address. A fixed swap search
places the sites in the slot (`slot_positions`) so that the gathers of a
half-warp hit distinct banks where it can (8-byte gathers). The trunk output
rows form tiles of 16 rows. The head rows of both sublattices share tiles
(MIX). Activations between launches keep the output row order: (B, T, rows, C). Padding rows hold values that no later stage reads.

- Trunk steps: the rows are the N tiles, in order. The last trunk step
  computes only the tiles that the head reads (`head_tiles`), in order, and
  the head reads them as its input sites.
- The head: the rows are the logical's data qubits of sublattice 0, then
  those of sublattice 1. Each pass sums the INT8 head outputs of every row
  into int32 pool sums in shared memory, then writes them: (B, T - 1, C).

The channel count pads to a multiple of 16 (C = 72 runs as 80). Every padding
channel has zero weights, a zero bias, and zero residual constants, so its
codes stay 0 and it adds nothing to the real channels. The pool sums keep only
the real channels.

All products run on the INT8 tensor cores (mma.m16n8k32, and m16n8k16 for a
remainder of 16 in k), and every integer sum is exact in int32:

- Depthwise: warp g keeps the block-diagonal kernels of channel group g (8
  channels) in registers, one set of B fragments per type and time tap. The
  spatial taps pad to a multiple of 4; lane quad position q reads tap 4s + q
  of k-step s. Two 8-byte loads fill its A words in fragment order, so the
  mma needs no register moves. A mixed tile runs both kernels and keeps each
  row's own. A warp runs JT tiles at a time (`StepKernel`).
- Expand, leaky requant, contract: `monarch`,
  with the codes kept in registers between the maps. With FACT (`_factored`:
  NB blocks of 16, NB a multiple of 4: C = 128), each map runs as its two
  block-diagonal factors instead (`monarch_f`). A first factor sum (a mid) fits int16,
  and the tile's z rows hold the mids of one half of the blocks at their
  places in the Monarch shuffle (`mid_store`). The second factor multiplies
  the high bytes (s8) and the low bytes (u8) of 16 contiguous mids in two
  m16n8k16 products, and sums them as hi 2**8 + lo, exact in int32.
- Every power-of-two requant is a rounding shift: (acc + 2**(n-1)) >> n. The
  residual stage forms t = x 2**j + acc 2**a in int32 and p = t * M + C in
  int64. Its shift k is at least 26, so p >> 26 fits int32, and the stage
  shifts that by k - 26: floors compose, so the result equals p >> k. A channel
  with k < 26 takes M 2**u, the offset 2**u, and the shift k + u, u = 26 - k
  (`_residual_lift`): the result stays p >> k.
- The residual constants of a channel pair form one 48-byte record per lane
  quad position (`_residual_records`): three loads per n-tile, on distinct
  banks. FACT: the constants of 4 channels form one 96-byte record
  (`_residual_records4`).
- The epilogue packs its output codes into the item's z rows, which are free
  once the expand holds its A fragments, and then stores the 16 rows with
  coalesced 16-byte stores. FACT: the z rows hold the mids, so each lane
  stores its 4-byte output words directly.

The tail is `surface.TailKernel`.
"""

import functools

import numpy as np
import torch

from cascade.model.kernels import runtime
from cascade.model.kernels.integer.surface import (
    INT8_MAX,
    MONARCH,
    RESIDUAL_SHIFT_MIN,
    TILE,
    TailKernel,
    _contract_orders,
    _depthwise_slot,
    _requant,
    _site_stride,
    _stride16,
    fragments,
)
from cascade.model.kernels.runtime import num_sms, smem_limit

_SRC = (
    r"""
#define NG (C / 8)
#define NR NG
// The depthwise of a warp runs JT tiles at a time.
#ifndef JT
#define JT 1
#endif
#define NT (32 * NW)
// MIX: the rows of both types share NTT tiles, sorted by type; rows below N0 have type 0. The
// depthwise runs both kernels on each tile and keeps each row's own.
#ifndef MIX
#define MIX 0
#endif
// FACT: the Monarch maps run as their two block-diagonal factors (`monarch_f`), NB blocks; EB is the
// expand's block of outputs. Without FACT, as one dense product each (`monarch`).
#ifndef FACT
#define FACT 0
#endif
#define TILES (MIX ? NTT : NTY * NTT)
#define ROWS_OUT (16 * TILES)
#define KS (NTAP / 4)
// PREF 1: the ring holds F more slots, and the next pass's frames load during this pass. PREF 2:
// the ring holds F - 1 more slots, and the next pass's frames load during the epilogue, into the
// slots of frames that only the depthwise read. PREF 0: they load after the epilogue, and another
// block on the SM hides the wait.
#ifndef PREF
#define PREF 1
#endif
#define NS (PREF == 1 ? 2 * F + KT - 1 : PREF == 2 ? 2 * F + KT - 2 : F + KT - 1)
#define NIN (F + KT - 1)
// Staged sites of a slot: the input sites, then the zero site.
#define P (S_IN + 1)
// Words of the C / 4 contiguous output channels of a lane's row.
#define CW (C / 16)
#define ITEMS (F * TILES)

"""
    + runtime.INT_HDR
    + r"""
// With R % 4 == 0 the fragments are (n-tiles, R/4, 32, 4) (`_b_layout`): one 16-byte load per 4 words.
template <int R>
__device__ __forceinline__ void load_b(unsigned (&b)[R], const unsigned* w, int nt, int lane) {
    if (R % 4 == 0) {
        #pragma unroll
        for (int v = 0; v < R / 4; v++) {
            const uint4 q = ((const uint4*)w)[(nt * (R / 4) + v) * 32 + lane];
            b[4 * v] = q.x; b[4 * v + 1] = q.y; b[4 * v + 2] = q.z; b[4 * v + 3] = q.w;
        }
    } else {
        #pragma unroll
        for (int r = 0; r < R; r++) b[r] = w[(nt * R + r) * 32 + lane];
    }
}

"""
    + MONARCH
    + r"""
#if FACT
// Byte offset of mid buffer row g (and g + 8) in `mid_store`: MROW packs 2 bits per row, in units of 8
// bytes (`_MID_ROWS`), so that the stores of a half-warp meet distinct banks.
#define MO(g) (8 * ((MROW >> (2 * ((g) & 7))) & 3))
// The u8 x s8 product of an m16n8k16 tile: the low bytes of the mid values are unsigned.
__device__ __forceinline__ void mma16u(int (&d)[4], unsigned a0, unsigned a1, unsigned b0) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a0), "r"(a1), "r"(b0));
}

// The first factor of one half (n-tile t of every block: mids j = 8 t .. 8 t + 7) into the mid buffer
// z: (16 rows, 8 NB int16), row stride ZS. Mid j of block b goes to position NB (j - 8 t) + b, its
// place in the Monarch shuffle, so the second factor's blocks t NB/2 .. read 16 contiguous mids each.
// Column 2 tig + v of every block is the NB contiguous positions NB (2 tig + v) ..: a lane stores
// them as int16 pairs, 8 bytes at a time. a(b, d) accumulates block b of the first factor.
template <class A_>
__device__ __forceinline__ void mid_store(unsigned char* z, int gid, int tig, A_ a) {
    unsigned char* r = z + gid * ZS + MO(gid) + 4 * NB * tig;
    #pragma unroll
    for (int b = 0; b < NB; b += 4) {
        int d[4][4];
        #pragma unroll
        for (int u = 0; u < 4; u++) {
            d[u][0] = d[u][1] = d[u][2] = d[u][3] = 0;
            a(b + u, d[u]);
        }
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            // i: row gid (i < 2) or gid + 8, column parity v = i % 2.
            unsigned char* p = r + (i / 2) * 8 * ZS + (i % 2) * 2 * NB;
            *(uint2*)(p + 2 * b) = make_uint2(__byte_perm(d[0][i], d[1][i], 0x5410), __byte_perm(d[2][i], d[3][i], 0x5410));
        }
    }
}

// The A words of the 16 mids at positions k .. k + 15 of the half's buffer: lo (unsigned low bytes) and
// hi (the high bytes, mid >> 8) of rows gid and gid + 8; slot 4 tig + i holds position k + 4 tig + i.
__device__ __forceinline__ void mid_load(const unsigned char* z, int k, int gid, int tig, unsigned (&lo)[2], unsigned (&hi)[2]) {
    const unsigned char* p = z + gid * ZS + MO(gid) + 2 * (k + 4 * tig);
    const uint2 x0 = ld64(p), x1 = ld64(p + 8 * ZS);
    lo[0] = __byte_perm(x0.x, x0.y, 0x6420);
    hi[0] = __byte_perm(x0.x, x0.y, 0x7531);
    lo[1] = __byte_perm(x1.x, x1.y, 0x6420);
    hi[1] = __byte_perm(x1.x, x1.y, 0x7531);
}

// One n-tile of the second factor plus c0 (columns 2 tig) and c1 (2 tig + 1): (hi B) 2**8 + lo B + c,
// exact in int32.
__device__ __forceinline__ void mid_mma(int (&d)[4], const unsigned (&lo)[2], const unsigned (&hi)[2], unsigned b,
                                        int c0 = 0, int c1 = 0) {
    int h[4] = {0, 0, 0, 0}, l[4] = {c0, c1, c0, c1};
    mma16(h, hi[0], hi[1], b);
    mma16u(l, lo[0], lo[1], b);
    #pragma unroll
    for (int i = 0; i < 4; i++) d[i] = h[i] * 256 + l[i];
}

// Expand, leaky requant, and contract of one 16-row tile of z as two block-diagonal factors each
// (`_factored`). The tile's z rows hold the mid values once the expand holds its A fragments.
// The factors: xw1 (NB, 2, 32) and xw2 (NB, EB/8, 32) of the expand, cw1 (NB, 2, 2, 32) and
// cw2 (NB, 2, 32) of the contract. emit(b2, d) receives the contract sums of block b2: d[u][i] for
// channels 16 b2 + 4 tig + 2 u + (i & 1), rows gid (i < 2) and gid + 8.
// The mid buffer is the warp's own, so __syncwarp orders it.
template <class F_>
__device__ __forceinline__ void monarch_f(unsigned char* z, const unsigned* xw1, const unsigned* xw2, const int* eq,
                                          const unsigned* cw1, const unsigned* cw2, int gid, int tig, int lane,
                                          F_ emit) {
    static_assert(NB % 4 == 0, "FACT runs whole quads of 4 blocks");
    // za: the A words of each quad (64 channels), ZA(b, i) word i of block b. ea: 4 words per block.
    unsigned za[NB / 4][8];
    #pragma unroll
    for (int q = 0; q < NB / 4; q++) load_a<64, ZS>(za[q], z + 64 * q, gid, tig);
#define ZA(b, i) za[(b) / 4][2 * ((b) % 4) + (i)]
    unsigned ea[4 * NB];
    __syncwarp();
    #pragma unroll
    for (int t = 0; t < 2; t++) {
        mid_store(z, gid, tig, [&](int b, int (&d)[4]) {
            mma16(d, ZA(b, 0), ZA(b, 1), xw1[(2 * b + t) * 32 + lane]);
        });
        __syncwarp();
        // The second factor blocks that meet half t: positions 8 NB t .. of the shuffle.
        #pragma unroll
        for (int bl = 0; bl < NB / 2; bl++) {
            const int b2 = t * NB / 2 + bl;
            unsigned lo[2], hi[2];
            mid_load(z, 16 * b2 - 8 * NB * t, gid, tig, lo, hi);
            #pragma unroll
            for (int k = 0; k < EB / 16; k++) {
                const int np = b2 * (EB / 16) + k;
                // eq: the E offsets, then the E shifts.
                const int2 p0 = *(const int2*)(eq + 16 * np + 2 * tig);
                const int2 p1 = *(const int2*)(eq + 16 * np + 8 + 2 * tig);
                const int2 n0 = *(const int2*)(eq + E + 16 * np + 2 * tig);
                const int2 n1 = *(const int2*)(eq + E + 16 * np + 8 + 2 * tig);
                int d0[4], d1[4];
                mid_mma(d0, lo, hi, xw2[(2 * np) * 32 + lane], p0.x, p0.y);
                mid_mma(d1, lo, hi, xw2[(2 * np + 1) * 32 + lane], p1.x, p1.y);
                // Words 4 b2 + 2 k, + 1 hold the outputs of block b2.
                const int w = 4 * b2 + 2 * k;
                const int s0 = n0.x, s1 = n0.y, s2 = n1.x, s3 = n1.y;
                ea[w] = packsat(leaky(d0[1] >> s1), leaky(d0[0] >> s0), packsat(leaky(d1[1] >> s3), leaky(d1[0] >> s2), 0u));
                ea[w + 1] = packsat(leaky(d0[3] >> s1), leaky(d0[2] >> s0), packsat(leaky(d1[3] >> s3), leaky(d1[2] >> s2), 0u));
            }
        }
        __syncwarp();
    }
    #pragma unroll
    for (int t = 0; t < 2; t++) {
        mid_store(z, gid, tig, [&](int b, int (&d)[4]) {
            const unsigned* w = cw1 + ((2 * b + t) * 2) * 32 + lane;
            mma32(d, ea[4 * b], ea[4 * b + 1], ea[4 * b + 2], ea[4 * b + 3], w[0], w[32]);
        });
        __syncwarp();
        #pragma unroll
        for (int bl = 0; bl < NB / 2; bl++) {
            const int b2 = t * NB / 2 + bl;
            unsigned lo[2], hi[2];
            mid_load(z, 16 * b2 - 8 * NB * t, gid, tig, lo, hi);
            int d[2][4];
            mid_mma(d[0], lo, hi, cw2[(2 * b2) * 32 + lane]);
            mid_mma(d[1], lo, hi, cw2[(2 * b2 + 1) * 32 + lane]);
            emit(b2, d);
        }
        __syncwarp();
    }
#undef ZA
}
#endif

// Post-norm residual stage of one channel (pre-adder form), before the clamp: t = x 2**j + acc 2**a < 2**26.
// |t * M + off| < 2**57, so p >> 26 fits 32 bits, and p >> k = (p >> 26) >> (k - 26) (floors compose).
// sj = 2**j, sa = 2**a (MAIN only; without MAIN every a = 0), k2 = k - 26.
__device__ __forceinline__ int post(int x, int acc, int m, int sj, int sa, int k2, long long off) {
    const int t = MAIN ? x * sj + acc * sa : x * sj + acc;
    const long long p = (long long)t * m + off;
    return (int)__funnelshift_r((unsigned)p, (unsigned)(p >> 32), 26) >> k2;
}


extern "C" __global__ void __launch_bounds__(NT, MINB) color_step(
    const signed char* __restrict__ x,  // (B, T_in, RIN, C), or codes (B, T_in, S_IN) with EMBED
    void* __restrict__ out,             // (B, T_out, ROWS_OUT, C) int8, or pool sums (B, T_out, C) int32 with POOL
    const unsigned* __restrict__ emb,   // embedding (NE, C) int8; EMBED only
    const int* __restrict__ tap,        // (ROWS_OUT, NTAP) staged offset of each tap's site
    const int* __restrict__ own,        // (ROWS_OUT,) staged offset of the row's own site (padding: -1)
    const int* __restrict__ pos,        // (S_IN + 1,) staged offset of each input site; the zero site last
    const unsigned* __restrict__ dwb,   // depthwise B fragments (NTY, NG, KT, 2 KS, 32)
    const int* __restrict__ dwq,        // (C,) depthwise requant
    const unsigned* __restrict__ we, const int* __restrict__ eq,  // expand fragments (E/8, RC, 32), requant (E,)
    const unsigned* __restrict__ wc,    // contract fragments (C/8, RE, 32)
    const int* __restrict__ res,        // (4, C) M, 2**j, k - 26, 2**a; RES only
    const int* __restrict__ cq,         // (C,) contract requant; POOL only
    int T_in, int T_out, int TCH)
{
    extern __shared__ __align__(16) unsigned char smem[];
    unsigned char* s_x = smem + OFF_X;            // NS slots of P sites, stride XS
    unsigned char* s_z = smem + OFF_Z;            // F frames of ROWS_OUT rows, stride ZS
    unsigned* s_we = (unsigned*)(smem + OFF_WE);
    unsigned* s_wc = (unsigned*)(smem + OFF_WC);
    int* s_eq = (int*)(smem + OFF_EQ);
    int* s_res = (int*)(smem + OFF_RES);          // M, 2**j, k - 26, 2**a of each channel
    int* s_pos = (int*)(smem + OFF_POS);
    int* s_cq = (int*)(smem + OFF_CQ);
    int* s_tap = (int*)(smem + OFF_TAP);
    int* s_own = (int*)(smem + OFF_OWN);
    unsigned* s_emb = (unsigned*)(smem + OFF_EMB);
    int* s_pool = (int*)(smem + OFF_POOL);        // POOL: F frames of C sums

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, gid = lane >> 2, tig = lane & 3;
    for (int i = tid; i < NS * P * XS / 4; i += NT) ((unsigned*)s_x)[i] = 0u;
    copy_words(s_we, we, WE_WORDS);
    copy_words(s_wc, wc, WC_WORDS);
    copy_words((unsigned*)s_eq, (const unsigned*)eq, FACT ? 2 * E : E);
    copy_words((unsigned*)s_pos, (const unsigned*)pos, P);
    if (RES) {
        copy_words((unsigned*)s_res, (const unsigned*)res, 6 * C);
    }
    if (POOL) {
        copy_words((unsigned*)s_cq, (const unsigned*)cq, C);
        for (int i = tid; i < F * C; i += NT) s_pool[i] = 0;
    }
    copy_words((unsigned*)s_tap, (const unsigned*)tap, ROWS_OUT * NTAP);
    copy_words((unsigned*)s_own, (const unsigned*)own, ROWS_OUT);
    if (EMBED) copy_words(s_emb, emb, NE * C / 4);

    const int b = blockIdx.y, t0 = blockIdx.x * TCH;
    const int t1 = min(t0 + TCH, T_out);
    // The last input frame that the block's output frames read.
    const int t_last = min(T_in - 1, t1 - 1 + KT - 1 - PAD);

    // The depthwise role of this warp: channels 8 gi .. 8 gi + 7 of the tiles of every type.
    const bool dw_role = warp < NR;
    const int gi = dw_role ? warp : 0;
    unsigned bw[NTY][KT][2 * KS];
    #pragma unroll
    for (int ty = 0; ty < NTY; ty++)
        #pragma unroll
        for (int kt = 0; kt < KT; kt++)
            #pragma unroll
            for (int r = 0; r < 2 * KS; r++)
                bw[ty][kt][r] = dw_role ? dwb[(((ty * NG + gi) * KT + kt) * 2 * KS + r) * 32 + lane] : 0u;
    const int c_lo = 8 * gi + 2 * tig;
    const int dqo0 = dwq[c_lo] >> 8, dqs0 = dwq[c_lo] & 0xff, dqo1 = dwq[c_lo + 1] >> 8, dqs1 = dwq[c_lo + 1] & 0xff;

    // The ring slot of input frame t.
    auto slot = [&](int t) { return s_x + ((t - t0 + PAD) % NS) * P * XS; };
#if EMBED
#define NPF ((S_IN * (C / 4) + NT - 1) / NT)
    int pf[F][NPF];
    auto stage_load = [&](int i, int t) {
        const bool ok = t >= 0 && t <= t_last;
        #pragma unroll
        for (int k = 0; k < NPF; k++) {
            const int v = tid + k * NT;
            pf[i][k] = (ok && v < S_IN * (C / 4)) ? (int)x[((size_t)b * T_in + t) * S_IN + v / (C / 4)] : -1;
        }
    };
    auto stage_store = [&](int i, int t) {
        unsigned char* s = slot(t);
        #pragma unroll
        for (int k = 0; k < NPF; k++) {
            const int v = tid + k * NT;
            if (pf[i][k] >= 0) {
                const int site = v / (C / 4), w4 = v % (C / 4);
                *(unsigned*)(s + s_pos[site] + 4 * w4) = s_emb[pf[i][k] * (C / 4) + w4];
            }
        }
    };
#else
#define NV (S_IN * (C / 16))
    auto stage_async = [&](int t) {
        if (t < 0 || t > t_last) return;
        unsigned char* s = slot(t);
        const uint2* g = (const uint2*)(x + ((size_t)b * T_in + t) * RIN * C);
        for (int v = tid; v < NV; v += NT) {
            unsigned char* p = s + s_pos[v / (C / 16)] + 16 * (v % (C / 16));
            cp8(p, g + 2 * v);
            cp8(p + 8, g + 2 * v + 1);
        }
    };
#endif

    __syncthreads();
#if EMBED
    for (int i = 0; i < NIN; i++) {
        stage_load(0, t0 - PAD + i);
        stage_store(0, t0 - PAD + i);
    }
#else
    for (int i = 0; i < NIN; i++) stage_async(t0 - PAD + i);
    cp_commit();
#endif
    for (int f = t0; f < t1; f += F) {
#if !EMBED
        cp_wait();
#endif
        __syncthreads();
        // The next pass reads input frames f + F - PAD ..; frames f - PAD + NIN + i, i < F, are new.
#if PREF == 1
#if EMBED
        #pragma unroll
        for (int i = 0; i < F; i++) stage_load(i, f - PAD + NIN + i);
#else
        for (int i = 0; i < F; i++) stage_async(f - PAD + NIN + i);
        cp_commit();
#endif
#endif
        if (dw_role) {
            const unsigned char* sp[NIN];
            bool ok[NIN];
            #pragma unroll
            for (int i = 0; i < NIN; i++) {
                const int t = f - PAD + i;
                ok[i] = t >= 0 && t < T_in;
                sp[i] = slot(max(t, t0 - PAD));
            }
            // JT tiles at a time.
            #pragma unroll
            for (int ty = 0; ty < (MIX ? 1 : NTY); ty++)
            #pragma unroll 1
            for (int j0 = 0; j0 < NTT; j0 += JT) {
                // Lane quad position tig reads tap 4 s + tig of k-step s, channels 8 gi .. 8 gi + 7.
                // A tile past the last (j0 + u >= NTT) repeats the last and stores nothing.
                // MIX: acc holds type 0, acc1 type 1.
                int row[JT], o0[JT][KS], o1[JT][KS], acc[JT][F][4], acc1[JT][MIX ? F : 1][4];
                #pragma unroll
                for (int u = 0; u < JT; u++) {
                    row[u] = (ty * NTT + (JT == 1 ? j0 : min(j0 + u, NTT - 1))) * 16 + gid;
                    #pragma unroll
                    for (int s = 0; s < KS; s++) {
                        o0[u][s] = s_tap[row[u] * NTAP + 4 * s + tig] + 8 * gi;
                        o1[u][s] = s_tap[(row[u] + 8) * NTAP + 4 * s + tig] + 8 * gi;
                    }
                }
                #pragma unroll
                for (int u = 0; u < JT; u++)
                    #pragma unroll
                    for (int o = 0; o < F; o++) {
                        acc[u][o][0] = acc[u][o][2] = dqo0;
                        acc[u][o][1] = acc[u][o][3] = dqo1;
                        if (MIX) {
                            acc1[u][MIX ? o : 0][0] = acc1[u][MIX ? o : 0][2] = dqo0;
                            acc1[u][MIX ? o : 0][1] = acc1[u][MIX ? o : 0][3] = dqo1;
                        }
                    }
                #pragma unroll
                for (int i = 0; i < NIN; i++) {
                    #pragma unroll
                    for (int s = 0; s < KS; s++) {
                        #pragma unroll
                        for (int u = 0; u < JT; u++) {
                            // Two 8-byte loads fill the A words in fragment order. A frame outside the
                            // input reads as zero codes.
                            const uint2 p = ld64(sp[i] + o0[u][s]);
                            const uint2 q = ld64(sp[i] + o1[u][s]);
                            const unsigned a0 = ok[i] ? p.x : 0u, a1 = ok[i] ? q.x : 0u;
                            const unsigned a2 = ok[i] ? p.y : 0u, a3 = ok[i] ? q.y : 0u;
                            // Input frame f - PAD + i, time tap kt, adds to output frame f + o with kt = i - o.
                            #pragma unroll
                            for (int o = 0; o < F; o++) {
                                const int kt = i - o;
                                if (kt < 0 || kt >= KT) continue;
                                mma32(acc[u][o], a0, a1, a2, a3, bw[ty][kt][2 * s], bw[ty][kt][2 * s + 1]);
                                if (MIX) mma32(acc1[u][MIX ? o : 0], a0, a1, a2, a3, bw[NTY - 1][kt][2 * s], bw[NTY - 1][kt][2 * s + 1]);
                            }
                        }
                    }
                }
                #pragma unroll
                for (int u = 0; u < JT; u++) {
                    if (JT > 1 && j0 + u >= NTT) continue;
                    #pragma unroll
                    for (int o = 0; o < F; o++) {
                        int (&d)[4] = acc[u][o];
                        if (MIX) {
                            #pragma unroll
                            for (int h = 0; h < 2; h++) {
                                if (row[u] + 8 * h >= N0) {
                                    d[2 * h] = acc1[u][MIX ? o : 0][2 * h];
                                    d[2 * h + 1] = acc1[u][MIX ? o : 0][2 * h + 1];
                                }
                            }
                        }
                        unsigned char* zr = s_z + (o * ROWS_OUT + row[u]) * ZS + 8 * gi + 2 * tig;
                        *(unsigned short*)zr = (unsigned short)packsat(d[1] >> dqs1, d[0] >> dqs0, 0u);
                        *(unsigned short*)(zr + 8 * ZS) = (unsigned short)packsat(d[3] >> dqs1, d[2] >> dqs0, 0u);
                    }
                }
            }
        }
#if EMBED && PREF == 1
        #pragma unroll
        for (int i = 0; i < F; i++) stage_store(i, f - PAD + NIN + i);
#endif
        __syncthreads();
#if PREF == 2
        // The depthwise is done: frames f - PAD + NIN + i go to the slots of frames f - PAD - F + 1 + i,
        // which no epilogue reads (its skip codes are frames f ..).
#if EMBED
        for (int i = 0; i < F; i++) {
            stage_load(0, f - PAD + NIN + i);
            stage_store(0, f - PAD + NIN + i);
        }
#else
        for (int i = 0; i < F; i++) stage_async(f - PAD + NIN + i);
        cp_commit();
#endif
#endif
        // Epilogue: items (frame f + o, tile), MT per warp.
        for (int it = warp * MT; it < ITEMS; it += NW * MT) {
            const unsigned char* zp[MT];
            int fo[MT], tile[MT], o_[MT];
            // RES: the skip codes of rows gid and gid + 8, channels tig C/4 .. (sk), one word at a time
            // (sw), and the output words being packed (ob). The item's z rows are free once `monarch`
            // holds its A fragments: each output word goes there once its two n-tiles are done (four
            // words at a time when C/16 is a multiple of 4), and the warp then stores the tile's rows
            // to global memory in 16-byte pieces.
            const unsigned char* sk[MT][2];
            unsigned sw[MT][2], ob[MT][2][4];
            bool val[MT][2];                 // POOL: the rows that are data qubits
            #pragma unroll
            for (int m = 0; m < MT; m++) {
                const int i = min(it + m, ITEMS - 1);
                const int o = i / TILES;
                o_[m] = o;
                tile[m] = i % TILES;
                fo[m] = (it + m < ITEMS) ? f + o : t1;
                zp[m] = s_z + (o * ROWS_OUT + tile[m] * 16) * ZS;
                const int w0 = s_own[tile[m] * 16 + gid], w1 = s_own[tile[m] * 16 + gid + 8];
                val[m][0] = w0 >= 0 && fo[m] < t1;
                val[m][1] = w1 >= 0 && fo[m] < t1;
                if (RES) {
                    const unsigned char* sx = slot(min(f + o, t1 - 1)) + (FACT ? 0 : tig * (C / 4));
                    sk[m][0] = sx + (w0 >= 0 ? w0 : s_pos[S_IN]);
                    sk[m][1] = sx + (w1 >= 0 ? w1 : s_pos[S_IN]);
                }
            }
#if FACT
            // Block b2 of the contract: channels c .. c + 3 of rows gid, gid + 8, one output word per row.
            monarch_f((unsigned char*)zp[0], s_we, s_we + XW1_WORDS, s_eq, s_wc, s_wc + CW1_WORDS, gid, tig, lane,
                      [&](int b2, const int (&d)[2][4]) {
                const int c = 16 * b2 + 4 * tig;
                if (POOL) {
                    #pragma unroll
                    for (int i = 0; i < 4; i++) {
                        const int q = s_cq[c + i];
                        const int* du = d[i / 2];
                        int s = (val[0][0] ? clamp8(rshift(du[i % 2], q)) : 0) + (val[0][1] ? clamp8(rshift(du[2 + i % 2], q)) : 0);
                        #pragma unroll
                        for (int k = 4; k < 32; k <<= 1) s += __shfl_xor_sync(0xffffffffu, s, k);
                        if (gid == 0 && fo[0] < t1) atomicAdd(s_pool + o_[0] * C + c + i, s);
                    }
                } else {
                    // The record of channels c .. c + 3 (`_residual_records4`): M; 2**j; the offsets; 2**a; k - 26 (bytes).
                    const int* rec = s_res + 24 * (4 * b2 + tig);
                    const int4 mm = *(const int4*)rec, sj = *(const int4*)(rec + 4);
                    const longlong2 of0 = *(const longlong2*)(rec + 8), of1 = *(const longlong2*)(rec + 12);
                    const int4 sa = *(const int4*)(rec + 16);
                    const int kk = rec[20];
                    #pragma unroll
                    for (int h = 0; h < 2; h++) {
                        const unsigned xs = ld32(sk[0][h] + c);
                        const int v0 = post((signed char)(xs & 0xff), d[0][2 * h], mm.x, sj.x, sa.x, kk & 0xff, of0.x);
                        const int v1 = post((signed char)((xs >> 8) & 0xff), d[0][2 * h + 1], mm.y, sj.y, sa.y, (kk >> 8) & 0xff, of0.y);
                        const int v2 = post((signed char)((xs >> 16) & 0xff), d[1][2 * h], mm.z, sj.z, sa.z, (kk >> 16) & 0xff, of1.x);
                        const int v3 = post((signed char)(xs >> 24), d[1][2 * h + 1], mm.w, sj.w, sa.w, (kk >> 24) & 0xff, of1.y);
                        if (fo[0] < t1)
                            *(unsigned*)((signed char*)out + (((size_t)b * T_out + fo[0]) * ROWS_OUT + tile[0] * 16 + gid + 8 * h) * C + c) =
                                packsat(v1, v0, packsat(v3, v2, 0u));
                    }
                }
            });
#else
            monarch<MT>(zp, s_we, s_eq, s_wc, gid, tig, lane, [&](int nt, int m, const int (&d)[4]) {
                // Columns 2 tig, 2 tig + 1 of n-tile nt are channels tig C/4 + 2 nt and the next.
                const int c = tig * (C / 4) + 2 * nt;
                if (POOL) {
                    const int q0 = s_cq[c], q1 = s_cq[c + 1];
                    int s0 = (val[m][0] ? clamp8(rshift(d[0], q0)) : 0) + (val[m][1] ? clamp8(rshift(d[2], q0)) : 0);
                    int s1 = (val[m][0] ? clamp8(rshift(d[1], q1)) : 0) + (val[m][1] ? clamp8(rshift(d[3], q1)) : 0);
                    #pragma unroll
                    for (int k = 4; k < 32; k <<= 1) {
                        s0 += __shfl_xor_sync(0xffffffffu, s0, k);
                        s1 += __shfl_xor_sync(0xffffffffu, s1, k);
                    }
                    if (gid == 0 && fo[m] < t1) {
                        atomicAdd(s_pool + o_[m] * C + c, s0);
                        atomicAdd(s_pool + o_[m] * C + c + 1, s1);
                    }
                } else {
                    const int w = (2 * nt) / 4, sh = 8 * ((2 * nt) % 4);
                    // The record of channels c, c + 1 (`_residual_records`): M, 2**j; the offsets; k - 26
                    // (bytes), 2**a.
                    const int* rec = s_res + 12 * (4 * nt + tig);
                    const int4 ra = *(const int4*)rec;
                    const longlong2 off = *(const longlong2*)(rec + 4);
                    const int4 rk = MAIN ? *(const int4*)(rec + 8) : make_int4(rec[8], 1, 1, 0);
                    const int2 mm = make_int2(ra.x, ra.y), sj = make_int2(ra.z, ra.w);
                    const int2 k2 = make_int2(rk.x & 0xff, rk.x >> 8), sa = make_int2(rk.y, rk.z);
                    #pragma unroll
                    for (int h = 0; h < 2; h++) {
                        if (sh == 0) {
                            sw[m][h] = ld32(sk[m][h] + 4 * w);
                        }
                        const unsigned xs = sw[m][h] >> sh;
                        const int x0 = (signed char)(xs & 0xff), x1 = (signed char)((xs >> 8) & 0xff);
                        unsigned& o = ob[m][h][w % 4];
                        if (sh == 0) o = 0u;
                        o |= packsat(post(x1, d[2 * h + 1], mm.y, sj.y, sa.y, k2.y, off.y),
                                     post(x0, d[2 * h], mm.x, sj.x, sa.x, k2.x, off.x), 0u) << sh;
                        unsigned char* zr = (unsigned char*)zp[m] + (gid + 8 * h) * ZS + tig * (C / 4);
                        if (sh != 0 && fo[m] < t1) {
                            if (CW % 4 == 0) {
                                if (w % 4 == 3)
                                    *(uint4*)(zr + 4 * (w - 3)) = make_uint4(ob[m][h][0], ob[m][h][1], ob[m][h][2], ob[m][h][3]);
                            } else {
                                *(unsigned*)(zr + 4 * w) = o;
                            }
                        }
                    }
                }
            });
            if (!POOL) {
                __syncwarp();
                #pragma unroll
                for (int m = 0; m < MT; m++) {
                    if (fo[m] >= t1) continue;
                    uint4* g = (uint4*)((signed char*)out + (((size_t)b * T_out + fo[m]) * ROWS_OUT + tile[m] * 16) * C);
                    for (int k = lane; k < C; k += 32) {
                        const int r = k / (C / 16), q = k % (C / 16);
                        g[k] = *(const uint4*)(zp[m] + r * ZS + 16 * q);
                    }
                }
            }
#endif
        }
        if (POOL) {
            __syncthreads();
            for (int i = tid; i < F * C; i += NT) {
                const int o = i / C;
                if (f + o < t1) ((int*)out)[((size_t)b * T_out + f + o) * C + i % C] = s_pool[i];
                s_pool[i] = 0;
            }
        }
#if PREF == 0
        // The epilogue has read its skip codes: the next pass's frames replace the oldest ones.
        __syncthreads();
#if EMBED
        for (int i = 0; i < F; i++) {
            stage_load(0, f - PAD + NIN + i);
            stage_store(0, f - PAD + NIN + i);
        }
#else
        for (int i = 0; i < F; i++) stage_async(f - PAD + NIN + i);
        cp_commit();
#endif
#endif
    }
#if !EMBED
    cp_wait();
#endif
}
"""
)

# Embedding rows of the color decoder: one per tile code 3 x + z.
EMBED_ROWS = 9


def _pad_to(n: int, m: int) -> int:
    return -(-n // m) * m


def _depthwise_fragments(dw_w: torch.Tensor) -> torch.Tensor:
    """(types, C/8 groups, kt, R, 32) B fragments of the block-diagonal depthwise kernels.

    dw_w is (C, type, kt, taps) with taps a multiple of 4. Group g, type t, and time tap i give
    the (8 taps, 8) matrix whose row k holds, at column j, the weight of channel 8 g + j for the
    (tap, j) of slot k (`surface._depthwise_slot`).
    """
    c, types, kt, taps = dw_w.shape
    assert taps % 4 == 0
    w = dw_w.cpu()
    out = []
    for t in range(types):
        for g in range(c // 8):
            for i in range(kt):
                m = torch.zeros((8 * taps, 8), dtype=torch.int64)
                for row in range(8 * taps):
                    tap, j = _depthwise_slot(row, taps)
                    m[row, j] = int(w[8 * g + j, t, i, tap])
                out.append(fragments(m)[0])
    r = out[0].shape[0]
    return torch.stack(out).view(types, c // 8, kt, r, 32).to(dw_w.device).contiguous()


def _residual_records(m, sj, k2, sa, off) -> torch.Tensor:
    """The residual constants as 12-word records, one per lane quad position and channel pair.

    Record 4 nt + q holds channels c = q C/4 + 2 nt and c + 1, the pair of contract n-tile nt
    that lane quad position q owns: M, M; 2**j, 2**j; the two int64 offsets; the two k - 26 as bytes
    0 and 1 of one word; 2**a, 2**a; 0. The four positions read distinct banks.
    """
    c = len(m)
    nt, q = np.divmod(np.arange(c // 2), 4)
    ch = torch.as_tensor(q * (c // 4) + 2 * nt)
    rec = torch.zeros((c // 2, 12), dtype=torch.int64)
    lo = lambda v: ((v & 0xFFFFFFFF) ^ 0x80000000) - 0x80000000
    for u in range(2):
        cu = (ch + u).to(m.device)
        rec[:, u] = m[cu].cpu()
        rec[:, 2 + u] = sj[cu].cpu()
        o = off[cu].cpu()
        rec[:, 4 + 2 * u] = lo(o)
        rec[:, 5 + 2 * u] = o >> 32
        rec[:, 9 + u] = sa[cu].cpu()
    rec[:, 8] = k2[ch.to(m.device)].cpu() | (k2[(ch + 1).to(m.device)].cpu() << 8)
    return rec.int().contiguous()


def _residual_records4(m, sj, k2, sa, off) -> torch.Tensor:
    """The residual constants as 24-word records, one per contract block b2 and lane quad position q.

    Record 4 b2 + q holds channels c = 16 b2 + 4 q .. c + 3 (`monarch_f`): M (4 words); 2**j (4);
    the int64 offsets (8); 2**a (4); the k - 26 as bytes 0 .. 3 of one word; 3 zero words.
    """
    c = len(m)
    ch = (4 * np.arange(c // 4))[:, None] + np.arange(4)
    idx = torch.as_tensor(ch, device=m.device)
    rec = torch.zeros((c // 4, 24), dtype=torch.int64)
    lo = lambda v: ((v & 0xFFFFFFFF) ^ 0x80000000) - 0x80000000
    rec[:, 0:4] = m[idx].cpu()
    rec[:, 4:8] = sj[idx].cpu()
    o = off[idx].cpu()
    rec[:, 8:16:2] = lo(o)
    rec[:, 9:16:2] = o >> 32
    rec[:, 16:20] = sa[idx].cpu()
    k = k2[idx].cpu()
    rec[:, 20] = lo(k[:, 0] | k[:, 1] << 8 | k[:, 2] << 16 | k[:, 3] << 24)
    return rec.int().contiguous()


def _residual_lift(step) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(M, offset, k) of a residual step with every shift k at least RESIDUAL_SHIFT_MIN.

    The kernel shifts p = t M + offset by 26 first (`post`). A channel with k < 26 takes
    M 2**u, offset 2**u, and shift k + u, u = 26 - k: (p 2**u) >> (k + u) equals p >> k. The
    lifted p must stay below 2**57 and the lifted M below 2**31. The bound of p uses the
    worst-case |t| of the channel (`QuantizedStep.residual_terms`), not 2**26.
    """
    u = (RESIDUAL_SHIFT_MIN - step.shift).clamp(min=0)
    mult = torch.bitwise_left_shift(step.mult, u)
    offset = torch.bitwise_left_shift(step.offset, u)
    if (u > 0).any():
        skip, main = step.residual_terms()
        p = (skip + main) * mult.abs() + offset.abs()
        assert int(p.max()) < 1 << 57, "a lifted residual product does not fit 57 bits"
        assert int(mult.abs().max()) < 1 << 31, "a lifted residual multiplier does not fit int32"
    return mult, offset, step.shift + u


# Mid values per block of each Monarch factor in `monarch_f`: one k16 chunk.
FACT_BLOCK = 16
# (blocks, ZS): the row offsets of the mid buffer (`MO`): 1 word per bank for the 8-byte stores of
# a half-warp and at most 2 for its 8-byte loads. Other layouts use no offsets.
_MID_ROWS = {(8, 144): 20560}


def _factored(step, c: int) -> tuple | None:
    """Fragments of the four Monarch factors of a step for `monarch_f`, or None where they do not apply.

    The factors apply with a number NB of blocks that is a multiple of 4, blocks of 16 inputs and 16 mids in the
    expand (32 outputs) and 32 inputs and 16 mids in the contract, no padding channel, and first
    factor sums that fit int16 for any INT8 input (so the high bytes are the mids >> 8). The second
    factor reads the mids of block b2 at their positions 16 b2 .. in the shuffle (`mid_store`); its
    columns follow the channel order of `monarch_f`.
    Returns (xw1, xw2, cw1, cw2, nb).
    """
    ex, ct = step.expand, step.contract
    nb = ex.w1.shape[0]
    shapes = (tuple(ex.w1.shape), tuple(ex.w2.shape), tuple(ct.w1.shape), tuple(ct.w2.shape))
    if step.dw_w.shape[0] != c or nb % 4 or c != nb * FACT_BLOCK or ct.w1.shape[0] != nb:
        return None
    if shapes != ((nb, 16, 16), (nb, 32, 16), (nb, 16, 32), (nb, 16, 16)):
        return None
    if max(ex.bounds(128)[0], ct.bounds(128)[0]) >= 1 << 15:
        return None
    cat = lambda fs: torch.cat([f.flatten() for f in fs]).contiguous()
    xw1 = cat(fragments(ex.w1[b].T) for b in range(nb))
    xw2 = cat(fragments(ex.w2[b].T) for b in range(nb))
    # Contract A word k = 16 h + 4 q + j holds expand n-tile 2 h + j / 2, column 2 q + j % 2.
    k = np.arange(32)
    h, r = np.divmod(k, 16)
    q, j = np.divmod(r, 4)
    rows = torch.as_tensor(8 * (2 * h + j // 2) + 2 * q + j % 2, device=ct.w1.device)
    cw1 = cat(fragments(ct.w1[b][:, rows].T) for b in range(nb))
    # Column n = 8 u + 2 q + v of block b2 is channel 16 b2 + 4 q + 2 u + v.
    n = np.arange(16)
    cols = torch.as_tensor(4 * ((n % 8) // 2) + 2 * (n // 8) + n % 2, device=ct.w2.device)
    cw2 = cat(fragments(ct.w2[b][cols].T) for b in range(nb))
    return xw1, xw2, cw1, cw2, nb


def _b_layout(frag: torch.Tensor) -> torch.Tensor:
    """B fragments (N/8, R, 32) as `load_b` reads them: (N/8, R/4, 32, 4) when R % 4 == 0."""
    n8, r, _ = frag.shape
    if r % 4:
        return frag
    return frag.view(n8, r // 4, 4, 32).transpose(2, 3).contiguous()


def _gather_groups(nbr: np.ndarray) -> list[np.ndarray]:
    """The distinct input sites of each half-warp load of the depthwise gathers.

    Lanes 4 g + q, g < 4, of k-step s read tap 4 s + q of row g (rows g + 8 in the second load);
    lanes 16 .. 31 read rows 4 .. 7 (12 .. 15). nbr: (rows, taps) input sites of each output row.
    """
    out = []
    for j in range(len(nbr) // TILE):
        for s in range(nbr.shape[1] // 4):
            for h in range(2):
                for half in range(2):
                    rows = TILE * j + 8 * h + 4 * half + np.arange(4)
                    out.append(np.unique(nbr[rows][:, 4 * s : 4 * s + 4]))
    return out


def slot_positions(nbr: np.ndarray, sites: int, iters: int = 4000) -> np.ndarray:
    """Slot position of each of `sites` staged sites (the zero site last) for conflict-free gathers.

    A site stride of 8 mod 16 bytes puts position p in the 8-byte bank pair p mod 16 (at a fixed
    channel group). The distinct sites of one half-warp load conflict when they share a bank pair.
    A swap search (fixed seed) lowers the summed worst bank-pair load over every half-warp load.
    """
    groups = _gather_groups(nbr)
    member = [[i for i, g in enumerate(groups) if site in g] for site in range(sites)]
    cost = lambda p, ids: sum(int(np.bincount(p[groups[i]] % 16, minlength=16).max()) for i in ids)
    p = np.arange(sites)
    rng = np.random.default_rng(0)
    for _ in range(iters):
        a, b = rng.integers(0, sites, 2)
        ids = sorted(set(member[a]) | set(member[b]))
        before = cost(p, ids)
        p[a], p[b] = p[b], p[a]
        if cost(p, ids) > before:
            p[a], p[b] = p[b], p[a]
    return p


@functools.cache
def _slots(nbr: bytes, shape: tuple, sites: int) -> np.ndarray:
    """`slot_positions` once per neighbor table: the trunk steps share one."""
    return slot_positions(np.frombuffer(nbr, dtype=np.int64).reshape(shape), sites)


class StepKernel:
    """Constants and launch of one `color_step`: a trunk step, or the head (POOL).

    `rows` lists the output site of each row (-1 for padding), in `ntt` tiles per target type.
    With `n0` (MIX), the rows of every type share `ntt` tiles, sorted by type; the first n0 have
    type 0. The input has s_in sites, in rows of rin per frame.
    """

    def __init__(self, step, c: int, rows: np.ndarray, ntt: int, ntypes: int, s_in: int, rin: int,
                 embed: bool, pool: bool, n0: int | None = None,
                 inputs: np.ndarray | None = None):  # fmt: skip
        dev = step.dw_w.device
        self.c, self.c_real, self.embed, self.pool = c, step.dw_w.shape[0], embed, pool
        self.residual = bool(step.residual)
        assert self.residual != pool, "a trunk step has a residual, the head pools"
        st = step.stencil
        # The input frame holds the sites `inputs` (default: every site); a tap reads its row.
        snbr = st.neighbors
        if inputs is not None:
            snbr = np.where(snbr >= 0, np.searchsorted(inputs, np.maximum(snbr, 0)), -1)
        self.kt, self.pad = st.time_taps, st.pad
        assert not self.residual or (self.kt == 3 and self.pad == 1), "the skip is the input frame"
        ntap = _pad_to(st.taps, 4)
        xs = _site_stride(c)
        # Tap offsets of each output row: a missing neighbor, a padding tap, and a padding row read
        # the zero site s_in.
        nbr = np.full((len(rows), ntap), s_in, dtype=np.int64)
        own = np.full(len(rows), -1, dtype=np.int64)
        for r, s in enumerate(rows):
            if s >= 0:
                nb = snbr[s]
                nbr[r, : st.taps] = np.where(nb >= 0, nb, s_in)
                own[r] = s
        # Slot position of each input site.
        slots = _slots(nbr.tobytes(), nbr.shape, s_in + 1)
        self.pos = torch.as_tensor(slots * xs, dtype=torch.int32, device=dev).contiguous()
        self.tap = torch.as_tensor(slots[nbr] * xs, dtype=torch.int32, device=dev).contiguous()
        self.own = torch.as_tensor(
            np.where(own >= 0, slots[own] * xs, -1), dtype=torch.int32, device=dev
        )
        pc = c - self.c_real
        dw = torch.nn.functional.pad(step.dw_w, (0, ntap - st.taps, 0, 0, 0, 0, 0, pc))
        self.dwb = _depthwise_fragments(dw)
        self.dwq = torch.nn.functional.pad(_requant(0, step.dw_rq), (0, pc))
        # The factored maps (`monarch_f`) where they apply.
        fact = _factored(step, c)
        self.fact = fact is not None
        if self.fact:
            xw1, xw2, cw1, cw2, self.nb = fact
            self.e = step.expand.w2.shape[0] * step.expand.w2.shape[1]
            self.we, self.wc = torch.cat([xw1, xw2]), torch.cat([cw1, cw2])
            self.xw1_words, self.cw1_words = len(xw1), len(cw1)
        else:
            we, wc = step.expand.dense(), step.contract.dense()
            assert max(we.abs().max(), wc.abs().max()) <= INT8_MAX, (
                "a Monarch product does not fit INT8"
            )
            we = torch.nn.functional.pad(we, (0, 0, 0, pc))
            wc = torch.nn.functional.pad(wc, (0, pc))
            self.e = we.shape[1]
            er, ec = _contract_orders(*wc.shape)
            self.we, self.wc = _b_layout(fragments(we)), _b_layout(fragments(wc[er][:, ec]))
            self.nb = self.xw1_words = self.cw1_words = 0
        self.eq = _requant(step.expand.bias, step.expand.rq)
        if self.fact:
            # The offsets, then the shifts (`monarch_f`).
            self.eq = torch.cat([self.eq >> 8, self.eq & 0xFF]).contiguous()
        if self.residual:
            assert step.preadd and (step.skip_mult == step.mult).all(), (
                "the color residual has one multiplier"
            )
            assert int(step.shift.min()) >= 1 and int(step.shift.max()) < 64
            assert int(step.skip_shift.max()) < 32 and int(step.main_shift.max()) < 32
            mult, offset, shift = _residual_lift(step)
            # M, 2**j, k - 26, 2**a, and the offset of each channel. A padding channel: M = 0 and offset
            # 0 give the code 0.
            one = torch.ones_like(step.shift)
            pad = lambda v: torch.nn.functional.pad(v.long(), (0, pc))
            self.res = (_residual_records4 if self.fact else _residual_records)(
                pad(mult), pad(torch.bitwise_left_shift(one, step.skip_shift)),
                pad(shift - RESIDUAL_SHIFT_MIN), pad(torch.bitwise_left_shift(one, step.main_shift)),
                pad(offset),
            ).to(dev)  # fmt: skip
            self.main = int(step.main_shift.max()) > 0
            self.cq = self.dwq  # unused
        else:
            self.cq = torch.nn.functional.pad(
                _requant(step.contract.bias, step.contract.rq), (0, pc)
            )
            self.res = self.dwq  # unused
            self.main = False
        tiles = ntt if n0 is not None else ntypes * ntt
        # Output frames per pass (F) and epilogue items per warp (MT) per width. F drops below when
        # one block does not fit.
        f, mt = (
            (8, 4)
            if c <= 16
            else (8, 2)
            if c <= 32
            else (6, 2 if tiles > 1 else 1)
            if c <= 48
            else (4, 1)
            if c <= 80
            else (6, 1)
        )
        self.f = f
        self.mt = 1 if self.fact else mt
        self.n0 = n0
        self.ntt, self.ntypes, self.s_in, self.rin, self.ntap, self.xs = (
            ntt,
            ntypes,
            s_in,
            rin,
            ntap,
            xs,
        )
        self.rows_out = TILE * tiles
        # One depthwise group of 8 channels per warp, and MT epilogue items per warp.
        self.jt = 1  # set below, once F is final
        warps = lambda: max(c // 8, -(-self.f * tiles // self.mt))
        self.nw = warps()
        # Two blocks per SM where they fit: the prefetch ring (PREF) stays unless dropping it lets
        # two blocks fit.
        sm, limit = (
            torch.cuda.get_device_properties(dev).shared_memory_per_multiprocessor,
            smem_limit(dev),
        )
        fits = lambda: 2 * (self._layout_defines()[1] + 1024) <= sm
        self.pref = 1
        if not fits():
            self.pref = 0
            if not fits():
                self.pref = 1
        # One block must fit: the smaller ring of PREF 2, then lower F.
        while self._layout_defines()[1] > limit:
            if self.pref == 1:
                self.pref = 2
            elif self.f > 1:
                self.f -= 1
                self.nw = warps()
            else:
                break
        # Depthwise tiles (JT) per warp at a time: at F = 1 three tiles, with FACT and an even tile
        # count two. The head (MIX) keeps one.
        self.jt = 1 if pool else 3 if self.f == 1 else 2 if self.fact and tiles % 2 == 0 else 1
        self.defines, self.smem = self._layout_defines()
        self.defines["PREF"] = self.pref
        # Blocks per SM per width, where they fit.
        blocks = 6 if c <= 32 else 3 if c <= 48 else 2
        self.minb = (
            blocks
            if blocks * (self.smem + 1024) <= sm
            else 2
            if 2 * (self.smem + 1024) <= sm
            else 1
        )
        self.defines["MINB"] = self.minb
        self.fn = None

    def _layout_defines(self):
        c, e, f, xs = self.c, self.e, self.f, self.xs
        zs = _stride16(c)
        sizes = [
            (
                "X",
                ({0: f + self.kt - 1, 1: 2 * f + self.kt - 1, 2: 2 * f + self.kt - 2}[self.pref])
                * (self.s_in + 1)
                * xs,
            ),
            ("Z", f * self.rows_out * zs),
            ("WE", self.we.numel() * 4),
            ("WC", self.wc.numel() * 4),
            ("EQ", self.eq.numel() * 4),
            ("POS", (self.s_in + 1) * 4),
            ("RES", c * 24 if self.residual else 0),
            ("CQ", c * 4 if self.pool else 0),
            ("TAP", self.rows_out * self.ntap * 4),
            ("OWN", self.rows_out * 4),
            ("EMB", EMBED_ROWS * c if self.embed else 0),
            ("POOL", f * c * 4 if self.pool else 0),
        ]
        defines, off = {}, 0
        for name, size in sizes:
            defines[f"OFF_{name}"] = off
            off += -(-size // 16) * 16
        defines |= {
            "C": c, "E": e, "F": f, "KT": self.kt, "PAD": self.pad, "NTAP": self.ntap, "NTY": self.ntypes, "NTT": self.ntt,
            "S_IN": self.s_in, "RIN": self.rin, "NW": self.nw, "MT": self.mt, "MINB": 1, "EMBED": int(self.embed),
            "RES": int(self.residual), "POOL": int(self.pool), "NE": EMBED_ROWS, "XS": xs, "ZS": zs, "MAIN": int(self.main),
            "MIX": int(self.n0 is not None), "N0": self.n0 or 0, "FACT": int(self.fact), "NB": self.nb, "JT": self.jt, "MROW": _MID_ROWS.get((self.nb, zs), 0), "EB": 32,
            "WE_WORDS": self.we.numel(), "WC_WORDS": self.wc.numel(), "XW1_WORDS": self.xw1_words,
            "CW1_WORDS": self.cw1_words,
        }  # fmt: skip
        return defines, off

    def __call__(
        self, x: torch.Tensor, emb: torch.Tensor, b: int, t_in: int, sms: int
    ) -> torch.Tensor:
        """x: codes (B, T, N) int8 (embed) or activations (B, T, rows, C) int8.

        Returns the activations (B, T_out, rows, C) int8, or the pool sums (B, T_out, C) int32 (pool).
        """
        t_out = t_in + 2 * self.pad - self.kt + 1
        if self.pool:
            out = torch.empty((b, max(t_out, 0), self.c), dtype=torch.int32, device=x.device)
        else:
            out = torch.empty((b, t_out, self.rows_out, self.c), dtype=torch.int8, device=x.device)
        if b * t_out <= 0:
            return out
        if self.fn is None:
            self.fn = runtime.function(x.device, "color_step", self.defines, _SRC, self.smem)
        # Output frames per block, a multiple of F: about 4 waves of blocks, at least 8 frames each.
        n = max(1, min(-(-t_out // 8), -(-4 * sms // b)))
        tch = _pad_to(-(-t_out // n), self.f)
        runtime.launch(
            self.fn, (-(-t_out // tch), b),
            [x, out, emb, self.tap, self.own, self.pos, self.dwb, self.dwq, self.we, self.eq, self.wc, self.res,
             self.cq],
            [t_in, t_out, tch], x.device, self.smem, 32 * self.nw,
        )  # fmt: skip
        return out


def _tiles(rows: list[int]) -> tuple[np.ndarray, int]:
    """Rows padded to whole tiles (-1 for padding), and the tile count."""
    n = -(-len(rows) // TILE)
    return np.array(list(rows) + [-1] * (n * TILE - len(rows))), n


def supported(q) -> bool:
    """Return True when the kernels handle this color decoder.

    Every dense Monarch product must fit INT8, the expand width must be a multiple of 16, each
    residual product lifted to a shift of at least 26 must fit 57 bits (`_residual_lift`), and the
    shared memory must fit one block.
    """
    if q.kind != "color" or not q.embedding.is_cuda or not runtime.available() or not len(q.steps):
        return False
    e = q.head.expand.w2.shape[0] * q.head.expand.w2.shape[1]
    if e % 16:
        return False
    for s in [*q.steps, q.head]:
        if max(s.expand.dense().abs().max(), s.contract.dense().abs().max()) > INT8_MAX:
            return False
    try:
        k = ColorKernels(q)
    except AssertionError:
        return False
    limit = smem_limit(q.embedding.device)
    return max(s.smem for s in k.steps) <= limit and max(s.nw for s in k.steps) <= 32


class ColorKernels:
    """The integer color decoder as one kernel per trunk step, one for the head and pool, and the tail."""

    def __init__(self, q):
        c_real = q.embedding.shape[1]
        self.c_real, self.c = c_real, _pad_to(c_real, 16)
        n_tiles = len(q.steps[0].neighbors)
        head_tiles = q.head_tiles.cpu().numpy()
        trunk_rows, ntt = _tiles(range(n_tiles))
        last_rows, ntl = _tiles(head_tiles)
        steps = []
        for i, s in enumerate(q.steps):
            last = i == len(q.steps) - 1
            rows, nt = (last_rows, ntl) if last else (trunk_rows, ntt)
            steps.append(StepKernel(s, self.c, rows, nt, 1, n_tiles, TILE * ntt, i == 0, False))
        ttype = q.head.stencil.target_type
        # The head rows: the data qubits of sublattice 0, then those of sublattice 1, in shared tiles (MIX).
        head_rows, nth = _tiles(np.concatenate([np.flatnonzero(ttype == t) for t in range(2)]))
        n0 = int((ttype == 0).sum())
        steps.append(StepKernel(q.head, self.c, head_rows, nth, 2, len(head_tiles), TILE * ntl, False, True,
                                n0, head_tiles))  # fmt: skip
        self.steps = steps
        self.emb = (
            torch.nn.functional.pad(q.embedding, (0, self.c - c_real)).to(torch.int8).contiguous()
        )
        self.sms = num_sms(q.embedding.device)
        self.tail = TailKernel(q) if TailKernel.supports(q) else None

    def pooled(self, x: torch.Tensor) -> torch.Tensor:
        """Integer pool sums (B, T-1, C) int32 of tile codes x (B, T, N)."""
        b, t = x.shape[:2]
        h = x.to(torch.int8).contiguous()
        for k in self.steps:
            h = k(h, self.emb, b, t, self.sms)
            t = h.shape[1]
        return h[..., : self.c_real].contiguous()
