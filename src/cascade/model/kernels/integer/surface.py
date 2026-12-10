"""CUDA kernels of the integer surface decoder, bitwise equal to `integer.QuantizedDecoder`.

`surface_step` runs one residual grid step of the trunk in one launch: the
3x3x3 depthwise, its requant, the Monarch expand, its leaky requant, the
Monarch contract, and the post-norm residual stage. The last trunk step also
runs the head and the pool (LAST): it computes only the two grid columns that
the head reads, and it writes the integer pool sums. The head column of d data
qubits fills ceil(d / 16) tiles of 16 rows; for d > 16 each tile adds its sums
to the zeroed pool sums. `surface_tail` runs the fp32 tail of
`QuantizedDecoder.tail` (surface): one warp per shot.

A block owns one shot and a span of output frames. It works in passes of F
output frames. A pass reads F + 2 input frames from a ring of 2F + 2 slots in
shared memory; cp.async loads the next pass's F frames meanwhile. When that
ring does not fit one block, the ring has 2F + 1 slots (LATE): the next frames
load after the depthwise, during the Monarch maps. When F = 2 does not fit
either, F is 1. Each slot
holds one frame on the (d+3) x (d+3) grid with a zero border, so every
stencil tap reads a valid address. The kernel groups the output sites by
target type (X or Z checks) into tiles of 16 rows. Activations between
launches keep this row order: (B, T, rows, C) with the type-0 tiles first.
Padding rows hold values that no later stage reads.

All products run on the INT8 tensor cores (mma.m16n8k32, and m16n8k16 for a
remainder of 16 in k), and every integer sum is exact in int32:

- Depthwise: warp (type t, channel group g) keeps the block-diagonal kernels
  of its 8 channels in registers, one B fragment per time tap. Lane quad
  position q reads tap 4s + q of k-step s, so one 8-byte load gives both of
  its A words. Each input frame of a pass meets the F output frames.
- Expand: one dense INT8 matrix. The leaky requant codes of the accumulators
  stay in registers: the contract reads its k in the order of the expand
  accumulators, so they form its A fragments.
- Contract: one dense INT8 matrix whose column order gives lane q the
  channels q C/4 .. q C/4 + C/4 - 1 of its rows, contiguous in memory.
- Every power-of-two requant is a rounding shift: (acc + 2**(n-1)) >> n. The
  residual stage forms t = (x << j) + (acc << a) in int32 and t * M + C in int64. A
  saturating pack clamps the shifted sum when it fits int32. A step whose shifted sum
  can exceed int32 (a small shift k) clamps it to INT8 in int64 (POST64).
"""

from types import SimpleNamespace

import numpy as np
import torch

from cascade.model.kernels import runtime
from cascade.model.kernels.runtime import num_sms, smem_limit
from cascade.model.quant.hardware import RESIDUAL_T_MAX, requant_adds, requant_shifts

# The Monarch maps of `surface_step` and `color.color_step`: the fragment-word counts, the expand
# requant reads, and `monarch`. Each source splices it in after its own `load_b`.
MONARCH = r"""
// B fragment words per lane and n-tile for K = C (expand) and K = E (contract).
#define RC (2 * (C / 32) + (C % 32) / 16)
#define RE (2 * (E / 32) + (E % 32) / 16)
// A fragment words per lane for K = C and K = E.
#define AC (4 * (C / 32) + 2 * ((C % 32) / 16))
#define AE (4 * (E / 32) + 2 * ((E % 32) / 16))

// The expand requant {offset, offset, shift, shift} of the channel pair c, c + 1 (c even).
// `surface_step` stores one int4 per pair; `color.color_step` packs each channel as
// offset * 256 + shift, and a lane reads the pair with one 8-byte broadcast load.
__device__ __forceinline__ int4 eq_pair(const int4* eq, int c) { return eq[c / 2]; }
__device__ __forceinline__ int4 eq_pair(const int* eq, int c) {
    const int2 p = *(const int2*)(eq + c);
    return make_int4(p.x >> 8, p.y >> 8, p.x & 0xff, p.y & 0xff);
}

// Expand, leaky requant, and contract of NM 16-row tiles of z in one warp. z[m] holds tile m
// (stride ZS). eq holds the expand requant (`eq_pair`); the accumulators start at the offsets.
// The codes of n-tiles 2 np and 2 np + 1 form A word 4 (np / 2) + 2 (np % 2) (row gid) and the
// next word (row gid + 8): the contract's k order.
// emit(nt, m, d) receives the contract accumulators of n-tile nt of tile m.
template <int NM, class EQ, class F_>
__device__ __forceinline__ void monarch(const unsigned char* const (&z)[NM], const unsigned* we, const EQ* eq,
                                        const unsigned* wc, int gid, int tig, int lane, F_ emit) {
    unsigned za[NM][AC], ea[NM][AE];
    #pragma unroll
    for (int m = 0; m < NM; m++) load_a<C, ZS>(za[m], z[m], gid, tig);
    #pragma unroll
    for (int np = 0; np < E / 16; np++) {
        unsigned b0[RC], b1[RC];
        load_b(b0, we, 2 * np, lane);
        load_b(b1, we, 2 * np + 1, lane);
        const int4 q0 = eq_pair(eq, 16 * np + 2 * tig), q1 = eq_pair(eq, 16 * np + 8 + 2 * tig);
        const int w = 4 * (np / 2) + 2 * (np % 2);
        #pragma unroll
        for (int m = 0; m < NM; m++) {
            int d0[4] = {q0.x, q0.y, q0.x, q0.y}, d1[4] = {q1.x, q1.y, q1.x, q1.y};
            tile_mma<C>(d0, za[m], b0);
            tile_mma<C>(d1, za[m], b1);
            ea[m][w] = packsat(leaky(d0[1] >> q0.w), leaky(d0[0] >> q0.z),
                               packsat(leaky(d1[1] >> q1.w), leaky(d1[0] >> q1.z), 0u));
            ea[m][w + 1] = packsat(leaky(d0[3] >> q0.w), leaky(d0[2] >> q0.z),
                                   packsat(leaky(d1[3] >> q1.w), leaky(d1[2] >> q1.z), 0u));
        }
    }
    #pragma unroll
    for (int nt = 0; nt < C / 8; nt++) {
        unsigned b[RE];
        load_b(b, wc, nt, lane);
        #pragma unroll
        for (int m = 0; m < NM; m++) {
            int d[4] = {0, 0, 0, 0};
            tile_mma<E>(d, ea[m], b);
            emit(nt, m, d);
        }
    }
}
"""

_SRC = (
    r"""
#define P ((G + 2) * (G + 2))
#define NG (C / 8)
#define NR (2 * NG)
#define NT (32 * NW)
#define ROWS_OUT (32 * NTT)
#define ROWS_IN (32 * NTI)
// LATE stages the next pass's frames after the depthwise, into the slot of frame f - 1: one slot fewer.
#define NS (LATE ? 2 * F + 1 : 2 * F + 2)
// Tiles of 16 data-qubit rows of the head column.
#define NHT ((D + 15) / 16)
// Words of the C / 4 contiguous output channels of a lane's row.
#define CW (C / 16)
// Tile-frame items of a pass, and pairs of them (one per warp at a time).
#define ITEMS (F * 2 * NTT)

"""
    + runtime.INT_HDR
    + r"""
template <int R>
__device__ __forceinline__ void load_b(unsigned (&b)[R], const unsigned* w, int nt, int lane) {
    #pragma unroll
    for (int r = 0; r < R; r++) b[r] = w[(nt * R + r) * 32 + lane];
}

"""
    + MONARCH
    + r"""
// Post-norm residual stage of one channel (pre-adder form), before the clamp: q = {M, 2**j, 2**a, k},
// t = (x << j) + (acc << a) < 2**26 and |t * M + off| < 2**57. Without POST64 the shifted sum fits
// 32 bits (`StepKernel`); with POST64 it clamps to INT8 in 64 bits.
__device__ __forceinline__ int post(int x, int acc, int4 q, long long off) {
    const long long v = ((long long)(x * q.y + acc * q.z) * q.x + off) >> q.w;
#if POST64
    return (int)max(-128LL, min(v, 127LL));
#else
    return (int)v;
#endif
}


extern "C" __global__ void __launch_bounds__(NT, MINB) surface_step(
    const signed char* __restrict__ x,  // (B, T, ROWS_IN, C), or codes (B, T, G * G) with EMBED
    void* __restrict__ out,             // (B, T, ROWS_OUT, C) int8, or pool sums (B, T - 1, C) int32 with LAST
    const unsigned* __restrict__ emb,   // embedding (3, C) int8
    const int* __restrict__ src,        // (ROWS_OUT,) staged offset of each output row's site
    const int* __restrict__ dst,        // (ROWS_IN,) staged offset of each input row's site (padding: -1)
    const int* __restrict__ rowh,       // (ROWS_OUT,) offset in the head frame (padding: -1); LAST only
    const unsigned* __restrict__ dwb,   // depthwise B fragments (2, NG, 3, 5, 32)
    const int* __restrict__ dwq,        // (C,) depthwise requant
    const unsigned* __restrict__ we, const int* __restrict__ eq,  // expand fragments (E/8, RC, 32), requant (E,)
    const unsigned* __restrict__ wc,    // contract fragments (C/8, RE, 32)
    const int* __restrict__ res, const long long* __restrict__ roff,  // (C, 4) {M, 2**j, 2**a, k}, (C,) offsets
    const unsigned* __restrict__ hdwb, const int* __restrict__ hdq,   // head depthwise (2, NG, 4, 32), (C,)
    const unsigned* __restrict__ hwe, const int* __restrict__ heq,    // head expand
    const unsigned* __restrict__ hwc, const int* __restrict__ hcq,    // head contract and its requant
    int T, int TCH)
{
    extern __shared__ __align__(16) unsigned char smem[];
    unsigned char* s_x = smem + OFF_X;            // NS slots of P sites, stride XS
    unsigned char* s_z = smem + OFF_Z;            // F frames of ROWS_OUT rows, stride ZS
    unsigned* s_we = (unsigned*)(smem + OFF_WE);
    unsigned* s_wc = (unsigned*)(smem + OFF_WC);
    int4* s_eq = (int4*)(smem + OFF_EQ);
    int4* s_res = (int4*)(smem + OFF_RES);
    long long* s_roff = (long long*)(smem + OFF_ROFF);
    int* s_src = (int*)(smem + OFF_SRC);
    int* s_dst = (int*)(smem + OFF_DST);
    int* s_rowh = (int*)(smem + OFF_ROWH);
    unsigned* s_emb = (unsigned*)(smem + OFF_EMB);
    unsigned char* s_h = smem + OFF_H;            // LAST: F + 1 head frames of 2 G sites, stride XS
    unsigned* s_hdw = (unsigned*)(smem + OFF_HDW);
    unsigned* s_hwe = (unsigned*)(smem + OFF_HWE);
    unsigned* s_hwc = (unsigned*)(smem + OFF_HWC);
    int* s_hdq = (int*)(smem + OFF_HDQ);
    int4* s_heq = (int4*)(smem + OFF_HEQ);
    int* s_hcq = (int*)(smem + OFF_HCQ);

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, gid = lane >> 2, tig = lane & 3;
    for (int i = tid; i < NS * P * XS / 4; i += NT) ((unsigned*)s_x)[i] = 0u;
    copy_words(s_we, we, (E / 8) * RC * 32);
    copy_words(s_wc, wc, (C / 8) * RE * 32);
    copy_words((unsigned*)s_eq, (const unsigned*)eq, 2 * E);
    copy_words((unsigned*)s_res, (const unsigned*)res, 4 * C);
    copy_words((unsigned*)s_roff, (const unsigned*)roff, 2 * C);
    copy_words((unsigned*)s_src, (const unsigned*)src, ROWS_OUT);
    if (!EMBED) copy_words((unsigned*)s_dst, (const unsigned*)dst, ROWS_IN);
    if (EMBED) copy_words(s_emb, emb, 3 * C / 4);
    if (LAST) {
        copy_words((unsigned*)s_rowh, (const unsigned*)rowh, ROWS_OUT);
        copy_words(s_hdw, hdwb, 2 * NG * 4 * 32);
        copy_words(s_hwe, hwe, (E / 8) * RC * 32);
        copy_words(s_hwc, hwc, (C / 8) * RE * 32);
        copy_words((unsigned*)s_hdq, (const unsigned*)hdq, C);
        copy_words((unsigned*)s_heq, (const unsigned*)heq, 2 * E);
        copy_words((unsigned*)s_hcq, (const unsigned*)hcq, C);
    }

    const int b = blockIdx.y, t0 = blockIdx.x * TCH;
    const int t1 = min(t0 + TCH, T);
    // LAST: the head frames [t0, th) read the step's output frames [t0, th + 1).
    const int t1s = LAST ? min(t1 + 1, T) : t1, th = min(t1, T - 1);

    // The depthwise role of this warp: type ty, channels 8 gi .. 8 gi + 7.
    const bool dw_role = warp < NR;
    const int ty = dw_role ? warp / NG : 0, gi = dw_role ? warp % NG : 0;
    unsigned bw[3][5];
    #pragma unroll
    for (int kt = 0; kt < 3; kt++)
        #pragma unroll
        for (int r = 0; r < 5; r++) bw[kt][r] = dw_role ? dwb[(((ty * NG + gi) * 3 + kt) * 5 + r) * 32 + lane] : 0u;
    const int c_lo = 8 * gi + 2 * tig;
    const int dq_off0 = dwq[c_lo] >> 8, dq_sh0 = dwq[c_lo] & 0xff, dq_off1 = dwq[c_lo + 1] >> 8, dq_sh1 = dwq[c_lo + 1] & 0xff;
    // Lane quad position tig reads tap tig (k-step 0), 4 + tig (k-step 1), and tap 8, channels
    // 4 (tig & 1) .. (the k16 step; its slots for tig >= 2 have zero weights). Tap k reads site
    // (y + k / 3 - 1, x + k % 3 - 1).
    int tap_d[3];
    #pragma unroll
    for (int i = 0; i < 3; i++) {
        const int k = i < 2 ? 4 * i + tig : 8;
        tap_d[i] = ((k / 3 - 1) * (G + 2) + (k % 3 - 1)) * XS + 8 * gi + (i == 2 ? 4 * (tig & 1) : 0);
    }

    // Staging of input frame t into its ring slot.
    auto slot = [&](int t) { return s_x + ((t - t0 + 1) % NS) * P * XS; };
#if EMBED
#define NPF ((G * G * (C / 4) + NT - 1) / NT)
    int pf[F][NPF];
    auto stage_load = [&](int i, int t) {
        const bool ok = t >= 0 && t < T && t <= t1s;
        #pragma unroll
        for (int k = 0; k < NPF; k++) {
            const int v = tid + k * NT;
            pf[i][k] = (ok && v < G * G * (C / 4)) ? (int)x[((size_t)b * T + t) * (G * G) + v / (C / 4)] : -1;
        }
    };
    auto stage_store = [&](int i, int t) {
        unsigned char* s = slot(t);
        #pragma unroll
        for (int k = 0; k < NPF; k++) {
            const int v = tid + k * NT;
            if (pf[i][k] >= 0) {
                const int site = v / (C / 4), w4 = v % (C / 4);
                const int pos = (site / G + 1) * (G + 2) + site % G + 1;
                *(unsigned*)(s + pos * XS + 4 * w4) = s_emb[pf[i][k] * (C / 4) + w4];
            }
        }
    };
#else
#define NV (ROWS_IN * C / 16)
    auto stage_async = [&](int t) {
        if (t < 0 || t >= T || t > t1s) return;
        unsigned char* s = slot(t);
        const uint2* g = (const uint2*)(x + ((size_t)b * T + t) * ROWS_IN * C);
        for (int v = tid; v < NV; v += NT) {
            const int o = s_dst[v / (C / 16)];
            if (o >= 0) {
                unsigned char* p = s + o + 16 * (v % (C / 16));
                cp8(p, g + 2 * v);
                cp8(p + 8, g + 2 * v + 1);
            }
        }
    };
#endif

    __syncthreads();
#if EMBED
    for (int i = 0; i < F + 2; i++) {
        stage_load(0, t0 - 1 + i);
        stage_store(0, t0 - 1 + i);
    }
#else
    for (int i = 0; i < F + 2; i++) stage_async(t0 - 1 + i);
    cp_commit();
#endif
    for (int f = t0; f < t1s; f += F) {
#if !EMBED
        cp_wait();
#endif
        __syncthreads();
        // The next pass reads input frames f + F - 1 .. f + 2F; frames f + F + 1 .. f + 2F are new.
#if EMBED
        #pragma unroll
        for (int i = 0; i < F; i++) stage_load(i, f + F + 1 + i);
#elif !LATE
        for (int i = 0; i < F; i++) stage_async(f + F + 1 + i);
        cp_commit();
#endif
        if (dw_role) {
            const unsigned char* sp[F + 2];
            bool ok[F + 2];
            #pragma unroll
            for (int i = 0; i < F + 2; i++) {
                const int t = f - 1 + i;
                ok[i] = t >= 0 && t < T;
                sp[i] = slot(max(t, t0 - 1));
            }
            // Tile j: the accumulators of the F output frames.
            auto dw_tile = [&](int j) {
                int acc[F][4];
                const int row = (ty * NTT + j) * 16 + gid;
                const int o0 = s_src[row], o1 = s_src[row + 8];
                #pragma unroll
                for (int o = 0; o < F; o++) {
                    acc[o][0] = acc[o][2] = dq_off0;
                    acc[o][1] = acc[o][3] = dq_off1;
                }
                #pragma unroll
                for (int i = 0; i < F + 2; i++) {
                    if (!ok[i]) continue;
                    const unsigned char* s = sp[i];
                    const uint2 p0 = ld64(s + o0 + tap_d[0]), q0 = ld64(s + o1 + tap_d[0]);
                    const uint2 p1 = ld64(s + o0 + tap_d[1]), q1 = ld64(s + o1 + tap_d[1]);
                    const unsigned p2 = ld32(s + o0 + tap_d[2]), q2 = ld32(s + o1 + tap_d[2]);
                    // Input frame f - 1 + i, time tap kt, adds to output frame f + o with kt = i - o.
                    #pragma unroll
                    for (int o = 0; o < F; o++) {
                        const int kt = i - o;
                        if (kt < 0 || kt > 2) continue;
                        mma32(acc[o], p0.x, q0.x, p0.y, q0.y, bw[kt][0], bw[kt][1]);
                        mma32(acc[o], p1.x, q1.x, p1.y, q1.y, bw[kt][2], bw[kt][3]);
                        mma16(acc[o], p2, q2, bw[kt][4]);
                    }
                }
                #pragma unroll
                for (int o = 0; o < F; o++) {
                    unsigned char* zr = s_z + (o * ROWS_OUT + row) * ZS + c_lo;
                    *(unsigned short*)zr = (unsigned short)packsat(acc[o][1] >> dq_sh1, acc[o][0] >> dq_sh0, 0u);
                    *(unsigned short*)(zr + 8 * ZS) = (unsigned short)packsat(acc[o][3] >> dq_sh1, acc[o][2] >> dq_sh0, 0u);
                }
            };
            #pragma unroll 1
            for (int j = 0; j < NTT; j++) dw_tile(j);
        }
#if EMBED && !LATE
        #pragma unroll
        for (int i = 0; i < F; i++) stage_store(i, f + F + 1 + i);
#endif
        __syncthreads();
#if LATE && EMBED
        #pragma unroll
        for (int i = 0; i < F; i++) stage_store(i, f + F + 1 + i);
#elif LATE
        for (int i = 0; i < F; i++) stage_async(f + F + 1 + i);
        cp_commit();
#endif
        // Epilogue: items (frame f + o, tile), MT per warp.
        for (int it = warp * MT; it < ITEMS; it += NW * MT) {
            const unsigned char* zp[MT];
            int fo[MT], tile[MT];
            const unsigned char* sk[MT][2];  // the skip codes of rows gid and gid + 8, channels tig C/4 ..
            unsigned ob[MT][2][CW];
            #pragma unroll
            for (int m = 0; m < MT; m++) {
                const int i = min(it + m, ITEMS - 1);
                const int o = i / (2 * NTT);
                tile[m] = i % (2 * NTT);
                fo[m] = (it + m < ITEMS) ? f + o : t1s;
                zp[m] = s_z + (o * ROWS_OUT + tile[m] * 16) * ZS;
                const unsigned char* sx = slot(min(f + o, t1s - 1)) + tig * (C / 4);
                sk[m][0] = sx + s_src[tile[m] * 16 + gid];
                sk[m][1] = sx + s_src[tile[m] * 16 + gid + 8];
                #pragma unroll
                for (int w = 0; w < CW; w++) ob[m][0][w] = ob[m][1][w] = 0u;
            }
            monarch<MT>(zp, s_we, s_eq, s_wc, gid, tig, lane, [&](int nt, int m, const int (&d)[4]) {
                // Columns 2 tig, 2 tig + 1 of n-tile nt are channels tig C/4 + 2 nt and the next.
                const int c = tig * (C / 4) + 2 * nt, w = (2 * nt) / 4, sh = 8 * ((2 * nt) % 4);
                const int4 q0 = s_res[c], q1 = s_res[c + 1];
                const longlong2 off = *(const longlong2*)(s_roff + c);
                #pragma unroll
                for (int h = 0; h < 2; h++) {
                    const unsigned short xs = *(const unsigned short*)(sk[m][h] + 2 * nt);
                    const int x0 = (signed char)(xs & 0xff), x1 = (signed char)(xs >> 8);
                    ob[m][h][w] |= packsat(post(x1, d[2 * h + 1], q1, off.y), post(x0, d[2 * h], q0, off.x), 0u) << sh;
                }
            });
            #pragma unroll
            for (int m = 0; m < MT; m++) {
                if (fo[m] >= t1s) continue;
                if (LAST) {
                    unsigned char* hf = s_h + ((fo[m] - t0) % (F + 1)) * 2 * G * XS + tig * (C / 4);
                    const int h0 = s_rowh[tile[m] * 16 + gid], h1 = s_rowh[tile[m] * 16 + gid + 8];
                    #pragma unroll
                    for (int w = 0; w < CW; w++) {
                        if (h0 >= 0) *(unsigned*)(hf + h0 + 4 * w) = ob[m][0][w];
                        if (h1 >= 0) *(unsigned*)(hf + h1 + 4 * w) = ob[m][1][w];
                    }
                } else {
                    signed char* g = (signed char*)out + (((size_t)b * T + fo[m]) * ROWS_OUT + tile[m] * 16 + gid) * C + tig * (C / 4);
                    #pragma unroll
                    for (int w = 0; w < CW; w++) {
                        *(unsigned*)(g + 4 * w) = ob[m][0][w];
                        *(unsigned*)(g + 8 * C + 4 * w) = ob[m][1][w];
                    }
                }
            }
        }
        if (LAST) {
            __syncthreads();
            // Warp (head output frame fh = f - 1 + warp / NHT, tile ht) reads the step's output frames fh
            // (time tap 0) and fh + 1, and data qubits 16 ht .. 16 ht + 15.
            const int fh = f - 1 + warp / NHT, ht = warp % NHT;
            if (warp < F * NHT && fh >= t0 && fh < th) {
                const unsigned char* h0 = s_h + ((fh - t0) % (F + 1)) * 2 * G * XS;
                const unsigned char* h1 = s_h + ((fh + 1 - t0) % (F + 1)) * 2 * G * XS;
                const int r0 = min(16 * ht + gid, D - 1), r1 = min(16 * ht + gid + 8, D - 1);
                // Data qubit r reads site (r + ky) * 2 + kx; lane quad position tig reads tap tig: ky = tig >> 1, kx = tig & 1.
                const int oa = (2 * (r0 + (tig >> 1)) + (tig & 1)) * XS, ob_ = (2 * (r1 + (tig >> 1)) + (tig & 1)) * XS;
                const int hty = (gid + COL) & 1;  // rows 16 ht + gid and 16 ht + gid + 8 have the parity of gid
                unsigned char* zh = s_z + warp * 16 * ZS;
                for (int g8 = 0; g8 < NG; g8++) {
                    const int c = 8 * g8;
                    int d0[4] = {0, 0, 0, 0}, d1[4] = {0, 0, 0, 0};
                    const unsigned* b0 = s_hdw + g8 * 4 * 32 + lane;
                    const unsigned* b1 = s_hdw + (NG + g8) * 4 * 32 + lane;
                    const uint2 a0 = ld64(h0 + oa + c), a1 = ld64(h0 + ob_ + c);
                    const uint2 e0 = ld64(h1 + oa + c), e1 = ld64(h1 + ob_ + c);
                    mma32(d0, a0.x, a1.x, a0.y, a1.y, b0[0], b0[32]);
                    mma32(d0, e0.x, e1.x, e0.y, e1.y, b0[64], b0[96]);
                    mma32(d1, a0.x, a1.x, a0.y, a1.y, b1[0], b1[32]);
                    mma32(d1, e0.x, e1.x, e0.y, e1.y, b1[64], b1[96]);
                    const int q0 = s_hdq[c + 2 * tig], q1 = s_hdq[c + 2 * tig + 1];
                    #pragma unroll
                    for (int h = 0; h < 2; h++) {
                        const int v0 = hty ? d1[2 * h] : d0[2 * h], v1 = hty ? d1[2 * h + 1] : d0[2 * h + 1];
                        *(unsigned short*)(zh + (gid + 8 * h) * ZS + c + 2 * tig) =
                            (unsigned short)packsat(rshift(v1, q1), rshift(v0, q0), 0u);
                    }
                }
                __syncwarp();
                int* pool = (int*)out + ((size_t)b * (T - 1) + fh) * C;
                const unsigned char* const zt[1] = {zh};
                monarch<1>(zt, s_hwe, s_heq, s_hwc, gid, tig, lane, [&](int nt, int m, const int (&d)[4]) {
                    const int c = tig * (C / 4) + 2 * nt;
                    const int q0 = s_hcq[c], q1 = s_hcq[c + 1];
                    const bool v0 = 16 * ht + gid < D, v1 = 16 * ht + gid + 8 < D;
                    int s0 = (v0 ? clamp8(rshift(d[0], q0)) : 0) + (v1 ? clamp8(rshift(d[2], q0)) : 0);
                    int s1 = (v0 ? clamp8(rshift(d[1], q1)) : 0) + (v1 ? clamp8(rshift(d[3], q1)) : 0);
                    #pragma unroll
                    for (int k = 4; k < 32; k <<= 1) {
                        s0 += __shfl_xor_sync(0xffffffffu, s0, k);
                        s1 += __shfl_xor_sync(0xffffffffu, s1, k);
                    }
                    // Several tiles add their sums to the zeroed pool sums; integer adds commute.
                    if (gid == 0 && NHT == 1) *(int2*)(pool + c) = make_int2(s0, s1);
                    if (gid == 0 && NHT > 1) {
                        atomicAdd(pool + c, s0);
                        atomicAdd(pool + c + 1, s1);
                    }
                });
            }
        }
    }
#if !EMBED
    cp_wait();
#endif
}
"""
)

_TAIL_SRC = r"""
// One warp runs the tail of one shot over all rounds. C pooled channels, M MLP units (the GRU
// input), H = 32 hidden units: lane l owns hidden unit l and the MLP units l, l + 32, ... Every
// multiply and add rounds to nearest even and flushes subnormal results to zero (mul.rn.ftz,
// add.rn.ftz), as `integer.ftz` after each op. A dot product forms its products, sums them in a
// balanced pairwise tree, and adds the bias last (`integer.fp32_dot`). x0 = sum * scale.
#define G3 (3 * H)
#define CP (C + 1)
#define MP (M + 1)
#define HP (H + 1)
#define VW (C > M ? C : M)
#define MU ((M + 31) / 32)
#define WARPS 4

__device__ __forceinline__ float fm(float a, float b) {
    float d; asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b)); return d;
}
__device__ __forceinline__ float fa(float a, float b) {
    float d; asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b)); return d;
}
__device__ __forceinline__ float fs(float a, float b) {
    float d; asm("sub.rn.ftz.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b)); return d;
}
// One level of the pairwise tree over p[0 .. N): adjacent pairs; an odd last term passes on.
template <int N> struct Tree {
    template <int L> static __device__ __forceinline__ void run(float (&p)[L]) {
        #pragma unroll
        for (int i = 0; i < N / 2; i++) p[i] = fa(p[2 * i], p[2 * i + 1]);
        if (N % 2) p[N / 2] = p[N - 1];
        Tree<(N + 1) / 2>::run(p);
    }
};
template <> struct Tree<1> {
    template <int L> static __device__ __forceinline__ void run(float (&)[L]) {}
};
// The tree dot product of w with the first N entries of v (L >= N), plus b.
template <int N, int L>
__device__ __forceinline__ float dot(const float* __restrict__ w, const float (&v)[L], float b) {
    float p[N];
    #pragma unroll
    for (int j = 0; j < N; j++) p[j] = fm(v[j], w[j]);
    Tree<N>::run(p);
    return fa(p[0], b);
}
__device__ __forceinline__ float lut(float x, const float* table, float step) {
    float i = rintf(x * step);
    i = fminf(fmaxf(i, -512.f), 511.f);
    return table[(int)i + 512];
}
template <int N, int L>
__device__ __forceinline__ void load_vec(float (&v)[L], const float* s) {
    #pragma unroll
    for (int j = 0; j < N; j++) v[j] = s[j];
}

extern "C" __global__ void __launch_bounds__(32 * WARPS) surface_tail(
    const int* __restrict__ pooled,   // (B, T, C) pool sums
    float* __restrict__ out,          // (B, T)
    float* __restrict__ state,        // (B, H) GRU state: read at the first round, written after the last
    const float* __restrict__ params, // pre_w (rows padded to CP), w_ih (rows padded to MP), w_hh (rows
                                      // padded to HP), pre_b, b_ih, b_hh, ro_w, ro_b, scale, sig, tanh
    int nchain, int T)
{
    extern __shared__ __align__(16) float sp[];
    const int n_par = M * CP + G3 * MP + G3 * HP + M + G3 + G3 + H + 2 + 2048;
    for (int i = threadIdx.x; i < n_par; i += blockDim.x) sp[i] = params[i];
    const float* pre_w = sp;
    const float* w_ih = pre_w + M * CP;
    const float* w_hh = w_ih + G3 * MP;
    const float* pre_b = w_hh + G3 * HP;
    const float* b_ih = pre_b + M;
    const float* b_hh = b_ih + G3;
    const float* ro_w = b_hh + G3;
    const float* ro_b = ro_w + H;
    const float* sig = ro_b + 2;
    const float* tnh = sig + 1024;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    float* s_v = sp + n_par + warp * (VW + H);
    float* s_h = s_v + VW;
    __syncthreads();

    const float rb = ro_b[0], scale = ro_b[1];
    for (int chain = blockIdx.x * WARPS + warp; chain < nchain; chain += gridDim.x * WARPS) {
        float h_own = state[(size_t)chain * H + lane];
        s_h[lane] = h_own;
        for (int t = 0; t < T; t++) {
            const int* frame = pooled + ((size_t)chain * T + t) * C;
            for (int j = lane; j < C; j += 32) s_v[j] = fm((float)frame[j], scale);
            __syncwarp();
            float v[VW];
            load_vec<C>(v, s_v);
            float m_own[MU];
            #pragma unroll
            for (int u = 0; u < MU; u++) {
                const int o = min(lane + 32 * u, M - 1);
                const float q = dot<C>(pre_w + o * CP, v, pre_b[o]);
                m_own[u] = q > 0.f ? q : fm(q, 0.125f);  // leaky, slope 1/8
            }
            __syncwarp();
            #pragma unroll
            for (int u = 0; u < MU; u++)
                if (lane + 32 * u < M) s_v[lane + 32 * u] = m_own[u];
            __syncwarp();
            float hv[H];
            load_vec<M>(v, s_v);
            load_vec<H>(hv, s_h);
            const int o = lane;
            const float ar = dot<M>(w_ih + o * MP, v, b_ih[o]);
            const float az = dot<M>(w_ih + (H + o) * MP, v, b_ih[H + o]);
            const float an = dot<M>(w_ih + (2 * H + o) * MP, v, b_ih[2 * H + o]);
            const float cr = dot<H>(w_hh + o * HP, hv, b_hh[o]);
            const float cz = dot<H>(w_hh + (H + o) * HP, hv, b_hh[H + o]);
            const float cn = dot<H>(w_hh + (2 * H + o) * HP, hv, b_hh[2 * H + o]);
            const float r = lut(fa(ar, cr), sig, SIG_STEP);
            const float z = lut(fa(az, cz), sig, SIG_STEP);
            const float n = lut(fa(an, fm(r, cn)), tnh, TANH_STEP);
            h_own = fa(n, fm(z, fs(h_own, n)));
            __syncwarp();
            s_h[lane] = h_own;
            // Readout: the products of lanes l and l ^ 1, then l ^ 2, ...: the pairwise tree over 32 terms.
            float p = fm(h_own, ro_w[lane]);
            #pragma unroll
            for (int m = 1; m < 32; m <<= 1) p = fa(p, __shfl_xor_sync(0xffffffffu, p, m));
            if (lane == 0) out[(size_t)chain * T + t] = fa(p, rb);
            __syncwarp();
        }
        state[(size_t)chain * H + lane] = h_own;
    }
}
"""

# Rows of a tile: one m16 fragment.
TILE = 16
# Largest entry of a Monarch product that runs on the INT8 tensor cores.
INT8_MAX = torch.iinfo(torch.int8).max
# Smallest residual shift k of the 32-bit residual stage of `color` (`color._residual_lift`).
# The surface steps here take any k: a step whose shifted sum can leave int32 compiles with POST64.
RESIDUAL_SHIFT_MIN = 26


def _stride16(n: int) -> int:
    """Row stride in bytes for A fragment loads: a multiple of 16 bytes, an odd number of 16-byte units.

    The 8 rows of a fragment then start in 8 distinct groups of 4 banks.
    """
    k = -(-n // 16)
    return 16 * (k if k % 2 else k + 1)


def _site_stride(c: int) -> int:
    """Site stride of a staged frame: at least c bytes and 8 mod 16, for the stride-2 site gathers."""
    return c + (8 - c % 16) % 16


def fragments(w: torch.Tensor) -> torch.Tensor:
    """B fragments of the (K, N) INT8 matrix w, shape (N/8, R, 32) int32, K a multiple of 16.

    Word r of lane (g, q) = (lane / 4, lane % 4) holds column 8 nt + g and rows base_r + 4q + j in
    byte j: base 32 kb (b0) and 32 kb + 16 (b1) for each m16n8k32 k-step kb, then base 32 kb for an
    m16n8k16 remainder.
    """
    k, n = w.shape
    assert k % 16 == 0 and n % 8 == 0, (k, n)
    bases = [b for kb in range(k // 32) for b in (32 * kb, 32 * kb + 16)]
    if k % 32:
        bases.append(32 * (k // 32))
    wb = w.to(torch.int64).cpu() & 0xFF
    lane = torch.arange(32)
    g, q = lane // 4, lane % 4
    out = torch.zeros((n // 8, len(bases), 32), dtype=torch.int64)
    for nt in range(n // 8):
        for r, base in enumerate(bases):
            out[nt, r] = sum(wb[base + 4 * q + j, 8 * nt + g] << (8 * j) for j in range(4))
    return out.to(torch.int32).view(torch.int32).to(w.device).contiguous()


def _depthwise_slot(k: int, taps: int):
    """(tap, channel) of k slot k of the depthwise A fragments, or None for a slot with zero weight.

    k-step s (32 slots): slots 4q + j and 16 + 4q + j hold channels j and 4 + j of tap 4s + q. A
    k16 remainder: slots 4q + j hold channel 4q + j of tap 4s, for q < 2.
    """
    s, r = divmod(k, 32)
    if 8 * taps - 32 * s >= 32:
        half, rr = divmod(r, 16)
        q, j = divmod(rr, 4)
        return 4 * s + q, 4 * half + j
    q, j = divmod(r, 4)
    return (4 * s, 4 * q + j) if q < 2 else None


def _depthwise_fragments(dw_w: torch.Tensor, kt: int) -> torch.Tensor:
    """(2 types, C/8 groups, kt, R, 32) B fragments of the block-diagonal depthwise kernels.

    dw_w is (C, type, kt, taps). Group g, type t, and time tap i give the (K, 8) matrix whose row
    k holds, at column j, the weight of channel 8 g + j for the (tap, j) of slot k (`_depthwise_slot`).
    """
    c, taps = dw_w.shape[0], dw_w.shape[-1]
    k = -(-8 * taps // 16) * 16
    out = []
    for t in range(2):
        for g in range(c // 8):
            for i in range(kt):
                m = torch.zeros((k, 8), dtype=torch.int64)
                for row in range(k):
                    slot = _depthwise_slot(row, taps)
                    if slot is not None and slot[0] < taps:
                        m[row, slot[1]] = int(dw_w[8 * g + slot[1], t, i, slot[0]])
                out.append(fragments(m)[0])
    r = out[0].shape[0]
    return torch.stack(out).view(2, c // 8, kt, r, 32).to(dw_w.device).contiguous()


def _contract_orders(e: int, c: int):
    """(rows, cols) of the contract matrix in the kernel's order.

    Row k of the kernel's matrix is expand channel rows[k]: k = 32 kb + 16 h + 4 q + j holds the
    accumulator of n-tile 4 kb + 2 h + j / 2, column 2 q + j % 2. Column n = 8 nt + 2 q + u is
    output channel cols[n] = q C/4 + 2 nt + u.
    """
    k = np.arange(e)
    kb, r = np.divmod(k, 32)
    h, rr = np.divmod(r, 16)
    q, j = np.divmod(rr, 4)
    rows = 8 * (4 * kb + 2 * h + j // 2) + 2 * q + j % 2
    n = np.arange(c)
    nt, rem = np.divmod(n, 8)
    q, u = np.divmod(rem, 2)
    cols = q * (c // 4) + 2 * nt + u
    return rows, cols


def _shift_form(bias, rq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(offset, n) of the rounding-shift form (acc + offset) >> n of power-of-two requants
    rq = 2**(WIDE_SHIFT - n). The offset holds the bias and the rounding half
    (`hardware.requant_adds`)."""
    r = rq.long().cpu().numpy()
    assert (r > 0).all() and not (r & (r - 1)).any(), "a requant is not a power of two"
    b = bias.long().cpu().numpy() if isinstance(bias, torch.Tensor) else bias
    as_tensor = lambda a: torch.from_numpy(a).to(rq.device)
    return as_tensor(requant_adds(b, r)), as_tensor(requant_shifts(r))


def _requant(bias, rq: torch.Tensor) -> torch.Tensor:
    """Rounding-shift requant (acc + offset) >> n of each channel, packed as offset * 256 + n (int32)."""
    off, n = _shift_form(bias, rq)
    assert off.abs().max() < 1 << 23 and n.min() >= 0 and n.max() < 32
    return (off * 256 + n).int().contiguous()


def _pair_requant(bias, rq: torch.Tensor) -> torch.Tensor:
    """(N/2, 4) int32 rows {offset, offset, shift, shift} of each channel pair of a rounding-shift requant."""
    q = _requant(bias, rq).long()
    off, sh = (q >> 8).view(-1, 2), (q & 0xFF).view(-1, 2)
    return torch.cat([off, sh], 1).int().contiguous()


def _monarch(step, requant_contract: bool):
    """(expand fragments, expand requant, contract fragments, contract requant or None) of a step."""
    we, wc = step.expand.dense(), step.contract.dense()
    assert max(we.abs().max(), wc.abs().max()) <= INT8_MAX, "a Monarch product does not fit INT8"
    rows, cols = _contract_orders(*wc.shape)
    eq = _pair_requant(step.expand.bias, step.expand.rq)
    cq = None
    if requant_contract:
        cq = _requant(step.contract.bias, step.contract.rq)
    return fragments(we), eq, fragments(wc[rows][:, cols]), cq


class StepKernel:
    """Constants and launch of one `surface_step`: a trunk step, or the last one with the head (LAST)."""

    def __init__(self, layout: "Layout", step, embed: bool, head=None):
        self.layout, self.embed, self.last = layout, embed, head is not None
        dev = step.dw_w.device
        c = layout.c
        self.dwb = _depthwise_fragments(step.dw_w, 3)
        self.dwq = _requant(0, step.dw_rq)
        self.we, self.eq, self.wc, _ = _monarch(step, False)
        assert step.preadd and (step.skip_mult == step.mult).all(), (
            "the surface residual has one multiplier"
        )
        assert (
            int(step.shift.max()) < 64
            and int(step.skip_shift.max()) < 32
            and int(step.main_shift.max()) < 32
        )
        one = torch.ones_like(step.shift)
        self.res = torch.stack(
            [step.mult, torch.bitwise_left_shift(one, step.skip_shift), torch.bitwise_left_shift(one, step.main_shift),
             step.shift], 1,
        ).int().contiguous()  # fmt: skip
        self.roff = step.offset.long().contiguous()
        # POST64 when some shifted sum (t * M + C) >> k can leave int32, with |t| < 2**26.
        p_max = (RESIDUAL_T_MAX * step.mult.abs() + step.offset.abs()) >> step.shift
        self.post64 = int(p_max.max()) >= 2**31 - 1
        self.ntt = layout.ntl if self.last else layout.ntt
        rows_out = layout.last_rows if self.last else layout.rows
        # A padding row reads site (0, 0): every tap of its stencil stays inside the staged frame.
        site0 = (layout.g + 3) * layout.xs
        self.src = torch.as_tensor(
            np.where(rows_out["pos"] >= 0, rows_out["pos"], site0), dtype=torch.int32, device=dev
        )
        self.dst = torch.as_tensor(layout.rows["pos"], dtype=torch.int32, device=dev)
        if self.last:
            self.rowh = torch.as_tensor(rows_out["head"], dtype=torch.int32, device=dev)
            self.hdwb = _depthwise_fragments(head.dw_w, 2)
            self.hdq = _requant(0, head.dw_rq)
            self.hwe, self.heq, self.hwc, self.hcq = _monarch(head, True)
        else:
            self.rowh = self.hdwb = self.hdq = self.hwe = self.heq = self.hwc = self.hcq = self.dwq
        self.f = layout.frames
        self.mt = 2
        self.minb = 1
        items = self.f * 2 * self.ntt
        # LAST: one warp per head frame and head tile.
        nht = -(-layout.d // TILE) if self.last else 0
        self.nw = max(2 * (c // 8), -(-items // self.mt), self.f * nht)
        # A ring of 2F + 2 slots, or 2F + 1 slots (LATE) when the shared memory does not fit one block.
        props = torch.cuda.get_device_properties(dev)
        self.late = False
        self.defines, self.smem = self._layout_defines()
        if self.smem > smem_limit(dev):
            self.late = True
            self.defines, self.smem = self._layout_defines()
        # Two blocks per SM when their shared memory fits.
        sm = props.shared_memory_per_multiprocessor
        self.minb = 2 if 2 * (self.smem + 1024) <= sm else 1
        self.defines["MINB"] = self.minb
        self.fn = None

    def _layout_defines(self):
        lay = self.layout
        c, e, g, f, xs = lay.c, lay.e, lay.g, self.f, lay.xs
        zs = _stride16(c)
        rc = 2 * (c // 32) + (c % 32) // 16
        re = 2 * (e // 32) + (e % 32) // 16
        rows_out = 32 * self.ntt
        last = self.last
        sizes = [
            ("X", (2 * f + 1 + (not self.late)) * (g + 2) ** 2 * xs),
            ("Z", f * rows_out * zs),
            ("WE", (e // 8) * rc * 32 * 4),
            ("WC", (c // 8) * re * 32 * 4),
            ("EQ", e * 8),
            ("RES", c * 16),
            ("ROFF", c * 8),
            ("SRC", rows_out * 4),
            ("DST", 32 * lay.ntt * 4),
            ("ROWH", rows_out * 4 if last else 0),
            ("EMB", 3 * c if self.embed else 0),
            ("H", (f + 1) * 2 * g * xs if last else 0),
            ("HDW", 2 * (c // 8) * 4 * 32 * 4 if last else 0),
            ("HWE", (e // 8) * rc * 32 * 4 if last else 0),
            ("HWC", (c // 8) * re * 32 * 4 if last else 0),
            ("HDQ", c * 4 if last else 0),
            ("HEQ", e * 8 if last else 0),
            ("HCQ", c * 4 if last else 0),
        ]
        defines, off = {}, 0
        for name, size in sizes:
            defines[f"OFF_{name}"] = off
            off += -(-size // 16) * 16
        defines |= {
            "G": g, "C": c, "E": e, "F": f, "NTT": self.ntt, "NTI": lay.ntt, "NW": self.nw, "MT": self.mt, "MINB": self.minb,
            "EMBED": int(self.embed), "LAST": int(last), "LATE": int(self.late), "POST64": int(self.post64), "D": lay.d,
            "COL": lay.column, "XS": xs, "ZS": zs,
        }  # fmt: skip
        return defines, off

    def __call__(self, x: torch.Tensor, b: int, t: int) -> torch.Tensor:
        """x: codes (B, T, S) int8 (embed) or activations (B, T, rows, C) int8.

        Returns the activations (B, T, rows, C) int8, or the pool sums (B, T - 1, C) int32 (LAST).
        """
        c = self.layout.c
        if self.last:
            # Several head tiles (d > 16) add to the pool sums.
            new = torch.zeros if self.layout.d > TILE else torch.empty
            out = new((b, max(t - 1, 0), c), dtype=torch.int32, device=x.device)
        else:
            out = torch.empty((b, t, 32 * self.ntt, c), dtype=torch.int8, device=x.device)
        if self.fn is None:
            self.fn = runtime.function(x.device, "surface_step", self.defines, _SRC, self.smem)
        tch = self.layout.chunk(b, t)
        runtime.launch(
            self.fn, (-(-t // tch), b),
            [x, out, self.layout.emb, self.src, self.dst, self.rowh, self.dwb, self.dwq, self.we, self.eq,
             self.wc, self.res, self.roff, self.hdwb, self.hdq, self.hwe, self.heq, self.hwc, self.hcq],
            [t, tch], x.device, self.smem, 32 * self.nw,
        )  # fmt: skip
        return out


class Layout:
    """Row order of the surface activations: the sites of each target type, in tiles of 16 rows.

    `rows` covers every site of the (d+1) x (d+1) grid; `last_rows` covers the two grid columns
    that the head reads. Each is a dict of arrays: the site of each row (-1 for padding), its
    offset in a staged frame ("pos", -1 for padding), and for `last_rows` its offset in the head
    frame ("head").
    """

    def __init__(self, q, frames: int = 2):
        self.d, self.column = q.code[0], q.column
        self.g = g = self.d + 1
        self.c = q.embedding.shape[1]
        self.e = q.head.expand.dense().shape[1]
        self.frames = frames
        self.xs = xs = _site_stride(self.c)
        ttype = np.asarray(q.steps[0].target_type.cpu())
        y, x = np.divmod(np.arange(g * g), g)

        def rows(sites, ntiles, head=False):
            out = []
            for t in range(2):
                own = [s for s in sites if ttype[s] == t]
                out += own + [-1] * (ntiles * TILE - len(own))
            site = np.array(out)
            pos = np.where(site >= 0, ((y[site] + 1) * (g + 2) + x[site] + 1) * xs, -1)
            rec = {"site": site, "pos": pos}
            if head:
                rec["head"] = np.where(site >= 0, (2 * y[site] + x[site] - self.column) * xs, -1)
            return rec

        self.ntt = int(-(-np.bincount(ttype, minlength=2).max() // TILE))
        self.rows = rows(range(g * g), self.ntt)
        cols = [s for s in range(g * g) if x[s] in (self.column, self.column + 1)]
        self.ntl = int(-(-np.bincount(ttype[cols], minlength=2).max() // TILE))
        self.last_rows = rows(cols, self.ntl, head=True)
        self.emb = q.embedding.to(torch.int8).contiguous()
        self.sms = num_sms(q.embedding.device)

    def chunk(self, b: int, t: int) -> int:
        """Output frames per block, a multiple of `frames`: about 4 waves of blocks, at least 8 frames each."""
        n = max(1, min(-(-t // 8), -(-4 * self.sms // b)))
        f = self.frames
        return -(-(-(-t // n)) // f) * f  # noqa: B002  # nested ceiling divisions


class TailKernel:
    """The fp32 surface tail of `QuantizedDecoder.tail` as one kernel, bitwise equal."""

    @staticmethod
    def _smem(c: int, m: int, h: int) -> int:
        n = m * (c + 1) + 3 * h * (m + 1) + 3 * h * (h + 1) + m + 6 * h + h + 2 + 2048
        return (n + 4 * (max(c, m) + h)) * 4

    @staticmethod
    def supports(q) -> bool:
        """Return True when the kernel handles this tail: 32 hidden units, parameters in shared memory."""
        (m, c), h = q.pre_gru_weight.shape, q.gru_weight_hh.shape[1]
        limit = smem_limit(q.pre_gru_weight.device)
        return h == 32 and TailKernel._smem(c, m, h) <= limit

    def __init__(self, q):
        from cascade.model.quant.qat import SIG_STEP, TANH_STEP

        (self.m, self.c), self.h = q.pre_gru_weight.shape, q.gru_weight_hh.shape[1]

        def pad(w):
            return torch.nn.functional.pad(w.float(), (0, 1)).flatten()

        self.params = torch.cat(
            [pad(q.pre_gru_weight), pad(q.gru_weight_ih), pad(q.gru_weight_hh)]
            + [
                t.float().flatten()
                for t in (
                    q.pre_gru_bias, q.gru_bias_ih, q.gru_bias_hh, q.readout_weight, q.readout_bias,
                    q.dequant_scale, q.sig_table, q.tanh_table,
                )
            ]
        ).contiguous()  # fmt: skip
        self.defines = {
            "C": self.c,
            "M": self.m,
            "H": self.h,
            "SIG_STEP": f"{SIG_STEP}.f",
            "TANH_STEP": f"{TANH_STEP}.f",
        }
        self.smem = self._smem(self.c, self.m, self.h)
        self.fn = None

    def __call__(
        self, pooled: torch.Tensor, h0: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """pooled: int32 pool sums (B, T, C). Returns fp32 logits (B, T) and the final GRU state
        (B, H). The state starts at h0, zero by default."""
        b, t, _ = pooled.shape
        out = torch.empty((b, t), dtype=torch.float32, device=pooled.device)
        state = _start_state(h0, b, self.h, pooled.device)
        if b * t == 0:
            return out, state
        if self.fn is None:
            self.fn = runtime.function(
                pooled.device, "surface_tail", self.defines, _TAIL_SRC, self.smem
            )
        sms = num_sms(pooled.device)
        grid = min(-(-b // 4), sms * 8)
        runtime.launch(
            self.fn,
            (grid, 1),
            [pooled.contiguous(), out, state, self.params],
            [b, t],
            pooled.device,
            self.smem,
            128,
        )
        return out, state


def _start_state(h0: torch.Tensor | None, n: int, h: int, device) -> torch.Tensor:
    """A fp32 GRU state (n, h) for a tail kernel to read and overwrite: a copy of h0, or zeros."""
    if h0 is None:
        return torch.zeros((n, h), dtype=torch.float32, device=device)
    return h0.to(device=device, dtype=torch.float32).clone().contiguous()


class _PaddedMap(SimpleNamespace):
    """A Monarch map of `_padded`: its padded dense matrix, bias, and requant rq if it has one."""

    def __init__(self, matrix: torch.Tensor, **kw):
        super().__init__(matrix=matrix, **kw)

    def dense(self) -> torch.Tensor:
        return self.matrix


def _padded(q):
    """q with its channels zero-padded to a multiple of 16, the k-chunk of the mma tiles (C = 24).

    The result holds what the kernels read. An extra channel has zero depthwise weights,
    embedding, Monarch rows and columns, contract bias, and residual offset, and the requants
    of channel 0, so it stays zero and adds nothing to the real channels.
    `SurfaceKernels.pooled` drops the extra channels. When C is a multiple of 16, the result is q.
    """
    c = q.embedding.shape[1]
    cp = -(-c // 16) * 16
    if cp == c:
        return q
    n = cp - c

    def zeros(t, dim=0):
        return torch.cat([t, t.new_zeros(*t.shape[:dim], n, *t.shape[dim + 1 :])], dim)

    def ch0(t):
        return torch.cat([t, t[:1].expand(n, *t.shape[1:])])

    def step(s):
        e, k = s.expand, s.contract
        out = SimpleNamespace(
            dw_w=zeros(s.dw_w), dw_rq=ch0(s.dw_rq), target_type=s.target_type, preadd=getattr(s, "preadd", False),
            expand=_PaddedMap(zeros(e.dense()), bias=e.bias, rq=e.rq),
            contract=_PaddedMap(zeros(k.dense(), 1), bias=zeros(k.bias)),
        )  # fmt: skip
        if hasattr(k, "rq"):
            out.contract.rq = ch0(k.rq)
        if s.residual:
            for name in ("skip_mult", "mult", "skip_shift", "main_shift", "shift"):
                setattr(out, name, ch0(getattr(s, name)))
            out.offset = zeros(s.offset)
        return out

    return SimpleNamespace(
        kind=q.kind, code=q.code, column=q.column, embedding=zeros(q.embedding, 1),
        steps=[step(s) for s in q.steps], head=step(q.head),
    )  # fmt: skip


def _frames(q):
    """Frames per pass F of the padded decoder q: 2, else 1 when the shared memory of F = 2 does
    not fit one block. None when neither fits.
    """
    limit = smem_limit(q.embedding.device)
    for f in (2, 1):
        lay = Layout(q, f)
        kernels = [
            StepKernel(lay, q.steps[-1], len(q.steps) == 1, q.head),
            StepKernel(lay, q.steps[0], True),
        ]
        if max(k.smem for k in kernels) <= limit and max(k.nw for k in kernels) <= 32:
            return f
    return None


def supported(q) -> bool:
    """Return True when the kernels handle this surface decoder.

    C must be a multiple of 8 (`_padded` pads it to a multiple of 16), the expand width a
    multiple of 16, every Monarch product must fit INT8, and the shared memory must fit one block
    (`_frames`).
    """
    if (
        q.kind != "surface"
        or not q.embedding.is_cuda
        or not runtime.available()
        or not len(q.steps)
    ):
        return False
    if q.embedding.shape[1] % 8:
        return False
    q = _padded(q)
    c = q.embedding.shape[1]
    e = q.head.expand.dense().shape[1]
    if c % 16 or e % 16:
        return False
    for s in [*q.steps, q.head]:
        if max(s.expand.dense().abs().max(), s.contract.dense().abs().max()) > INT8_MAX:
            return False
    return _frames(q) is not None


class SurfaceKernels:
    """The integer surface decoder as one kernel per trunk step (the last with the head) and a tail kernel."""

    def __init__(self, q):
        self.tail = TailKernel(q) if TailKernel.supports(q) else None
        self.c = q.embedding.shape[1]
        q = _padded(q)
        self.layout = lay = Layout(q, _frames(q))
        n = len(q.steps)
        self.steps = [
            StepKernel(lay, s, i == 0, q.head if i == n - 1 else None)
            for i, s in enumerate(q.steps)
        ]

    def pooled(self, x: torch.Tensor) -> torch.Tensor:
        """Integer pool sums (B, T-1, C) int32 of syndrome codes x (B, T, d+1, d+1) or (B, T, S)."""
        b, t = x.shape[:2]
        h = x.flatten(2).to(torch.int8).contiguous()
        for k in self.steps:
            h = k(h, b, t)
        return h if h.shape[-1] == self.c else h[..., : self.c].contiguous()
