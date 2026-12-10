"""CUDA kernel for the forward row part of a fused step (`fused`) under bf16 autocast.

The kernel computes the row part of `step.Step.forward` after the convolution:

    z   = q(dw * gain; s1, -128) + shift                (rounded to bf16)
    e   = qleaky(z @ De + be; s2)                       (z @ De rounded to bf16)
    m   = e @ Dc                                        (rounded to bf16)
    out = clamp(round(m / s_out))

qleaky is the leaky quantizer of `quant.qat.ActQuant` (slope 1/8): r = round(v / s2) clamped
above at 127, then a negative r becomes floor(r / 8), at least -128.

The kernel writes the INT8 codes out, and y = out * s_out only with WRITE_Y. With POST (a residual
step), it writes m instead. Each warp then also writes the per-channel sum and sum of squares of
its rows of y = x + m, with x = codes * s_in and y in fp32: the batch statistics of the post-norm.
Each warp keeps a 16-row tile in the register layout of mma.m16n8k16. The products and roundings
follow the forward stages of `row_bwd`. Each block of WARPS warps walks tiles of 16 WARPS rows.

A width whose k dimension is not whole k-chunks of 16 (C = 40, 72) pads it with zeros. At a WIDE
width (C = 128), each warp loads its dw rows from global memory into registers and writes m from
registers; without POST, it also writes m for the backward (`row_bwd_wide`). The post-norm statistics
of a WIDE width sum over 12 warps per block.
"""

import torch

from cascade.model.kernels import runtime
from cascade.model.kernels.runtime import num_sms

_SRC = (
    runtime.HDR
    + r"""
// C channels and E = 2C expand channels, set by the wrapper.
// WARPS warps per block, set by the wrapper only when not 4. A block walks tiles of TROWS rows.
#ifndef WARPS
#define WARPS 4
#endif
#ifndef WIDE
#define WIDE 0
#endif
// QT (WIDE, C = 128): a warp loads dw and stores m in 16-byte chunks per lane, and transposes
// them within each quad of lanes from and to the mma layout.
#define QT (WIDE && C == 128)
// STREAM (WIDE, C = 128): each 16-column chunk of e adds its product with Dc to m as soon as it
// is formed. The warp keeps m in fp32 instead of e in bf16, and the quantizer of e overlaps the
// products.
#define STREAM (WIDE && C == 128)
#define TROWS (16 * WARPS)
#define CP ((C + 15) / 16 * 16)  // C padded to whole k-chunks (C = 72: 80)
#define SC (CP + 8)  // row stride in bf16 of C-wide tiles in shared memory
#define SE (E + 8)   // row stride of E-wide tiles
// Byte b of row lr of a codes or out tile. A WIDE row of C = 128 codes is one bank sweep, so the
// 16-byte chunks XOR-swizzle by lr % 8 and the reads in the mma layout have no bank conflicts.
#if WIDE && C == 128
#define COFF(lr, b) ((lr) * C + (((((b) >> 4) ^ ((lr) & 7)) << 4) | ((b) & 15)))
#else
#define COFF(lr, b) ((lr) * C + (b))
#endif
#define NJ (C / 8)   // 8-column blocks of a C-wide tile
#define NK (CP / 16) // 16-column k-chunks of a C-wide tile
#define NE (E / 8)   // 8-column blocks of an E-wide tile
// Bytes per copy of a row of codes: a row of C = 72 codes is 4.5 chunks of 16 bytes, so its rows
// align only to 8 bytes.
#define CQ (C % 16 ? 8 : 16)
// The swizzle of the 16-byte chunks of a dw row: the reads in the mma layout have no bank
// conflicts.
#if C == 48 || C == 16
#define SWZ(i) (((i) >> 2) & 1)
#elif C == 72 || C == 40
#define SWZ(i) 0
#elif C == 64 || C == 128
#define SWZ(i) ((i) & 7)
#else
#define SWZ(i) (((i) >> 1) & 3)
#endif

// The leaky code of v, exactly as fmaxf(fmaxf(c, floorf(c / 8)), -128) with
// c = fminf(rintf(v), 127), in integer operations. The bits b of v + 1.5 2^23 are K + rint(v)
// for |v| < 2^22, and b orders as v does (a larger |v| keeps its side of K). The clamp of b to rint(v) >= -1024 keeps b > 0; then
// K + floor(c / 8) = (b >> 3) + K - K / 8, which reaches -128 at c = -1024.
__device__ __forceinline__ float qleaky(float v) {
    const int K = 0x4B400000;
    const int b = max(__float_as_int(__fadd_rn(v, 12582912.f)), K - 1024);
    return __int_as_float(min(max(b, (b >> 3) + (K - K / 8)), K + 127)) - 12582912.f;
}
// A copy of CQ bytes.
__device__ __forceinline__ void cpq(void* dst, const void* src, bool valid) {
    if (CQ == 16) cp16(dst, src, valid);
    else cp8(dst, src, valid);
}
// The transpose of the 4 x 4 words w[k] of the 4 lanes q of a quad: lane q receives word q of
// lane k in w[k]. Each step swaps the off-diagonal 2 x 2 blocks of one lane bit.
__device__ __forceinline__ void tr4(unsigned (&w)[4], int q) {
#pragma unroll
    for (int m = 2; m >= 1; m >>= 1) {
        const bool up = q & m;
#pragma unroll
        for (int c = 0; c < 4; c++) {
            if (c & m) continue;
            const unsigned recv = __shfl_xor_sync(0xffffffffu, up ? w[c] : w[c | m], m);
            if (up) w[c] = recv;
            else w[c | m] = recv;
        }
    }
}

// Shared memory, in bytes: De, Dc, the per-channel vectors, the dw and codes tiles, the out
// tile (INT8 codes, or m in bf16 with POST). WIDE keeps no dw tile, and with POST no out tile.
// De has CP rows and Dc CP columns; the padding (C = 72) holds zeros.
#define OFS_DC (CP * SE * 2)
#define OFS_V (OFS_DC + E * SC * 2)
#define OFS_DW (OFS_V + (2 * C + E) * 4)
#define OFS_CO (OFS_DW + (WIDE ? 0 : TROWS * C * 2))
#define OFS_OUT (OFS_CO + (WIDE && !POST ? 0 : TROWS * C))

// POST: m_p receives m, and st_p[WARPS * block + warp] = (sum, sum of squares) of the warp's
// rows of y = x + m, per channel. WIDE without POST: m_p also receives m.
extern "C" __global__ void __launch_bounds__(32 * WARPS, MINB) rowfwd(
        const unsigned short* __restrict__ dw_p, const signed char* __restrict__ codes_p, float* __restrict__ y_p,
        signed char* __restrict__ out_p, const float* __restrict__ vec_p, const float* __restrict__ scal_p,
        const unsigned short* __restrict__ de_p, const unsigned short* __restrict__ dc_p,
        unsigned short* __restrict__ m_p, float* __restrict__ st_p, int M) {
    extern __shared__ __align__(16) unsigned char smem[];
    unsigned short* sDe = (unsigned short*)smem;
    unsigned short* sDc = (unsigned short*)(smem + OFS_DC);
    float* sv = (float*)(smem + OFS_V);  // gain (C), shift (C), be (E)
    unsigned short* bDW = (unsigned short*)(smem + OFS_DW);
    unsigned char* bCO = smem + OFS_CO;
    unsigned char* bOut = smem + OFS_OUT;
    unsigned short* bM = (unsigned short*)bOut;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, q = lane & 3;
#if WIDE
    // POST: the warp's sums of y (s = 0) and y^2 (s = 1) over its rows, at column 8 (nb + h) + 2q + p,
    // with (h, s, p) the bits of g, in sacc[nb / 2]. The warp sums each step's rows across its
    // lanes, so a thread keeps one sum per pair of n-blocks.
    float sacc[NJ / 2];
#pragma unroll
    for (int i = 0; i < NJ / 2; i++) sacc[i] = 0.f;
#else
    // POST: the thread's sums of y and y^2 over its rows, at columns 8j + 2q + p.
    float ssum[NJ][2], ssq[NJ][2];
#pragma unroll
    for (int j = 0; j < NJ; j++)
#pragma unroll
        for (int p = 0; p < 2; p++) { ssum[j][p] = 0.f; ssq[j][p] = 0.f; }
#endif
    // Each warp copies rows 16 warp.. of a tile: dw (16-byte chunks swizzled so the reads
    // in the mma layout have no bank conflicts), and the skip codes.
    auto load = [&](int st) {
#pragma unroll
        for (int t = 0; t < (WIDE ? 0 : (C + 15) / 16); t++) {
            const int k = lane + 32 * t, i = k / NJ, c = k % NJ, lr = warp * 16 + i;
            const long row = (long)st * TROWS + lr;
            const bool ok = row < M;
            if (C % 16 == 0 || k < 2 * C) cp16(bDW + lr * C + ((c ^ SWZ(i)) << 3), dw_p + (ok ? row : 0) * C + 8 * c, ok);
        }
        if (POST) {
            // 16 rows of C / CQ chunks of CQ codes.
#pragma unroll
            for (int t = 0; t < (16 * C / CQ + 31) / 32; t++) {
                const int k = lane + 32 * t, i = k / (C / CQ), c = k % (C / CQ), lr = warp * 16 + i;
                const long row = (long)st * TROWS + lr;
                const bool ok = row < M;
                if (16 * C / CQ % 32 == 0 || k < 16 * C / CQ)
                    cpq(bCO + COFF(lr, CQ * c), codes_p + (ok ? row : 0) * C + CQ * c, ok);
            }
        }
    };
    const int nsteps = (M + TROWS - 1) / TROWS;
    if (blockIdx.x < nsteps) load(blockIdx.x);
    cp_commit();
#if WIDE
    // dw of the thread's rows lr0 and lr0 + 8 (see below) of step st, as dwu reads it from the tile.
    // With QT, lane q loads the 16-byte chunks 4i + q of each row: dwn[4i + k][r] holds word k of
    // chunk 4i + q, and a transpose within the quad (tr4) gives the mma layout at use.
    unsigned dwn[NJ][2];
    auto load_regs = [&](int st) {
#pragma unroll
        for (int r = 0; r < 2; r++) {
            const long row = (long)st * TROWS + warp * 16 + g + 8 * r;
#if QT
#pragma unroll
            for (int i = 0; i < NJ / 4; i++) {
                const uint4 w = row < M ? __ldg((const uint4*)&dw_p[row * C + 8 * (4 * i + q)]) : make_uint4(0u, 0u, 0u, 0u);
                dwn[4 * i][r] = w.x;
                dwn[4 * i + 1][r] = w.y;
                dwn[4 * i + 2][r] = w.z;
                dwn[4 * i + 3][r] = w.w;
            }
#else
#pragma unroll
            for (int j = 0; j < NJ; j++)
                dwn[j][r] = row < M ? __ldg((const unsigned*)&dw_p[row * C + 8 * j + 2 * q]) : 0u;
#endif
        }
    };
    if (blockIdx.x < nsteps) load_regs(blockIdx.x);
#endif
    // De and Dc in 16-byte chunks of 8 values (C and E are multiples of 8).
    for (int i = threadIdx.x; i < C * E / 8; i += 32 * WARPS) {
        const int de = 8 * i, dc = 8 * i;
        *(uint4*)&sDe[(de / E) * SE + de % E] = __ldg((const uint4*)&de_p[de]);
        *(uint4*)&sDc[(dc / C) * SC + dc % C] = __ldg((const uint4*)&dc_p[dc]);
    }
    for (int i = threadIdx.x; i < (CP - C) * E; i += 32 * WARPS) {
        sDe[(C + i / E) * SE + i % E] = 0;
        sDc[(i % E) * SC + C + i / E] = 0;
    }
    for (int i = threadIdx.x; i < 2 * C + E; i += 32 * WARPS) sv[i] = vec_p[i];
    const float s1 = scal_p[0], s2 = scal_p[1], s_in = scal_p[2], s_out = scal_p[3];
    const float rs1 = rcp(s1), rs2 = rcp(s2), rso = rcp(s_out);
#define GAIN(j, p) sv[8 * (j) + 2 * q + (p)]
#define SHIFT(j, p) sv[C + 8 * (j) + 2 * q + (p)]
#define BE(j, p) sv[2 * C + 8 * (j) + 2 * q + (p)]
    __syncthreads();
    const int lr0 = warp * 16 + g;  // local rows lr0 and lr0 + 8
    for (int step = blockIdx.x; step < nsteps; step += gridDim.x) {
        const int next = step + gridDim.x;
        cp_wait();
        __syncwarp();
        // z = q(dw * gain; s1, -128) + shift as bf16 A fragments.
        unsigned dwu[NJ][2], za[NK][4];
        unsigned short cus[NJ][2];
#pragma unroll
        for (int j = 0; j < NJ; j++)
#pragma unroll
            for (int r = 0; r < 2; r++) {
#if QT
                if (j % 4 == 0) {
                    unsigned w[4] = {dwn[j][r], dwn[j + 1][r], dwn[j + 2][r], dwn[j + 3][r]};
                    tr4(w, q);
#pragma unroll
                    for (int k = 0; k < 4; k++) dwu[j + k][r] = w[k];
                }
#elif WIDE
                dwu[j][r] = dwn[j][r];
#else
                dwu[j][r] = *(const unsigned*)&bDW[(lr0 + 8 * r) * C + ((j ^ SWZ(g)) << 3) + 2 * q];
                cus[j][r] = POST ? *(const unsigned short*)&bCO[(lr0 + 8 * r) * C + 8 * j + 2 * q] : 0;
#endif
            }
#if !WIDE
        __syncwarp();
        if (next < nsteps) load(next);
        cp_commit();
#endif
#pragma unroll
        for (int j = 0; j < NJ; j++)
#pragma unroll
            for (int r = 0; r < 2; r++) {
                const unsigned u = dwu[j][r];
                float z[2];
#pragma unroll
                for (int p = 0; p < 2; p++) {
                    const float a = (p ? hi16(u) : lo16(u)) * GAIN(j, p);
                    const float c1 = clamp8(rnd(fdiv(a, rs1)));
                    z[p] = fmaf(c1, s1, SHIFT(j, p));
                }
                za[j >> 1][(j & 1) * 2 + r] = pack(z[0], z[1]);
            }
        // C = 72: the last k-chunk is half padding.
        if (NJ & 1) za[NK - 1][2] = za[NK - 1][3] = 0u;
#if STREAM
        // e = qleaky(z @ De + be; s2), one 16-column chunk at a time; each chunk then adds its
        // product with Dc to the fp32 sums of m. Every sum runs over its k-chunks in order, so m
        // matches the order below.
        float macc[NJ][4];
#pragma unroll
        for (int j = 0; j < NJ; j++)
#pragma unroll
            for (int k = 0; k < 4; k++) macc[j][k] = 0.f;
#pragma unroll
        for (int ck = 0; ck < E / 16; ck++) {
            // The next dw, into the registers that dw held.
            if (ck == 4 && next < nsteps) load_regs(next);
            float d[2][4];
#pragma unroll
            for (int k = 0; k < 4; k++) { d[0][k] = 0.f; d[1][k] = 0.f; }
#pragma unroll
            for (int kk = 0; kk < NK; kk++) {
                unsigned b[4];
                b_kn(b, sDe, SE, 16 * kk, 16 * ck, lane);
                mma(d[0], za[kk], b[0], b[1]);
                mma(d[1], za[kk], b[2], b[3]);
            }
            unsigned ec[4];
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const unsigned pp[2] = {pack(d[h][0], d[h][1]), pack(d[h][2], d[h][3])};
                float ev[4];
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    const unsigned u = pp[k >> 1];
                    ev[k] = qleaky(fdiv(((k & 1) ? hi16(u) : lo16(u)) + BE(2 * ck + h, k & 1), rs2)) * s2;
                }
                ec[h * 2] = pack(ev[0], ev[1]);
                ec[h * 2 + 1] = pack(ev[2], ev[3]);
            }
#pragma unroll
            for (int nb = 0; nb < NJ; nb += 2) {
                unsigned b[4];
                b_kn(b, sDc, SC, 16 * ck, 8 * nb, lane);
                mma(macc[nb], ec, b[0], b[1]);
                mma(macc[nb + 1], ec, b[2], b[3]);
            }
        }
#else
        // e = qleaky(z @ De + be; s2) as A fragments.
        unsigned ea[E / 16][4];
#pragma unroll
        for (int nb = 0; nb < NE; nb += 2) {
            float d[2][4];
#pragma unroll
            for (int k = 0; k < 4; k++) { d[0][k] = 0.f; d[1][k] = 0.f; }
#pragma unroll
            for (int kk = 0; kk < NK; kk++) {
                unsigned b[4];
                b_kn(b, sDe, SE, 16 * kk, 8 * nb, lane);
                mma(d[0], za[kk], b[0], b[1]);
                mma(d[1], za[kk], b[2], b[3]);
            }
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const int n = nb + h;
                const unsigned pp[2] = {pack(d[h][0], d[h][1]), pack(d[h][2], d[h][3])};
                float ev[4];
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    const unsigned u = pp[k >> 1];
                    ev[k] = qleaky(fdiv(((k & 1) ? hi16(u) : lo16(u)) + BE(n, k & 1), rs2)) * s2;
                }
                ea[n >> 1][(n & 1) * 2] = pack(ev[0], ev[1]);
                ea[n >> 1][(n & 1) * 2 + 1] = pack(ev[2], ev[3]);
            }
        }
#if WIDE
        // The next dw, into the registers that z held. The epilogue reads the codes from the tile;
        // the next codes load after it.
        if (next < nsteps) load_regs(next);
#endif
#endif
        // m = e @ Dc as bf16 pairs, then the output codes. With QT, mq[r][k] keeps m of n-block
        // 4 (nb / 4) + k until the warp stores the 4 n-blocks.
#if QT
        unsigned mq[2][4];
#endif
#pragma unroll
        for (int nb = 0; nb < NJ; nb += 2) {
#if STREAM
            float d0[4], d1[4];
#pragma unroll
            for (int k = 0; k < 4; k++) { d0[k] = macc[nb][k]; d1[k] = macc[nb + 1][k]; }
#else
            float d0[4] = {0.f, 0.f, 0.f, 0.f}, d1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int kk = 0; kk < E / 16; kk++) {
                unsigned b[4];
                b_kn(b, sDc, SC, 16 * kk, 8 * nb, lane);
                mma(d0, ea[kk], b[0], b[1]);
                // An odd NJ (C = 72) leaves the last pair one n-block.
                if (nb + 1 < NJ) mma(d1, ea[kk], b[2], b[3]);
            }
#endif
            const long row0 = (long)step * TROWS + lr0;
#if POST && WIDE
            float v[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};  // index 4h + 2s + p
#endif
#pragma unroll
            for (int h = 0; h < 2 - (nb + 1 == NJ); h++) {
                const int j = nb + h;
                const float* d = h ? d1 : d0;
#pragma unroll
                for (int r = 0; r < 2; r++) {
                    const unsigned mp = pack(d[2 * r], d[2 * r + 1]);
                    const long row = row0 + 8 * r;
#if POST
                    // y = x + m = codes * s_in + m (one fma), over the rows below M.
#if WIDE
                    const unsigned short cu = *(const unsigned short*)&bCO[COFF(lr0 + 8 * r, 8 * j + 2 * q)];
#else
                    const unsigned short cu = cus[j][r];
#endif
#if QT
                    mq[r][j & 3] = mp;
#elif WIDE
                    if (row < M) *(unsigned*)&m_p[row * C + 8 * j + 2 * q] = mp;
#else
                    *(unsigned*)&bM[(lr0 + 8 * r) * C + 8 * j + 2 * q] = mp;
#endif
                    if (row < M) {
#pragma unroll
                        for (int p = 0; p < 2; p++) {
                            const float y = fmaf(i8f(cu, p), s_in,
                                                 p ? hi16(mp) : lo16(mp));
#if WIDE
                            v[4 * h + p] += y;
                            v[4 * h + 2 + p] = fmaf(y, y, v[4 * h + 2 + p]);
#else
                            ssum[j][p] += y;
                            ssq[j][p] = fmaf(y, y, ssq[j][p]);
#endif
                        }
                    }
#else
                    float o[2];
#pragma unroll
                    for (int p = 0; p < 2; p++) o[p] = clamp8(rnd(fdiv(p ? hi16(mp) : lo16(mp), rso)));
                    const int lr = lr0 + 8 * r;
                    *(unsigned short*)&bOut[COFF(lr, 8 * j + 2 * q)] =
                        (unsigned short)(((unsigned)(int)o[0] & 0xffu) | (((unsigned)(int)o[1] & 0xffu) << 8));
                    if (WRITE_Y && row < M)
                        *(float2*)&y_p[row * C + 8 * j + 2 * q] = make_float2(o[0] * s_out, o[1] * s_out);
#if QT
                    mq[r][j & 3] = mp;
#else
                    if (WIDE && row < M) *(unsigned*)&m_p[row * C + 8 * j + 2 * q] = mp;
#endif
#endif
                }
            }
#if POST && WIDE
            // Sum v over the 8 lanes of the same q, halving it at each level: lane g keeps index g.
#pragma unroll
            for (int lv = 2; lv >= 0; lv--) {
                const bool up = (g >> lv) & 1;
#pragma unroll
                for (int i = 0; i < (1 << lv); i++) {
                    const float keep = up ? v[i + (1 << lv)] : v[i], send = up ? v[i] : v[i + (1 << lv)];
                    v[i] = keep + __shfl_xor_sync(0xffffffffu, send, 4 << lv);
                }
            }
            sacc[nb / 2] += v[0];
#endif
#if QT
            // Lane q stores the 8 columns of n-block nb - 2 + q of each row.
            if (nb % 4 == 2)
#pragma unroll
                for (int r = 0; r < 2; r++) {
                    tr4(mq[r], q);
                    if (row0 + 8 * r < M)
                        *(uint4*)&m_p[(row0 + 8 * r) * C + 8 * (nb - 2 + q)] = make_uint4(mq[r][0], mq[r][1], mq[r][2], mq[r][3]);
                }
#endif
        }
        __syncwarp();
#if POST && WIDE
#elif POST
        // The warp's 16 rows of m, 16 bytes per chunk.
#pragma unroll
        for (int t = 0; t < (C + 15) / 16; t++) {
            const int k = lane + 32 * t, i = k / (C / 8), c = k % (C / 8), lr = warp * 16 + i;
            const long row = (long)step * TROWS + lr;
            if ((C % 16 == 0 || k < 2 * C) && row < M) *(uint4*)&m_p[row * C + 8 * c] = *(const uint4*)&bM[lr * C + 8 * c];
        }
#else
        // The warp's 16 rows of codes, CQ bytes per lane.
#pragma unroll
        for (int t = 0; t < (16 * C / CQ + 31) / 32; t++) {
            const int k = lane + 32 * t, i = k / (C / CQ), c = k % (C / CQ), lr = warp * 16 + i;
            const long row = (long)step * TROWS + lr;
            if ((16 * C / CQ % 32 == 0 || k < 16 * C / CQ) && row < M) {
                if (CQ == 16) *(uint4*)&out_p[row * C + 16 * c] = *(const uint4*)&bOut[COFF(lr, 16 * c)];
                else *(uint2*)&out_p[row * C + 8 * c] = *(const uint2*)&bOut[COFF(lr, 8 * c)];
            }
        }
#endif
        __syncwarp();
#if WIDE && POST
        if (next < nsteps) load(next);
        cp_commit();
#endif
    }
#if POST && WIDE
    float* st = st_p + ((long)blockIdx.x * WARPS + warp) * 2 * C;
#pragma unroll
    for (int i = 0; i < NJ / 2; i++) st[((g >> 1) & 1) * C + 8 * (2 * i + (g >> 2)) + 2 * q + (g & 1)] = sacc[i];
#elif POST
    // Sums over the warp's rows: lanes with the same q hold the same columns.
    float* st = st_p + ((long)blockIdx.x * WARPS + warp) * 2 * C;
#pragma unroll
    for (int j = 0; j < NJ; j++)
#pragma unroll
        for (int p = 0; p < 2; p++) {
#pragma unroll
            for (int o = 4; o < 32; o <<= 1) {
                ssum[j][p] += __shfl_xor_sync(0xffffffffu, ssum[j][p], o);
                ssq[j][p] += __shfl_xor_sync(0xffffffffu, ssq[j][p], o);
            }
            if (g == 0) {
                st[8 * j + 2 * q + p] = ssum[j][p];
                st[C + 8 * j + 2 * q + p] = ssq[j][p];
            }
        }
#endif
}
"""
)

# Per widths (C, E) of the row kernels: blocks per SM of the persistent grid, also the MINB of
# the launch bounds.
BLOCKS = {
    (16, 32): 4, (32, 64): 4, (40, 80): 3, (48, 96): 3, (64, 128): 2, (72, 144): 2, (128, 256): 1,
}  # fmt: skip
# Warps per block, where not 4.
WARPS = {(128, 256): 12}
# Widths without dw tiles (WIDE). Without POST, the kernel there also writes m for the backward.
WIDE = {(128, 256)}


def _launch_of(c: int, e: int) -> tuple[int, int, int]:
    """(blocks per SM, MINB, warps) of a launch."""
    return BLOCKS[c, e], BLOCKS[c, e], _warps(c, e)


def _warps(c: int, e: int) -> int:
    return WARPS.get((c, e), 4)


def _defines(c: int, e: int, minb: int, post: bool, write_y: bool, warps: int = 0) -> dict:
    """Return the defines of the kernel. WARPS appears only where it is not 4, WIDE only where set.
    warps replaces `WARPS` of the width when set.
    """
    defines = {"MINB": minb, "POST": int(post), "WRITE_Y": int(write_y), "C": c, "E": e}
    warps = warps or _warps(c, e)
    if warps != 4:
        defines["WARPS"] = warps
    if (c, e) in WIDE:
        defines["WIDE"] = 1
    return defines


def smem(c: int, e: int, post: bool = False, warps: int = 0) -> int:
    """Shared memory in bytes: De, Dc, the per-channel vectors, the dw, codes, and out tiles. WIDE
    keeps one tile of a byte per value: the codes with POST, the output codes without. warps
    replaces `WARPS` of the width when set.
    """
    rows = 16 * (warps or _warps(c, e))
    tiles = 1 if (c, e) in WIDE else 2 + 1 + 1 + post
    cp = -(-c // 16) * 16  # C padded to whole k-chunks
    return 2 * (cp * (e + 8) + e * (cp + 8)) + 4 * (2 * c + e) + rows * c * tiles


def _launch(dw, ptrs, post, write_y):
    """Launch the kernel; ptrs are the tensors of its arguments."""
    n = dw.numel() // dw.shape[-1]
    c, e = ptrs[6].shape
    blocks, minb, warps = _launch_of(c, e)
    nprog = blocks * num_sms(dw.device)
    size = smem(c, e, post, warps)
    fn = runtime.function(
        dw.device, "rowfwd", _defines(c, e, minb, post, write_y, warps), _SRC, size
    )
    runtime.launch(fn, (nprog, 1), ptrs, [n], dw.device, size, 32 * warps)


def _m_out(dw, de):
    """The m output of `row_forward`: bf16 at a WIDE width, for the backward; elsewhere empty."""
    return torch.empty_like(dw) if tuple(de.shape) in WIDE else dw.new_empty(0)


def _row_forward(dw, vec, scal, de, dc, write_y):
    """(y, out codes, m) of a step without a residual. Without write_y, y is unwritten."""
    y = torch.empty(dw.shape, device=dw.device, dtype=torch.float32)
    out = torch.empty(dw.shape, device=dw.device, dtype=torch.int8)
    m = _m_out(dw, de)
    _launch(dw, [dw, dw, y, out, vec, scal, de, dc, m, dw], False, write_y)
    return y, out, m


def _row_forward_fake(dw, vec, scal, de, dc, write_y):
    y, out = dw.new_empty(dw.shape, dtype=torch.float32), dw.new_empty(dw.shape, dtype=torch.int8)
    return y, out, _m_out(dw, de)


row_forward = runtime.op(
    "row_forward(Tensor dw, Tensor vec, Tensor scal, Tensor de, Tensor dc, "
    "bool write_y) -> (Tensor, Tensor, Tensor)",
    _row_forward,
    _row_forward_fake,
)


def _stats_rows(c: int, e: int, device) -> int:
    """Rows of the statistics of `row_post`: one per warp of the persistent grid."""
    sms = num_sms(device)
    blocks, _, warps = _launch_of(c, e)
    return warps * blocks * sms


def _row_post(dw, codes, vec, scal, de, dc):
    """(m, stats) of a residual step: m in bf16, and per warp the
    sum and sum of squares of its rows of y = codes * s_in + m, per channel, shape (rows, 2, C).
    """
    c, e = de.shape
    m = torch.empty_like(dw)
    shape = (_stats_rows(c, e, dw.device), 2, c)
    stats = torch.empty(shape, device=dw.device, dtype=torch.float32)
    _launch(dw, [dw, codes, dw, dw, vec, scal, de, dc, m, stats], True, False)
    return m, stats


def _row_post_fake(dw, codes, vec, scal, de, dc):
    c, e = de.shape
    rows = _stats_rows(c, e, dw.device)
    return torch.empty_like(dw), dw.new_empty((rows, 2, c), dtype=torch.float32)


row_post = runtime.op(
    "row_post(Tensor dw, Tensor codes, Tensor vec, Tensor scal, Tensor de, Tensor dc) "
    "-> (Tensor, Tensor)",
    _row_post,
    _row_post_fake,
)
