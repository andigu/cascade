"""CUDA kernel for the gradients of the row part of a fused step (`fused`), C = 32, bf16.

The kernel computes the gradients that autograd computes through the row part of
`step.Step.forward` under bf16 autocast. Each warp keeps a 16-row tile in the register layout of
mma.m16n8k16. The weight gradients sum over rows: each warp stages its tile in shared memory, and
the four warps of a block share the products over 64 rows. Each warp copies the inputs of its next
tile into shared memory with cp.async while it computes the current tile.

The forward stages recompute the values of `row_fwd` in its order. The gradient of the leaky
quantizer of e is 1 where the pre-activation is >= 0 and 1/8 where it is negative, inside the
clamp to [-1024, 127] of the rounded value.
"""

import torch

from cascade.model.kernels import runtime
from cascade.model.kernels.runtime import num_sms

# The device helpers that `row_bwd` and `row_bwd_wide` share: the ldmatrix fragments of transposed
# and row-major tiles (`runtime.HDR` holds b_kn), and the per-warp sums of the epilogue. Each
# source splices it in after its defines.
BWD_HDR = r"""
// B fragments of two n-blocks (n0, n0 + 8) for k-chunk k0 of B = S^T, where S is row-major n x k.
__device__ __forceinline__ void b_nk(unsigned (&r)[4], const unsigned short* s, int ld, int k0, int n0, int lane) {
    const int mat = lane >> 3, i = lane & 7;
    ldm(r, s + (n0 + i + (mat >> 1) * 8) * ld + k0 + (mat & 1) * 8);
}
// A fragment (m0.., k0..) of A = S^T, where S is row-major k x m.
__device__ __forceinline__ void a_km(unsigned (&r)[4], const unsigned short* s, int ld, int k0, int m0, int lane) {
    const int mat = lane >> 3, i = lane & 7;
    ldmt(r, s + (k0 + i + (mat >> 1) * 8) * ld + m0 + (mat & 1) * 8);
}
// A fragment (m0.., k0..) of A = S, row-major m x k.
__device__ __forceinline__ void a_mk(unsigned (&r)[4], const unsigned short* s, int ld, int m0, int k0, int lane) {
    const int mat = lane >> 3, i = lane & 7;
    ldm(r, s + (m0 + i + (mat & 1) * 8) * ld + k0 + (mat >> 1) * 8);
}

// The per-warp sums over the rows of the warp's steps, written to red (one row of 2 C + E + 3).
// Lanes with the same q hold the same columns: a butterfly over g sums the NJ_ gain and shift and
// the NEP_ be column blocks, and one over all lanes the three scale sums. Lane 0 writes the gain
// columns at c0, the shift columns at C + c0, the be columns at 2 C + e0 and the scale sums at
// 2 C + E. C and E are the macros of the source.
template <int NJ_, int NEP_>
__device__ __forceinline__ void warp_sums(float* red, int c0, int e0, float (&acc_gain)[NJ_][2],
                                          float (&acc_shift)[NJ_][2], float (&acc_be)[NEP_][2],
                                          float acc_sout, float acc_s1, float acc_s2, int lane) {
    const int g = lane >> 2, q = lane & 3;
#pragma unroll
    for (int o = 4; o < 32; o <<= 1) {
#pragma unroll
        for (int j = 0; j < NJ_; j++)
#pragma unroll
            for (int p = 0; p < 2; p++) {
                acc_gain[j][p] += __shfl_xor_sync(0xffffffffu, acc_gain[j][p], o);
                acc_shift[j][p] += __shfl_xor_sync(0xffffffffu, acc_shift[j][p], o);
            }
#pragma unroll
        for (int j = 0; j < NEP_; j++)
#pragma unroll
            for (int p = 0; p < 2; p++) acc_be[j][p] += __shfl_xor_sync(0xffffffffu, acc_be[j][p], o);
    }
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        acc_sout += __shfl_xor_sync(0xffffffffu, acc_sout, o);
        acc_s1 += __shfl_xor_sync(0xffffffffu, acc_s1, o);
        acc_s2 += __shfl_xor_sync(0xffffffffu, acc_s2, o);
    }
    if (g == 0) {
#pragma unroll
        for (int j = 0; j < NJ_; j++)
#pragma unroll
            for (int p = 0; p < 2; p++) {
                red[c0 + 8 * j + 2 * q + p] = acc_gain[j][p];
                red[C + c0 + 8 * j + 2 * q + p] = acc_shift[j][p];
            }
#pragma unroll
        for (int j = 0; j < NEP_; j++)
#pragma unroll
            for (int p = 0; p < 2; p++) red[2 * C + e0 + 8 * j + 2 * q + p] = acc_be[j][p];
    }
    if (lane == 0) {
        red[2 * C + E] = acc_sout;
        red[2 * C + E + 1] = acc_s1;
        red[2 * C + E + 2] = acc_s2;
    }
}
"""

_SRC = (
    runtime.HDR
    + r"""
#define C 32
#define E 64
#define SC 40   // row stride in bf16 of C-wide tiles in shared memory
#define SE 72   // row stride of E-wide tiles
#ifndef POST
#define POST 0
#endif
// Per-channel vectors: gain, shift, be; with POST also k, h, gain2, alpha2, beta2.
#define NV (POST ? 7 * C + E : 2 * C + E)


"""
    + BWD_HDR
    + r"""

// Columns 8nb.. and 8nb + 8.. of z @ De, for the A fragments za of z.
__device__ __forceinline__ void pre(float (&d)[2][4], const unsigned (&za)[2][4], const unsigned short* sDe, int nb,
                                    int lane) {
#pragma unroll
    for (int k = 0; k < 4; k++) { d[0][k] = 0.f; d[1][k] = 0.f; }
#pragma unroll
    for (int kk = 0; kk < 2; kk++) {
        unsigned b[4];
        b_kn(b, sDe, SE, 16 * kk, 8 * nb, lane);
        mma(d[0], za[kk], b[0], b[1]);
        mma(d[1], za[kk], b[2], b[3]);
    }
}

// Shared memory, in bytes: De, Dc, the staged tiles Z, GM, E, GP, the per-channel
// vectors, and the input tiles gy, dw, codes. The input tiles store 16-byte chunks
// in a swizzled order, so the reads in the mma layout have no bank conflicts.
#define OFS_DC (C * SE * 2)
#define OFS_Z (OFS_DC + E * SC * 2)
#define OFS_GM (OFS_Z + 64 * SC * 2)
#define OFS_E (OFS_GM + 64 * SC * 2)
#define OFS_GP (OFS_E + 64 * SE * 2)
#define OFS_V (OFS_GP + 64 * SE * 2)
#define OFS_GY (OFS_V + NV * 4)
#define OFS_DW (OFS_GY + 64 * C * 4)
#define OFS_CO (OFS_DW + 64 * C * 2)

// Per program: sums over its rows. pvec = (gain C, shift C, be E, s_out C, s1 C, s2 E),
// with each scale sum in the first slot of its range. pmat = (De C x E, Dc E x C).
extern "C" __global__ void __launch_bounds__(128, MINB) rowbwd(
        const unsigned short* __restrict__ dw_p, const signed char* __restrict__ codes_p, const float* __restrict__ gy_p,
        unsigned short* __restrict__ gdw_p, float* __restrict__ dxs_p, const float* __restrict__ vec_p,
        const float* __restrict__ scal_p, const unsigned short* __restrict__ de_p, const unsigned short* __restrict__ dc_p,
        float* __restrict__ pvec_p, float* __restrict__ pmat_p, int M) {
    extern __shared__ __align__(16) unsigned char smem[];
    unsigned short* sDe = (unsigned short*)smem;
    unsigned short* sDc = (unsigned short*)(smem + OFS_DC);
    unsigned short* sZ = (unsigned short*)(smem + OFS_Z);
    unsigned short* sGM = (unsigned short*)(smem + OFS_GM);
    unsigned short* sE = (unsigned short*)(smem + OFS_E);
    unsigned short* sGP = (unsigned short*)(smem + OFS_GP);
    // gain (C), shift (C), be (E), and with POST k, h, gain2, alpha2, beta2 (C each).
    float* sv = (float*)(smem + OFS_V);
    float* bGY = (float*)(smem + OFS_GY);
    unsigned short* bDW = (unsigned short*)(smem + OFS_DW);
    unsigned char* bCO = smem + OFS_CO;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, q = lane & 3;
    // Each warp copies the rows 16 warp.. of a tile: dw and codes, then gy.
    auto load_dw = [&](int st) {
#pragma unroll
        for (int t = 0; t < 2; t++) {
            const int k = lane + 32 * t, i = k >> 2, c = k & 3, lr = warp * 16 + i;
            const long row = (long)st * 64 + lr;
            const bool ok = row < M;
            cp16(bDW + lr * C + ((c ^ ((i >> 1) & 3)) << 3), dw_p + (ok ? row : 0) * C + 8 * c, ok);
        }
    };
    auto load_gc = [&](int st) {
#pragma unroll
        for (int t = 0; t < 4; t++) {
            const int k = lane + 32 * t, i = k >> 3, c = k & 7, lr = warp * 16 + i;
            const long row = (long)st * 64 + lr;
            const bool ok = row < M;
            cp16(bGY + lr * C + ((c ^ ((i & 3) << 1)) << 2), gy_p + (ok ? row : 0) * C + 4 * c, ok);
        }
        const int i = lane >> 1, c = lane & 1, lr = warp * 16 + i;
        const long row = (long)st * 64 + lr;
        const bool ok = row < M;
        if (POST) cp16(bCO + lr * C + 16 * c, codes_p + (ok ? row : 0) * C + 16 * c, ok);
    };
    const int nsteps = (M + 63) / 64;
    if (blockIdx.x < nsteps) {
        load_dw(blockIdx.x);
        load_gc(blockIdx.x);
    }
    cp_commit();
    for (int i = threadIdx.x; i < C * E; i += 128) {
        sDe[(i / E) * SE + i % E] = de_p[i];
        sDc[(i / C) * SC + i % C] = dc_p[i];
    }
    for (int i = threadIdx.x; i < NV; i += 128) sv[i] = vec_p[i];
    const float s1 = scal_p[0], s2 = scal_p[1], s_in = scal_p[2], s_out = scal_p[3];
    const float rs1 = rcp(s1), rs2 = rcp(s2), rso = rcp(s_out);
    // Per-channel values at the columns of this thread: column 8j + 2q + p.
#define GAIN(j, p) sv[8 * (j) + 2 * q + (p)]
#define SHIFT(j, p) sv[C + 8 * (j) + 2 * q + (p)]
#define BE(j, p) sv[2 * C + 8 * (j) + 2 * q + (p)]
#define POSTV(i, j, p) sv[(2 + (i)) * C + E + 8 * (j) + 2 * q + (p)]
    float acc_gain[4][2], acc_shift[4][2], acc_be[8][2], acc_sout = 0.f, acc_s1 = 0.f, acc_s2 = 0.f;
#pragma unroll
    for (int j = 0; j < 4; j++)
#pragma unroll
        for (int p = 0; p < 2; p++) { acc_gain[j][p] = 0.f; acc_shift[j][p] = 0.f; }
#pragma unroll
    for (int j = 0; j < 8; j++) { acc_be[j][0] = 0.f; acc_be[j][1] = 0.f; }
    // Weight gradients of this warp: De columns 16w.., Dc rows 16w...
    float wde[2][2][4], wdc[4][4];
#pragma unroll
    for (int a = 0; a < 2; a++)
#pragma unroll
        for (int b = 0; b < 2; b++)
#pragma unroll
            for (int k = 0; k < 4; k++) wde[a][b][k] = 0.f;
#pragma unroll
    for (int a = 0; a < 4; a++)
#pragma unroll
        for (int k = 0; k < 4; k++) wdc[a][k] = 0.f;
    __syncthreads();
    const int lr0 = warp * 16 + g;  // local rows lr0 and lr0 + 8
    for (int step = blockIdx.x; step < nsteps; step += gridDim.x) {
        const long row0 = (long)step * 64 + lr0;
        const int next = step + gridDim.x;
        cp_wait();
        __syncwarp();
        // Tile values at rows (row0, row0 + 8), columns 8j + 2q + p.
        // dw as bf16 pairs; z = q(dw * gain; s1, -128) + shift as A fragments.
        unsigned dwu[4][2], za[2][4];
        // tz: the LSQ term of s1 per element (c1 - v in range, c1 when clamped); zok: in range.
        unsigned tzh[4][2], zok = 0;
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
            for (int r = 0; r < 2; r++)
                dwu[j][r] = *(const unsigned*)&bDW[(lr0 + 8 * r) * C + ((j ^ ((g >> 1) & 3)) << 3) + 2 * q];
        __syncwarp();
        if (next < nsteps) load_dw(next);
        cp_commit();
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
            for (int r = 0; r < 2; r++) {
                const unsigned u = dwu[j][r];
                float z[2];
                float tz[2];
#pragma unroll
                for (int p = 0; p < 2; p++) {
                    const float a = (p ? hi16(u) : lo16(u)) * GAIN(j, p);
                    const float v = fdiv(a, rs1);
                    const float r1 = rnd(v);
                    const float c1 = clamp8(r1);
                    const bool ok = c1 == r1;
                    tz[p] = ok ? c1 - v : c1;
                    zok |= (unsigned)ok << (4 * j + 2 * r + p);
                    z[p] = fmaf(c1, s1, SHIFT(j, p));
                }
                tzh[j][r] = packh(tz[0], tz[1]);
                za[j >> 1][(j & 1) * 2 + r] = pack(z[0], z[1]);
                *(unsigned*)&sZ[(lr0 + 8 * r) * SC + 8 * j + 2 * q] = za[j >> 1][(j & 1) * 2 + r];
            }
        // pre = z @ De as bf16 pairs (rows lr0, lr0 + 8); e = qleaky(pre + be; s2) as
        // A fragments; m = e @ Dc.
        unsigned ea[4][4];
        // te: the LSQ term of s2 per element (c2 - v in range, c2 otherwise); eok: in range.
        unsigned teh[8][2], eok = 0;
        unsigned eneg = 0;  // the pre-activation is negative: the gradient slope is 1/8
#pragma unroll
        for (int nb = 0; nb < 8; nb += 2) {
            float d[2][4];
            pre(d, za, sDe, nb, lane);
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const int n = nb + h;
                const unsigned pp[2] = {pack(d[h][0], d[h][1]), pack(d[h][2], d[h][3])};
                float ev[4];
                float te[4];
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    const unsigned u = pp[k >> 1];
                    // r2 = round(v); a negative code is floor(r2 / 8), clamped to -128. The LSQ
                    // term is code - slope * v in range, code otherwise.
                    const float uv = ((k & 1) ? hi16(u) : lo16(u)) + BE(n, k & 1);
                    const float v = fdiv(uv, rs2);
                    const float r2 = rintf(v);
                    const float c2 = fminf(r2, 127.f);
                    const float code = fmaxf(fmaxf(c2, floorf(c2 * 0.125f)), -128.f);
                    const bool ok = c2 == r2 && r2 >= -1024.f, neg = uv < 0.f;
                    te[k] = ok ? code - (neg ? 0.125f * v : v) : code;
                    eok |= (unsigned)ok << (4 * n + k);
                    eneg |= (unsigned)neg << (4 * n + k);
                    ev[k] = code * s2;
                }
                teh[n][0] = packh(te[0], te[1]);
                teh[n][1] = packh(te[2], te[3]);
                ea[n >> 1][(n & 1) * 2] = pack(ev[0], ev[1]);
                ea[n >> 1][(n & 1) * 2 + 1] = pack(ev[2], ev[3]);
                *(unsigned*)&sE[lr0 * SE + 8 * n + 2 * q] = ea[n >> 1][(n & 1) * 2];
                *(unsigned*)&sE[(lr0 + 8) * SE + 8 * n + 2 * q] = ea[n >> 1][(n & 1) * 2 + 1];
            }
        }
        // m as bf16 pairs: mp[j][r] holds row lr0 + 8r, columns 8j + 2q + (0, 1).
        unsigned mp[4][2];
#pragma unroll
        for (int nb = 0; nb < 4; nb += 2) {
            float d0[4] = {0.f, 0.f, 0.f, 0.f}, d1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int kk = 0; kk < 4; kk++) {
                unsigned b[4];
                b_kn(b, sDc, SC, 16 * kk, 8 * nb, lane);
                mma(d0, ea[kk], b[0], b[1]);
                mma(d1, ea[kk], b[2], b[3]);
            }
#pragma unroll
            for (int r = 0; r < 2; r++) {
                mp[nb][r] = pack(d0[2 * r], d0[2 * r + 1]);
                mp[nb + 1][r] = pack(d1[2 * r], d1[2 * r + 1]);
            }
        }
        // Output and its gradient. k = 2r + p indexes (row, column) within an n-block.
        // In-range tests compare the rounded value with its clamp.
        unsigned gma[2][4];
#pragma unroll
        for (int j = 0; j < 4; j++) {
            float gmv[4];
#pragma unroll
            for (int r = 0; r < 2; r++) {
                const long row = row0 + 8 * r;
                const int lr = lr0 + 8 * r;
                const unsigned short cu = POST ? *(const unsigned short*)&bCO[lr * C + 8 * j + 2 * q] : 0;
                const float2 gy = *(const float2*)&bGY[lr * C + (((2 * j + (q >> 1)) ^ ((g & 3) << 1)) << 2) + 2 * (q & 1)];
                float dxs[2];
#pragma unroll
                for (int p = 0; p < 2; p++) {
                    const float gyv = p ? gy.y : gy.x;
#if POST
                    // y = x + m = codes * s_in + m (one fma); out = clamp(round(y * k + h)).
                    // The gradient of y goes to the skip and to m:
                    // where(in range, gy, 0) * gain2 + alpha2 + beta2 * y.
                    const float xc = i8f(cu, p);
                    const float y = fmaf(xc, s_in, p ? hi16(mp[j][r]) : lo16(mp[j][r]));
                    const float rp = rnd(fmaf(y, POSTV(0, j, p), POSTV(1, j, p)));
                    const float gz = clamp8(rp) == rp ? gyv : 0.f;
                    dxs[p] = fmaf(POSTV(4, j, p), y, fmaf(gz, POSTV(2, j, p), POSTV(3, j, p)));
                    gmv[2 * r + p] = dxs[p];
#else
                    // Without the residual the output is the main branch alone: out = mn.
                    const float vm = fdiv(p ? hi16(mp[j][r]) : lo16(mp[j][r]), rso);
                    const float rm = rnd(vm);
                    const float mn = clamp8(rm);
                    // The straight-through gradient of round(v / s) * s is 1.
                    const float gr = gyv;
                    gmv[2 * r + p] = mn == rm ? gr : 0.f;
                    acc_sout = fmaf(gyv, mn, acc_sout);
                    acc_sout = fmaf(-gmv[2 * r + p], vm, acc_sout);
#endif
                }
                if (POST && row < M)
                    *(float2*)&dxs_p[row * C + 8 * j + 2 * q] = make_float2(dxs[0], dxs[1]);
            }
            gma[j >> 1][(j & 1) * 2] = pack(gmv[0], gmv[1]);
            gma[j >> 1][(j & 1) * 2 + 1] = pack(gmv[2], gmv[3]);
            *(unsigned*)&sGM[lr0 * SC + 8 * j + 2 * q] = gma[j >> 1][(j & 1) * 2];
            *(unsigned*)&sGM[(lr0 + 8) * SC + 8 * j + 2 * q] = gma[j >> 1][(j & 1) * 2 + 1];
        }
#if POST
        // The rows past M pass no gradient, so they add nothing to the sums (only the last step
        // has such rows).
        if (row0 + 8 >= M) {
#pragma unroll
            for (int j = 0; j < 4; j++)
#pragma unroll
                for (int r = 0; r < 2; r++)
                    if (row0 + 8 * r >= M) {
                        gma[j >> 1][(j & 1) * 2 + r] = 0u;
                        *(unsigned*)&sGM[(lr0 + 8 * r) * SC + 8 * j + 2 * q] = 0u;
                    }
        }
#endif
        __syncwarp();
        if (next < nsteps) load_gc(next);
        cp_commit();
        // g_e = g_m @ Dc^T; then the gradient through e = qleaky(pre + be; s2).
        // The tensor cores recompute pre from z in shared memory.
        unsigned gpa[4][4];
#pragma unroll
        for (int nb = 0; nb < 8; nb += 2) {
            float d0[4] = {0.f, 0.f, 0.f, 0.f}, d1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int kk = 0; kk < 2; kk++) {
                unsigned b[4];
                b_nk(b, sDc, SC, 16 * kk, 8 * nb, lane);
                mma(d0, gma[kk], b[0], b[1]);
                mma(d1, gma[kk], b[2], b[3]);
            }
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const int n = nb + h;
                float gp[4];
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    // The fp32 product stays; only the next matmul input rounds to bf16.
                    const float g_e = h ? d1[k] : d0[k];
                    const float g_pre = (eok >> (4 * n + k)) & 1u ? ((eneg >> (4 * n + k)) & 1u ? 0.125f * g_e : g_e) : 0.f;
                    const float te = (k & 1) ? hih(teh[n][k >> 1]) : loh(teh[n][k >> 1]);
                    acc_s2 = fmaf(g_e, te, acc_s2);
                    acc_be[n][k & 1] += g_pre;
                    gp[k] = g_pre;
                }
                gpa[n >> 1][(n & 1) * 2] = pack(gp[0], gp[1]);
                gpa[n >> 1][(n & 1) * 2 + 1] = pack(gp[2], gp[3]);
                *(unsigned*)&sGP[lr0 * SE + 8 * n + 2 * q] = gpa[n >> 1][(n & 1) * 2];
                *(unsigned*)&sGP[(lr0 + 8) * SE + 8 * n + 2 * q] = gpa[n >> 1][(n & 1) * 2 + 1];
            }
        }
        // g_z = g_pre @ De^T; then the gradient through z and a = dw * gain.
#pragma unroll
        for (int nb = 0; nb < 4; nb += 2) {
            float d0[4] = {0.f, 0.f, 0.f, 0.f}, d1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int kk = 0; kk < 4; kk++) {
                unsigned b[4];
                b_nk(b, sDe, SE, 16 * kk, 8 * nb, lane);
                mma(d0, gpa[kk], b[0], b[1]);
                mma(d1, gpa[kk], b[2], b[3]);
            }
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const int j = nb + h;
#pragma unroll
                for (int r = 0; r < 2; r++) {
                    const long row = row0 + 8 * r;
                    float gd[2];
#pragma unroll
                    for (int p = 0; p < 2; p++) {
                        const float g_z = h ? d1[2 * r + p] : d0[2 * r + p];
                        const float dwv = p ? hi16(dwu[j][r]) : lo16(dwu[j][r]);
                        const float g_a = (zok >> (4 * j + 2 * r + p)) & 1u ? g_z : 0.f;
                        const float tzv = p ? hih(tzh[j][r]) : loh(tzh[j][r]);
                        acc_shift[j][p] += g_z;
                        acc_s1 = fmaf(g_z, tzv, acc_s1);
                        acc_gain[j][p] = fmaf(g_a, dwv, acc_gain[j][p]);
                        gd[p] = g_a * GAIN(j, p);
                    }
                    if (row < M) *(unsigned*)&gdw_p[row * C + 8 * j + 2 * q] = pack(gd[0], gd[1]);
                }
            }
        }
        __syncthreads();
        // Weight gradients over the 64 staged rows: De += Z^T GP (columns 16w..), Dc += E^T GM (rows 16w..).
#pragma unroll
        for (int ks = 0; ks < 4; ks++) {
            unsigned b[4], a0[4], a1[4];
            b_kn(b, sGP, SE, 16 * ks, 16 * warp, lane);
            a_km(a0, sZ, SC, 16 * ks, 0, lane);
            a_km(a1, sZ, SC, 16 * ks, 16, lane);
            mma(wde[0][0], a0, b[0], b[1]);
            mma(wde[0][1], a0, b[2], b[3]);
            mma(wde[1][0], a1, b[0], b[1]);
            mma(wde[1][1], a1, b[2], b[3]);
            unsigned ae[4], bc0[4], bc1[4];
            a_km(ae, sE, SE, 16 * ks, 16 * warp, lane);
            b_kn(bc0, sGM, SC, 16 * ks, 0, lane);
            b_kn(bc1, sGM, SC, 16 * ks, 16, lane);
            mma(wdc[0], ae, bc0[0], bc0[1]);
            mma(wdc[1], ae, bc0[2], bc0[3]);
            mma(wdc[2], ae, bc1[0], bc1[1]);
            mma(wdc[3], ae, bc1[2], bc1[3]);
        }
        __syncthreads();
    }
    // The staged tile E is free after the loop; the per-warp sums go there.
    float (*red)[2 * C + E + 3] = (float (*)[2 * C + E + 3])sE;
    warp_sums(red[warp], 0, 0, acc_gain, acc_shift, acc_be, acc_sout, acc_s1, acc_s2, lane);
    __syncthreads();
    float* pv = pvec_p + (long)blockIdx.x * (4 * C + 2 * E);
    for (int i = threadIdx.x; i < 4 * C + 2 * E; i += 128) {
        float v = 0.f;
        int src = -1;
        if (i < 2 * C + E) src = i;
        else if (i == 2 * C + E) src = 2 * C + E;
        else if (i == 3 * C + E) src = 2 * C + E + 1;
        else if (i == 4 * C + E) src = 2 * C + E + 2;
        if (src >= 0) v = ((red[0][src] + red[1][src]) + red[2][src]) + red[3][src];
        pv[i] = v;
    }
    float* pm = pmat_p + (long)blockIdx.x * (2 * C * E);
#pragma unroll
    for (int a = 0; a < 2; a++)
#pragma unroll
        for (int b = 0; b < 2; b++)
#pragma unroll
            for (int k = 0; k < 4; k++) {
                const int c = 16 * a + g + 8 * (k >> 1), e = 16 * warp + 8 * b + 2 * q + (k & 1);
                pm[c * E + e] = wde[a][b][k];
            }
#pragma unroll
    for (int b = 0; b < 4; b++)
#pragma unroll
        for (int k = 0; k < 4; k++) {
            const int e = 16 * warp + g + 8 * (k >> 1), c = 8 * b + 2 * q + (k & 1);
            pm[C * E + e * C + c] = wdc[b][k];
        }
}
"""
)

# Blocks per SM of the persistent grid, and the blocks per SM the register budget must allow.
BLOCKS_PER_SM, MIN_BLOCKS = 3, 3
# Dynamic shared memory per block in bytes: SMEM in the source.
_C, _E, _SC, _SE = 32, 64, 40, 72
SMEM = (
    2 * (_C * _SE + _E * _SC + 2 * 64 * _SC + 2 * 64 * _SE)
    + 4 * (2 * _C + _E)
    + 64 * _C * (4 + 2 + 1)
)
# With post, the five post-norm vectors add 5 * C floats.
SMEM_POST = SMEM + 4 * 5 * _C


def grid(device) -> int:
    return BLOCKS_PER_SM * num_sms(device)


def _row_backward(dw, codes, gy, vec, scal, de, dc, post=False):
    """(g_dw, skip gradient, pvec, pmat) of the row part of a step.

    The kernel keeps the LSQ terms of s1 and s2 from the forward stages as
    fp16 instead of recomputing them, takes the straight-through gradient of
    round(v / s) * s as exactly 1, and keeps the gradients of e and z in fp32.
    Without post (a step without a residual), the output is the main branch
    alone, the codes are unused, and the skip gradient is empty. With post
    (the post-norm residual), vec continues with (k, h, gain2, alpha2, beta2).
    """
    c = dw.shape[-1]
    n = dw.numel() // c
    e = de.shape[1]
    nprog = grid(dw.device)
    g_dw = torch.empty_like(dw)
    dxs = torch.empty(dw.shape if post else 0, device=dw.device, dtype=torch.float32)
    pvec = torch.empty((nprog, 4 * c + 2 * e), device=dw.device, dtype=torch.float32)
    pmat = torch.empty((nprog, 2 * c * e), device=dw.device, dtype=torch.float32)
    defines = {"MINB": MIN_BLOCKS}
    if post:
        defines["POST"] = 1
    smem = SMEM_POST if post else SMEM
    fn = runtime.function(dw.device, "rowbwd", defines, _SRC, smem)
    runtime.launch(
        fn,
        (nprog, 1),
        [dw, codes, gy, g_dw, dxs, vec, scal, de, dc, pvec, pmat],
        [n],
        dw.device,
        smem,
    )
    return g_dw, dxs, pvec, pmat


def _row_backward_fake(dw, codes, gy, vec, scal, de, dc, post=False):
    c, e = dw.shape[-1], de.shape[1]
    nprog = grid(dw.device)
    return (
        torch.empty_like(dw),
        dw.new_empty(dw.shape if post else 0, dtype=torch.float32),
        dw.new_empty((nprog, 4 * c + 2 * e), dtype=torch.float32),
        dw.new_empty((nprog, 2 * c * e), dtype=torch.float32),
    )


row_backward = runtime.op(
    "row_backward(Tensor dw, Tensor codes, Tensor gy, Tensor vec, Tensor scal, "
    "Tensor de, Tensor dc, bool post=False) "
    "-> (Tensor, Tensor, Tensor, Tensor)",
    _row_backward,
    _row_backward_fake,
)
