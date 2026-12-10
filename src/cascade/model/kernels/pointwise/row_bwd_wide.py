"""CUDA kernel for the gradients of the row part of a fused step at C = 16, 40, 48, 64, 72, 128.

The kernel computes what `row_bwd.row_backward` computes (bf16, E = 2C). NH = E / EP warps share
each 16-row tile: warp part h owns the C columns [CW h, CW h + CW), CW = C / NH, and the E columns
[EP h, EP h + EP). Each stage that needs a full row of the other parts (z for z @ De, e for e @ Dc,
g_m for g_m @ Dc^T, g_pre for g_pre @ De^T) reads its A fragments from the tile staged in shared
memory. A block of NW warps walks steps of 16 NW / NH rows. Each warp keeps the weight gradients
of E / NW columns (De) and E / NW rows (Dc) over its steps, in registers. The per-width EP, NW and
blocks per SM are in the tables below the source.

Flags of the source:
- C = 40, 72: the k dimension pads to whole k-chunks of 16 with zeros.
- TDC (C = 72): the warp's E = 24 weight-gradient columns are not whole m-blocks of 16, so the
  kernel sums the Dc gradient transposed, as GM^T E.
- WS (C = 72): NQ more warps sum the weight gradients. Named barriers hand each staged step to
  them and hand the tiles back once they are read. Z has two tiles, of the even and odd steps.
- SPLIT (C = 128): the kernel runs twice, and each pass holds half of De and Dc (E = 128
  columns). Each pass reads m of the forward. Pass 0 writes its fp32 sums of g_pre @ De^T, the
  skip gradient and the s_out terms; pass 1 continues the sums and writes g_dw and the terms of
  gain, shift and s1. Each pass sums the weight gradients of its half. With post, pass 1 reads
  the skip gradient of pass 0 as g_m in place of gy, m and the codes (G1).
- MREAD (with post, C = 40, 64, 72): the kernel reads m of the forward (`row_fwd.row_post`)
  instead of forming m = e @ Dc. The forward's m has the same roundings.

Each matrix product runs over the whole K dimension in one accumulator, as in `row_bwd`, so the
values differ from it only by summation order. With post (a residual step), y = x + m, and vec
continues with (k, h, gain2, alpha2, beta2). The rows past M of the last step pass no gradient.
"""

import torch

from cascade.model.kernels import runtime
from cascade.model.kernels.pointwise.row_bwd import BWD_HDR
from cascade.model.kernels.runtime import num_sms

_SRC = (
    runtime.HDR
    + r"""
// C channels, E expand channels (2C), EP (E columns of a warp part), NW (warps per block) and
// MINB, set by the wrapper. With SPLIT, E = C is the half of the expand channels that pass PASS (0 or 1) handles.
#ifndef SPLIT
#define SPLIT 0
#define PASS 0
#endif
// Pass 1 of SPLIT with POST: g_m is the skip gradient that pass 0 wrote to dxs, so the pass
// reads it in place of gy, m, and the codes, and skips the post-norm terms.
#define G1 (SPLIT && PASS && POST)
// MREAD (set by the wrapper only when 1, with POST): the kernel reads m of the forward, staged with
// gy as at SPLIT, instead of forming it from e.
#ifndef MREAD
#define MREAD 0
#endif
// WS (set by the wrapper only when 1, with NQ): NQ more warps sum the weight gradients, while the
// NW row warps walk the row stages of the steps (see the module docstring).
#ifndef WS
#define WS 0
#define NQ 0
#endif
#if C == 48
// A dw row (96 bytes) is 3/4 of a bank sweep: rows g and g + 4 meet, so their swizzles differ
// in the lowest bit. A gy row (192 bytes) is 3/2 sweeps: rows g and g + 2 meet.
#define DSWZ(i) (((i) >> 2) & 1)
#define GSWZ(i) ((i) & 2)
#elif C == 16
// A dw row (32 bytes) is 1/4 of a bank sweep: rows g and g + 4 meet. A gy row (64 bytes) is 1/2
// sweep: rows g, g + 2, g + 4, and g + 6 meet, so their swizzles all differ.
#define DSWZ(i) (((i) >> 2) & 1)
#define GSWZ(i) (((i) >> 1) & 3)
#elif C == 64
// A dw row (128 bytes) is one whole sweep, so all 8 rows meet; a gy row (256 bytes) swizzles
// within aligned groups of 4 chunks.
#define DSWZ(i) ((i) & 7)
#define GSWZ(i) (((i) & 3) << 1)
#elif C == 72
// A dw row (144 bytes, 9/8 of a sweep) and a gy row (288 bytes) already spread the 8 rows (4
// rows for the 8-byte gy reads) over distinct banks.
#define DSWZ(i) 0
#define GSWZ(i) 0
#elif C == 40
// A dw row (80 bytes) and a gy row (160 bytes) already spread the rows over distinct banks.
#define DSWZ(i) 0
#define GSWZ(i) 0
#elif C == 128
// A dw row (256 bytes) is two whole sweeps, so all 8 rows meet; a gy row (512 bytes) swizzles
// within aligned groups of 4 chunks.
#define DSWZ(i) ((i) & 7)
#define GSWZ(i) (((i) & 3) << 1)
#else
#error "row_bwd_wide runs C = 16, 40, 48, 64, 72 and 128"
#endif
#define CP ((C + 15) / 16 * 16)  // C padded to whole k-chunks (C = 72: 80)
#define SC (CP + 8)  // row stride in bf16 of C-wide tiles in shared memory
#define SE (E + 8)   // row stride of E-wide tiles
#define NH (E / EP)  // warps per tile
#define CW (C / NH)  // C columns of a warp
#define NJ (CW / 8)  // 8-column blocks of a warp's C columns
#define NK (CP / 16) // 16-column k-chunks of a C-wide tile
// Bytes per copy of a warp's part of a codes row: 24 bytes at C = 72, which align only to 8.
#define CQ (CW % 16 ? 8 : 16)
#define NEP (EP / 8) // 8-column blocks of a warp's E columns
#define NT (NW / NH) // tiles per step
#define ROWS (16 * NT)  // rows per step
#define EW (E / NW)  // E columns (De) and E rows (Dc) of a warp's weight gradients
// RELOAD: the kernel loads the A fragments of z @ De and g_m @ Dc^T at each use, not once per tile.
#define RELOAD (C == 72)
// Where EW is not whole m-blocks of 16 (EW = 24 at C = 72), the kernel sums the Dc
// gradient transposed, GM^T E (C rows, the warp's EW columns): EW needs only whole n-blocks of 8.
#define TDC (EW % 16 != 0)
// LATE: the block barrier after the weight gradients of a step waits at the z stores of the next
// step instead. ROWL: row indices in 64 bits; without it, 32 bits (the wrapper checks M C < 2^31).
#define LATE (C == 128 && G1)
#define ROWL (!(C == 128 && SPLIT && !G1) && C != 72 && C != 40)
#if ROWL
#define ROW_T long
#else
#define ROW_T int
#endif
// ZROW: the rows past M pass no gradient by a test of each value, not by zeroing their part of GM.
#define ZROW (C == 128 && SPLIT)
// Per-channel vectors: gain, shift, be; with POST also k, h, gain2, alpha2, beta2.
#define NV (POST ? 7 * C + E : 2 * C + E)
// ILEAKY: the leaky code of e in integer operations (QK: the bits of 1.5 2^23). The codes are the
// same.
#define ILEAKY (C == 72 || (C == 128 && SPLIT))
#define QK 0x4B400000

__device__ __forceinline__ float pick(float2 v, int p) { return p ? v.y : v.x; }
// Barrier of the NH warps of tile t (named barrier t + 1).
__device__ __forceinline__ void pair_sync(int t) { asm volatile("bar.sync %0, %1;" ::"r"(t + 1), "r"(32 * NH) : "memory"); }
// WS: threads of the block, and the named barriers between the row warps and the weight-gradient
// warps. The row warps arrive at READY_GM once E and GM of a step are staged, and at READY_GP once
// GP is staged; the weight-gradient warps arrive at FREE_GM once they have read E and GM, and at
// FREE_GP once they have read Z and GP.
#define NTHR (32 * (NW + NQ))
#define MT (E / 8 / NQ)  // m-tiles of 16 E rows per weight-gradient warp
// Threads at each named barrier: the row warps and the NQ / 2 warps of one weight gradient.
#define BAR_N (32 * (NW + NQ / 2))
#define READY_GM 12
#define READY_GP 13
#define FREE_GM 14
#define FREE_GP 15
__device__ __forceinline__ void bar_arrive(int id) { asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(BAR_N) : "memory"); }
__device__ __forceinline__ void bar_wait(int id) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(BAR_N) : "memory"); }
// A copy of CQ bytes.
__device__ __forceinline__ void cpq(void* dst, const void* src, bool valid) {
    if (CQ == 16) cp16(dst, src, valid);
    else cp8(dst, src, valid);
}
// Wait until at most n of the last copy groups are pending.
template <int n>
__device__ __forceinline__ void cp_wait_n() { asm volatile("cp.async.wait_group %0;" ::"n"(n) : "memory"); }
"""
    + BWD_HDR
    + r"""

// Shared memory, in bytes: De, Dc, the staged tiles Z, GM, E, GP of a step, the
// per-channel vectors, and the input tiles gy, dw, codes. De has CP rows, and Dc, Z, and GM
// have CP columns; the padding (C = 72) holds zeros.
#define OFS_DC (CP * SE * 2)
#define OFS_Z (OFS_DC + E * SC * 2)
#define OFS_GM (OFS_Z + (1 + WS) * ROWS * SC * 2)  // WS: two Z tiles, of the even and odd steps
#define OFS_E (OFS_GM + ROWS * SC * 2)
#define OFS_GP (OFS_E + ROWS * SE * 2)
#define OFS_V (OFS_GP + ROWS * SE * 2)
#define OFS_GY (OFS_V + NV * 4)
#define OFS_DW (OFS_GY + ROWS * C * 4)
#define OFS_CO (OFS_DW + ROWS * C * 2)
// The fp16 LSQ terms of s1 (NJ x 2 per thread) and s2 (NEP x 2 per thread), kept between
// the forward stages and the backward stages of a step, per (warp, slot, lane).
// G1 reads no codes.
#define OFS_TZ (OFS_CO + (G1 ? 0 : ROWS * C))
#define OFS_TE (OFS_TZ + NW * 2 * NJ * 32 * 4)
// SPLIT: the m tile of a step, staged with gy (bf16 rows stored as the dw rows). G1 reads no m,
// and keeps the carry tile there instead (fp32 rows stored as the gy rows).
#define OFS_M (OFS_TE + NW * 2 * NEP * 32 * 4)
#define OFS_CA OFS_M

// pvec = (gain C, shift C, be E, s_out C, s1 C, s2 E), each scale sum in the first slot of
// its range. pmat = (De C x E, Dc E x C). One row of each per block.
// SPLIT: each pass reads m (bf16) of the forward from m_p, and writes its part of the rows of
// pvec and pmat, whose widths count both halves. Pass 0 writes the fp32 sums of its half of
// g_pre @ De^T to carry_p; pass 1 continues them. The s_out terms and the skip gradient come
// from pass 0; the terms of gain, shift, and s1, and g_dw, from pass 1.
#if WS
// One block of NTHR threads per SM: a thread may hold 16384 / (32 ceil((NW + NQ) / 4)) registers,
// in steps of 8.
#define WSREG (512 / ((NW + NQ + 3) / 4) / 8 * 8)
#define LB_THREADS NTHR
#define KATTR __maxnreg__(WSREG)
#else
#define LB_THREADS (32 * NW)
#define KATTR __launch_bounds__(32 * NW, MINB)
#endif
extern "C" __global__ void KATTR rowbwdwide(
        const unsigned short* __restrict__ dw_p, const signed char* __restrict__ codes_p, const float* __restrict__ gy_p,
        unsigned short* __restrict__ gdw_p, float* __restrict__ dxs_p, const float* __restrict__ vec_p,
        const float* __restrict__ scal_p, const unsigned short* __restrict__ de_p, const unsigned short* __restrict__ dc_p,
        float* __restrict__ pvec_p, float* __restrict__ pmat_p, const unsigned short* __restrict__ m_p,
        float* __restrict__ carry_p, int M) {
    extern __shared__ __align__(16) unsigned char smem[];
    unsigned short* sDe = (unsigned short*)smem;
    unsigned short* sDc = (unsigned short*)(smem + OFS_DC);
    unsigned short* sZ = (unsigned short*)(smem + OFS_Z);
    unsigned short* sGM = (unsigned short*)(smem + OFS_GM);
    unsigned short* sE = (unsigned short*)(smem + OFS_E);
    unsigned short* sGP = (unsigned short*)(smem + OFS_GP);
    float* sv = (float*)(smem + OFS_V);  // gain (C), shift (C), be (E), and the POST vectors
    float* bGY = (float*)(smem + OFS_GY);
    unsigned short* bDW = (unsigned short*)(smem + OFS_DW);
    unsigned char* bCO = smem + OFS_CO;
    unsigned short* bM = (unsigned short*)(smem + OFS_M);
    float* bCA = (float*)(smem + OFS_CA);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    unsigned* sTZ = (unsigned*)(smem + OFS_TZ) + warp * 2 * NJ * 32 + lane;  // slot j * 2 + r
    unsigned* sTE = (unsigned*)(smem + OFS_TE) + warp * 2 * NEP * 32 + lane;  // slot n * 2 + i
    const int g = lane >> 2, q = lane & 3;
    // Warp (tile t, part h): rows 16t.. of each step; C columns CW h..; E columns EP h...
    const int t = warp / NH, h = warp % NH;
    // The warp copies rows 16t.. of its part of each input tile. dw rows store their 16-byte
    // chunks at chunk ^ DSWZ(row), gy rows at chunk ^ GSWZ(row), so the reads in the mma
    // layout spread over the banks.
    auto load_bf16 = [&](unsigned short* dst, const unsigned short* src, int st) {
#pragma unroll
        for (int it = 0; it < (NJ + 1) / 2; it++) {
            const int k = lane + 32 * it, i = k / NJ, c = NJ * h + k % NJ, lr = 16 * t + i;
            const ROW_T row = (ROW_T)st * ROWS + lr;
            const bool ok = row < M;
            if (NJ % 2 == 0 || k < 16 * NJ)
                cp16(dst + lr * C + ((c ^ DSWZ(i)) << 3), src + (ok ? row : 0) * C + 8 * c, ok);
        }
    };
    auto load_dw = [&](int st) { load_bf16(bDW, dw_p, st); };
    // fp32 rows (gy, g_m, or the carry of pass 1 of SPLIT) into dst (bGY or bCA).
    auto load_f32 = [&](float* dst, const float* src, int st) {
#pragma unroll
        for (int it = 0; it < NJ; it++) {
            const int k = lane + 32 * it, i = k / (2 * NJ), c = 2 * NJ * h + k % (2 * NJ), lr = 16 * t + i;
            const ROW_T row = (ROW_T)st * ROWS + lr;
            const bool ok = row < M;
            cp16(dst + lr * C + ((c ^ GSWZ(i)) << 2), src + (ok ? row : 0) * C + 4 * c, ok);
        }
    };
    auto load_gc = [&](int st) {
#if G1
        // Pass 1 reads g_m (the skip gradient dxs of pass 0) in place of gy, m, and the codes.
        load_f32(bGY, dxs_p, st);
#else
        load_f32(bGY, gy_p, st);
#if SPLIT || MREAD
        load_bf16(bM, m_p, st);
#endif
        // A codes row holds CW / CQ chunks of CQ bytes for this warp.
#pragma unroll
        for (int it = 0; it < (POST ? (16 * CW / CQ + 31) / 32 : 0); it++) {
            const int k = lane + 32 * it, i = k / (CW / CQ), c = k % (CW / CQ), lr = 16 * t + i;
            const ROW_T row = (ROW_T)st * ROWS + lr;
            const bool ok = row < M;
            if (k < 16 * CW / CQ)
                cpq(bCO + lr * C + CW * h + CQ * c, codes_p + (ok ? row : 0) * C + CW * h + CQ * c, ok);
        }
#endif
    };
    const int nsteps = (M + ROWS - 1) / ROWS;
    if (blockIdx.x < nsteps && (!WS || warp < NW)) {
        load_dw(blockIdx.x);
        load_gc(blockIdx.x);
    }
    cp_commit();
#if G1
    // G1 copies the carry of each step one step ahead, into its own tile (one more group).
    if (blockIdx.x < nsteps) load_f32(bCA, carry_p, blockIdx.x);
    cp_commit();
#endif
#if SPLIT
    // The pass reads columns PASS E.. of De (C x 2E), rows PASS E.. of Dc, and the same part of be.
    for (int i = threadIdx.x; i < C * E; i += LB_THREADS) {
        sDe[(i / E) * SE + i % E] = de_p[(i / E) * 2 * E + PASS * E + i % E];
        sDc[(i / C) * SC + i % C] = dc_p[PASS * E * C + i];
    }
    for (int i = threadIdx.x; i < NV; i += LB_THREADS) sv[i] = vec_p[i < 2 * C ? i : (i < 2 * C + E ? i + PASS * E : i + E)];
#else
    for (int i = threadIdx.x; i < C * E; i += LB_THREADS) {
        sDe[(i / E) * SE + i % E] = de_p[i];
        sDc[(i / C) * SC + i % C] = dc_p[i];
    }
    for (int i = threadIdx.x; i < NV; i += LB_THREADS) sv[i] = vec_p[i];
#endif
    // The padding: De rows, Dc columns, and the Z and GM columns C.. CP - 1.
    for (int i = threadIdx.x; i < (CP - C) * E; i += LB_THREADS) {
        sDe[(C + i / E) * SE + i % E] = 0;
        sDc[(i % E) * SC + C + i / E] = 0;
    }
    for (int i = threadIdx.x; i < (CP - C) * ROWS; i += LB_THREADS) {
        sZ[(i % ROWS) * SC + C + i / ROWS] = 0;
        if (WS) sZ[(ROWS + i % ROWS) * SC + C + i / ROWS] = 0;
        sGM[(i % ROWS) * SC + C + i / ROWS] = 0;
    }
    const float s1 = scal_p[0], s2 = scal_p[1], s_in = scal_p[2], s_out = scal_p[3];
    const float rs1 = rcp(s1), rs2 = rcp(s2), rso = rcp(s_out);
    // Per-channel values at columns 8j + 2q and 8j + 2q + 1 of this warp's C columns (j < NJ) or E
    // columns (j < NEP), as one 8-byte load.
#define VEC2(o, j) (*(const float2*)&sv[(o) + 8 * (j) + 2 * q])
#define GAIN(j) VEC2(CW * h, j)
#define SHIFT(j) VEC2(C + CW * h, j)
#define BE(j) VEC2(2 * C + EP * h, j)
#define POSTV(i, j) VEC2((2 + (i)) * C + E + CW * h, j)
    float acc_gain[NJ][2], acc_shift[NJ][2], acc_be[NEP][2], acc_sout = 0.f, acc_s1 = 0.f, acc_s2 = 0.f;
#pragma unroll
    for (int j = 0; j < NJ; j++)
#pragma unroll
        for (int p = 0; p < 2; p++) { acc_gain[j][p] = 0.f; acc_shift[j][p] = 0.f; }
#pragma unroll
    for (int j = 0; j < NEP; j++) { acc_be[j][0] = 0.f; acc_be[j][1] = 0.f; }
    // Weight gradients of this warp: De columns EW w.. (all C rows), Dc rows EW w.. (all C columns).
    // TDC holds the Dc gradient as De's: wdc[a][b] is (C rows 16a.., E columns EW w + 8b..).
#if TDC
#define WDC_A NK
#define WDC_B (EW / 8)
#else
#define WDC_A (EW / 16)
#define WDC_B (CP / 8)
#endif
#if !WS
    float wde[NK][EW / 8][4], wdc[WDC_A][WDC_B][4];
#pragma unroll
    for (int a = 0; a < NK; a++)
#pragma unroll
        for (int b = 0; b < EW / 8; b++)
#pragma unroll
            for (int k = 0; k < 4; k++) wde[a][b][k] = 0.f;
#pragma unroll
    for (int a = 0; a < WDC_A; a++)
#pragma unroll
        for (int b = 0; b < WDC_B; b++)
#pragma unroll
            for (int k = 0; k < 4; k++) wdc[a][b][k] = 0.f;
#endif
    __syncthreads();
    const int lr0 = 16 * t + g;  // local rows lr0 and lr0 + 8
#if WS
    // The NQ weight-gradient warps. The first NQ / 2 sum Dc += E^T GM, the others De^T += GP^T Z,
    // over the staged rows of each step: warp u holds E rows 16 MT u.. (MT m-tiles) and all C
    // columns (n-blocks of 8), so each B fragment serves MT products.
    if (warp >= NW) {
        const int mat = (warp - NW) / (NQ / 2), u0 = (warp - NW) % (NQ / 2) * MT;
        const unsigned short* sa = mat ? sGP : sE;
        float acc[MT][C / 8][4];
#pragma unroll
        for (int i = 0; i < MT; i++)
#pragma unroll
            for (int n = 0; n < C / 8; n++)
#pragma unroll
                for (int k = 0; k < 4; k++) acc[i][n][k] = 0.f;
        int zb = 0;
        for (int step = blockIdx.x; step < nsteps; step += gridDim.x) {
            bar_wait(mat ? READY_GP : READY_GM);
            const unsigned short* sb = mat ? sZ + zb * ROWS * SC : sGM;
#pragma unroll
            for (int ks = 0; ks < NT; ks++) {
                unsigned a[MT][4];
#pragma unroll
                for (int i = 0; i < MT; i++) a_km(a[i], sa, SE, 16 * ks, 16 * (u0 + i), lane);
#pragma unroll
                for (int nn = 0; nn < (C / 8 + 1) / 2; nn++) {
                    unsigned b[4];
                    b_kn(b, sb, SC, 16 * ks, 16 * nn, lane);
#pragma unroll
                    for (int i = 0; i < MT; i++) {
                        mma(acc[i][2 * nn], a[i], b[0], b[1]);
                        // An odd C / 8 (C = 72) leaves the last pair one n-block.
                        if (2 * nn + 1 < C / 8) mma(acc[i][min(2 * nn + 1, C / 8 - 1)], a[i], b[2], b[3]);
                    }
                }
            }
            bar_arrive(mat ? FREE_GP : FREE_GM);
            zb ^= 1;
        }
        float* pm = pmat_p + (long)blockIdx.x * (2 * C * E);
#pragma unroll
        for (int i = 0; i < MT; i++)
#pragma unroll
            for (int n = 0; n < C / 8; n++)
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    const int e = 16 * (u0 + i) + g + 8 * (k >> 1), c = 8 * n + 2 * q + (k & 1);
                    pm[mat ? c * E + e : C * E + e * C + c] = acc[i][n][k];
                }
    } else {
    int zb = 0;  // the Z tile of this step
#endif
    for (int step = blockIdx.x; step < nsteps; step += gridDim.x) {
        const ROW_T row0 = (ROW_T)step * ROWS + lr0;
#if WS
        unsigned short* const sZs = sZ + zb * ROWS * SC;
#else
        unsigned short* const sZs = sZ;
#endif
        const int next = step + gridDim.x;
#if G1
        // dw and g_m of this step; the carry, the last group, may still be in flight.
        cp_wait_n<1>();
#else
        cp_wait();
#endif
        __syncwarp();
        // z = q(dw * gain; s1, -128) + shift on this warp's C columns, staged in sZ.
        unsigned dwu[NJ][2], zok = 0, zs[NJ][2];
#pragma unroll
        for (int j = 0; j < NJ; j++)
#pragma unroll
            for (int r = 0; r < 2; r++)
                dwu[j][r] = *(const unsigned*)&bDW[(lr0 + 8 * r) * C + (((NJ * h + j) ^ DSWZ(g)) << 3) + 2 * q];
        __syncwarp();
        if (next < nsteps) load_dw(next);
        cp_commit();
#pragma unroll
        for (int j = 0; j < NJ; j++) {
            const float2 gain = GAIN(j), shift = SHIFT(j);
#pragma unroll
            for (int r = 0; r < 2; r++) {
                const unsigned u = dwu[j][r];
                float z[2], tz[2];
#pragma unroll
                for (int p = 0; p < 2; p++) {
                    const float a = (p ? hi16(u) : lo16(u)) * pick(gain, p);
                    const float v = fdiv(a, rs1);
                    const float r1 = rnd(v);
                    const float c1 = clamp8(r1);
                    const bool ok = c1 == r1;
                    tz[p] = ok ? c1 - v : c1;
                    zok |= (unsigned)ok << (4 * j + 2 * r + p);
                    z[p] = fmaf(c1, s1, pick(shift, p));
                }
                sTZ[(j * 2 + r) * 32] = packh(tz[0], tz[1]);
                zs[j][r] = pack(z[0], z[1]);
            }
        }
#if LATE
        // The weight gradients of the last step have read the staged tiles. The barrier waits
        // only here, so the warps that finish them first already form z.
        __syncthreads();
#endif
#pragma unroll
        for (int j = 0; j < NJ; j++)
#pragma unroll
            for (int r = 0; r < 2; r++) *(unsigned*)&sZs[(lr0 + 8 * r) * SC + CW * h + 8 * j + 2 * q] = zs[j][r];
        // Until the weight gradients, a warp reads only the rows of its own tile.
        pair_sync(t);
#if WS
        // E and GM of the previous step are read.
        if (step != blockIdx.x) bar_wait(FREE_GM);
#endif
        // pre = z @ De on this warp's E columns; e = qleaky(pre + be; s2), staged in sE.
        unsigned eok = 0;
        unsigned eneg = 0;  // the pre-activation is negative: the gradient slope is 1/8
        {
            unsigned za[RELOAD ? 1 : NK][4];
#pragma unroll
            for (int kk = 0; kk < (RELOAD ? 0 : NK); kk++) a_mk(za[kk], sZs, SC, 16 * t, 16 * kk, lane);
#pragma unroll
            for (int nb = 0; nb < NEP; nb += 2) {
                float d[2][4];
#pragma unroll
                for (int k = 0; k < 4; k++) { d[0][k] = 0.f; d[1][k] = 0.f; }
#pragma unroll
                for (int kk = 0; kk < NK; kk++) {
                    unsigned b[4];
                    if (RELOAD) a_mk(za[0], sZs, SC, 16 * t, 16 * kk, lane);
                    b_kn(b, sDe, SE, 16 * kk, EP * h + 8 * nb, lane);
                    mma(d[0], za[RELOAD ? 0 : kk], b[0], b[1]);
                    mma(d[1], za[RELOAD ? 0 : kk], b[2], b[3]);
                }
#pragma unroll
                for (int hh = 0; hh < 2; hh++) {
                    const int n = nb + hh;
                    const unsigned pp[2] = {pack(d[hh][0], d[hh][1]), pack(d[hh][2], d[hh][3])};
                    const float2 be = BE(n);
                    float ev[4], te[4];
#pragma unroll
                    for (int k = 0; k < 4; k++) {
                        const unsigned u = pp[k >> 1];
                        const float uv = ((k & 1) ? hi16(u) : lo16(u)) + pick(be, k & 1);
                        const float v = fdiv(uv, rs2);
#if ILEAKY
                        // The leaky code in integer operations, as `qleaky` of `row_fwd`. Outside the
                        // range, no code is in range.
                        const float bv = __fadd_rn(v, 12582912.f), r2 = __fsub_rn(bv, 12582912.f);
                        const int b = max(__float_as_int(bv), QK - 1024);
                        const float code = __int_as_float(min(max(b, (b >> 3) + (QK - QK / 8)), QK + 127)) - 12582912.f;
                        const bool ok = r2 <= 127.f && r2 >= -1024.f, neg = uv < 0.f;
#else
                        const float r2 = rintf(v);
                        const float c2 = fminf(r2, 127.f);
                        const float code = fmaxf(fmaxf(c2, floorf(c2 * 0.125f)), -128.f);
                        const bool ok = c2 == r2 && r2 >= -1024.f, neg = uv < 0.f;
#endif
                        te[k] = ok ? code - (neg ? 0.125f * v : v) : code;
                        eok |= (unsigned)ok << (4 * n + k);
                        eneg |= (unsigned)neg << (4 * n + k);
                        ev[k] = code * s2;
                    }
                    sTE[(n * 2) * 32] = packh(te[0], te[1]);
                    sTE[(n * 2 + 1) * 32] = packh(te[2], te[3]);
                    *(unsigned*)&sE[lr0 * SE + EP * h + 8 * n + 2 * q] = pack(ev[0], ev[1]);
                    *(unsigned*)&sE[(lr0 + 8) * SE + EP * h + 8 * n + 2 * q] = pack(ev[2], ev[3]);
                }
            }
        }
#if !(SPLIT || MREAD)
        // m reads E of the whole tile. With m of the forward, no warp reads another's part
        // until GM is staged.
        pair_sync(t);
#endif
        // m = e @ Dc on this warp's C columns, as bf16 pairs: mp[j][r] holds row lr0 + 8r.
#if !G1
        unsigned mp[NJ][2];
#endif
#if G1
        // g_m comes from pass 0; m is unused.
#elif SPLIT || MREAD
        // The forward's m, staged with gy.
#pragma unroll
        for (int j = 0; j < NJ; j++)
#pragma unroll
            for (int r = 0; r < 2; r++)
                mp[j][r] = *(const unsigned*)&bM[(lr0 + 8 * r) * C + (((NJ * h + j) ^ DSWZ(g)) << 3) + 2 * q];
#else
        {
            float d[NJ][4];
#pragma unroll
            for (int j = 0; j < NJ; j++)
#pragma unroll
                for (int k = 0; k < 4; k++) d[j][k] = 0.f;
#pragma unroll
            for (int kk = 0; kk < E / 16; kk++) {
                unsigned ae[4];
                a_mk(ae, sE, SE, 16 * t, 16 * kk, lane);
#pragma unroll
                for (int nb = 0; nb < NJ; nb += 2) {
                    unsigned b[4];
                    b_kn(b, sDc, SC, 16 * kk, CW * h + 8 * nb, lane);
                    mma(d[nb], ae, b[0], b[1]);
                    // An odd NJ (C = 72) leaves the last pair one n-block.
                    if (nb + 1 < NJ) mma(d[nb + 1 < NJ ? nb + 1 : nb], ae, b[2], b[3]);
                }
            }
#pragma unroll
            for (int j = 0; j < NJ; j++)
#pragma unroll
                for (int r = 0; r < 2; r++) mp[j][r] = pack(d[j][2 * r], d[j][2 * r + 1]);
        }
#endif
        // The output and its gradient on this warp's C columns; g_m staged in sGM.
#pragma unroll
        for (int j = 0; j < NJ; j++) {
            float gmv[4];
#if POST && !G1
            const float2 pk = POSTV(0, j), ph = POSTV(1, j), pg = POSTV(2, j), pa = POSTV(3, j), pb = POSTV(4, j);
#endif
#pragma unroll
            for (int r = 0; r < 2; r++) {
                const ROW_T row = row0 + 8 * r;
                const int lr = lr0 + 8 * r;
                const unsigned short cu =
                    POST && !G1 ? *(const unsigned short*)&bCO[lr * C + CW * h + 8 * j + 2 * q] : 0;
                const float2 gy = *(const float2*)&bGY[
                    lr * C + (((2 * NJ * h + 2 * j + (q >> 1)) ^ GSWZ(g)) << 2) + 2 * (q & 1)];
                float dxs[2];
#pragma unroll
                for (int p = 0; p < 2; p++) {
                    const float gyv = p ? gy.y : gy.x;
#if !G1
                    const float mv = p ? hi16(mp[j][r]) : lo16(mp[j][r]);
#endif
#if G1
                    // bGY holds g_m of pass 0, which is also the skip gradient it wrote.
                    gmv[2 * r + p] = gyv;
                    dxs[p] = gyv;
#elif POST
                    // y = x + m = codes * s_in + m (one fma); out = clamp(round(y * k + h)).
                    // The gradient of y goes to the skip and to m:
                    // where(in range, gy, 0) * gain2 + alpha2 + beta2 * y.
                    const float y = fmaf(i8f(cu, p), s_in, mv);
                    const float rp = rnd(fmaf(y, pick(pk, p), pick(ph, p)));
                    const float gz = clamp8(rp) == rp ? gyv : 0.f;
                    dxs[p] = fmaf(pick(pb, p), y, fmaf(gz, pick(pg, p), pick(pa, p)));
                    // ZROW: the rows past M pass no gradient (see below).
                    gmv[2 * r + p] = ZROW && row >= M ? 0.f : dxs[p];
#else
                    const float vm = fdiv(mv, rso);
                    const float rm = rnd(vm);
                    const float mn = clamp8(rm);
                    // The straight-through gradient of round(v / s) * s passes g.
                    gmv[2 * r + p] = mn == rm ? gyv : 0.f;
                    if (PASS == 0) {
                        acc_sout = fmaf(gyv, mn, acc_sout);
                        acc_sout = fmaf(-gmv[2 * r + p], vm, acc_sout);
                    }
                    dxs[p] = 0.f;
#endif
                }
                if (POST && PASS == 0 && row < M)
                    *(float2*)&dxs_p[row * C + CW * h + 8 * j + 2 * q] = make_float2(dxs[0], dxs[1]);
            }
            *(unsigned*)&sGM[lr0 * SC + CW * h + 8 * j + 2 * q] = pack(gmv[0], gmv[1]);
            *(unsigned*)&sGM[(lr0 + 8) * SC + CW * h + 8 * j + 2 * q] = pack(gmv[2], gmv[3]);
        }
#if POST && !G1 && !ZROW
        // The rows past M pass no gradient, so they add nothing to the sums (only the last step
        // has such rows).
        if (row0 + 8 >= M) {
#pragma unroll
            for (int j = 0; j < NJ; j++)
#pragma unroll
                for (int r = 0; r < 2; r++)
                    if (row0 + 8 * r >= M) *(unsigned*)&sGM[(lr0 + 8 * r) * SC + CW * h + 8 * j + 2 * q] = 0u;
        }
#endif
        __syncwarp();
#if SPLIT && PASS && !G1
        // The carry of pass 0 takes the place of gy until g_z; the next gy follows it.
        load_f32(bGY, carry_p, step);
#else
        if (next < nsteps) load_gc(next);
#endif
        cp_commit();
        pair_sync(t);
#if WS
        bar_arrive(READY_GM);
        // Z and GP of the previous step are read.
        if (step != blockIdx.x) bar_wait(FREE_GP);
#endif
        // g_e = g_m @ Dc^T on this warp's E columns; g_pre through e = qleaky(pre + be; s2),
        // staged in sGP.
        {
            unsigned gma[RELOAD ? 1 : NK][4];
#pragma unroll
            for (int kk = 0; kk < (RELOAD ? 0 : NK); kk++) a_mk(gma[kk], sGM, SC, 16 * t, 16 * kk, lane);
#pragma unroll
            for (int nb = 0; nb < NEP; nb += 2) {
                float d0[4] = {0.f, 0.f, 0.f, 0.f}, d1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int kk = 0; kk < NK; kk++) {
                    unsigned b[4];
                    if (RELOAD) a_mk(gma[0], sGM, SC, 16 * t, 16 * kk, lane);
                    b_nk(b, sDc, SC, 16 * kk, EP * h + 8 * nb, lane);
                    mma(d0, gma[RELOAD ? 0 : kk], b[0], b[1]);
                    mma(d1, gma[RELOAD ? 0 : kk], b[2], b[3]);
                }
#pragma unroll
                for (int hh = 0; hh < 2; hh++) {
                    const int n = nb + hh;
                    float gp[4];
#pragma unroll
                    for (int k = 0; k < 4; k++) {
                        const float g_e = hh ? d1[k] : d0[k];
                        const float g_pre = (eok >> (4 * n + k)) & 1u ? ((eneg >> (4 * n + k)) & 1u ? 0.125f * g_e : g_e) : 0.f;
                        const unsigned tu = sTE[(n * 2 + (k >> 1)) * 32];
                        const float te = (k & 1) ? hih(tu) : loh(tu);
                        acc_s2 = fmaf(g_e, te, acc_s2);
                        acc_be[n][k & 1] += g_pre;
                        gp[k] = g_pre;
                    }
                    *(unsigned*)&sGP[lr0 * SE + EP * h + 8 * n + 2 * q] = pack(gp[0], gp[1]);
                    *(unsigned*)&sGP[(lr0 + 8) * SE + EP * h + 8 * n + 2 * q] = pack(gp[2], gp[3]);
                }
            }
        }
#if WS
        bar_arrive(READY_GP);
#endif
        pair_sync(t);
        // g_z = g_pre @ De^T on this warp's C columns; then the gradient through z and a = dw * gain.
        {
            float d[NJ][4];
#pragma unroll
            for (int j = 0; j < NJ; j++)
#pragma unroll
                for (int k = 0; k < 4; k++) d[j][k] = 0.f;
#if SPLIT && PASS
            // Continue the sums of pass 0. G1: the carry is the oldest of 3 pending groups (the
            // carry, then the next dw and the next g_m).
#if G1
            cp_wait_n<2>();
            const float* ca = bCA;
#else
            cp_wait();
            const float* ca = bGY;
#endif
            __syncwarp();
#pragma unroll
            for (int j = 0; j < NJ; j++)
#pragma unroll
                for (int r = 0; r < 2; r++) {
                    const float2 v = *(const float2*)&ca[
                        (lr0 + 8 * r) * C + (((2 * NJ * h + 2 * j + (q >> 1)) ^ GSWZ(g)) << 2) + 2 * (q & 1)];
                    d[j][2 * r] = v.x;
                    d[j][2 * r + 1] = v.y;
                }
            __syncwarp();
#if G1
            if (next < nsteps) load_f32(bCA, carry_p, next);
#else
            if (next < nsteps) load_gc(next);
#endif
            cp_commit();
#endif
#pragma unroll
            for (int kk = 0; kk < E / 16; kk++) {
                unsigned ag[4];
                a_mk(ag, sGP, SE, 16 * t, 16 * kk, lane);
#pragma unroll
                for (int nb = 0; nb < NJ; nb += 2) {
                    unsigned b[4];
                    b_nk(b, sDe, SE, 16 * kk, CW * h + 8 * nb, lane);
                    mma(d[nb], ag, b[0], b[1]);
                    if (nb + 1 < NJ) mma(d[nb + 1 < NJ ? nb + 1 : nb], ag, b[2], b[3]);
                }
            }
#if SPLIT && !PASS
#pragma unroll
            for (int j = 0; j < NJ; j++)
#pragma unroll
                for (int r = 0; r < 2; r++) {
                    const ROW_T row = row0 + 8 * r;
                    if (row < M) *(float2*)&carry_p[row * C + CW * h + 8 * j + 2 * q] = make_float2(d[j][2 * r], d[j][2 * r + 1]);
                }
#else
#pragma unroll
            for (int j = 0; j < NJ; j++) {
                const float2 gain = GAIN(j);
#pragma unroll
                for (int r = 0; r < 2; r++) {
                    const ROW_T row = row0 + 8 * r;
                    float gd[2];
#pragma unroll
                    for (int p = 0; p < 2; p++) {
                        const float g_z = d[j][2 * r + p];
                        const float dwv = p ? hi16(dwu[j][r]) : lo16(dwu[j][r]);
                        const float g_a = (zok >> (4 * j + 2 * r + p)) & 1u ? g_z : 0.f;
                        acc_shift[j][p] += g_z;
                        const unsigned tu = sTZ[(j * 2 + r) * 32];
                        const float tzv = p ? hih(tu) : loh(tu);
                        acc_s1 = fmaf(g_z, tzv, acc_s1);
                        acc_gain[j][p] = fmaf(g_a, dwv, acc_gain[j][p]);
                        gd[p] = g_a * pick(gain, p);
                    }
                    if (row < M) *(unsigned*)&gdw_p[row * C + CW * h + 8 * j + 2 * q] = pack(gd[0], gd[1]);
                }
            }
#endif
        }
#if WS
        zb ^= 1;
#else
        // Weight gradients over the staged rows of all tiles: De += Z^T GP (E columns
        // EW w..), Dc += E^T GM (E rows EW w..).
        __syncthreads();
#if TDC
        // EW = 24: three n-blocks, so the second x4 load of each operand uses half its fragments.
        // Dc^T += GM^T E.
#define NB2 ((EW + 15) / 16)
#pragma unroll
        for (int ks = 0; ks < NT; ks++) {
            unsigned b[NB2][4], be[NB2][4];
#pragma unroll
            for (int i = 0; i < NB2; i++) {
                b_kn(b[i], sGP, SE, 16 * ks, EW * warp + 16 * i, lane);
                b_kn(be[i], sE, SE, 16 * ks, EW * warp + 16 * i, lane);
            }
#pragma unroll
            for (int a = 0; a < NK; a++) {
                unsigned az[4], ag[4];
                a_km(az, sZ, SC, 16 * ks, 16 * a, lane);
                a_km(ag, sGM, SC, 16 * ks, 16 * a, lane);
#pragma unroll
                for (int i = 0; i < NB2; i++) {
                    mma(wde[a][2 * i], az, b[i][0], b[i][1]);
                    mma(wdc[a][2 * i], ag, be[i][0], be[i][1]);
                    if (2 * i + 1 < EW / 8) {
                        mma(wde[a][min(2 * i + 1, EW / 8 - 1)], az, b[i][2], b[i][3]);
                        mma(wdc[a][min(2 * i + 1, EW / 8 - 1)], ag, be[i][2], be[i][3]);
                    }
                }
            }
        }
#else
#pragma unroll
        for (int ks = 0; ks < NT; ks++) {
            unsigned b[EW / 16][4], ae[EW / 16][4];
#pragma unroll
            for (int i = 0; i < EW / 16; i++) {
                b_kn(b[i], sGP, SE, 16 * ks, EW * warp + 16 * i, lane);
                a_km(ae[i], sE, SE, 16 * ks, EW * warp + 16 * i, lane);
            }
#pragma unroll
            for (int a = 0; a < NK; a++) {
                unsigned az[4];
                a_km(az, sZ, SC, 16 * ks, 16 * a, lane);
#pragma unroll
                for (int i = 0; i < EW / 16; i++) {
                    mma(wde[a][2 * i], az, b[i][0], b[i][1]);
                    mma(wde[a][2 * i + 1], az, b[i][2], b[i][3]);
                }
            }
#pragma unroll
            for (int nn = 0; nn < NK; nn++) {
                unsigned bc[4];
                b_kn(bc, sGM, SC, 16 * ks, 16 * nn, lane);
#pragma unroll
                for (int i = 0; i < EW / 16; i++) {
                    mma(wdc[i][2 * nn], ae[i], bc[0], bc[1]);
                    mma(wdc[i][2 * nn + 1], ae[i], bc[2], bc[3]);
                }
            }
        }
#endif
#if !LATE
        __syncthreads();
#endif
#endif
    }
#if WS
    // The weight-gradient warps have read the last step.
    if (blockIdx.x < nsteps) {
        bar_wait(FREE_GM);
        bar_wait(FREE_GP);
    }
#endif
#if LATE
    // The weight gradients of the last step have read E (below, the per-warp sums).
    __syncthreads();
#endif
    // Per-warp sums in the free staged tiles E and GP: red[warp] holds the columns the warp owns (gain and shift C columns
    // CW h.., be E columns EP h..) and its three scale sums.
    static_assert(NW * (2 * C + E + 3) * 4 <= OFS_DW - OFS_E, "the per-warp sums overflow");
    float (*red)[2 * C + E + 3] = (float (*)[2 * C + E + 3])sE;
    warp_sums(red[warp], CW * h, EP * h, acc_gain, acc_shift, acc_be, acc_sout, acc_s1, acc_s2, lane);
#if WS
    }
    float (*red)[2 * C + E + 3] = (float (*)[2 * C + E + 3])sE;
#endif
    __syncthreads();
#if SPLIT
    float* pv = pvec_p + (long)blockIdx.x * (4 * C + 4 * E);
#else
    float* pv = pvec_p + (long)blockIdx.x * (4 * C + 2 * E);
#endif
    for (int i = threadIdx.x; i < 4 * C + 2 * E; i += LB_THREADS) {
        float v = 0.f;
        int src = -1, hh = -1;  // hh: the part that owns the column, or -1 for all NW warps
        if (i < C) { src = i; hh = i / CW; }
        else if (i < 2 * C) { src = i; hh = (i - C) / CW; }
        else if (i < 2 * C + E) { src = i; hh = (i - 2 * C) / EP; }
        else if (i == 2 * C + E) src = 2 * C + E;
        else if (i == 3 * C + E) src = 2 * C + E + 1;
        else if (i == 4 * C + E) src = 2 * C + E + 2;
        if (src >= 0) {
            if (hh >= 0) {
                for (int tt = 0; tt < NT; tt++) v += red[tt * NH + hh][src];
            } else {
                for (int w = 0; w < NW; w++) v += red[w][src];
            }
        }
#if SPLIT
        // Pass 0 owns the s_out range, pass 1 the gain, shift, and s1 ranges; each owns its half of
        // the be and s2 ranges.
        const bool own = i < 2 * C || (i >= 3 * C + E && i < 4 * C + E) ? PASS == 1 : (i < 2 * C + E || i >= 3 * C + E || PASS == 0);
        if (own) pv[i < 2 * C ? i : (i < 2 * C + E ? i + PASS * E : (i < 4 * C + E ? i + E : i + E + PASS * E))] = v;
#else
        pv[i] = v;
#endif
    }
#if SPLIT
    // De is C x 2E and Dc is 2E x C; the pass writes De columns and Dc rows PASS E...
    float* pm = pmat_p + (long)blockIdx.x * (4 * C * E);
#define DE_AT(c, e) ((c) * 2 * E + PASS * E + (e))
#define DC_AT(e, c) (2 * C * E + (PASS * E + (e)) * C + (c))
#else
    float* pm = pmat_p + (long)blockIdx.x * (2 * C * E);
#define DE_AT(c, e) ((c) * E + (e))
#define DC_AT(e, c) (C * E + (e) * C + (c))
#endif
#if !WS
#pragma unroll
    for (int a = 0; a < NK; a++)
#pragma unroll
        for (int b = 0; b < EW / 8; b++)
#pragma unroll
            for (int k = 0; k < 4; k++) {
                const int c = 16 * a + g + 8 * (k >> 1), e = EW * warp + 8 * b + 2 * q + (k & 1);
                if (c < C) pm[DE_AT(c, e)] = wde[a][b][k];
            }
#pragma unroll
    for (int a = 0; a < WDC_A; a++)
#pragma unroll
        for (int b = 0; b < WDC_B; b++)
#pragma unroll
            for (int k = 0; k < 4; k++) {
#if TDC
                const int c = 16 * a + g + 8 * (k >> 1), e = EW * warp + 8 * b + 2 * q + (k & 1);
#else
                const int e = EW * warp + 16 * a + g + 8 * (k >> 1), c = 8 * b + 2 * q + (k & 1);
#endif
                if (c < C) pm[DC_AT(e, c)] = wdc[a][b][k];
            }
#endif
}
"""
)

# Widths that run in two passes over the halves of E (SPLIT).
SPLIT = {(128, 256)}
# Per C: E columns of a warp part, and warps per block.
EP = {16: 32, 40: 16, 48: 32, 64: 32, 72: 48, 128: 32}
NW = {16: 2, 40: 5, 48: 6, 64: 8, 72: 9, 128: 8}
# Per C: blocks per SM of the persistent grid (NW warps and `smem` bytes each), also the MINB of
# the launch bounds.
BLOCKS_PER_SM = {16: 8, 40: 3, 48: 2, 64: 1, 72: 1, 128: 1}
# Widths whose backward with post reads m of the forward (MREAD) when the caller passes it.
MREAD = {40, 64, 72}
# Widths whose weight gradients NQ more warps sum (WS).
WS = {72}
# Per WS width: the weight-gradient warps, NQ / 2 per matrix; each holds E / (8 NQ) m-tiles.
WS_NQ = {72: 6}


def smem(
    c: int,
    e: int,
    post: bool,
    split: bool = False,
    mread: bool = False,
    ws: bool = False,
    g1: bool = False,
) -> int:
    """Shared memory in bytes; see the offsets in the source. At a SPLIT width, e is the half."""
    ep, nw = EP[c], NW[c]
    nh = e // ep
    rows = 16 * nw // nh  # rows per step
    cp = -(-c // 16) * 16  # C padded to whole k-chunks
    n = 2 * (cp * (e + 8) + e * (cp + 8) + 2 * rows * (cp + 8) + 2 * rows * (e + 8))
    # The fp16 LSQ terms: 2 NJ + 2 EP / 8 words per lane, NJ = C / (8 NH).
    n += 4 * (2 * c + e) + rows * c * (4 + 2 + 1) + 4 * nw * 32 * (c // (4 * nh) + ep // 4)
    # With post, the five post-norm vectors add 5 * C floats; SPLIT stages the m tile.
    # WS adds the second Z tile. G1 drops the codes tile (rows C bytes) and widens the m tile to the
    # fp32 carry tile (rows C bytes more).
    n += 4 * 5 * c * post + 2 * rows * c * (split or mread) + 2 * rows * (cp + 8) * ws
    return n + rows * c * g1


def pass_smem(c: int, e: int, post: bool, mread: bool) -> list[int]:
    """Shared memory in bytes of each pass of a launch at width (C, E)."""
    split = (c, e) in SPLIT
    ws = c in WS and not split
    eh = e // 2 if split else e
    return [
        smem(c, eh, post, split, mread, ws, split and p == 1 and post) for p in range(1 + split)
    ]


def grid(device, c: int) -> int:
    return BLOCKS_PER_SM[c] * num_sms(device)


def _row_backward(dw, codes, gy, vec, scal, de, dc, m, post):
    """(g_dw, skip gradient, pvec, pmat) as `row_bwd.row_backward` writes them.

    Without post, the codes are unused and the skip gradient is empty.
    m is the forward's m (bf16) at a SPLIT width and, with post, at the widths of
    `MREAD`; elsewhere it is unused.
    """
    c, e = de.shape
    n = dw.numel() // c
    nprog = grid(dw.device, c)
    g_dw = torch.empty_like(dw)
    dxs = torch.empty(dw.shape if post else 0, device=dw.device, dtype=torch.float32)
    f32 = {"device": dw.device, "dtype": torch.float32}
    pvec = torch.empty(nprog, 4 * c + 2 * e, **f32)
    pmat = torch.empty(nprog, 2 * c * e, **f32)
    split = (c, e) in SPLIT
    defines = {"POST": int(post), "E": e, "C": c}
    defines.update(EP=EP[c], NW=NW[c], MINB=BLOCKS_PER_SM[c])
    mread = post and not split and c in MREAD and m.numel() == dw.numel()
    if split:
        defines.update(E=e // 2, SPLIT=1)
    if mread:
        defines["MREAD"] = 1
    nw = NW[c]
    ws = c in WS and not split
    if ws:
        defines.update(WS=1, NQ=WS_NQ[c])
    assert n * c < 2**31, "the row indices are 32 bits"
    carry = torch.empty((n, c) if split else 0, **f32)
    for p, size in enumerate(pass_smem(c, e, post, mread)):
        if split:
            defines["PASS"] = p
        fn = runtime.function(dw.device, "rowbwdwide", defines, _SRC, size)
        runtime.launch(
            fn,
            (nprog, 1),
            [dw, codes, gy, g_dw, dxs, vec, scal, de, dc, pvec, pmat, m, carry],
            [n],
            dw.device,
            size,
            threads=32 * (nw + ws * defines.get("NQ", 0)),
        )
    return g_dw, dxs, pvec, pmat


def _row_backward_fake(dw, codes, gy, vec, scal, de, dc, m, post):
    c, e = de.shape
    nprog = grid(dw.device, c)
    return (
        torch.empty_like(dw),
        dw.new_empty(dw.shape if post else 0, dtype=torch.float32),
        dw.new_empty(nprog, 4 * c + 2 * e, dtype=torch.float32),
        dw.new_empty(nprog, 2 * c * e, dtype=torch.float32),
    )


row_backward = runtime.op(
    "row_backward_wide(Tensor dw, Tensor codes, Tensor gy, Tensor vec, Tensor scal, "
    "Tensor de, Tensor dc, Tensor m, bool post) "
    "-> (Tensor, Tensor, Tensor, Tensor)",
    _row_backward,
    _row_backward_fake,
)
