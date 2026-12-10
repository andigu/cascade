"""The fused BB pool and tail in training: a TF32 forward and a bf16 backward.

`fused_bb_head` computes, for every logical k of every shot b and every round t, the logit of
the pool, the pre Linear, the GRU, and the readout of the tail of `Decoder`:

    pre_t   = b1 + sum over data qubits s in supp(k) of v[b, t, s]
    x_t     = leaky(pre_t)                    (slope 1/8)
    a_t     = x_t @ W_ih^T + b_ih,   c_t = h_{t-1} @ W_hh^T + b_hh
    r = SIG(a_r + c_r), z = SIG(a_z + c_z), n = TANH(a_n + r * c_n)
    h_t     = n + z * (h_{t-1} - n)
    logit_t = h_t . w_o + b_o

with v = (u @ W1^T) / sqrt(weight) in fp32, computed by the caller: the pool and the first Linear
commute, so the forward gathers rows of v instead of pooling u. SIG and TANH are the table
functions of `quant.qat` in the forward and the exact functions in the backward.

Forward (`headfwd`). The matrix products run on TF32 tensor cores (mma.m16n8k8); the state and
all element-wise math stay fp32. The kernel handles C a multiple of 32 (the width of v) and
H = 32 (the hidden size). A block of NW warps owns 16 NW logicals of one shot; each warp owns 16
of them and walks all rounds with h in registers.

- The pool gathers rows of v (one round of one shot) as float4 loads of whole 128-byte lines.
  The block prefetches the next frame into L1.
- The six gate matrices and the biases sit in shared memory, the matrices rounded to TF32. All
  tiles in shared memory use an XOR swizzle (see `at`).
- The products order the k index so that an accumulator fragment is an A fragment (see
  `cfrag`). h feeds the next products from registers.
- The forward saves x and h of every round as the bf16 A fragments that the backward reads.

Backward precision. The products of the backward run on mma.m16n8k16 with bf16 operands and
fp32 sums: x, h_{t-1}, the weights, and the gate gradients enter the products as bf16. The state
gradient and the gates stay fp32. The backward writes the gradient of pre in bf16.

Layouts. A tile is 16 logicals. The kernels pad the logicals to ntp = 16 ceil(K / 256) tiles.
- xs (B, ntp, T, C / 16, 32) uint4: the A fragments of x (see `_frag_index`), one per k-chunk of
  16 columns.
- hs (B, ntp, T, 2, 32) uint4: the A fragments of h_t.
- dpre (Kp, B, T, C) bf16: the gradient of pre for the Kp = 16 NW gridDim.x rows of the grid
  (zeros past K).

`bf16bwd`: a warp owns one tile and walks the rounds backward. Each round it adds g_t w_o to the
gradient of h_t, recomputes the gates (the same code and order as the forward), forms the gate
gradients D in registers, then dx = D W_ih and dh += D_c W_hh from D as A fragments. The weight
gradients D^T x and D_c^T h_{t-1} sum over the block's rows: each warp transposes its D, x, and
h_{t-1} with movmatrix into fragment layout and stages them in shared memory; warp (mg, ng) then
sums the output tiles of m-group mg (3 m-tiles of 16 gates) and n-group ng over all warps' rows.
The sums for round t + 1 run in the same barrier interval as the gates of round t; warps 4 .. 7
run them before their round and warps 0 .. 3 after it. Each warp also sums g_t h_t, the
gradient of w_o.

`dvmm`: dv = supp^T dpre, a product with M = S exactly, written as (B, T, S, C).
"""

import functools

import torch

from cascade.model.kernels import runtime
from cascade.model.kernels.runtime import smem_limit

# Warps per block of the forward and the backward. In the forward, the launch bound of 2 blocks
# per SM caps the registers at 128.
NW = 8

_FWD_SRC = (
    r"""
// C (the width of v), H (the hidden size: 32), W (data qubits per logical), NW (warps per
// block), SIG_STEP and TANH_STEP come from the defines.
#define KX (C / 8)     // k-chunks of x
#define KH (H / 8)     // k-chunks of h; n-blocks of h and of each gate
#define KM (KX > KH ? KX : KH)
// The gate matrices in shared memory, as TF32 bits: W_ih (3 H rows of C words), then W_hh (3 H
// rows of H). Then the biases as floats (see `load_b`).
#define SWH (3 * H * C)
#define SWB (3 * H * C + 3 * H * H)
#define SW_WORDS (SWB + 6 * H + C)

// The tiles in shared memory have no padding. Word (r, c) of a tile with a row stride of RS words
// (a multiple of 32) sits at r * RS + (c ^ s(r)), with s(r) = 8 (2 b1 + (b0 ^ b2)) for the bits b
// of r. The swizzle permutes the 8-word groups of each row, so the 64-bit fragment accesses at
// (g, 8 kc + 2q) and the 128-bit stores of the gather are free of bank conflicts.
__device__ __forceinline__ int at(int r, int c, int rs) {
    return r * rs + (c ^ (((r & 2) << 3) | (((r ^ (r >> 2)) & 1) << 3)));
}
// The products of the recurrence order the k index of each 8-chunk as 0, 2, 4, 6, 1, 3, 5, 7:
// k-slot q holds column 2q and k-slot q + 4 holds column 2q + 1. In this order an accumulator
// fragment is an A fragment (`cfrag`), and the fragment loads are 64 bits wide.

"""
    + runtime.BF16_PACK
    + r"""__device__ __forceinline__ unsigned tf32(float f) {
    unsigned r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(f));
    return r;
}
__device__ __forceinline__ void mma(float (&d)[4], const unsigned (&a)[4], uint2 b) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y));
}
// A fragment (rows 0..15, k-chunk kc) of a 16-row tile of TF32 bits with row stride RS.
template <int RS>
__device__ __forceinline__ void afrag(unsigned (&a)[4], const unsigned* t, int kc, int g, int q) {
    const uint2 lo = *(const uint2*)&t[at(g, kc * 8 + 2 * q, RS)];
    const uint2 hi = *(const uint2*)&t[at(g + 8, kc * 8 + 2 * q, RS)];
    a[0] = lo.x; a[1] = hi.x; a[2] = lo.y; a[3] = hi.y;
}
// The A fragment of k-chunk nb, from the accumulator fragment of n-block nb.
__device__ __forceinline__ void cfrag(unsigned (&a)[4], const float (&c)[4]) {
    a[0] = tf32(c[0]); a[1] = tf32(c[2]); a[2] = tf32(c[1]); a[3] = tf32(c[3]);
}
// Operand B for x @ W^T (B[k][n] = W[n][k]); W has rows of RS words (C for W_ih, H for W_hh), as
// TF32 bits.
template <int RS>
__device__ __forceinline__ uint2 bT(const unsigned* w, int nb, int kc, int g, int q) {
    return *(const uint2*)&w[at(nb * 8 + g, kc * 8 + 2 * q, RS)];
}
// Table value of x; the table sits in shared memory.
__device__ __forceinline__ float lut(float x, const float* table, float step) {
    float i = fminf(fmaxf(rintf(x * step), -512.f), 511.f);
    return table[(int)i + 512];
}
// Copy the sigmoid and tanh tables to shared memory at tab (2 x 1024 floats).
__device__ __forceinline__ void load_tables(float* tab, const float* __restrict__ sig, const float* __restrict__ tnh) {
    for (int e = threadIdx.x; e < 2048; e += blockDim.x) tab[e] = e < 1024 ? __ldg(sig + e) : __ldg(tnh + e - 1024);
}
// The leaky activation (slope 1/8): max(p, p / 8) equals it for every p, and p / 8 is exact.
__device__ __forceinline__ float leaky(float p) { return fmaxf(p, 0.125f * p); }

// Row indices of a warp's 16 logicals: valid flags and global row numbers of the lane's rows g
// and g + 8.
struct Rows {
    long r0, r1;
    bool v0, v1;
};
// The rows, and the warp's support offsets in shared memory, as sidx[w][lr][j] = C * (support w
// of row lr + 4j), so that one int4 load gives a lane the offsets of its four gather rows.
__device__ __forceinline__ void load_rows(Rows& R, int* sidx, const int* __restrict__ idx, int K, int k0,
                                          int lane) {
    const int g = lane >> 2;
    R.r0 = k0 + g; R.r1 = k0 + g + 8;
    R.v0 = R.r0 < K; R.v1 = R.r1 < K;
    for (int e = lane; e < 16 * W; e += 32) {
        const int r = e / W, w = e % W;
        sidx[(w * 4 + (r & 3)) * 4 + (r >> 2)] = k0 + r < K ? __ldg(idx + (long)(k0 + r) * W + w) * C : 0;
    }
    __syncwarp();
}
// x = leaky(pre), pre = b1 + the sum of the W support rows of v (one round of one shot, shared by
// the block and cached in L1), into the warp's 16 x C tile xt as TF32 bits. Lane (lr, lc) sums
// rows lr + 4j (j < 4) at columns 32 cc + 4 lc .. 32 cc + 4 lc + 3 (cc < C / 32), so each load
// instruction reads 4 whole 128-byte lines of v.
__device__ __forceinline__ void gather(unsigned* xt, const int* sidx, const float* vf, const float* b1, int lane) {
    const int lr = lane >> 3, lc = lane & 7;
    float4 p[4][C / 32];
#pragma unroll
    for (int cc = 0; cc < C / 32; cc++) {
        const float4 bb = ((const float4*)b1)[lc + 8 * cc];
#pragma unroll
        for (int j = 0; j < 4; j++) p[j][cc] = bb;
    }
#pragma unroll
    for (int w = 0; w < W; w++) {
        const int4 o = *(const int4*)&sidx[(w * 4 + lr) * 4];
        const int oo[4] = {o.x, o.y, o.z, o.w};
#pragma unroll
        for (int j = 0; j < 4; j++) {
#pragma unroll
            for (int cc = 0; cc < C / 32; cc++) {
                const float4 a = __ldg((const float4*)(vf + oo[j]) + lc + 8 * cc);
                p[j][cc].x += a.x; p[j][cc].y += a.y; p[j][cc].z += a.z; p[j][cc].w += a.w;
            }
        }
    }
#pragma unroll
    for (int j = 0; j < 4; j++) {
#pragma unroll
        for (int cc = 0; cc < C / 32; cc++) {
            const float4 pj = p[j][cc];
            *(uint4*)&xt[at(lr + 4 * j, 32 * cc + 4 * lc, C)] =
                make_uint4(tf32(leaky(pj.x)), tf32(leaky(pj.y)), tf32(leaky(pj.z)), tf32(leaky(pj.w)));
        }
    }
}
// Prefetch one frame of v (S rows of C floats) into L1, one 128-byte line per thread.
__device__ __forceinline__ void prefetch_frame(const float* vf) {
    for (int r = threadIdx.x; r < S * C / 32; r += blockDim.x)
        asm volatile("prefetch.global.L1 [%0];" ::"l"(vf + r * 32));
}
// The x and h products of n-block nb: acc_r += x Wih_r^T + h Whh_r^T, acc_z likewise,
// a_n += x Wih_n^T, c_n += h Whh_n^T. The k-chunks of x and h alternate while both last.
__device__ __forceinline__ void gate_nb(float (&ar)[4], float (&az)[4], float (&an)[4], float (&cn)[4],
                                        const unsigned (&xa)[KX][4], const unsigned (&ha)[KH][4],
                                        const unsigned* sw, int nb, int g, int q) {
#pragma unroll
    for (int kc = 0; kc < KM; kc++) {
        if (kc < KX) {
            mma(ar, xa[kc], bT<C>(sw, nb, kc, g, q));
            mma(az, xa[kc], bT<C>(sw + H * C, nb, kc, g, q));
            mma(an, xa[kc], bT<C>(sw + 2 * H * C, nb, kc, g, q));
        }
        if (kc < KH) {
            mma(ar, ha[kc], bT<H>(sw + SWH, nb, kc, g, q));
            mma(az, ha[kc], bT<H>(sw + SWH + H * H, nb, kc, g, q));
            mma(cn, ha[kc], bT<H>(sw + SWH + 2 * H * H, nb, kc, g, q));
        }
    }
}
// The biases in shared memory at sb: b_ih, b_hh (3 H each), then b1 (C).
__device__ __forceinline__ void load_b(float* sb, const float* __restrict__ b_ih, const float* __restrict__ b_hh,
                                       const float* __restrict__ b1) {
    for (int e = threadIdx.x; e < 6 * H + C; e += blockDim.x)
        sb[e] = e < 3 * H ? __ldg(b_ih + e) : (e < 6 * H ? __ldg(b_hh + e - 3 * H) : __ldg(b1 + e - 6 * H));
}
__device__ __forceinline__ void load_w(unsigned* sw, const float* __restrict__ w_ih, const float* __restrict__ w_hh) {
    for (int e = threadIdx.x; e < 3 * H * C; e += blockDim.x) sw[at(e / C, e % C, C)] = tf32(w_ih[e]);
    for (int e = threadIdx.x; e < 3 * H * H; e += blockDim.x) sw[SWH + at(e / H, e % H, H)] = tf32(w_hh[e]);
}

extern "C" __global__ void __launch_bounds__(32 * NW, 2) headfwd(
        const float* __restrict__ v, const int* __restrict__ idx, const float* __restrict__ b1,
        const float* __restrict__ w_ih, const float* __restrict__ b_ih, const float* __restrict__ w_hh,
        const float* __restrict__ b_hh, const float* __restrict__ w_o, const float* __restrict__ b_o,
        const float* __restrict__ sig, const float* __restrict__ tnh, uint4* __restrict__ hs,
        uint4* __restrict__ xs, float* __restrict__ out, int K, int T) {
    extern __shared__ __align__(16) float smem[];
    unsigned* sw = (unsigned*)smem;  // SW_WORDS
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, q = lane & 3;
    unsigned* xt = sw + SW_WORDS + warp * 16 * C;  // x tile
    int* sidx = (int*)(sw + SW_WORDS + NW * 16 * C) + warp * 16 * W;
    float* stab = (float*)(sw + SW_WORDS + NW * 16 * C + NW * 16 * W);  // sigmoid, then tanh table
    float* sb = (float*)(sw + SWB);
    const long b = blockIdx.y;
    load_w(sw, w_ih, w_hh);
    load_b(sb, b_ih, b_hh, b1);
    load_tables(stab, sig, tnh);
    __syncthreads();
    Rows R;
    const int k0 = blockIdx.x * (16 * NW) + warp * 16;
    load_rows(R, sidx, idx, K, k0, lane);
    // xs and hs: (B, ntp, T, chunks, 32) uint4 with ntp = 16 ceil(K / 256), as the backward lays
    // them out.
    const long tb = (b * (16 * ((K + 255) / 256)) + k0 / 16) * T;
    uint4* xw = xs + tb * (KX / 2 * 32) + lane;
    uint4* hw = hs + tb * (2 * 32) + lane;
    float wo[KH][2];
#pragma unroll
    for (int nb = 0; nb < KH; nb++) {
        const float2 w2 = __ldg((const float2*)(w_o + nb * 8 + 2 * q));
        wo[nb][0] = w2.x; wo[nb][1] = w2.y;
    }
    const float bo = __ldg(b_o);
    float h[KH][4];
#pragma unroll
    for (int nb = 0; nb < KH; nb++)
#pragma unroll
        for (int i = 0; i < 4; i++) h[nb][i] = 0.f;
    for (int t = 0; t < T; t++) {
        if (t + 1 < T) prefetch_frame(v + (b * T + t + 1) * S * C);
        const float* vf = v + (b * T + t) * S * C;
        unsigned xa[KX][4], ha[KH][4];
        __syncwarp();  // the tile reads of the previous round are done
        gather(xt, sidx, vf, sb + 6 * H, lane);
        __syncwarp();
#pragma unroll
        for (int kc = 0; kc < KX; kc++) {
            afrag<C>(xa[kc], xt, kc, g, q);
            // xs holds the bf16 A fragments (m16n8k16) of x for the backward, from the x tile.
            if (kc & 1) {
                const int j = kc >> 1;
                const float2 a0 = *(const float2*)&xt[at(g, 16 * j + 2 * q, C)];
                const float2 a1 = *(const float2*)&xt[at(g + 8, 16 * j + 2 * q, C)];
                const float2 a2 = *(const float2*)&xt[at(g, 16 * j + 8 + 2 * q, C)];
                const float2 a3 = *(const float2*)&xt[at(g + 8, 16 * j + 8 + 2 * q, C)];
                xw[(t * (KX / 2) + j) * 32] = make_uint4(pack(a0.x, a0.y), pack(a1.x, a1.y), pack(a2.x, a2.y), pack(a3.x, a3.y));
            }
        }
#pragma unroll
        for (int kc = 0; kc < KH; kc++) cfrag(ha[kc], h[kc]);
        // ha holds h_{t-1}, so each n-block of h updates in place.
        float s0 = 0.f, s1 = 0.f;
#pragma unroll
        for (int nb = 0; nb < KH; nb++) {
            float ar[4] = {0.f, 0.f, 0.f, 0.f}, az[4] = {0.f, 0.f, 0.f, 0.f}, an[4] = {0.f, 0.f, 0.f, 0.f},
                  cn[4] = {0.f, 0.f, 0.f, 0.f};
            gate_nb(ar, az, an, cn, xa, ha, sw, nb, g, q);
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const int col = nb * 8 + 2 * q + (i & 1);
                const float xr = (ar[i] + sb[col]) + sb[3 * H + col];
                const float xz = (az[i] + sb[H + col]) + sb[4 * H + col];
                const float r = lut(xr, stab, SIG_STEP), z = lut(xz, stab, SIG_STEP);
                const float c_n = cn[i] + sb[5 * H + col];
                const float xn = (an[i] + sb[2 * H + col]) + r * c_n;
                const float n = lut(xn, stab + 1024, TANH_STEP);
                h[nb][i] = n + z * (h[nb][i] - n);
            }
            s0 += h[nb][0] * wo[nb][0] + h[nb][1] * wo[nb][1];
            s1 += h[nb][2] * wo[nb][0] + h[nb][3] * wo[nb][1];
        }
        // hs holds the bf16 A fragments of h_t (2 k-chunks of 16 units).
#pragma unroll
        for (int kc = 0; kc < 2; kc++)
            hw[(t * 2 + kc) * 32] = make_uint4(pack(h[2 * kc][0], h[2 * kc][1]), pack(h[2 * kc][2], h[2 * kc][3]),
                                               pack(h[2 * kc + 1][0], h[2 * kc + 1][1]), pack(h[2 * kc + 1][2], h[2 * kc + 1][3]));
        // The logit of round t: the 4 lanes of a row hold its 32 products.
        s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
        s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
        if (q == 0) {
            if (R.v0) out[(b * T + t) * K + R.r0] = s0 + bo;
            if (R.v1) out[(b * T + t) * K + R.r1] = s1 + bo;
        }
    }
}
"""
)
_BWD_SRC = (
    r"""
#define H 32
#define KC (C / 16)    // k-chunks of x
#define NXB (C / 8)    // n-blocks of x
#define NPX (NXB / 4)  // x n-blocks of a warp in the weight gradients
#define SK (S / 16)    // k-chunks of the support
typedef unsigned u32;
typedef unsigned short u16;

"""
    + runtime.BF16_PACK
    + r"""__device__ __forceinline__ float lo16(u32 x) { return __uint_as_float(x << 16); }
__device__ __forceinline__ float hi16(u32 x) { return __uint_as_float(x & 0xffff0000u); }
__device__ __forceinline__ float tanhx(float x) {
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ float sigx(float x) { return fmaf(0.5f, tanhx(0.5f * x), 0.5f); }
// The gradient of pre from the gradient d of x = leaky(pre), given x: x has the sign of pre, and
// the gradient at pre = 0 is the slope, as in torch.
__device__ __forceinline__ float dact(float d, float x) { return x > 0.f ? d : 0.125f * d; }
// The forward values of sigmoid and tanh are the table values of `quant.qat`, from the tables at
// stab (sigmoid, then tanh); the backward takes the gradient of the exact functions.
// The index rounds half to even as rintf: adding 1.5 2^23 leaves the rounded value in the low
// mantissa bits. Clamping first gives the same index and keeps |x step| small.
__device__ __forceinline__ float lut(float x, const float* table, float step) {
    const float v = fminf(fmaxf(x * step, -512.f), 511.f) + 12582912.f;
    return table[__float_as_int(v) - 0x4B400000 + 512];
}
#define SIGV(x) lut(x, stab, SIG_STEP)
#define TANV(x) lut(x, stab + 1024, TANH_STEP)
// TC copies of the tables, copy j at j TCS words (8 banks apart); lane l reads copy l % TC.
#define TCS 2056
__device__ __forceinline__ void load_tables(float* stab, const float* __restrict__ sig, const float* __restrict__ tnh) {
    for (int e = threadIdx.x; e < TC * 2048; e += blockDim.x) {
        const int f = e % 2048;
        stab[(e / 2048) * TCS + f] = f < 1024 ? __ldg(sig + f) : __ldg(tnh + f - 1024);
    }
}
__device__ __forceinline__ void mma(float (&d)[4], const u32 (&a)[4], u32 b0, u32 b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma(float (&d)[4], uint4 a, u32 b0, u32 b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm(u32 (&r)[4], u32 a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void ldsmt(u32 (&r)[4], u32 a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
// The transpose of the 8 x 8 bf16 matrix whose row lane / 4 holds columns 2 (lane % 4), + 1 in lane.
__device__ __forceinline__ u32 trn(u32 x) {
    u32 y;
    asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(y) : "r"(x));
    return y;
}

// Row-major bf16 matrices in shared memory with RS elements per row (32, 64, or 128) permute the
// 16-byte chunks of row r by XOR with sw(r), so that ldmatrix reads 8 rows without bank conflicts.
template <int RS>
__device__ __forceinline__ int sw(int r) { return RS >= 64 ? (r & 7) : ((r >> 1) & 3); }
template <int RS>
__device__ __forceinline__ int woff(int r, int ch) { return r * RS + ((ch ^ sw<RS>(r)) << 3); }
// Byte address for ldmatrix of rows r0 .. r0 + 7, chunks c0 .. c0 + 3 (r0 % 8 == 0, c0 % 4 == 0): matrix
// i is chunk c0 + i. As B (k = column, n = row) the result is the fragments of k-chunks c0 / 2, + 1.
template <int RS>
__device__ __forceinline__ u32 ldn(u32 base, int r0, int c0, int lane) {
    const int lr = lane & 7;
    return base + 2 * ((r0 + lr) * RS + ((c0 ^ (lane >> 3) ^ sw<RS>(lr)) << 3));
}
// Byte address for ldmatrix.trans of rows r0 .. r0 + 15, chunks c0, c0 + 1 (r0 % 16 == 0, c0 even): as B
// (k = row, n = column) the result is the fragments of n-blocks c0, c0 + 1.
template <int RS>
__device__ __forceinline__ u32 ldt(u32 base, int r0, int c0, int lane) {
    const int lr = (lane & 7) + (lane & 8);
    return base + 2 * ((r0 + lr) * RS + ((c0 ^ (lane >> 4) ^ sw<RS>(lr)) << 3));
}
__device__ __forceinline__ u32 smaddr(const void* p) { return (u32)__cvta_generic_to_shared(p); }

// The weights in shared memory as bf16 (W_ih: 3 H rows of C; W_hh: 3 H rows of H), and the biases sb:
// b_ir + b_hr, b_iz + b_hz, b_in, b_hn (H each), 2 H unused, then b1 (C; the forward only).
__device__ __forceinline__ void load_w(u16* wih, u16* whh, float* sb, const float* __restrict__ w_ih,
                                       const float* __restrict__ w_hh, const float* __restrict__ b_ih,
                                       const float* __restrict__ b_hh, const float* __restrict__ b1) {
#pragma unroll 4
    for (int e = threadIdx.x; e < 3 * H * C / 4; e += blockDim.x) {
        const float4 w = __ldg((const float4*)w_ih + e);
        const int c = 4 * e % C;
        *(uint2*)&wih[woff<C>(4 * e / C, c >> 3) + (c & 7)] = make_uint2(pack(w.x, w.y), pack(w.z, w.w));
    }
#pragma unroll 4
    for (int e = threadIdx.x; e < 3 * H * H / 4; e += blockDim.x) {
        const float4 w = __ldg((const float4*)w_hh + e);
        const int c = 4 * e % H;
        *(uint2*)&whh[woff<H>(4 * e / H, c >> 3) + (c & 7)] = make_uint2(pack(w.x, w.y), pack(w.z, w.w));
    }
    for (int e = threadIdx.x; e < 6 * H + (b1 ? C : 0); e += blockDim.x)
        sb[e] = e < 2 * H ? __ldg(b_ih + e) + __ldg(b_hh + e)
                : (e < 3 * H ? __ldg(b_ih + e) : (e < 4 * H ? __ldg(b_hh + e - H) : (e < 6 * H ? 0.f : __ldg(b1 + e - 6 * H))));
}

// The gate pre-activations of n-block nb (hidden units 8 nb ..): ar, az (x and h parts), an (x part),
// cn (h part), from the A fragments of x and h_{t-1}.
__device__ __forceinline__ void gates(float (&ar)[4], float (&az)[4], float (&an)[4], float (&cn)[4],
                                      const u32 (&xa)[KC][4], const u32 (&ha)[2][4], u32 wih, u32 whh,
                                      int nb, int lane) {
#pragma unroll
    for (int i = 0; i < 4; i++) ar[i] = az[i] = an[i] = cn[i] = 0.f;
    u32 b[4];
#pragma unroll
    for (int kc = 0; kc < KC; kc += 2) {
        ldsm(b, ldn<C>(wih, nb * 8, 2 * kc, lane));
        mma(ar, xa[kc], b[0], b[1]); mma(ar, xa[kc + 1], b[2], b[3]);
        ldsm(b, ldn<C>(wih, H + nb * 8, 2 * kc, lane));
        mma(az, xa[kc], b[0], b[1]); mma(az, xa[kc + 1], b[2], b[3]);
        ldsm(b, ldn<C>(wih, 2 * H + nb * 8, 2 * kc, lane));
        mma(an, xa[kc], b[0], b[1]); mma(an, xa[kc + 1], b[2], b[3]);
    }
    ldsm(b, ldn<H>(whh, nb * 8, 0, lane));
    mma(ar, ha[0], b[0], b[1]); mma(ar, ha[1], b[2], b[3]);
    ldsm(b, ldn<H>(whh, H + nb * 8, 0, lane));
    mma(az, ha[0], b[0], b[1]); mma(az, ha[1], b[2], b[3]);
    ldsm(b, ldn<H>(whh, 2 * H + nb * 8, 0, lane));
    mma(cn, ha[0], b[0], b[1]); mma(cn, ha[1], b[2], b[3]);
}
// The bf16 value of element i of n-block nb in the C layout, from the A fragments a of the same tile.
#define FRAG_AT(a, nb, i) (((i) & 1) ? hi16((a)[(nb) >> 1][((nb) & 1) * 2 + ((i) >> 1)]) \
                                     : lo16((a)[(nb) >> 1][((nb) & 1) * 2 + ((i) >> 1)]))
#define U4(u) {(u).x, (u).y, (u).z, (u).w}

#ifdef BWD
#if NW != 8
#error "the weight gradients of bf16bwd split their tiles over 8 warps"
#endif
// Staging per warp: the A fragments of D^T for the 8 m-tiles r0, r1, z0, z1, n0, n1, c0, c1 (16 gates by
// 16 rows each), and the B fragments of x (NXB n-blocks) and h_{t-1} (4 n-blocks), 16 rows by 8 columns.
#define NB (NXB + 4)
extern "C" __global__ void __launch_bounds__(32 * NW, 1) bf16bwd(
        const float* __restrict__ gl, const uint4* __restrict__ xs, const uint4* __restrict__ hs,
        const float* __restrict__ w_ih, const float* __restrict__ b_ih, const float* __restrict__ w_hh,
        const float* __restrict__ b_hh, const float* __restrict__ w_o, const float* __restrict__ sig,
        const float* __restrict__ tnh, u32* __restrict__ dpre, float* __restrict__ part, int K, int T, int NTP) {
    extern __shared__ __align__(16) unsigned char smem[];
    u16* wih = (u16*)smem;
    u16* whh = wih + 3 * H * C;
    float* sb = (float*)(whh + 3 * H * H);           // b_ih, b_hh
    uint4* stD = (uint4*)(sb + 6 * H);         // [NW][8][32]
    uint2* stX = (uint2*)(stD + NW * 8 * 32);  // [2][NW][NB][32]
    float* stab = (float*)(stX + 2 * NW * NB * 32);  // the sigmoid and tanh tables (TC copies)
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, q = lane & 3, g = lane >> 2;
    load_w(wih, whh, sb, w_ih, w_hh, b_ih, b_hh, nullptr);
    load_tables(stab, sig, tnh);
    stab += ((threadIdx.x & 31) % TC) * TCS;
    for (int e = threadIdx.x; e < NW * 8 * 32; e += blockDim.x) stD[e] = make_uint4(0u, 0u, 0u, 0u);
    for (int e = threadIdx.x; e < 2 * NW * NB * 32; e += blockDim.x) stX[e] = make_uint2(0u, 0u);
    __syncthreads();
    const u32 wa = smaddr(wih), wh = smaddr(whh);
    const long b = blockIdx.y;
    const int tile = blockIdx.x * NW + warp;
    const long r0 = tile * 16 + g, r1 = r0 + 8;
    const bool v0 = r0 < K, v1 = r1 < K;
    const uint4* xw = xs + (b * NTP + tile) * T * (KC * 32) + lane;
    const uint4* hw = hs + (b * NTP + tile) * T * (2 * 32) + lane;
    // The readout row, the gradient of h, and this warp's sums of g_t h_t (the gradient of w_o).
    float wo[4][2], gh[4][4], dwo[4][2];
#pragma unroll
    for (int nb = 0; nb < 4; nb++) {
        const float2 w2 = __ldg((const float2*)(w_o + nb * 8 + 2 * q));
        wo[nb][0] = w2.x; wo[nb][1] = w2.y;
        dwo[nb][0] = dwo[nb][1] = 0.f;
#pragma unroll
        for (int i = 0; i < 4; i++) gh[nb][i] = 0.f;
    }
    // The weight-gradient tiles of this warp: m-tiles 3 mg + i of D (x part) or of (r0, r1, z0 | z1, c0, c1)
    // (h part), x n-blocks ng NPX .. ng NPX + NPX - 1, h n-block ng, and the sums of m-tile warp.
    const u32 ONE2 = 0x3f803f80u;
    const int mg = warp & 1, ng = warp >> 1;
    float accx[3][NPX][4], acch[3][4], accs[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
#pragma unroll
        for (int m = 0; m < 3; m++) {
#pragma unroll
            for (int p = 0; p < NPX; p++) accx[m][p][i] = 0.f;
            acch[m][i] = 0.f;
        }
        accs[i] = 0.f;
    }
    auto wgrad = [&](const uint4* sd, const uint2* sx) {
#pragma unroll 2
        for (int s = 0; s < NW; s++) {
            const uint4* D = sd + s * 8 * 32 + lane;
            const uint4 a0 = D[(3 * mg) * 32], a1 = D[(3 * mg + 1) * 32], a2 = D[(3 * mg + 2) * 32];
            const uint4 h1 = mg ? D[6 * 32] : a1, h2 = mg ? D[7 * 32] : a2;
            const uint4 as = D[warp * 32];
            const uint2* X = sx + s * NB * 32 + lane;
#pragma unroll
            for (int p = 0; p < NPX; p++) {
                const uint2 bx = X[(ng * NPX + p) * 32];
                mma(accx[0][p], a0, bx.x, bx.y);
                mma(accx[1][p], a1, bx.x, bx.y);
                mma(accx[2][p], a2, bx.x, bx.y);
            }
            const uint2 bh = X[(NXB + ng) * 32];
            mma(acch[0], a0, bh.x, bh.y);
            mma(acch[1], h1, bh.x, bh.y);
            mma(acch[2], h2, bh.x, bh.y);
            mma(accs, as, ONE2, ONE2);
        }
    };
    // Stage the A fragments of D^T (movmatrix of dA) at sd.
    auto stage_d = [&](uint4* sd, const u32 (&dA)[4][2][4]) {
        uint4* D = sd + warp * 8 * 32 + lane;
#pragma unroll
        for (int x = 0; x < 4; x++)
#pragma unroll
            for (int hm = 0; hm < 2; hm++)
                D[(2 * x + hm) * 32] = make_uint4(trn(dA[x][hm][0]), trn(dA[x][hm][2]), trn(dA[x][hm][1]), trn(dA[x][hm][3]));
    };
    // The registers hold the inputs of the next round, loaded while a round runs.
    uint4 pre[KC], hpv[2];
#pragma unroll
    for (int kc = 0; kc < KC; kc++) pre[kc] = xw[((T - 1) * KC + kc) * 32];
#pragma unroll
    for (int kc = 0; kc < 2; kc++) hpv[kc] = T > 1 ? hw[((T - 2) * 2 + kc) * 32] : make_uint4(0u, 0u, 0u, 0u);
    for (int it = 0; it < T; it++) {
        const int t = T - 1 - it;
        uint4 npre[KC], nhp[2];
        {
            // The logit of round t adds g_t w_o to the gradient of h_t; h_t adds to dwo.
            const float g0 = v0 ? __ldg(gl + (b * T + t) * K + r0) : 0.f;
            const float g1 = v1 ? __ldg(gl + (b * T + t) * K + r1) : 0.f;
            u32 hc[2][4];
#pragma unroll
            for (int kc = 0; kc < 2; kc++) {
                const uint4 u = hw[(t * 2 + kc) * 32];
                hc[kc][0] = u.x; hc[kc][1] = u.y; hc[kc][2] = u.z; hc[kc][3] = u.w;
            }
#pragma unroll
            for (int nb = 0; nb < 4; nb++) {
                gh[nb][0] += g0 * wo[nb][0]; gh[nb][1] += g0 * wo[nb][1];
                gh[nb][2] += g1 * wo[nb][0]; gh[nb][3] += g1 * wo[nb][1];
#pragma unroll
                for (int i = 0; i < 4; i++) dwo[nb][i & 1] += (i < 2 ? g0 : g1) * FRAG_AT(hc, nb, i);
            }
        }
#pragma unroll
        for (int kc = 0; kc < KC; kc++) npre[kc] = t > 0 ? xw[((t - 1) * KC + kc) * 32] : pre[kc];
#pragma unroll
        for (int kc = 0; kc < 2; kc++) nhp[kc] = t > 1 ? hw[((t - 2) * 2 + kc) * 32] : make_uint4(0u, 0u, 0u, 0u);
        u32 dA[4][2][4];  // the gate gradients (see below)
        auto compute = [&]() {
        u32 xa[KC][4], ha[2][4];
#pragma unroll
        for (int kc = 0; kc < KC; kc++) {
            xa[kc][0] = pre[kc].x; xa[kc][1] = pre[kc].y;
            xa[kc][2] = pre[kc].z; xa[kc][3] = pre[kc].w;
        }
#pragma unroll
        for (int kc = 0; kc < 2; kc++) {
            ha[kc][0] = hpv[kc].x; ha[kc][1] = hpv[kc].y; ha[kc][2] = hpv[kc].z; ha[kc][3] = hpv[kc].w;
        }
        // The B fragments of x and h_{t-1} (k = row) for the weight gradients, by movmatrix.
        {
            uint2* sx = stX + ((it & 1) * NW + warp) * NB * 32 + lane;
#pragma unroll
            for (int nx = 0; nx < NXB; nx++)
                sx[nx * 32] = make_uint2(trn(xa[nx >> 1][(nx & 1) * 2]), trn(xa[nx >> 1][(nx & 1) * 2 + 1]));
#pragma unroll
            for (int nh = 0; nh < 4; nh++)
                sx[(NXB + nh) * 32] = make_uint2(trn(ha[nh >> 1][(nh & 1) * 2]), trn(ha[nh >> 1][(nh & 1) * 2 + 1]));
        }
        // The gate gradients, packed as the A fragments of k-chunks (16 gates) of d_r, d_z, d_n, d_c.
#pragma unroll
        for (int nb = 0; nb < 4; nb++) {
            float ar[4], az[4], an[4], cn[4];
            gates(ar, az, an, cn, xa, ha, wa, wh, nb, lane);
            const float* bp = sb + nb * 8 + 2 * q;
            const float2 br = *(const float2*)bp, bz = *(const float2*)(bp + H), bn = *(const float2*)(bp + 2 * H),
                         bh = *(const float2*)(bp + 3 * H);
            float dr[4], dz[4], dn[4], dc[4];
#pragma unroll
            for (int i = 0; i < 4; i++) {
                // r, z, n: the forward values; s_r, s_z, t_n: the exact functions for the gradients.
                const float xr = ar[i] + (i & 1 ? br.y : br.x), xz = az[i] + (i & 1 ? bz.y : bz.x);
                const float s_r = sigx(xr), s_z = sigx(xz);
                const float r = SIGV(xr), z = SIGV(xz);
                const float c_n = cn[i] + (i & 1 ? bh.y : bh.x);
                const float xn = (an[i] + (i & 1 ? bn.y : bn.x)) + r * c_n;
                const float t_n = tanhx(xn), n = TANV(xn);
                const float hp = FRAG_AT(ha, nb, i);
                const float gv = gh[nb][i];
                dn[i] = gv * (1.f - z) * (1.f - t_n * t_n);
                dr[i] = dn[i] * c_n * (1.f - s_r) * s_r;
                dz[i] = gv * (hp - n) * (1.f - s_z) * s_z;
                dc[i] = dn[i] * r;
                gh[nb][i] = gv * z;
            }
            const int kc = nb >> 1, o = (nb & 1) * 2;
            dA[0][kc][o] = pack(dr[0], dr[1]); dA[0][kc][o + 1] = pack(dr[2], dr[3]);
            dA[1][kc][o] = pack(dz[0], dz[1]); dA[1][kc][o + 1] = pack(dz[2], dz[3]);
            dA[2][kc][o] = pack(dn[0], dn[1]); dA[2][kc][o + 1] = pack(dn[2], dn[3]);
            dA[3][kc][o] = pack(dc[0], dc[1]); dA[3][kc][o + 1] = pack(dc[2], dc[3]);
        }
        // dh_{t-1} += D_c W_hh (k-chunks j: d_r 0, 1; d_z 2, 3; d_c 4, 5 = gates 16 j ..).
#pragma unroll
        {
            // The 6 k-chunks run outermost, so the 4 n-blocks are independent chains.
            float d[4][4];
#pragma unroll
            for (int n = 0; n < 4; n++)
#pragma unroll
                for (int i = 0; i < 4; i++) d[n][i] = 0.f;
#pragma unroll
            for (int j = 0; j < 6; j++) {
                const u32 (&A)[4] = dA[j < 2 ? 0 : (j < 4 ? 1 : 3)][j & 1];
#pragma unroll
                for (int np = 0; np < 4; np += 2) {
                    u32 bb[4];
                    ldsmt(bb, ldt<H>(wh, 16 * j, np, lane));
                    mma(d[np], A, bb[0], bb[1]);
                    mma(d[np + 1], A, bb[2], bb[3]);
                }
            }
#pragma unroll
            for (int n = 0; n < 4; n++)
#pragma unroll
                for (int i = 0; i < 4; i++) gh[n][i] += d[n][i];
        }
        // dpre = (D_x W_ih) act'(pre) (k-chunks j: d_r, d_z, d_n), in groups of DXG n-blocks with the
        // k-chunks outermost. dpre (Kp, B, T, C): every row of the grid, zeros past K (the gradient of the
        // logit is 0 there). Lanes q and q ^ 1 trade halves so that each stores 4 adjacent columns.
        u32* dp = dpre + (b * T + t) * (C / 2);
        const long rs = (long)gridDim.y * T * (C / 2);
        const bool odd = q & 1;
#pragma unroll
        for (int n0 = 0; n0 < NXB; n0 += DXG) {
            float d[DXG][4];
#pragma unroll
            for (int n = 0; n < DXG; n++)
#pragma unroll
                for (int i = 0; i < 4; i++) d[n][i] = 0.f;
#pragma unroll
            for (int j = 0; j < 6; j++) {
                const u32 (&A)[4] = dA[j >> 1][j & 1];
#pragma unroll
                for (int p = 0; p < DXG; p += 2) {
                    u32 bb[4];
                    ldsmt(bb, ldt<C>(wa, 16 * j, n0 + p, lane));
                    mma(d[p], A, bb[0], bb[1]);
                    mma(d[p + 1], A, bb[2], bb[3]);
                }
            }
#pragma unroll
            for (int p = 0; p < DXG; p += 2) {
                const int np = n0 + p;
                const uint4 pu = pre[np >> 1];
                const u32 pa[4] = U4(pu);
                float e0[4], e1[4];
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    e0[i] = dact(d[p][i], (i & 1) ? hi16(pa[i >> 1]) : lo16(pa[i >> 1]));
                    e1[i] = dact(d[p + 1][i], (i & 1) ? hi16(pa[2 + (i >> 1)]) : lo16(pa[2 + (i >> 1)]));
                }
                const u32 a0 = pack(e0[0], e0[1]), a1 = pack(e1[0], e1[1]), c0 = pack(e0[2], e0[3]), c1 = pack(e1[2], e1[3]);
                const u32 x0 = __shfl_xor_sync(0xffffffffu, odd ? a0 : a1, 1);
                const u32 x1 = __shfl_xor_sync(0xffffffffu, odd ? c0 : c1, 1);
                // Even q: columns np 8 + 2q .. + 3; odd q: columns np 8 + 8 + 2q - 2 .. + 3.
                const int col2 = np * 4 + (odd ? 4 + q - 1 : q);
                *(uint2*)&dp[r0 * rs + col2] = odd ? make_uint2(x0, a1) : make_uint2(a0, x0);
                *(uint2*)&dp[r1 * rs + col2] = odd ? make_uint2(x1, c1) : make_uint2(c0, x1);
            }
        }
        };
        // The weight gradients of round t + 1 (staged in the previous round; zeros in the first):
        // warps 4 .. 7 sum them before the round and warps 0 .. 3 after it.
        const uint4* rd = stD;
        const uint2* rx = stX + ((it + 1) & 1) * NW * NB * 32;
        if (warp & 4) {
            wgrad(rd, rx);
            compute();
        } else {
            compute();
            wgrad(rd, rx);
        }
        __syncthreads();  // every warp's reads of the staged data are done
        stage_d(stD, dA);
        __syncthreads();  // D of round t is staged
#pragma unroll
        for (int kc = 0; kc < KC; kc++) pre[kc] = npre[kc];
#pragma unroll
        for (int kc = 0; kc < 2; kc++) hpv[kc] = nhp[kc];
    }
    wgrad(stD, stX + ((T + 1) & 1) * NW * NB * 32);
    // part[block] = (dW_ih (3 H x C); dW_hh (3 H x H); sums of d_r, d_z, d_n, d_c (H each); sums of
    // g_t h_t per warp (NW x H)).
    float* p = part + ((long)blockIdx.y * gridDim.x + blockIdx.x) * (3 * H * C + 3 * H * H + 4 * H + NW * H);
#pragma unroll
    for (int m = 0; m < 3; m++) {
        const int row = 16 * (3 * mg + m) + g;
#pragma unroll
        for (int pp = 0; pp < NPX; pp++) {
            const int col = (ng * NPX + pp) * 8 + 2 * q;
            *(float2*)&p[row * C + col] = make_float2(accx[m][pp][0], accx[m][pp][1]);
            *(float2*)&p[(row + 8) * C + col] = make_float2(accx[m][pp][2], accx[m][pp][3]);
        }
        float* ph = p + 3 * H * C;
        const int col = ng * 8 + 2 * q;
        *(float2*)&ph[row * H + col] = make_float2(acch[m][0], acch[m][1]);
        *(float2*)&ph[(row + 8) * H + col] = make_float2(acch[m][2], acch[m][3]);
    }
    if (q == 0) {
        float* ps = p + 3 * H * C + 3 * H * H + (warp >> 1) * H + (warp & 1) * 16;
        ps[g] = accs[0];
        ps[g + 8] = accs[2];
    }
    // The sums of g_t h_t over the warp's rows: lanes of one q hold one column pair.
#pragma unroll
    for (int nb = 0; nb < 4; nb++)
#pragma unroll
        for (int e = 0; e < 2; e++) {
            float d = dwo[nb][e];
            d += __shfl_xor_sync(0xffffffffu, d, 4);
            d += __shfl_xor_sync(0xffffffffu, d, 8);
            d += __shfl_xor_sync(0xffffffffu, d, 16);
            if (g == 0) p[3 * H * C + 3 * H * H + 4 * H + warp * H + nb * 8 + 2 * q + e] = d;
        }
}
#endif
#ifdef DVMM
// dv[bt, s, c] = sum over rows k of supp[k, s] dpre[k, n] with n = bt C + c: the product supp^T dpre with
// M = S (9 m-tiles), N = B T C, and the reduction over the Kp rows. A block of 6 warps owns 128 columns of
// n; warp w owns m-tiles 3 (w % 3) .. + 2 and n-blocks 8 (w / 3) .. + 7. Each stage of a 4-deep cp.async
// ring holds 32 rows of dpre (row-major, swizzled for ldmatrix.trans) and the A fragments of supp^T for
// those rows. Two blocks fit an SM.
#define MT (S / 16)
#define NST 4
extern "C" __global__ void __launch_bounds__(192, 2) dvmm(const uint4* __restrict__ dpre, const uint4* __restrict__ supt,
                                                         u32* __restrict__ dv, int KP, int N) {
    extern __shared__ __align__(16) unsigned char smem[];
    u16* sbt = (u16*)smem;                         // [NST][32][128]
    uint4* sat = (uint4*)(sbt + NST * 32 * 128);    // [NST][2][MT][32]
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, q = lane & 3, g = lane >> 2;
    const int m0 = 3 * (warp % 3), nb0 = 8 * (warp / 3);
    const long n0 = (long)blockIdx.x * 128;
    const int nk = KP / 32;
    auto load = [&](int kb, int st) {
        const u32 d = smaddr(sbt + st * 32 * 128);
        for (int e = threadIdx.x; e < 32 * 16; e += 192) {
            const int r = e >> 4, ch = e & 15;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(d + 2 * woff<128>(r, ch)),
                         "l"(dpre + ((long)(kb * 32 + r) * N + n0) / 8 + ch));
        }
        const u32 a = smaddr(sat + st * 2 * MT * 32);
        for (int e = threadIdx.x; e < 2 * MT * 32; e += 192) {
            const int kk = e / (MT * 32), rest = e % (MT * 32);  // rest = m 32 + lane
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(a + 16 * e),
                         "l"(supt + ((long)(rest / 32) * (KP / 16) + kb * 2 + kk) * 32 + rest % 32));
        }
        asm volatile("cp.async.commit_group;");
    };
    float acc[3][8][4];
#pragma unroll
    for (int m = 0; m < 3; m++)
#pragma unroll
        for (int j = 0; j < 8; j++)
#pragma unroll
            for (int i = 0; i < 4; i++) acc[m][j][i] = 0.f;
#pragma unroll
    for (int st = 0; st < NST - 1; st++) {
        if (st < nk) load(st, st);
        else asm volatile("cp.async.commit_group;");
    }
    for (int kb = 0; kb < nk; kb++) {
        asm volatile("cp.async.wait_group %0;" ::"n"(NST - 2));
        __syncthreads();  // stage kb is in; every warp is done with stage kb - 1
        if (kb + NST - 1 < nk) load(kb + NST - 1, (kb + NST - 1) % NST);
        else asm volatile("cp.async.commit_group;");
        const int st = kb % NST;
        const u32 bb = smaddr(sbt + st * 32 * 128);
        const uint4* A = sat + st * 2 * MT * 32 + lane;
#pragma unroll
        for (int kk = 0; kk < 2; kk++) {
            uint4 a[3];
#pragma unroll
            for (int m = 0; m < 3; m++) a[m] = A[(kk * MT + m0 + m) * 32];
#pragma unroll
            for (int j = 0; j < 8; j += 2) {
                u32 b[4];
                ldsmt(b, ldt<128>(bb, 16 * kk, nb0 + j, lane));
#pragma unroll
                for (int m = 0; m < 3; m++) {
                    mma(acc[m][j], a[m], b[0], b[1]);
                    mma(acc[m][j + 1], a[m], b[2], b[3]);
                }
            }
        }
    }
    // Column n = bt C + c of the tile goes to dv[bt, s, c].
#pragma unroll
    for (int j = 0; j < 8; j++) {
        const long n = n0 + (nb0 + j) * 8 + 2 * q;
        const long bt = n / C;
        const int c = n % C;
        u32* o = dv + (bt * S * C + c) / 2;
#pragma unroll
        for (int m = 0; m < 3; m++) {
            o[(16 * (m0 + m) + g) * (C / 2)] = pack(acc[m][j][0], acc[m][j][1]);
            o[(16 * (m0 + m) + g + 8) * (C / 2)] = pack(acc[m][j][2], acc[m][j][3]);
        }
    }
}
#endif

"""
)


def _fwd_smem(c: int, h: int, w: int) -> int:
    """Bytes of shared memory: the gate matrices and biases, per warp the x tile and the support
    offsets of w data qubits, and the two tables.
    """
    return (3 * h * c + 3 * h * h + 6 * h + c + NW * (16 * c + 16 * w) + 2048) * 4


def forward(v, idx, b1, w_ih, b_ih, w_hh, b_hh, w_o, b_o, sig, tanh, sig_step, tanh_step):
    """(logits (B, T, K), hs (B, ntp, T, 2, 32, 4), xs (B, ntp, T, C / 16, 32, 4)) int32: hs and xs
    hold h and x as the bf16 fragments of `backward`, ntp = 16 ceil(K / 256).
    """
    b, t, s, c = v.shape
    assert v.dtype == torch.float32 and v.is_contiguous(), "the head kernel reads fp32 v"
    k, w = idx.shape
    h = w_hh.shape[1]
    ntp = 16 * -(-k // 256)
    out = torch.empty((b, t, k), device=v.device, dtype=torch.float32)
    hs = torch.empty((b, ntp, t, 2, 32, 4), device=v.device, dtype=torch.int32)
    xs = torch.empty((b, ntp, t, c // 16, 32, 4), device=v.device, dtype=torch.int32)
    smem = _fwd_smem(c, h, w)
    defines = {
        "S": s,
        "W": w,
        "C": c,
        "H": h,
        "NW": NW,
        "SIG_STEP": f"{float(sig_step)}f",
        "TANH_STEP": f"{float(tanh_step)}f",
    }
    fn = runtime.function(v.device, "headfwd", defines, _FWD_SRC, smem=smem)
    ptrs = [v, idx, b1, w_ih, b_ih, w_hh, b_hh, w_o, b_o, sig, tanh, hs, xs, out]
    runtime.launch(fn, (-(-k // (16 * NW)), b), ptrs, [k, t], v.device, smem=smem, threads=32 * NW)
    return out, hs, xs


DXG = 4  # n-blocks of dx per group
TC = 2  # copies of the tables in shared memory


def _part_size(c: int, h: int) -> int:
    """Floats per block of `part`: dW_ih, dW_hh, the four sums of the gate gradients, and the sums
    of g_t h_t of each warp.
    """
    return 3 * h * c + 3 * h * h + 4 * h + NW * h


def _bwd_smem(c: int, h: int) -> int:
    """Bytes of shared memory of the backward."""
    w = (3 * h * c + 3 * h * h) * 2 + TC * 2056 * 4
    return w + 6 * h * 4 + NW * 8 * 512 + 2 * NW * (c // 8 + 4) * 256


def supports(c: int, hidden: int, s: int, w: int) -> bool:
    """Return True when `fused_bb_head` handles v of width C over S data qubits, hidden size H,
    and w data qubits per logical on the current device: H = 32 (the backward compiles it), C a
    multiple of 32 (the x n-blocks of a warp), S a multiple of 16 (the 16 x 16 fragments of the
    support), and shared memory for both passes.
    """
    if hidden != 32 or c % 32 or s % 16 or not runtime.available():
        return False
    limit = smem_limit()
    return _fwd_smem(c, hidden, w) <= limit and _bwd_smem(c, hidden) <= limit


@functools.cache
def _frag_list() -> tuple:
    idx = []
    for lane in range(32):
        g, q = lane >> 2, lane & 3
        for e in range(8):
            reg, half = e >> 1, e & 1
            idx.append((g + 8 * (reg & 1)) * 16 + 2 * q + half + 8 * (reg >> 1))
    return tuple(idx)


@functools.cache
def _frag_index(device) -> torch.Tensor:
    """(32 lanes x 8) indices into a row-major 16 x 16 tile: the bf16 A fragment of mma.m16n8k16, as
    lane l holds it (registers a0 .. a3, low half first).

    The table is built once per device, so a call under CUDA-graph capture copies nothing from
    the host.
    """
    return torch.tensor(_frag_list(), device=device)


def to_frags(x: torch.Tensor) -> torch.Tensor:
    """(..., 16 R, 16 N) to the A fragments (..., R, N, 32, 8) of its 16 x 16 tiles."""
    *lead, rows, cols = x.shape
    t = (
        x.reshape(*lead, rows // 16, 16, cols // 16, 16)
        .transpose(-3, -2)
        .reshape(*lead, rows // 16, cols // 16, 256)
    )
    return t[..., _frag_index(x.device)].view(*lead, rows // 16, cols // 16, 32, 8)


def from_frags(f: torch.Tensor) -> torch.Tensor:
    """Inverse of `to_frags`."""
    *lead, r, n, _, _ = f.shape
    t = torch.empty((*lead, r, n, 256), dtype=f.dtype, device=f.device)
    t[..., _frag_index(f.device)] = f.reshape(*lead, r, n, 256)
    return t.view(*lead, r, n, 16, 16).transpose(-3, -2).reshape(*lead, 16 * r, 16 * n)


def _fn(name, c, s, smem, device):
    from cascade.model.quant.qat import SIG_STEP, TANH_STEP

    if name == "dvmm":
        defines = {"C": c, "S": s, "TC": TC, "DVMM": 1}
        return runtime.function(device, name, defines, _BWD_SRC, smem=smem)
    defines = {"C": c, "S": s, "NW": NW, "DXG": DXG, "TC": TC,
               "SIG_STEP": f"{float(SIG_STEP)}f", "TANH_STEP": f"{float(TANH_STEP)}f", "BWD": 1}  # fmt: skip
    return runtime.function(device, name, defines, _BWD_SRC, smem=smem)


def backward(g, xs, hs, w_ih, b_ih, w_hh, b_hh, w_o, sig, tanh, k: int):
    """(dpre (Kp, B, T, C) bf16, part (blocks, `_part_size`) fp32), Kp = 16 NW blocks.

    g (B, T, K) is the gradient of the logits of every round.
    """
    b, ntp, t, kc = xs.shape[:4]
    c, h = 16 * kc, w_hh.shape[1]
    grid = (-(-k // (16 * NW)), b)
    dpre = torch.empty((16 * NW * grid[0], b, t, c), device=xs.device, dtype=torch.bfloat16)
    part = torch.empty((grid[0] * grid[1], _part_size(c, h)), device=xs.device, dtype=torch.float32)
    smem = _bwd_smem(c, h)
    fn = _fn("bf16bwd", c, 16, smem, xs.device)
    ptrs = [g, xs, hs, w_ih, b_ih, w_hh, b_hh, w_o, sig, tanh, dpre, part]
    runtime.launch(fn, grid, ptrs, [k, t, ntp], xs.device, smem=smem, threads=32 * NW)
    return dpre, part


def support_t_frags(idx: torch.Tensor, s: int) -> torch.Tensor:
    """supp^T (S by the Kp rows of the backward's grid) as bf16 A fragments (S / 16, Kp / 16,
    32, 4) int32, for `dv_product`.
    """
    kp = 16 * NW * -(-idx.shape[0] // (16 * NW))
    sup = torch.zeros((s, kp), device=idx.device, dtype=torch.bfloat16)
    sup[:, : idx.shape[0]].scatter_(0, idx.long().T, 1.0)
    return to_frags(sup).contiguous().view(torch.int32)


def dv_product(dpre: torch.Tensor, supt: torch.Tensor, b: int, t: int, s: int) -> torch.Tensor:
    """dv (B, T, S, C) bf16 = supp^T dpre, dpre (Kp, B, T, C) from `backward`, supt from
    `support_t_frags`.
    """
    kp, c = dpre.shape[0], dpre.shape[-1]
    n = b * t * c
    if n % 128 or kp % 32:
        # The kernel takes whole tiles of 128 columns; other shapes take one cuBLAS product.
        sup = from_frags(supt.view(torch.bfloat16).view(*supt.shape[:3], 8)).T  # (kp, S)
        with torch.autocast(device_type="cuda", enabled=False):
            return torch.mm(dpre.view(kp, n).T, sup).view(b, t, c, s).transpose(2, 3).contiguous()
    dv = torch.empty((b, t, s, c), device=dpre.device, dtype=torch.bfloat16)
    smem = 4 * (32 * 128 * 2 + 2 * (s // 16) * 512)
    fn = _fn("dvmm", c, s, smem, dpre.device)
    runtime.launch(
        fn, (n // 128, 1), [dpre, supt, dv], [kp, n], dpre.device, smem=smem, threads=192
    )
    return dv


def _backward_fake(g, xs, hs, w_ih, b_ih, w_hh, b_hh, w_o, sig, tanh, k):
    b, _, t, kc = xs.shape[:4]
    c, h = 16 * kc, w_hh.shape[1]
    gx = -(-k // (16 * NW))
    return (xs.new_empty((16 * NW * gx, b, t, c), dtype=torch.bfloat16),
            xs.new_empty((gx * b, _part_size(c, h)), dtype=torch.float32))  # fmt: skip


dv_op = runtime.op(
    "bb_head_dv(Tensor dpre, Tensor supt, int b, int t, int s) -> Tensor",
    dv_product,
    lambda dpre, supt, b, t, s: dpre.new_empty((b, t, s, dpre.shape[-1])),
)
head_backward = runtime.op(
    "bb_head_backward(Tensor g, Tensor xs, Tensor hs, Tensor w_ih, Tensor b_ih, Tensor w_hh, "
    "Tensor b_hh, Tensor w_o, Tensor sig, Tensor tanh, int k) -> (Tensor, Tensor)",
    backward,
    _backward_fake,
)


def _head_forward(v, idx, b1, w_ih, b_ih, w_hh, b_hh, w_o, b_o, sig, tanh):
    from cascade.model.quant.qat import SIG_STEP, TANH_STEP

    return forward(v, idx, b1, w_ih, b_ih, w_hh, b_hh, w_o, b_o, sig, tanh, SIG_STEP, TANH_STEP)


def _head_forward_fake(v, idx, b1, w_ih, b_ih, w_hh, b_hh, w_o, b_o, sig, tanh):
    b, t, _, c = v.shape
    k, ntp = idx.shape[0], 16 * -(-idx.shape[0] // 256)
    i32 = torch.int32
    return (v.new_empty((b, t, k)), v.new_empty((b, ntp, t, 2, 32, 4), dtype=i32),
            v.new_empty((b, ntp, t, c // 16, 32, 4), dtype=i32))  # fmt: skip


head_forward = runtime.op(
    "bb_head_forward(Tensor v, Tensor idx, Tensor b1, Tensor w_ih, Tensor b_ih, "
    "Tensor w_hh, Tensor b_hh, Tensor w_o, Tensor b_o, Tensor sig, Tensor tanh) "
    "-> (Tensor, Tensor, Tensor)",
    _head_forward,
    _head_forward_fake,
)


@torch.library.custom_op("cascade::fused_bb_head", mutates_args=())
def fused_bb_head(
    v: torch.Tensor,
    idx: torch.Tensor,
    supt: torch.Tensor,
    b1: torch.Tensor,
    w_ih: torch.Tensor,
    b_ih: torch.Tensor,
    w_hh: torch.Tensor,
    b_hh: torch.Tensor,
    w_o: torch.Tensor,
    b_o: torch.Tensor,
    sig: torch.Tensor,
    tanh: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The BB pool and tail: the TF32 forward and the bf16 backward.

    v: (B, T, S, C) fp32; idx: (K, W) int32, the support of each logical; supt: from
    `support_t_frags`. Returns (logits (B, T, K), hs, xs): the forward saves x and h as bf16
    fragments for the backward.
    """
    return head_forward(v, idx, b1, w_ih, b_ih, w_hh, b_hh, w_o, b_o, sig, tanh)


@fused_bb_head.register_fake
def _(v, idx, supt, b1, w_ih, b_ih, w_hh, b_hh, w_o, b_o, sig, tanh):
    return _head_forward_fake(v, idx, b1, w_ih, b_ih, w_hh, b_hh, w_o, b_o, sig, tanh)


def _setup_context(ctx, inputs, output):
    v, idx, supt, _, w_ih, b_ih, w_hh, b_hh, w_o, _, sig, tanh = inputs
    _, hs, xs = output
    ctx.mark_non_differentiable(hs, xs)
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(idx, supt, w_ih, b_ih, w_hh, b_hh, w_o, sig, tanh, hs, xs)
    ctx.s = v.shape[2]


def _backward(ctx, g, *_):
    """Gradients of (v, -, -, b1, w_ih, b_ih, w_hh, b_hh, w_o, b_o, -, -)."""
    idx, supt, w_ih, b_ih, w_hh, b_hh, w_o, sig, tanh, hs, xs = ctx.saved_tensors
    k, w = idx.shape
    h, s = w_hh.shape[1], ctx.s
    c = 16 * xs.shape[3]
    b, t = hs.shape[0], hs.shape[2]
    g = g.contiguous()
    dpre, part = head_backward(g, xs, hs, w_ih, b_ih, w_hh, b_hh, w_o, sig, tanh, k)
    ps = part.sum(0)
    d_wih = ps[: 3 * h * c].view(3 * h, c)
    d_whh = ps[3 * h * c : 3 * h * c + 3 * h * h].view(3 * h, h)
    sums = ps[3 * h * c + 3 * h * h : 3 * h * c + 3 * h * h + 4 * h].view(4, h)
    d_bih = torch.cat([sums[0], sums[1], sums[2]])
    d_bhh = torch.cat([sums[0], sums[1], sums[3]])
    d_wo = ps[3 * h * c + 3 * h * h + 4 * h :].view(NW, h).sum(0)
    dv = dv_op(dpre, supt, b, t, s)
    # Every logical covers w rows of v, so the sum of dv over the rows is w times the sum of dpre.
    d_b1 = dv.sum((0, 1, 2), dtype=torch.float32) / w
    d_bo = g.sum().reshape(1)
    return dv.float(), None, None, d_b1, d_wih, d_bih, d_whh, d_bhh, d_wo, d_bo, None, None


fused_bb_head.register_autograd(_backward, setup_context=_setup_context)
