"""CUDA kernel for the backward of `pointwise.bn_mlp` in bf16.

One kernel computes what the backward needs before the BatchNorm input gradient. NVRTC compiles
one variant per (C, E). A block of NW = E / 16 warps walks steps of 16 NW rows. Warp w keeps a
16-row tile in the register layout of mma.m16n8k16 and computes z = BN(x), gm = dy gamma,
u = z w1^T + b1, g = gm w2, gu = g silu'(u) and gz = gu w1. It writes gz in bf16 and stages z,
dy, e = silu(u) and gu in shared memory. Warp w then sums the weight gradients of the hidden
channels [16 w, 16 w + 16) over the staged rows: d = dy^T e, dW1 = gu^T z and db1 = gu^T 1.
The sums stay in registers over all steps of the block. Each warp loads x and dy of its next
tile while the block sums the weight gradients.

part[block] = (d (C x E), dW1 (E x C), db1 (E), sum gz (C), sum gz (x - mean) (C)), where gz is
the bf16 value that the kernel writes. Each block owns fixed rows, so the sums do not depend on
the run. The products take bf16 operands and sum in fp32. e, gu and gz round to bf16 as under
autocast.
"""

import torch

from cascade.model.kernels import runtime
from cascade.model.kernels.runtime import num_sms

SMEM_MAX = 163 * 1024  # opt-in shared memory per block on sm_80

_SRC = (
    runtime.HDR
    + r"""
// C, E and MINB (blocks per SM), set by the wrapper. Warp w sums the weight gradients of the
// hidden channels [16 w, 16 w + 16).
#define NW (E / 16)       // warps per block
#define SC (C + 8)        // row stride in bf16 of C-wide tiles in shared memory
#define SE (E + 8)        // row stride of E-wide tiles
#define RS (16 * NW)      // rows per step
#define NVEC (5 * C + E)
__device__ __forceinline__ void b_nk(unsigned (&r)[4], const unsigned short* s, int ld, int k0, int n0, int lane) {
    const int mat = lane >> 3, i = lane & 7;
    ldm(r, s + (n0 + i + (mat >> 1) * 8) * ld + k0 + (mat & 1) * 8);
}
__device__ __forceinline__ void a_km(unsigned (&r)[4], const unsigned short* s, int ld, int k0, int m0, int lane) {
    const int mat = lane >> 3, i = lane & 7;
    ldmt(r, s + (k0 + i + (mat >> 1) * 8) * ld + m0 + (mat & 1) * 8);
}

extern "C" __global__ void __launch_bounds__(32 * NW, MINB) bnmlp_bwd(
        const unsigned short* __restrict__ x_p, const unsigned short* __restrict__ dy_p,
        const float* __restrict__ vec_p, const unsigned short* __restrict__ w1_p,
        const unsigned short* __restrict__ w2_p, unsigned short* __restrict__ gz_p,
        float* __restrict__ part_p, int M) {
    extern __shared__ __align__(16) unsigned char smem[];
    unsigned short* sW1 = (unsigned short*)smem;  // E x C
    unsigned short* sW2 = sW1 + E * SC;           // C x E
    unsigned short* sZ = sW2 + C * SE;            // RS x C
    unsigned short* sDY = sZ + RS * SC;           // RS x C
    unsigned short* sE = sDY + RS * SC;           // RS x E
    unsigned short* sGU = sE + RS * SE;           // RS x E
    float* sv = (float*)(sGU + RS * SE);          // mean, invstd, nw, nb, gamma (C each), b1 (E)
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, q = lane & 3;
    for (int i = threadIdx.x; i < E * C; i += 32 * NW) {
        sW1[(i / C) * SC + i % C] = w1_p[i];
        sW2[(i / E) * SE + i % E] = w2_p[i];
    }
    for (int i = threadIdx.x; i < NVEC; i += 32 * NW) sv[i] = vec_p[i];
    __syncthreads();
    const unsigned ONES = 0x3F803F80u;
    float wd[C / 16][2][4], ww[C / 8][4], wb[4], sg[C / 8][2], sgv[C / 8][2];
#pragma unroll
    for (int k = 0; k < 4; k++) {
        wb[k] = 0.f;
#pragma unroll
        for (int a = 0; a < C / 16; a++) { wd[a][0][k] = 0.f; wd[a][1][k] = 0.f; }
#pragma unroll
        for (int a = 0; a < C / 8; a++) ww[a][k] = 0.f;
    }
#pragma unroll
    for (int j = 0; j < C / 8; j++) { sg[j][0] = sg[j][1] = sgv[j][0] = sgv[j][1] = 0.f; }
    const int nsteps = (M + RS - 1) / RS;
    const int lr0 = warp * 16 + g;  // local rows lr0 and lr0 + 8
    // x and dy of the next step, as bf16 pairs at rows (lr0, lr0 + 8), columns 8j + 2q.
    unsigned xn[C / 8][2], dn[C / 8][2];
    auto fetch = [&](int step) {
#pragma unroll
        for (int j = 0; j < C / 8; j++)
#pragma unroll
            for (int r = 0; r < 2; r++) {
                const long row = (long)step * RS + lr0 + 8 * r;
                const bool ok = step < nsteps && row < M;
                xn[j][r] = ok ? __ldg((const unsigned*)(x_p + row * C + 8 * j + 2 * q)) : 0u;
                dn[j][r] = ok ? __ldg((const unsigned*)(dy_p + row * C + 8 * j + 2 * q)) : 0u;
            }
    };
    fetch(blockIdx.x);
    for (int step = blockIdx.x; step < nsteps; step += gridDim.x) {
        const long row0 = (long)step * RS + lr0;
        unsigned za[C / 16][4], gma[C / 16][4];
#pragma unroll
        for (int j = 0; j < C / 8; j++)
#pragma unroll
            for (int r = 0; r < 2; r++) {
                const int c = 8 * j + 2 * q;
                const unsigned xu = xn[j][r], du = dn[j][r];
                float z[2], gm[2];
#pragma unroll
                for (int p = 0; p < 2; p++) {
                    const float v = p ? hi16(xu) : lo16(xu);
                    z[p] = (v - sv[c + p]) * sv[C + c + p] * sv[2 * C + c + p] + sv[3 * C + c + p];
                    gm[p] = (p ? hi16(du) : lo16(du)) * sv[4 * C + c + p];
                }
                za[j >> 1][(j & 1) * 2 + r] = pack(z[0], z[1]);
                gma[j >> 1][(j & 1) * 2 + r] = pack(gm[0], gm[1]);
                *(unsigned*)&sZ[(lr0 + 8 * r) * SC + c] = za[j >> 1][(j & 1) * 2 + r];
                *(unsigned*)&sDY[(lr0 + 8 * r) * SC + c] = du;
            }
        float gz[C / 8][4];
#pragma unroll
        for (int j = 0; j < C / 8; j++) gz[j][0] = gz[j][1] = gz[j][2] = gz[j][3] = 0.f;
#pragma unroll
        for (int nb = 0; nb < E / 8; nb += 2) {
            float u0[4] = {0.f, 0.f, 0.f, 0.f}, u1[4] = {0.f, 0.f, 0.f, 0.f};
            float g0[4] = {0.f, 0.f, 0.f, 0.f}, g1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int kk = 0; kk < C / 16; kk++) {
                unsigned b[4];
                b_nk(b, sW1, SC, 16 * kk, 8 * nb, lane);
                mma(u0, za[kk], b[0], b[1]);
                mma(u1, za[kk], b[2], b[3]);
                b_kn(b, sW2, SE, 16 * kk, 8 * nb, lane);
                mma(g0, gma[kk], b[0], b[1]);
                mma(g1, gma[kk], b[2], b[3]);
            }
            unsigned gua[4];
#pragma unroll
            for (int h = 0; h < 2; h++) {
                float ev[4], gv[4];
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    const int e = 8 * (nb + h) + 2 * q + (k & 1);
                    const float u = (h ? u1[k] : u0[k]) + sv[5 * C + e];
                    const float s = __fdividef(1.f, 1.f + __expf(-u));
                    ev[k] = u * s;
                    gv[k] = (h ? g1[k] : g0[k]) * (s * (1.f + u * (1.f - s)));
                }
                const int n = nb + h;
                gua[2 * h] = pack(gv[0], gv[1]);
                gua[2 * h + 1] = pack(gv[2], gv[3]);
                *(unsigned*)&sE[lr0 * SE + 8 * n + 2 * q] = pack(ev[0], ev[1]);
                *(unsigned*)&sE[(lr0 + 8) * SE + 8 * n + 2 * q] = pack(ev[2], ev[3]);
                *(unsigned*)&sGU[lr0 * SE + 8 * n + 2 * q] = gua[2 * h];
                *(unsigned*)&sGU[(lr0 + 8) * SE + 8 * n + 2 * q] = gua[2 * h + 1];
            }
#pragma unroll
            for (int cb = 0; cb < C / 8; cb += 2) {
                unsigned b[4];
                b_kn(b, sW1, SC, 8 * nb, 8 * cb, lane);
                mma(gz[cb], gua, b[0], b[1]);
                mma(gz[cb + 1], gua, b[2], b[3]);
            }
        }
#pragma unroll
        for (int j = 0; j < C / 8; j++)
#pragma unroll
            for (int r = 0; r < 2; r++) {
                const long row = row0 + 8 * r;
                const int c = 8 * j + 2 * q;
                const unsigned gp = pack(gz[j][2 * r], gz[j][2 * r + 1]);
                if (row < M) {
                    *(unsigned*)&gz_p[row * C + c] = gp;
                    const unsigned xu = xn[j][r];
#pragma unroll
                    for (int p = 0; p < 2; p++) {
                        const float gr = p ? hi16(gp) : lo16(gp);
                        sg[j][p] += gr;
                        sgv[j][p] = fmaf(gr, (p ? hi16(xu) : lo16(xu)) - sv[c + p], sgv[j][p]);
                    }
                }
            }
        fetch(step + gridDim.x);
        __syncthreads();
        // Weight gradients over the staged rows, hidden channels [16 warp, 16 warp + 16).
#pragma unroll 2
        for (int ks = 0; ks < RS / 16; ks++) {
            unsigned be[4], ag[4];
            b_kn(be, sE, SE, 16 * ks, 16 * warp, lane);
#pragma unroll
            for (int mb = 0; mb < C / 16; mb++) {
                unsigned a[4];
                a_km(a, sDY, SC, 16 * ks, 16 * mb, lane);
                mma(wd[mb][0], a, be[0], be[1]);
                mma(wd[mb][1], a, be[2], be[3]);
            }
            a_km(ag, sGU, SE, 16 * ks, 16 * warp, lane);
#pragma unroll
            for (int nb = 0; nb < C / 8; nb += 2) {
                unsigned b[4];
                b_kn(b, sZ, SC, 16 * ks, 8 * nb, lane);
                mma(ww[nb], ag, b[0], b[1]);
                mma(ww[nb + 1], ag, b[2], b[3]);
            }
            mma(wb, ag, ONES, ONES);
        }
        __syncthreads();
    }
    float* pp = part_p + (long)blockIdx.x * (2 * C * E + E + 2 * C);
#pragma unroll
    for (int mb = 0; mb < C / 16; mb++)
#pragma unroll
        for (int h = 0; h < 2; h++)
#pragma unroll
            for (int k = 0; k < 4; k++)
                pp[(16 * mb + g + 8 * (k >> 1)) * E + 16 * warp + 8 * h + 2 * q + (k & 1)] = wd[mb][h][k];
#pragma unroll
    for (int nb = 0; nb < C / 8; nb++)
#pragma unroll
        for (int k = 0; k < 4; k++)
            pp[C * E + (16 * warp + g + 8 * (k >> 1)) * C + 8 * nb + 2 * q + (k & 1)] = ww[nb][k];
    if (q == 0) {
        pp[2 * C * E + 16 * warp + g] = wb[0];
        pp[2 * C * E + 16 * warp + g + 8] = wb[2];
    }
    // BN sums: over the lanes with the same q, then over the warps in order.
#pragma unroll
    for (int o = 4; o < 32; o <<= 1)
#pragma unroll
        for (int j = 0; j < C / 8; j++)
#pragma unroll
            for (int p = 0; p < 2; p++) {
                sg[j][p] += __shfl_xor_sync(0xffffffffu, sg[j][p], o);
                sgv[j][p] += __shfl_xor_sync(0xffffffffu, sgv[j][p], o);
            }
    float (*red)[2 * C] = (float (*)[2 * C])sE;
    if (g == 0)
#pragma unroll
        for (int j = 0; j < C / 8; j++)
#pragma unroll
            for (int p = 0; p < 2; p++) {
                red[warp][8 * j + 2 * q + p] = sg[j][p];
                red[warp][C + 8 * j + 2 * q + p] = sgv[j][p];
            }
    __syncthreads();
    for (int i = threadIdx.x; i < 2 * C; i += 32 * NW) {
        float v = 0.f;
        for (int w = 0; w < NW; w++) v += red[w][i];
        pp[2 * C * E + E + i] = v;
    }
}
"""
)


def plan(c: int, e: int) -> tuple[int, int, int]:
    """(warps per block, blocks per SM, shared memory per block in bytes) for C, E."""
    nw = e // 16
    rs = 16 * nw
    smem = 2 * (e * (c + 8) + c * (e + 8) + 2 * rs * (c + 8) + 2 * rs * (e + 8)) + 4 * (5 * c + e)
    return nw, max(1, min(SMEM_MAX // smem, 8 // nw)), smem


def supports(c: int, e: int) -> bool:
    """Whether the kernel runs C channels and E hidden channels on the current device: multiples
    of 16 with C <= 64 and E <= 128, and a block's shared memory (`plan`) within the device's
    limit. A warp sums the weight gradients of 16 hidden channels in C registers per thread, and
    a block has at most 8 warps."""
    shape = c % 16 == 0 and e % 16 == 0 and 16 <= c <= 64 and 16 <= e <= 128
    return shape and plan(c, e)[2] <= runtime.smem_limit()


def _grid(x, c, e):
    nw, blocks, smem = plan(c, e)
    return nw, blocks, smem, blocks * num_sms(x.device)


def _backward(dy, x, w1, w2, vec):
    """(gz in bf16, part (programs, 2 C E + E + 2 C)) for bf16 x, dy, w1 (E, C), w2 (C, E) and
    vec = (mean, invstd, nw, nb, gamma, b1) in fp32."""
    c, e = x.shape[-1], w1.shape[0]
    nw, blocks, smem, nprog = _grid(x, c, e)
    gz = torch.empty_like(x)
    part = x.new_empty((nprog, 2 * c * e + e + 2 * c), dtype=torch.float32)
    defines = {"C": c, "E": e, "NW": nw, "MINB": blocks}
    fn = runtime.function(x.device, "bnmlp_bwd", defines, _SRC, smem)
    runtime.launch(
        fn, (nprog, 1), [x, dy, vec, w1, w2, gz, part], [x.numel() // c], x.device, smem, 32 * nw
    )
    return gz, part


def _backward_fake(dy, x, w1, w2, vec):
    c, e = x.shape[-1], w1.shape[0]
    part = x.new_empty((_grid(x, c, e)[3], 2 * c * e + e + 2 * c), dtype=torch.float32)
    return torch.empty_like(x), part


backward_op = runtime.op(
    "bn_mlp_cuda_backward(Tensor dy, Tensor x, Tensor w1, Tensor w2, Tensor vec) -> (Tensor, Tensor)",
    _backward,
    _backward_fake,
)


def backward(dy, x, stat, nw, nb, w1, b1, w2, gamma):
    """(gz, part) from stat = (mean, invstd) and the BatchNorm affine nw, nb."""
    vec = torch.cat([stat[0], stat[1], nw.float(), nb.float(), gamma.float(), b1.float()])
    return backward_op(dy, x, w1, w2, vec)
