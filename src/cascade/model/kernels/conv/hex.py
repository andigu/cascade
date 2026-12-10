"""CUDA kernel for the plaquette-lattice depthwise convolution of the color-code trunk.

`hexconv` computes the convolution of the color trunk stencil (`stencil.color_stencils`) in fp32
for the fused training ops of `fused`. The stencil has N sites (one per tile), 3 time taps,
7 spatial taps (tap j reads tile neighbor j; j = 0 is the tile itself), and one target type.

Block mapping. A block owns S whole shots and CB channels (`channel_block`): grid x is the
channel block, grid y the group of S shots. Its frame r holds round r of the S shots as S
planes, so one barrier per round serves S N tiles. A thread holds CPT = 1 or 2 channels, so
CB / CPT threads form a tile lane. The tile lanes take the tiles in turn. `CONFIG` sets S,
CPT, the warps and the ring of each pass.

Time. A block walks the rounds of its shots in order. Every frame passes through a ring of KS
stages in shared memory, copied with cp.async KS - 2 frames ahead. Where CB INT8 codes are not
whole 16-byte chunks (CB = 8), the copies take 8-byte chunks. After a barrier, the block
converts the next frame from its stage into one of two fp32 frames and applies the input
prologue once per element. Frame r reaches the outputs r - 1, r, and r + 1, so each lane keeps
3 open accumulators per tile in registers.

Tap addressing. The tiles sit at cell r * pitch + i of a padded plane, with (i, r) their axial
lattice coordinates and the smallest pitch that keeps the cells distinct. Each neighbor is a
constant cell offset. An absent neighbor reads a padding cell, which stays zero. The rows sit
in the order of `stack_order`, so the tile lanes of a shared-memory wavefront read distinct
banks.

The adjoint (SGN = -1) reads the tiles at the opposite offsets. It also computes the weight
gradient of the forward convolution (WG) from the INT8 codes of each lane's own site at rounds
r - 1, r, r + 1, which it keeps in registers. The stages also carry the added tensor of the
adjoint (EPI). Modes: PRO (input prologue), EPI (add a tensor to the output), STATS
(per-channel sums of the output), WG.
"""

import functools
import math

import numpy as np
import torch

from cascade.model.kernels import runtime

_SRC = (
    r"""
#define NW (NT / 32)
#define TPL (CB / CPT)                  // threads per tile lane
#define SLOTS (NT / TPL)                // tile lanes per block
#define TPW ((N_ + SLOTS - 1) / SLOTS)  // tiles per tile lane
#define NVEC ((N_ * CB / 4 + NT - 1) / NT)
#define KR 21                           // kernel rows x time taps
// Bytes of one round of each staged stream: the input, the prologue input, the codes (WG), and
// the added tensor (EPI), of the block's CB channels of the N_ tiles, rounded up to 16 bytes.
#define R16(n) (((n) + 15) / 16 * 16)
#define XB R16(N_ * CB * (int)sizeof(IN_T))
#define YB (PRO ? R16(N_ * CB * (int)sizeof(Y_T)) : 0)
#define WB (WG ? R16(N_ * CB) : 0)
#define AB (EPI ? N_ * CB * 4 : 0)
#define STAGE (XB + YB + WB + AB)

__device__ __forceinline__ float bf2f(unsigned h) { return __uint_as_float(h << 16); }
"""
    + runtime.BF16_PACK
    + r"""__device__ __forceinline__ unsigned f2bf2(float2 v) { return pack(v.x, v.y); }
__device__ __forceinline__ void cp16(void* dst, const void* src, bool valid) {
    const unsigned d = (unsigned)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(d), "l"(src), "r"(valid ? 16 : 0) : "memory");
}
// A copy of Q bytes (16 or 8): a tile row of CB = 8 INT8 codes is 8 bytes.
template <int Q> __device__ __forceinline__ void cpq(void* dst, const void* src, bool valid) {
    const unsigned d = (unsigned)__cvta_generic_to_shared(dst);
    if (Q == 16)
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(d), "l"(src), "r"(valid ? 16 : 0) : "memory");
    else
        asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;" ::"r"(d), "l"(src), "r"(valid ? 8 : 0) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }

// Byte k of the word u (an INT8 code) as fp32, with u = r ^ 0x80808080: the byte, biased by 128,
// becomes the low mantissa byte of 2^23, and the subtraction removes 2^23 + 128 exactly.
template <int K> __device__ __forceinline__ float i8f(unsigned u) {
    return __uint_as_float(__byte_perm(u, 0x4B000000u, 0x7650 + K)) - 8388736.f;
}
// Four consecutive channels in shared memory, converted to fp32.
__device__ __forceinline__ float4 cvt4(const signed char* p) {
    const unsigned u = *(const unsigned*)p ^ 0x80808080u;
    return make_float4(i8f<0>(u), i8f<1>(u), i8f<2>(u), i8f<3>(u));
}
__device__ __forceinline__ float4 cvt4(const unsigned short* p) {
    const uint2 r = *(const uint2*)p;
    return make_float4(bf2f(r.x & 0xffffu), bf2f(r.x >> 16), bf2f(r.y & 0xffffu), bf2f(r.y >> 16));
}

// The slot of time tap kt: slot 0 is output r - 1, slot 1 output r, slot 2 output r + 1 of
// frame r. The forward sends frame r to output r + 1 - kt, the adjoint to r - 1 + kt.
#define SLOT(kt) (SGN > 0 ? 2 - (kt) : (kt))

__device__ constexpr int OFF[7] = {OFFSETS};

// out[b, t, s] = sum over kt, j of w[j, kt] * x[b, t + SGN (kt - 1), s + SGN off_j], a tap with
// no tile or a round outside [0, T) reading zero. The input and the output have the same T
// rounds. A block owns S whole shots and the channels [co, co + CB). Its frame r holds round r
// of the S shots as S planes of PL cells each: N_ = S * NB rows (unit: plane s, tile t). tab[k]
// is the cell of row k in the stacked frame, tab[N_ + k] its element offset in the global tensor
// from the block's frame base (s T NB C + t C). Frame r runs from 0 to T, and frame T only
// stores output T - 1. The loop unrolls by 3, so the 3 open accumulators rotate by index, not
// by copies.
// PRO: the input is x + alpha + beta * y. EPI: out adds add. STATS: stats[block * NW + warp] =
// per-channel sum and sum of squares of the outputs, rounded as stored. WG (the adjoint):
// part[block] = the weight gradient of the forward convolution of the codes wx.
struct V {
    float v[CPT];
};
__device__ __forceinline__ V ldv(const float* p) {
    V r;
    if constexpr (CPT == 2) {
        const float2 t = *(const float2*)p;
        r.v[0] = t.x;
        r.v[1] = t.y;
    } else {
        r.v[0] = *p;
    }
    return r;
}
__device__ __forceinline__ V ldgv(const float* p) {
    V r;
    if constexpr (CPT == 2) {
        const float2 t = __ldg((const float2*)p);
        r.v[0] = t.x;
        r.v[1] = t.y;
    } else {
        r.v[0] = __ldg(p);
    }
    return r;
}
__device__ __forceinline__ V zv() {
    V r;
#pragma unroll
    for (int q = 0; q < CPT; q++) r.v[q] = 0.f;
    return r;
}
// Store the CPT channels; return the values as stored.
__device__ __forceinline__ V stv(float* p, V a) {
    if constexpr (CPT == 2)
        *(float2*)p = make_float2(a.v[0], a.v[1]);
    else
        *p = a.v[0];
    return a;
}
__device__ __forceinline__ V stv(unsigned short* p, V a) {
    V r;
    if constexpr (CPT == 2) {
        const unsigned u = f2bf2(make_float2(a.v[0], a.v[1]));
        *(unsigned*)p = u;
        r.v[0] = __uint_as_float(u << 16);
        r.v[1] = __uint_as_float(u & 0xffff0000u);
    } else {
        unsigned short h;
        asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(a.v[0]));
        *p = h;
        r.v[0] = __uint_as_float((unsigned)h << 16);
    }
    return r;
}
// The INT8 codes of the CPT channels at p, as fp32.
__device__ __forceinline__ V ldcodes(const unsigned char* p) {
    V r;
    if constexpr (CPT == 2) {
        const unsigned u = (unsigned)*(const unsigned short*)p ^ 0x8080u;
        r.v[0] = i8f<0>(u);
        r.v[1] = i8f<1>(u);
    } else {
        r.v[0] = i8f<0>((unsigned)*p ^ 0x80u);
    }
    return r;
}

extern "C" __global__ void __launch_bounds__(NT, MINB) hexconv(
        const IN_T* __restrict__ x, const float* __restrict__ w, OUT_T* __restrict__ out,
        const Y_T* __restrict__ y, const float* __restrict__ alpha_p, const float* __restrict__ beta_p,
        const float* __restrict__ add, float* __restrict__ stats, const signed char* __restrict__ wx,
        float* __restrict__ part, const int* __restrict__ tab, int T) {
    extern __shared__ __align__(16) unsigned char smem[];
    float* frames = (float*)smem;
    unsigned char* stages = smem + 2 * CELLS * CB * 4;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, ch = CPT * (threadIdx.x % TPL);
    const int sl = threadIdx.x / TPL;
    const int co = blockIdx.x * CB, c = co + ch;
    for (int i = threadIdx.x; i < 2 * CELLS * CB / 4; i += NT) ((float4*)frames)[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    int cell[NVEC];
#pragma unroll
    for (int n = 0; n < NVEC; n++) {
        const int e = n * NT + threadIdx.x;
        cell[n] = e < N_ * CB / 4 ? __ldg(tab + e / (CB / 4)) * CB + 4 * (e % (CB / 4)) : 0;
    }
    const int cg = 4 * (threadIdx.x % (CB / 4));
    float4 alpha = make_float4(0.f, 0.f, 0.f, 0.f), beta = alpha;
    if (PRO) {
        alpha = *(const float4*)&alpha_p[co + cg];
        beta = *(const float4*)&beta_p[co + cg];
    }
    V wr[7][3], wacc[7][3];
#pragma unroll
    for (int j = 0; j < 7; j++)
#pragma unroll
        for (int kt = 0; kt < 3; kt++) {
            wr[j][kt] = ldgv(w + (j * 3 + kt) * C + c);
            wacc[j][kt] = zv();
        }
    // The cell and the global offset of each row of the lane.
    int ad[TPW], ro[TPW];
#pragma unroll
    for (int i = 0; i < TPW; i++) {
        const int k = min(sl + i * SLOTS, N_ - 1);
        ad[i] = __ldg(tab + k) * CB + ch;
        ro[i] = __ldg(tab + N_ + k);
    }
    V ssum = zv(), ssq = zv();

    constexpr int QX = CB * sizeof(IN_T) % 16 ? 8 : 16, QY = CB * sizeof(Y_T) % 16 ? 8 : 16, QW = CB % 16 ? 8 : 16;
    constexpr int CX = CB * sizeof(IN_T) / QX, CY = CB * sizeof(Y_T) / QY, CW = CB / QW, CA = CB / 4;
    constexpr int NX = (N_ * CX + NT - 1) / NT, NY = PRO ? (N_ * CY + NT - 1) / NT : 1;
    constexpr int NWX = WG ? (N_ * CW + NT - 1) / NT : 1, NA = EPI ? (N_ * CA + NT - 1) / NT : 1;
    int ox[NX], oy[NY], ow[NWX], oa[NA];
#pragma unroll
    for (int i = 0; i < NX; i++) {
        const int k = threadIdx.x + i * NT;
        ox[i] = k < N_ * CX ? __ldg(tab + N_ + k / CX) * (int)sizeof(IN_T) + QX * (k % CX) : -1;
    }
#pragma unroll
    for (int i = 0; i < NY; i++) {
        const int k = threadIdx.x + i * NT;
        oy[i] = PRO && k < N_ * CY ? __ldg(tab + N_ + k / CY) * (int)sizeof(Y_T) + QY * (k % CY) : -1;
    }
#pragma unroll
    for (int i = 0; i < NWX; i++) {
        const int k = threadIdx.x + i * NT;
        ow[i] = WG && k < N_ * CW ? __ldg(tab + N_ + k / CW) + QW * (k % CW) : -1;
    }
#pragma unroll
    for (int i = 0; i < NA; i++) {
        const int k = threadIdx.x + i * NT;
        oa[i] = EPI && k < N_ * CA ? __ldg(tab + N_ + k / CA) * 4 + 16 * (k % CA) : -1;
    }
    // The element offset of the block's frame 0 (its first shot, channel co).
    const long sb = (long)blockIdx.y * S * T * NB * C + co;
    // Copy frame r into stage slot k.
    auto issue = [&](int r, int k) {
        unsigned char* st = stages + k * STAGE;
        const long fb = sb + (long)r * NB * C;
        const char *xb = (const char*)(x + fb), *yb = (const char*)(y + fb);
        const char *wb = (const char*)(wx + fb), *ab = (const char*)(add + fb);
#pragma unroll
        for (int i = 0; i < NX; i++)
            if (ox[i] >= 0) cpq<QX>(st + QX * (threadIdx.x + NT * i), xb + ox[i], true);
#pragma unroll
        for (int i = 0; i < NY; i++)
            if (PRO && oy[i] >= 0) cpq<QY>(st + XB + QY * (threadIdx.x + NT * i), yb + oy[i], true);
#pragma unroll
        for (int i = 0; i < NWX; i++)
            if (WG && ow[i] >= 0) cpq<QW>(st + XB + YB + QW * (threadIdx.x + NT * i), wb + ow[i], true);
#pragma unroll
        for (int i = 0; i < NA; i++)
            if (EPI && oa[i] >= 0) cp16(st + XB + YB + WB + 16 * (threadIdx.x + NT * i), ab + oa[i], true);
    };
    // Stage slot k into fp32 frame f, with the prologue.
    auto convert = [&](int k, int f) {
        const unsigned char* st = stages + k * STAGE;
        float* fr = frames + f * CELLS * CB;
#pragma unroll
        for (int n = 0; n < NVEC; n++) {
            const int e = n * NT + threadIdx.x;
            if (e < N_ * CB / 4) {
                float4 v = cvt4((const IN_T*)st + 4 * e);
                if (PRO) {
                    const float4 yv = cvt4((const Y_T*)(st + XB) + 4 * e);
                    v.x = fmaf(beta.x, yv.x, v.x + alpha.x);
                    v.y = fmaf(beta.y, yv.y, v.y + alpha.y);
                    v.z = fmaf(beta.z, yv.z, v.z + alpha.z);
                    v.w = fmaf(beta.w, yv.w, v.w + alpha.w);
                }
                *(float4*)&fr[cell[n]] = v;
            }
        }
    };

#pragma unroll
    for (int k = 0; k < KS - 2; k++) {
        if (k < T) issue(k, k);
        cp_commit();
    }
    cp_wait<KS - 3>();
    __syncthreads();
    convert(0, 0);
    V acc[TPW][3];
    // WG: the codes of each row of the lane at rounds r - 1, r, r + 1 of frame r sit in
    // xr[i][(P + kt) % 3], kt = 0, 1, 2; each frame loads only round r + 1. Rounds outside
    // [0, T) and rows past N_ hold zeros.
    V xr[TPW][3];
#pragma unroll
    for (int i = 0; i < TPW; i++) {
        acc[i][0] = acc[i][1] = acc[i][2] = zv();
        xr[i][0] = xr[i][1] = xr[i][2] = zv();
        if (WG && (N_ % SLOTS == 0 || sl + i * SLOTS < N_))
            xr[i][1] = ldcodes(stages + XB + YB + min(sl + i * SLOTS, N_ - 1) * CB + ch);
    }
    for (int r = 0; r <= T;) {
#pragma unroll
        for (int P = 0; P < 3; P++, r++) {
            if (r > T) break;
            cp_wait<KS - 4>();
            __syncthreads();
            if (r + 1 < T) convert((r + 1) % KS, (r + 1) & 1);
            if (r + KS - 2 < T) issue(r + KS - 2, (r + KS - 2) % KS);
            cp_commit();
            // The stages of rounds r - 1 (index 0), r, and r + 1.
            const unsigned char* sg[3] = {stages + ((r + KS - 1) % KS) * STAGE, stages + (r % KS) * STAGE,
                                          stages + ((r + 1) % KS) * STAGE};
            if (r < T) {
                const float* fr = frames + (r & 1) * CELLS * CB;
                const bool on2 = r + 1 < T;
#pragma unroll
                for (int i = 0; i < TPW; i++) {
                    const int k = sl + i * SLOTS, kc = min(k, N_ - 1);
                    if (WG) {
                        const V u = ldcodes(sg[2] + XB + YB + kc * CB + ch);
                        const bool on = (N_ % SLOTS == 0 || k < N_) && on2;
#pragma unroll
                        for (int q = 0; q < CPT; q++) xr[i][(P + 2) % 3].v[q] = on ? u.v[q] : 0.f;
                    }
                    V xe[3];
#pragma unroll
                    for (int kt = 0; kt < 3; kt++) xe[kt] = xr[i][(P + kt) % 3];
#pragma unroll
                    for (int j = 0; j < 7; j++) {
                        const V v = ldv(&fr[ad[i] + SGN * OFF[j] * CB]);
#pragma unroll
                        for (int kt = 0; kt < 3; kt++) {
                            V& a = acc[i][(SLOT(kt) + P) % 3];
#pragma unroll
                            for (int q = 0; q < CPT; q++) {
                                a.v[q] = fmaf(wr[j][kt].v[q], v.v[q], a.v[q]);
                                if (WG) wacc[j][kt].v[q] = fmaf(v.v[q], xe[kt].v[q], wacc[j][kt].v[q]);
                            }
                        }
                    }
                }
            }
            if (r >= 1) {
                OUT_T* ob = out + sb + (long)(r - 1) * NB * C + ch;
#pragma unroll
                for (int i = 0; i < TPW; i++) {
                    const int k = sl + i * SLOTS;
                    if (N_ % SLOTS == 0 || k < N_) {
                        V v = acc[i][P];
                        if (EPI) {
                            const V av = ldv((const float*)(sg[0] + XB + YB + WB) + k * CB + ch);
#pragma unroll
                            for (int q = 0; q < CPT; q++) v.v[q] += av.v[q];
                        }
                        const V qv = stv(ob + ro[i], v);
                        if (STATS) {
#pragma unroll
                            for (int q = 0; q < CPT; q++) {
                                ssum.v[q] += qv.v[q];
                                ssq.v[q] = fmaf(qv.v[q], qv.v[q], ssq.v[q]);
                            }
                        }
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < TPW; i++) acc[i][P] = zv();
        }
    }
    cp_wait<0>();
    __syncthreads();
    static_assert(32 % TPL == 0, "the tile lanes of a warp hold the same channels");
    if (STATS) {
#pragma unroll
        for (int o = TPL; o < 32; o <<= 1)
#pragma unroll
            for (int q = 0; q < CPT; q++) {
                ssum.v[q] += __shfl_xor_sync(0xffffffffu, ssum.v[q], o);
                ssq.v[q] += __shfl_xor_sync(0xffffffffu, ssq.v[q], o);
            }
        const long p = ((long)blockIdx.y * NW + warp) * 2 * C;
        if (lane < TPL)
#pragma unroll
            for (int q = 0; q < CPT; q++) {
                stats[p + c + q] = ssum.v[q];
                stats[p + C + c + q] = ssq.v[q];
            }
    }
    if (WG) {
        // The tile lanes of a warp add their sums by shuffles; then the first lane of each warp
        // adds them in shared memory.
        float* red = frames;
        for (int i = threadIdx.x; i < KR * CB; i += NT) red[i] = 0.f;
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 7; j++)
#pragma unroll
            for (int kt = 0; kt < 3; kt++)
#pragma unroll
                for (int q = 0; q < CPT; q++) {
                    float v = wacc[j][kt].v[q];
#pragma unroll
                    for (int o = TPL; o < 32; o <<= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                    if (lane < TPL) atomicAdd(&red[(j * 3 + kt) * CB + ch + q], v);
                }
        __syncthreads();
        float* pb = part + (long)blockIdx.y * KR * C;
        for (int i = threadIdx.x; i < KR * CB; i += NT) pb[(i / CB) * C + co + i % CB] = red[i];
    }
}
"""
)

KT, TAPS = 3, 7


# Tile-center offsets of the 7 taps j (`simulate.codes.color.TILE_NEIGHBORS`) in axial lattice coordinates
# (di, dr), with i = (x + 1) / 2 and r = (y + i + 1) / 2 for the tile center x + iy.
AXIAL = ((0, 0), (1, 1), (0, 1), (-1, 0), (-1, -1), (0, -1), (1, 0))


@functools.cache
def geometry(d: int):
    """The tables of `hexconv` for distance d: (pos, cells, offsets).

    pos (N,) is the cell of each tile, cells the size of a frame, and offsets the cell offset of
    each tap. Every tap of a tile with no neighbor there lands on a padding cell. The axial
    coordinates come from the trunk stencil of `ColorCode(d)`: tap j of a tile reads the tile at
    axial offset AXIAL[j].
    """
    from cascade.model.stencil import code_stencils
    from cascade.simulate.codes import ColorCode

    fwd = code_stencils(ColorCode(d)).trunk[0].neighbors
    n = len(fwd)
    axial = {0: (0, 0)}
    todo = [0]
    while todo:
        k = todo.pop()
        for j, (di, dr) in enumerate(AXIAL):
            nb = int(fwd[k, j])
            if nb < 0:
                continue
            want = (axial[k][0] + di, axial[k][1] + dr)
            if nb not in axial:
                axial[nb] = want
                todo.append(nb)
            assert axial[nb] == want, "the stencil is not a tile lattice"
    assert len(axial) == n, "the tile lattice is not connected"
    ii = np.array([axial[k][0] for k in range(n)])
    rr = np.array([axial[k][1] for k in range(n)])
    # Cell r * pitch + i, for the pitch with the smallest plane. A neighbor offset of a tile is a
    # constant, and an absent neighbor must land on a zero cell, not on a tile. The plane spans
    # every neighbor of every tile. The 7 offsets are symmetric (the 6 neighbors come in
    # opposite pairs), so the adjoint reads inside the plane, and its absent taps read zero too.
    best = None
    for pitch in range(1, 2 * (ii.max() - ii.min() + 3)):
        cell = rr * pitch + ii
        reach = np.stack([cell + dr * pitch + di for di, dr in AXIAL], 1)  # (N, 7)
        if len(set(cell.tolist())) < n or np.isin(reach[fwd < 0], cell).any():
            continue
        if best is None or np.ptp(reach) < np.ptp(best[1]):
            best = pitch, reach, cell
    pitch, reach, cell = best
    offsets = tuple(int(dr * pitch + di) for di, dr in AXIAL)
    return cell - reach.min(), int(np.ptp(reach)) + 1, offsets


_device_tables = {}


def _device_table(key, make, device) -> torch.Tensor:
    """The int32 table make() on device, built once per key."""
    key = (*key, device)
    if key not in _device_tables:
        _device_tables[key] = torch.from_numpy(np.ascontiguousarray(make(), dtype=np.int32)).to(
            device
        )
    return _device_tables[key]


# Per (C, d): the channels per block where 32 does not divide C.
CHANNEL_AT = {(40, 7): 8, (72, 11): 8}


def channel_block(c: int, d: int) -> int:
    """Channels per block at width c and distance d: 32 when 32 divides c, else the entry of
    `CHANNEL_AT`, else 16 (8 when 16 does not divide c).
    """
    if c % 32 == 0:
        return 32
    return CHANNEL_AT.get((c, d), 16 if c % 16 == 0 else 8)


# Per pass, the forward (fwd) and the adjoint with the weight gradient (dx): stack, the shots per
# block (S; the greatest common divisor with B where S does not divide B); warps, the warps per
# block; ks, the stages of the ring (KS); min_warps, the warps per SM that the register bound
# must allow (shared memory can allow fewer blocks; the bound then relaxes to match); cpt, the
# channels per thread. `CONFIG_AT` holds the settings of a (pass, C, d) where they differ.
CONFIG = {
    "fwd": {"stack": 1, "warps": 8, "ks": 4, "min_warps": 16, "cpt": 2},
    "dx": {"stack": 1, "warps": 8, "ks": 4, "min_warps": 16, "cpt": 1},
}
CONFIG_AT = {
    ("fwd", 16, 3): {"stack": 8, "warps": 8, "ks": 6, "min_warps": 24, "cpt": 1},
    ("dx", 16, 3): {"stack": 16, "warps": 8, "ks": 6, "min_warps": 16, "cpt": 1},
    ("fwd", 40, 7): {"stack": 2, "warps": 1, "ks": 4, "min_warps": 8, "cpt": 1},
    ("dx", 40, 7): {"stack": 4, "warps": 3, "ks": 4, "min_warps": 16, "cpt": 1},
    ("fwd", 72, 11): {"stack": 8, "warps": 16, "ks": 4, "min_warps": 16, "cpt": 2},
    ("dx", 72, 11): {"stack": 1, "warps": 4, "ks": 6, "min_warps": 16, "cpt": 1},
}
# The bytes per value of the staged streams of each pass: the input, the prologue input, the
# codes (WG), and the added tensor (EPI); 0 for a stream the pass does not read.
SIZES = {"fwd": (1, 0, 0, 0), "dx": (2, 2, 1, 4)}


def config(kind: str, b: int, c: int, d: int) -> dict:
    """The settings of pass `kind` at width c and distance d, with stack set for batch b."""
    cfg = CONFIG_AT.get((kind, c, d), CONFIG[kind])
    return dict(cfg, stack=math.gcd(cfg["stack"], b))


def stats_rows(b: int, c: int, d: int) -> int:
    """Rows of the stats tensor of the forward: one per warp of each block along y."""
    cfg = config("fwd", b, c, d)
    return b // cfg["stack"] * cfg["warps"]


def part_rows(b: int, c: int, d: int) -> int:
    """Rows of the weight-gradient sums of the adjoint: one per block along y."""
    return b // config("dx", b, c, d)["stack"]


def stack_table(d: int, s: int, t: int, c: int, perm: tuple) -> np.ndarray:
    """The table of `hexconv`: the cell of each of the s * N rows in the stacked frame, then
    its element offset in the global (B, T, N, C) tensor from the block's frame base. Row k is
    unit perm[k]; unit u is tile u % N of plane (shot) u // N.
    """
    pos, cells, _ = geometry(d)
    n = len(pos)
    u = np.asarray(perm)
    return np.concatenate([(u // n) * cells + pos[u % n], (u // n) * t * n * c + (u % n) * c])


@functools.cache
def stack_order(d: int, s: int, cb: int) -> tuple:
    """The units of `hexconv` in row order, so that the rows of a shared-memory wavefront
    hit distinct banks. A half warp (16 threads, 128 bytes of float2) holds L = 32 / CB tile
    lanes, and a cell row of CB fp32 values starts at bank 4 CB cell mod 32. So L rows with
    distinct cells mod L read in one wavefront. Rows k and k + 1 sit in the lanes k and k + 1
    mod SLOTS, so the groups of L consecutive rows take one unit of each class.
    """
    pos, cells, _ = geometry(d)
    n = len(pos)
    lq = max(1, 32 // cb)
    units = np.arange(s * n)
    cls = ((units // n) * cells + pos[units % n]) % lq
    buckets = [list(units[cls == q]) for q in range(lq)]
    order = []
    while any(buckets):
        # One unit of each class while the classes last; then the fullest classes fill the group.
        group = [b.pop(0) for b in sorted((b for b in buckets if b), key=len, reverse=True)[:lq]]
        while len(group) < lq and any(buckets):
            group.append(max(buckets, key=len).pop(0))
        order += group
    return tuple(int(u) for u in order)


def conv(
    x, w, out, d, sgn, y=None, alpha=None, beta=None, stats=None, add=None, wx=None, part=None,
):  # fmt: skip
    """Launch `hexconv`: out = the plaquette convolution of x (sgn = 1) or its adjoint (sgn = -1).

    x is (B, T, N, C) and channel-last; w is the kernel (7, 3, C) of
    `fused.kernel_rows`. The forward reads INT8 codes x and writes bf16 with
    stats (shape (stats_rows, 2, C)): each warp writes the sum and sum of
    squares of its outputs per channel, rounded to bf16. The adjoint reads
    bf16 x and y, and its input is x + alpha + beta * y. It writes fp32 out
    plus add, and part (shape (part_rows, 7, 3, C)) receives the weight
    gradient of the forward convolution of the codes wx.
    """
    b, t, n, c = x.shape
    fn, grid3, ints, smem, nt, table = _launch_config(x.device, b, t, n, c, d, sgn)
    dummy = w
    ptrs = [
        x, w, out, y if y is not None else dummy,
        alpha if y is not None else dummy, beta if y is not None else dummy,
        add if add is not None else dummy, stats if stats is not None else dummy,
        wx if wx is not None else dummy, part if part is not None else dummy,
        _device_table(*table, x.device),
    ]  # fmt: skip
    runtime.launch(fn, grid3, ptrs, ints, x.device, smem=smem, threads=nt)


@functools.cache
def _launch_config(device, b, t, n, c, d, sgn):
    """(function, grid, int arguments, shared memory, threads, table) of a `conv` launch,
    computed once.
    """
    kind = "dx" if sgn < 0 else "fwd"
    cfg = config(kind, b, c, d)
    s, cb, cpt = cfg["stack"], channel_block(c, d), cfg["cpt"]
    pos, cells, offsets = geometry(d)
    assert n == len(pos) and c % 8 == 0
    assert 32 % (cb // cpt) == 0 and b % s == 0 and cfg["ks"] >= 4
    adj = sgn < 0
    nt = 32 * cfg["warps"]
    # Two fp32 frames of s planes and the ks stages of the ring.
    stage = sum(-(-cb * s * n * z // 16) * 16 for z in SIZES[kind])
    smem = 4 * 2 * s * cells * cb + cfg["ks"] * stage
    props = torch.cuda.get_device_properties(device)
    blocks = props.shared_memory_per_multiprocessor // (smem + 1024)
    minb = max(1, min(cfg["min_warps"] // cfg["warps"], blocks))
    defines = {
        "IN_T": runtime.CTYPE[torch.bfloat16 if adj else torch.int8],
        "Y_T": runtime.CTYPE[torch.bfloat16],
        "OUT_T": runtime.CTYPE[torch.float32 if adj else torch.bfloat16],
        "SGN": sgn, "PRO": int(adj), "EPI": int(adj),
        "STATS": int(not adj), "WG": int(adj), "CPT": cpt, "NT": nt, "MINB": minb, "N_": s * n, "NB": n, "S": s,
        "KS": cfg["ks"], "C": c, "CB": cb, "CELLS": s * cells,
        "OFFSETS": ",".join(map(str, offsets)),
    }  # fmt: skip
    fn = runtime.function(device, "hexconv", defines, _SRC, smem)
    perm = stack_order(d, s, cb)
    table = (("stk", d, s, t, c), lambda: stack_table(d, s, t, c, perm))
    return fn, (c // cb, b // s), [t], smem, nt, table


def _conv_stats(codes, w, d):
    """(dw, stats): the convolution of the codes in bf16, and per-warp (sum, sum of squares) of dw."""
    b, c = codes.shape[0], codes.shape[-1]
    dw = codes.new_empty(codes.shape, dtype=torch.bfloat16)
    stats = codes.new_empty((stats_rows(b, c, d), 2, c), dtype=torch.float32)
    conv(codes, w, dw, d, 1, stats=stats)
    return dw, stats


def _conv_stats_fake(codes, w, d):
    b, c = codes.shape[0], codes.shape[-1]
    dw = codes.new_empty(codes.shape, dtype=torch.bfloat16)
    return dw, codes.new_empty((stats_rows(b, c, d), 2, c), dtype=torch.float32)


conv_stats = runtime.op(
    "hex_conv_stats(Tensor codes, Tensor w, int d) -> (Tensor, Tensor)",
    _conv_stats,
    _conv_stats_fake,
)


def _conv_backward(g, w, y, alpha, beta, codes, d, add=None):
    """(dx, g_w): add plus the adjoint convolution of g + alpha + beta * y, and the weight
    gradient of the convolution of the codes, in one adjoint pass with WG.
    """
    b, c = codes.shape[0], codes.shape[-1]
    dx = codes.new_empty(codes.shape, dtype=torch.float32)
    if add is None:
        add = torch.zeros_like(dx)
    part = codes.new_empty((part_rows(b, c, d), TAPS, KT, c), dtype=torch.float32)
    conv(g, w, dx, d, -1, y=y, alpha=alpha, beta=beta, add=add, wx=codes, part=part)
    return dx, part.sum(0)


def _conv_backward_fake(g, w, y, alpha, beta, codes, d, add=None):
    return codes.new_empty(codes.shape, dtype=torch.float32), w.new_empty(w.shape)


conv_backward = runtime.op(
    "hex_conv_backward(Tensor g, Tensor w, Tensor y, Tensor alpha, Tensor beta, Tensor codes, "
    "int d, Tensor? add=None) -> (Tensor, Tensor)",
    _conv_backward,
    _conv_backward_fake,
)
