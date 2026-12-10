"""CUDA kernels for the Tanner-graph depthwise convolution of a BB half-step.

`bbconv` computes the depthwise convolution of a BB stencil (`stencil.bb_stencils`)
in fp32, for the fused training ops of `fused`. A block of THREADS
threads owns a chunk of the output rounds of one shot. An output round reads two
input rounds, and shared memory holds exactly those two as a ring of two
frames (S sites x 32 channels each, fp32). Each step loads one new frame,
prefetched into registers during the step before, and applies the input
prologue once per element. A block owns 32 channels (blockIdx.y selects them
at a wider width), lane i of a warp owns channel i of those, and warp w owns
sites [w * S/4, (w+1) * S/4), all of one type, so each thread keeps the 12
weights of its type in registers. The torus makes every neighbor a fixed
offset per (type, tap); the offsets are compile-time constants, so each
shared-memory address is a constant plus the lane. A site's output is
complete within its round, so no accumulator lives across rounds.

The adjoint (sgn = -1) also computes the weight gradient of the forward
convolution (WG): it already reads every (output gradient, tap) pair that the
weight gradient needs, and multiplies each by the INT8 code of its own site.
Modes: PRO (input prologue), EPI (add a tensor to the output), STATS (per-channel sums of
the output).

The adjoint runs a persistent grid (SEG): one block per SM slot of its register bound, each
with an equal run of the B x T output rounds in shot order.

Links between BB blocks (`fused.fused_block`):
- POST (`conv_backward_post`): the check-to-data adjoint of a block writes the gradient of the
  previous block's output, so it also forms that block's post-norm sums (`post_norm.sums`)
  from its m, skip codes, and qvec, in place of a separate pass.
"""

import functools

import numpy as np
import torch

from cascade.model.kernels import runtime
from cascade.model.kernels.runtime import num_sms

_GATHER_SRC = (
    r"""
#define HALF (L_ * M_)
#define S (2 * HALF)
#define NW (NT / 32)
#define SPT (S / NW)
// A block owns CB of the C channels, [co, co + CB) with co = blockIdx.y * CB.
#ifndef CB
#define CB C
#endif
#define NVEC ((S * CB / 4 + NT - 1) / NT)

// Output round t reads input rounds t + SGN * kt + SHIFT. With lo = t + SHIFT + LO_OFF,
// the two rounds are lo and lo + 1; KT_LO is the time tap of lo.
#define LO_OFF (SGN == 1 ? 0 : -1)
#define KT_LO (SGN == 1 ? 0 : 1)

"""
    + runtime.BF16_PACK
    + runtime.CONV_HDR
    + r"""// Two adjacent channels: load (as fp32), store (rounded to the output dtype), and that rounding.
__device__ __forceinline__ float2 ld2(const signed char* p) {
    const short v = *(const short*)p;
    return make_float2((float)(signed char)(v & 0xff), (float)(v >> 8));
}
__device__ __forceinline__ float2 ld2(const unsigned short* p) {
    const unsigned v = *(const unsigned*)p;
    return make_float2(bf2f(v & 0xffffu), bf2f(v >> 16));
}
__device__ __forceinline__ float2 ld2(const float* p) { return *(const float2*)p; }
__device__ __forceinline__ void st2(unsigned short* p, float2 v) { *(unsigned*)p = pack(v.x, v.y); }
__device__ __forceinline__ void st2(float* p, float2 v) { *(float2*)p = v; }


// One whole frame (S sites x the block's CB channels): raw loads into registers, then
// fp32 values (with the prologue x + alpha + beta * y) into shared memory, S x CB.
// A round outside [0, T) stores zeros.
template <typename XT, typename YT, bool P>
struct Frame {
    typename V4<XT>::raw rx[NVEC];
    typename V4<YT>::raw ry[NVEC];
    bool valid;
    __device__ __forceinline__ void load(const XT* __restrict__ xb, const YT* __restrict__ yb, int t, int T,
                                         int co) {
        valid = t >= 0 && t < T;
#pragma unroll
        for (int n = 0; n < NVEC; n++) {
            const int e = n * NT + threadIdx.x;
            rx[n] = V4<XT>::zero();
            if (P) ry[n] = V4<YT>::zero();
            if (valid && e < S * CB / 4) {
                const long g = (long)t * S * C + (e / (CB / 4)) * C + co + 4 * (e % (CB / 4));
                rx[n] = V4<XT>::load(xb + g);
                if (P) ry[n] = V4<YT>::load(yb + g);
            }
        }
    }
    __device__ __forceinline__ void store(float* sm, float4 alpha, float4 beta) {
#pragma unroll
        for (int n = 0; n < NVEC; n++) {
            const int e = n * NT + threadIdx.x;
            if (e < S * CB / 4) {
                float4 v = V4<XT>::cvt(rx[n]);
                if (P && valid) {
                    const float4 yv = V4<YT>::cvt(ry[n]);
                    v.x = fmaf(beta.x, yv.x, v.x + alpha.x);
                    v.y = fmaf(beta.y, yv.y, v.y + alpha.y);
                    v.z = fmaf(beta.z, yv.z, v.z + alpha.z);
                    v.w = fmaf(beta.w, yv.w, v.w + alpha.w);
                }
                *(float4*)&sm[4 * e] = v;
            }
        }
    }
};

// Off<T, R>: source type, x offset, y offset, and weight row of tap R of the
// sites of type T. The Python wrapper generates the specializations.
template <int T, int R> struct Off;
OFFSETS

// The weight row of tap r of the sites of type T.
template <int T>
__device__ __forceinline__ int wrow(int r) {
    switch (r) {
        case 0: return Off<T, 0>::w;
        case 1: return Off<T, 1>::w;
        case 2: return Off<T, 2>::w;
        case 3: return Off<T, 3>::w;
        case 4: return Off<T, 4>::w;
        default: return Off<T, 5>::w;
    }
}

// The first site of row a of the source of tap R of a site of type T: the row part of the
// neighbor (st, (a + dx) % L, (b + dy) % M). The column part is a constant per b.
template <int T, int R>
__device__ __forceinline__ int row_base(int a) {
    const int r = a + Off<T, R>::dx;
    return Off<T, R>::st * HALF + (r >= L_ ? r - L_ : r) * M_;
}

__device__ __forceinline__ void fma2(float2& acc, float2 a, float2 b) {
    acc.x = fmaf(a.x, b.x, acc.x);
    acc.y = fmaf(a.y, b.y, acc.y);
}

// The weights of channels c, c + 1 of the sites of type T: wl[R] at input round lo, wh[R] at lo + 1.
template <int T, int R>
__device__ __forceinline__ void load_w(const float* __restrict__ w, int c, float2 (&wl)[6], float2 (&wh)[6]) {
    wl[R] = *(const float2*)&w[(Off<T, R>::w * 2 + KT_LO) * C + c];
    wh[R] = *(const float2*)&w[(Off<T, R>::w * 2 + 1 - KT_LO) * C + c];
}

// Tap R of two channels at shared-memory offset o (source site * CB + channel): acc += wl * lo +
// wh * hi. With WG, wacc[2R + kt] += (value at tap kt) * xv.
template <int R>
__device__ __forceinline__ void tap(const float* slo, const float* shi, int o, const float2 (&wl)[6],
                                    const float2 (&wh)[6], float2& acc, float2 (&wacc)[12], float2 xv) {
    const float2 vl = *(const float2*)&slo[o], vh = *(const float2*)&shi[o];
    fma2(acc, wl[R], vl);
    fma2(acc, wh[R], vh);
    if (WG) {
        fma2(wacc[2 * R + KT_LO], vl, xv);
        fma2(wacc[2 * R + 1 - KT_LO], vh, xv);
    }
}

"""
)

# The bbconv kernel. Other kernels can reuse the gather helpers: prepend _GATHER_SRC and
# define NT, L_, M_, C, SGN, IN_T, Y_T, and OFFSETS (see `offsets`).
_SRC = (
    _GATHER_SRC
    + r"""
// POST: the sums of the post-norm backward (`post_norm.sums`) of the previous block for one
// value: g is its output gradient (this adjoint's output), y = m + skip codes * s_skip its sum.
__device__ __forceinline__ void post_sum(float g, float y, float k, float h, float& gain, float& shift,
                                         float& sout) {
    const float v = fmaf(y, k, h), r = rintf(v);
    const float gz = r >= -128.f && r <= 127.f ? g : 0.f;
    gain = fmaf(gz, y, gain);
    shift += gz;
    sout += fmaf(g, fminf(fmaxf(r, -128.f), 127.f), -gz * v);
}

// The sites of a warp at output round t, from the frames lo and lo + 1 in shared memory: rows
// [a0, a0 + SPT / M_) of the sites of type T. A lane owns 2 channels, so a half warp covers the
// CB channels of a site and a warp covers two adjacent sites of a row, b = 2p + hf. One row
// runs unrolled; the rows loop at run time, so every warp of a type runs one short body.
template <int T>
__device__ __forceinline__ void round_run(const float* slo, const float* shi, const float2 (&wl)[6],
                                          const float2 (&wh)[6], OUT_T* __restrict__ ob, const float* __restrict__ ab,
                                          const signed char* __restrict__ xb, int t, int a0, int hf, int c, int cc,
                                          float2& ssum, float2& ssq, float2 (&wacc)[12],
                                          const unsigned short* __restrict__ pmb, const signed char* __restrict__ pcb,
                                          float2 pk, float2 ph, float pss, float2 (&pacc)[3]) {
    static_assert(SPT % M_ == 0 && M_ % 2 == 0, "a warp owns whole rows of the torus, in site pairs");
#pragma unroll 1
    for (int a = a0; a < a0 + SPT / M_; a++) {
        const int rb[6] = {row_base<T, 0>(a) * CB + c, row_base<T, 1>(a) * CB + c, row_base<T, 2>(a) * CB + c,
                           row_base<T, 3>(a) * CB + c, row_base<T, 4>(a) * CB + c, row_base<T, 5>(a) * CB + c};
        // Site b = 2p + hf of the row.
        const long g0 = ((long)t * S + T * HALF + a * M_ + hf) * C + cc;
        float2 acc[M_ / 2], xv[M_ / 2];
#pragma unroll
        for (int p = 0; p < M_ / 2; p++) {
            xv[p] = WG ? ld2(xb + g0 + 2 * p * C) : make_float2(0.f, 0.f);
            acc[p] = EPI ? ld2(ab + g0 + 2 * p * C) : make_float2(0.f, 0.f);
        }
#pragma unroll
        for (int p = 0; p < M_ / 2; p++) {
#define COL(R, bb) (((bb) + Off<T, R>::dy) % M_ * CB)
#define TAP(R) tap<R>(slo, shi, rb[R] + (hf ? COL(R, 2 * p + 1) : COL(R, 2 * p)), wl, wh, acc[p], wacc, xv[p])
            TAP(0); TAP(1); TAP(2); TAP(3); TAP(4); TAP(5);
#undef TAP
#undef COL
            st2(ob + g0 + 2 * p * C, acc[p]);
            if (POST) {
                const float2 mv = ld2(pmb + g0 + 2 * p * C), cv = ld2(pcb + g0 + 2 * p * C);
                post_sum(acc[p].x, fmaf(cv.x, pss, mv.x), pk.x, ph.x, pacc[0].x, pacc[1].x, pacc[2].x);
                post_sum(acc[p].y, fmaf(cv.y, pss, mv.y), pk.y, ph.y, pacc[0].y, pacc[1].y, pacc[2].y);
            }
            if (STATS) {
                const float qx = rnd((OUT_T*)0, acc[p].x), qy = rnd((OUT_T*)0, acc[p].y);
                ssum.x += qx;
                ssum.y += qy;
                ssq.x += qx * qx;
                ssq.y += qy * qy;
            }
        }
    }
}

// out[b, t, s] = sum over kt, r of w[widx(s, r), kt] * x[b, t + SGN * kt + SHIFT, nbr(s, r)].
// A block of NT threads owns a chunk of the output rounds of one shot. Shared memory
// holds the two input rounds that an output round reads, as a ring of two frames;
// each step loads one new frame, prefetched into registers during the step before.
// Warp w owns sites [w * SPT, (w+1) * SPT), all of one type. Lane l owns channels 2 (l % 16)
// and 2 (l % 16) + 1 of the block, in sites of parity l / 16 (see `round_run`).
// PRO: the input is x + alpha + beta * y. EPI: out adds add.
// STATS: stats[block * NW + warp] = per-channel sum and sum of squares of the outputs,
// rounded as stored. WG (the adjoint): part[block] = the weight gradient
// sum of input(t') * wx(t) over the taps, with wx the codes of the forward input.
// POST (the adjoint): ppart[block] = the post-norm sums of the previous block
// (`post_sum`) over the outputs, from its m (pm), skip codes (pc), qvec (pq), and s_skip (*pscal).
extern "C" __global__ void __launch_bounds__(NT, MINB) bbconv(
        const IN_T* __restrict__ x, const float* __restrict__ w, OUT_T* __restrict__ out,
        const Y_T* __restrict__ y, const float* __restrict__ alpha_p, const float* __restrict__ beta_p,
        const float* __restrict__ add, float* __restrict__ stats, const signed char* __restrict__ wx,
        float* __restrict__ part, const unsigned short* __restrict__ pm, const signed char* __restrict__ pc,
        const float* __restrict__ pq, const float* __restrict__ pscal, float* __restrict__ ppart, int B,
        int T_IN, int T_OUT, int TCH) {
    __shared__ __align__(16) float sm[2][S * CB];
    // Lane l owns channels cc, cc + 1 = co + c, co + c + 1 of the block's range, in the sites of parity hf.
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, hf = lane >> 4, c = 2 * (lane & 15);
    const int co = blockIdx.y * CB, cc = co + c;
    const long blk = blockIdx.x;
    float4 alpha = make_float4(0.f, 0.f, 0.f, 0.f), beta = alpha;
    if (PRO) {
        const int cg = co + 4 * (threadIdx.x % (CB / 4));
        alpha = *(const float4*)&alpha_p[cg];
        beta = *(const float4*)&beta_p[cg];
    }
    const int type = (warp * SPT) / HALF, a0 = (warp * SPT) % HALF / M_;
    float2 wl[6], wh[6];
    if (type == 0) {
        load_w<0, 0>(w, cc, wl, wh); load_w<0, 1>(w, cc, wl, wh); load_w<0, 2>(w, cc, wl, wh);
        load_w<0, 3>(w, cc, wl, wh); load_w<0, 4>(w, cc, wl, wh); load_w<0, 5>(w, cc, wl, wh);
    } else {
        load_w<1, 0>(w, cc, wl, wh); load_w<1, 1>(w, cc, wl, wh); load_w<1, 2>(w, cc, wl, wh);
        load_w<1, 3>(w, cc, wl, wh); load_w<1, 4>(w, cc, wl, wh); load_w<1, 5>(w, cc, wl, wh);
    }
    float2 wacc[12];
#pragma unroll
    for (int k = 0; k < 12; k++) wacc[k] = make_float2(0.f, 0.f);
    float2 ssum = make_float2(0.f, 0.f), ssq = ssum;
    float2 pacc[3] = {ssum, ssum, ssum}, pk = ssum, ph = ssum;
    float pss = 0.f;
    if (POST) {
        pk = *(const float2*)&pq[cc];
        ph = *(const float2*)&pq[C + cc];
        pss = *pscal;
    }
    // Without SEG, item (b, j) is output rounds [j * TCH, (j+1) * TCH) of shot b. The block walks
    // items blockIdx.x, blockIdx.x + gridDim.x, ... and sums its statistics and weight gradient over them.
#if SEG
    // SEG: block k owns the output rounds [k * N / G, (k + 1) * N / G) of all N = B * T_OUT
    // rounds in shot order, G = gridDim.x. Each run of them within one shot is one item, so
    // every block gets the same number of rounds.
    const long total = (long)B * T_OUT, end = total * (blk + 1) / gridDim.x;
    for (long pos = total * blk / gridDim.x; pos < end;) {
    const long b = pos / T_OUT;
    const int t0 = (int)(pos % T_OUT), t1 = (int)min((long)T_OUT, t0 + (end - pos));
    pos += t1 - t0;
#else
    const int nch = (T_OUT + TCH - 1) / TCH;
    for (long item = blockIdx.x; item < (long)B * nch; item += gridDim.x) {
    const long b = item / nch;
    const int t0 = (int)(item % nch) * TCH, t1 = min(t0 + TCH, T_OUT);
#endif
    const IN_T* xb = x + b * T_IN * S * C;
    const Y_T* yb = y + b * T_IN * S * C;
    OUT_T* ob = out + b * T_OUT * S * C;
    const float* ab = add + b * T_OUT * S * C;
    const signed char* wxb = wx + b * T_OUT * S * C;
    const unsigned short* pmb = pm + b * T_OUT * S * C;
    const signed char* pcb = pc + b * T_OUT * S * C;
    const int lo0 = t0 + SHIFT + LO_OFF;
    Frame<IN_T, Y_T, PRO> f;
    f.load(xb, yb, lo0, T_IN, co);
    __syncthreads();
    f.store(sm[lo0 & 1], alpha, beta);
    f.load(xb, yb, lo0 + 1, T_IN, co);
    for (int t = t0; t < t1; t++) {
        const int hi = lo0 + (t - t0) + 1;
        __syncthreads();
        f.store(sm[hi & 1], alpha, beta);
        __syncthreads();
        if (t + 1 < t1) f.load(xb, yb, hi + 1, T_IN, co);
        const float* slo = sm[(hi - 1) & 1];
        const float* shi = sm[hi & 1];
        if (type == 0)
            round_run<0>(slo, shi, wl, wh, ob, ab, wxb, t, a0, hf, c, cc, ssum, ssq, wacc, pmb, pcb, pk, ph, pss, pacc);
        else
            round_run<1>(slo, shi, wl, wh, ob, ab, wxb, t, a0, hf, c, cc, ssum, ssq, wacc, pmb, pcb, pk, ph, pss, pacc);
    }
    }
    // The two half warps hold the same channels: add the sums of the other half.
    auto fold = [](float2& v) {
        v.x += __shfl_xor_sync(0xffffffffu, v.x, 16);
        v.y += __shfl_xor_sync(0xffffffffu, v.y, 16);
    };
    if (STATS) {
        fold(ssum);
        fold(ssq);
        const long p = (blk * NW + warp) * 2 * C;
        if (!hf) {
            *(float2*)&stats[p + cc] = ssum;
            *(float2*)&stats[p + C + cc] = ssq;
        }
    }
    if (POST) {
        // ppart[block] = (sum gz y, sum gz, sum g out - gz v) per channel: the warps add their
        // sums in shared memory (the second frame), and warp 0 writes them.
        float* red = &sm[1][0];
#pragma unroll
        for (int k = 0; k < 3; k++) fold(pacc[k]);
        __syncthreads();
        if (!hf) {
#pragma unroll
            for (int k = 0; k < 3; k++) *(float2*)&red[(warp * 3 + k) * CB + c] = pacc[k];
        }
        __syncthreads();
        if (warp == 0 && !hf) {
#pragma unroll
            for (int k = 0; k < 3; k++) {
                float2 v = pacc[k];
                for (int u = 1; u < NW; u++) {
                    const float2 r = *(const float2*)&red[(u * 3 + k) * CB + c];
                    v.x += r.x;
                    v.y += r.y;
                }
                *(float2*)&ppart[blk * 3 * C + k * C + cc] = v;
            }
        }
    }
    if (WG) {
#pragma unroll
        for (int k = 0; k < 12; k++) fold(wacc[k]);
        // The NW / 2 warps of each type add their sums; the first of them writes the 6 weight rows of the type.
        __syncthreads();
        float* red = &sm[0][0];
        const int first = (warp / (NW / 2)) * (NW / 2);
        if (warp != first && !hf) {
#pragma unroll
            for (int k = 0; k < 12; k++) *(float2*)&red[(warp * 12 + k) * CB + c] = wacc[k];
        }
        __syncthreads();
        if (warp == first && !hf) {
            for (int v = first + 1; v < first + NW / 2; v++) {
#pragma unroll
                for (int k = 0; k < 12; k++) {
                    const float2 r = *(const float2*)&red[(v * 12 + k) * CB + c];
                    wacc[k].x += r.x;
                    wacc[k].y += r.y;
                }
            }
            float* pb = part + blk * 12 * 2 * C;
#pragma unroll
            for (int r = 0; r < 6; r++) {
                const int row = type == 0 ? wrow<0>(r) : wrow<1>(r);
#pragma unroll
                for (int kt = 0; kt < 2; kt++)
                    *(float2*)&pb[(row * 2 + kt) * C + cc] = wacc[2 * r + kt];
            }
        }
    }
}
"""
)

# Blocks per SM that the register budget must allow (MINB): the forward, and the adjoint with the
# weight gradient.
MIN_BLOCKS, MIN_BLOCKS_WG = 3, 3
# MINB of the adjoint on tori of LARGE_S sites or more.
MIN_BLOCKS_WG_LARGE, LARGE_S = 2, 144
# MINB of the adjoint with the post-norm sums (POST).
MIN_BLOCKS_POST = 2
# Blocks per SM to aim for: a shot's output rounds split into chunks until the grid has this many.
TARGET_BLOCKS_PER_SM = 16


# Threads per block of the forward and of the adjoint.
THREADS = 128


def stats_rows(b: int, t_out: int, device) -> int:
    """Rows of the stats tensor of the forward: one per warp of each block."""
    return grid_blocks(b, t_out, device) * (THREADS // 32)


def chunks(b: int, t_out: int, device, wg: bool = False) -> int:
    """Chunks of output rounds per shot: in the forward, enough blocks to fill the GPU, at
    least 2 rounds each. The persistent weight-gradient grid takes whole shots, since each
    chunk loads one extra input round.
    """
    if wg:
        return 1
    sms = num_sms(device)
    return max(1, min(-(-TARGET_BLOCKS_PER_SM * sms // b), t_out // 2))


def grid_blocks(b: int, t_out: int, device) -> int:
    """Blocks of the forward launch, one per (shot, round chunk) item; times the warps, the rows
    of stats.
    """
    n = chunks(b, t_out, device)
    return b * -(-t_out // -(-t_out // n))


def _min_blocks_wg(s: int, post: bool = False) -> int:
    """Return the register bound (blocks per SM) of the adjoint with the weight gradient (and POST)."""
    if post:
        return MIN_BLOCKS_POST
    return MIN_BLOCKS_WG_LARGE if s >= LARGE_S else MIN_BLOCKS_WG


def wg_blocks(b: int, t_out: int, c: int, s: int, device, post: bool = False) -> int:
    """blockIdx.x range of the adjoint with the weight gradient (the rows of its parts).

    The grid fills each SM slot of the register bound once, over the c / 32 channel blocks.
    Each block takes an equal run of the B * t_out output rounds (SEG in `bbconv`).
    """
    sms = num_sms(device)
    return max(1, min(b * t_out, _min_blocks_wg(s, post) * sms // (c // CHANNEL_BLOCK)))


_offsets_cache = {}


def _offsets(tables, l: int, m: int) -> str:
    """`offsets` of a cached table pair, computed once per pair."""
    key = (id(tables[0]), id(tables[1]), l, m)
    if key not in _offsets_cache:
        _offsets_cache[key] = offsets(*tables, l, m)
    return _offsets_cache[key]


def offsets(nbr: np.ndarray, widx: np.ndarray, l: int, m: int) -> str:
    """C++ specializations Off<T, R> of a gather table: source type, offsets, and weight row.

    Asserts that each (target type, tap) is one torus offset for every site.
    """
    half = l * m
    s = np.arange(2 * half)
    a, b = s % half // m, s % m
    lines = []
    for t in range(2):
        for r in range(6):
            src = nbr[t * half, r]
            st, dx, dy = src // half, src % half // m, src % m
            rows = s[t * half : (t + 1) * half]
            want = st * half + (a[rows] + dx) % l * m + (b[rows] + dy) % m
            assert (nbr[rows, r] == want).all(), "the table is not translation invariant"
            assert (widx[rows, r] == widx[t * half, r]).all()
            lines.append(
                f"template <> struct Off<{t}, {r}> {{ static constexpr int st = {st}, "
                f"dx = {dx}, dy = {dy}, w = {widx[t * half, r]}; }};"
            )
    return " ".join(lines)


# Channels per block: lane i of a warp owns channel i of the block's range.
CHANNEL_BLOCK = 32
# Static shared memory per block, in bytes.
STATIC_SMEM = 48 * 1024


def fits(sites: int) -> bool:
    """Return True when the two fp32 frames of a block, `sm` (sites x CHANNEL_BLOCK each), fit
    the static shared memory."""
    return 2 * sites * CHANNEL_BLOCK * 4 <= STATIC_SMEM


def conv(
    x, w, out, tables, l, m, shift, sgn, y=None, alpha=None, beta=None, stats=None, add=None,
    wx=None, part=None, post=None,
):  # fmt: skip
    """Launch `bbconv`: out = the gather convolution of x (sgn = 1) or its adjoint (sgn = -1).

    tables = (nbr, widx) as numpy arrays, the forward or the adjoint tables.
    With y, the input is x + alpha + beta * y. With add, out adds it. With
    stats (shape (stats_rows, 2, C)), each warp writes the sum and sum of squares of its
    outputs per channel, rounded to the dtype of out. With wx (INT8 codes) and part (the
    adjoint only), part (shape (wg_blocks, 12, 2, C)) receives the weight gradient of the
    forward convolution of wx. With post = (m, skip codes, qvec, scal, ppart) of the previous
    block (the adjoint with add and wx only), ppart (shape (wg_blocks, 3, C)) receives that
    block's post-norm sums (`post_norm.sums`) of the gradient out.
    """
    b, t_in, _, c = x.shape
    t_out = out.shape[1]
    pro = y is not None
    dummy = w
    defines = {
        "IN_T": runtime.CTYPE[x.dtype],
        "Y_T": runtime.CTYPE[y.dtype if pro else torch.float32],
        "OUT_T": runtime.CTYPE[out.dtype],
        "SGN": sgn,
        "SHIFT": shift,
        "PRO": int(pro),
        "EPI": int(add is not None),
        "STATS": int(stats is not None),
        "WG": int(wx is not None),
        "MINB": _min_blocks_wg(2 * l * m, post is not None) if wx is not None else MIN_BLOCKS,
        "SEG": int(wx is not None),
        "POST": int(post is not None),
        "NT": THREADS,
        "L_": l,
        "M_": m,
        "C": c,
        "OFFSETS": _offsets(tables, l, m),
    }
    if c != CHANNEL_BLOCK:
        # Wider channels split over blockIdx.y.
        defines["CB"] = CHANNEL_BLOCK
    fn = runtime.function(x.device, "bbconv", defines, _SRC)
    ptrs = [
        x,
        w,
        out,
        y if pro else dummy,
        alpha if pro else dummy,
        beta if pro else dummy,
        add if add is not None else dummy,
        stats if stats is not None else dummy,
        wx if wx is not None else dummy,
        part if part is not None else dummy,
        *(post[:3] if post is not None else [dummy] * 3),
        *(post[3:] if post is not None else [dummy] * 2),
    ]
    tch = -(-t_out // chunks(b, t_out, x.device, wx is not None))
    nx = (
        wg_blocks(b, t_out, c, 2 * l * m, x.device, post is not None)
        if wx is not None
        else grid_blocks(b, t_out, x.device)
    )
    runtime.launch(
        fn,
        (nx, c // CHANNEL_BLOCK),
        ptrs,
        [b, t_in, t_out, tch],
        x.device,
        threads=THREADS,
    )


def tap_tables(
    nbr: np.ndarray,
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """((nbr, widx), (adj_nbr, adj_widx)): the forward and adjoint gather tables of nbr (S_out, 6).

    Weight row widx = 6 * (target type) + r; the first half of the sites is
    type 0. The adjoint lists, for each input site, the 6 (output site, weight
    row) pairs that read it, sorted by weight row.
    """
    s_out = len(nbr)
    widx = (np.arange(s_out) // (s_out // 2))[:, None] * 6 + np.arange(6)
    pairs = [[] for _ in range(nbr.max() + 1)]
    for s in range(s_out):
        for r in range(6):
            pairs[nbr[s, r]].append((widx[s, r], s))
    assert all(len(p) == 6 for p in pairs), "the graph is not 6-regular"
    adj = np.array([sorted(p) for p in pairs])  # (S_in, 6, 2): (weight row, output site)
    c = lambda a: np.ascontiguousarray(a).astype(np.int32)
    return (c(nbr), c(widx)), (c(adj[..., 1]), c(adj[..., 0]))


@functools.cache
def tables(l: int, m: int, shift: int):
    """`tap_tables` of the check-to-data (shift 0) or data-to-check (shift -1) stencil."""
    from cascade.model.stencil import bb_stencils
    from cascade.simulate.codes import BB_CODES

    code = next(c for c in BB_CODES.values() if (c.l, c.m) == (l, m))
    return tap_tables(bb_stencils(code).trunk[0 if shift == 0 else 1].neighbors)


def _conv_stats(codes, w, l, m, shift):
    """(dw, stats): the convolution of the codes, and per-warp (sum, sum of squares) of dw."""
    b, t_in, s, c = codes.shape
    dw = codes.new_empty((b, t_in - 1 - 2 * shift, s, c), dtype=torch.bfloat16)
    rows = stats_rows(b, dw.shape[1], codes.device)
    stats = codes.new_empty((rows, 2, c), dtype=torch.float32)
    conv(codes, w, dw, tables(l, m, shift)[0], l, m, shift, 1, stats=stats)
    return dw, stats


def _conv_stats_fake(codes, w, l, m, shift):
    b, t_in, s, c = codes.shape
    dw = codes.new_empty((b, t_in - 1 - 2 * shift, s, c), dtype=torch.bfloat16)
    rows = stats_rows(b, dw.shape[1], codes.device)
    return dw, codes.new_empty((rows, 2, c), dtype=torch.float32)


conv_stats = runtime.op(
    "tanner_conv_stats(Tensor codes, Tensor w, int l, int m, int shift) -> (Tensor, Tensor)",
    _conv_stats,
    _conv_stats_fake,
)


def _conv_backward(g, w, y, alpha, beta, codes, l, m, shift, add=None):
    """(dx, g_w): add plus the adjoint convolution of g + alpha + beta * y, and the weight
    gradient of the convolution of the codes, from one kernel.
    """
    adj = tables(l, m, shift)[1]
    dx = codes.new_empty(codes.shape, dtype=torch.float32)
    b, _, _, c = codes.shape
    rows = wg_blocks(b, codes.shape[1], c, 2 * l * m, codes.device)
    part = codes.new_empty((rows, 12, 2, c), dtype=torch.float32)
    conv(g, w, dx, adj, l, m, -shift, -1, y=y, alpha=alpha, beta=beta, add=add, wx=codes, part=part)
    return dx, part.sum(-4)


def _conv_backward_fake(g, w, y, alpha, beta, codes, l, m, shift, add=None):
    return codes.new_empty(codes.shape, dtype=torch.float32), w.new_empty(w.shape)


conv_backward = runtime.op(
    "tanner_conv_backward(Tensor g, Tensor w, Tensor y, Tensor alpha, Tensor beta, Tensor codes, "
    "int l, int m, int shift, Tensor? add=None) -> (Tensor, Tensor)",
    _conv_backward,
    _conv_backward_fake,
)


def post_rows(b: int, t: int, c: int, s: int, device) -> int:
    """Rows of the post-norm sums of `conv_backward_post` for an adjoint output (b, t, s, c)."""
    return wg_blocks(b, t, c, s, device, True)


def _conv_backward_post(g, w, y, alpha, beta, codes, l, m, shift, add, pm, pc, pq, pscal):
    """`conv_backward` that also forms the post-norm sums (P, 3, C) of the previous block
    (`post_norm.sums`) of its output dx, from that block's m (pm), skip codes (pc), qvec (pq),
    and skip grid pscal (0-d fp32). Returns (dx, g_w, sums).
    """
    adj = tables(l, m, shift)[1]
    dx = codes.new_empty(codes.shape, dtype=torch.float32)
    b, t, s, c = codes.shape
    part = codes.new_empty(
        (wg_blocks(b, t, c, s, codes.device, True), 12, 2, c), dtype=torch.float32
    )
    ppart = codes.new_empty((post_rows(b, t, c, s, codes.device), 3, c), dtype=torch.float32)
    conv(g, w, dx, adj, l, m, -shift, -1, y=y, alpha=alpha, beta=beta, add=add, wx=codes, part=part,
         post=(pm, pc, pq, pscal, ppart))  # fmt: skip
    return dx, part.sum(-4), ppart


def _conv_backward_post_fake(g, w, y, alpha, beta, codes, l, m, shift, add, pm, pc, pq, pscal):
    b, t, s, c = codes.shape
    rows = post_rows(b, t, c, s, codes.device)
    return (codes.new_empty(codes.shape, dtype=torch.float32), w.new_empty(w.shape),
            codes.new_empty((rows, 3, c), dtype=torch.float32))  # fmt: skip


conv_backward_post = runtime.op(
    "tanner_conv_backward_post(Tensor g, Tensor w, Tensor y, Tensor alpha, Tensor beta, Tensor codes, "
    "int l, int m, int shift, Tensor add, Tensor pm, Tensor pc, Tensor pq, Tensor pscal) "
    "-> (Tensor, Tensor, Tensor)",
    _conv_backward_post,
    _conv_backward_post_fake,
)
