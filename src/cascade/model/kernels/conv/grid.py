"""CUDA kernels for the two-site 3x3x3 depthwise convolution of the surface grid stencil.

`dwconv` computes the grid convolution of the surface trunk stencil
(`stencil.surface_stencils`) in fp32 for the fused ops of `fused`. It
stages each input frame in shared memory. Each block of 4 NP C
threads owns one batch element, a span of rounds, and a band of two grid rows.
For each round it loads the band and its halo rows once, applies the input
prologue once per element, and then reads the nine spatial taps from shared
memory. The block has 4 NP groups of C threads, and thread i of a group owns
channel i. At C = 32 each group is a warp. Each group owns sites of one type,
so each thread keeps its 27 taps in registers. The adjoint can also compute
the weight gradient of the forward convolution in the same pass: the thread
keeps one sum per tap in registers.
"""

import torch

from cascade.model.kernels import runtime

# X-type stabilizers sit at even checkerboard parity (y + x) % 2 == 0.
SITE_X_PARITY = 0

_SRC = (
    r"""
#define WP (W + 2)
// NP parts of each group's sites, set by the wrapper only when not 1 (the adjoint at C = 48).
#ifndef NP
#define NP 1
#endif
#define NT (4 * NP * C)  // threads per block: 4 NP groups of C
#define BH 2  // grid rows per band
#define LROWS (BH + 2)
#define SPT (BH * (W / 2) / 2 / NP)
#define NVEC ((LROWS * W * C / 4 + NT - 1) / NT)

"""
    + runtime.CONV_HDR
    + r"""__device__ __forceinline__ void st(unsigned short* p, float v) { *p = f2bf(v); }
__device__ __forceinline__ void st(float* p, float v) { *p = v; }

// A compile-time int, the index argument of the loop step of `run`.
template <int N> struct IC { static constexpr int v = N; };


// One frame of a band and its halo rows: raw loads into registers, then fp32
// values (with the prologue x + alpha + beta * y) into shared memory.
template <typename XT, typename YT, bool P>
struct Frame {
    typename V4<XT>::raw rx[NVEC];
    typename V4<YT>::raw ry[NVEC];
    int ylo, nvec, rbase;
    __device__ __forceinline__ Frame(int y0) {
        ylo = y0 > 0 ? y0 - 1 : 0;
        const int yhi = y0 + BH < H ? y0 + BH : H - 1;
        nvec = (yhi - ylo + 1) * W * C / 4;
        rbase = ylo - (y0 - 1);
    }
    __device__ __forceinline__ void load(const XT* __restrict__ xb, const YT* __restrict__ yb, int t) {
#pragma unroll
        for (int n = 0; n < NVEC; n++) {
            const int e = n * NT + threadIdx.x;
            if (e < nvec) {
                const long g = ((long)t * H + ylo) * W * C + 4 * e;
                rx[n] = V4<XT>::load(xb + g);
                if (P) ry[n] = V4<YT>::load(yb + g);
            }
        }
    }
    __device__ __forceinline__ void store(float* sm, float4 alpha, float4 beta) {
#pragma unroll
        for (int n = 0; n < NVEC; n++) {
            const int e = n * NT + threadIdx.x;
            if (e < nvec) {
                float4 v = V4<XT>::cvt(rx[n]);
                if (P) {
                    const float4 yv = V4<YT>::cvt(ry[n]);
                    v.x = fmaf(beta.x, yv.x, v.x + alpha.x);
                    v.y = fmaf(beta.y, yv.y, v.y + alpha.y);
                    v.z = fmaf(beta.z, yv.z, v.z + alpha.z);
                    v.w = fmaf(beta.w, yv.w, v.w + alpha.w);
                }
                const int site = e / (C / 4);
                const int row = rbase + site / W, col = site % W + 1;
                *(float4*)&sm[(row * WP + col) * C + 4 * (e % (C / 4))] = v;
            }
        }
    }
};

// The sites of type s in the band, half hf of them: grid row hf of the band.
// Site i sits at shared-memory offset sb + 2iC and global frame offset gb + 2iC.
// With WG (adjoint only), the loop also sums the weight gradient of the forward
// convolution of the codes xw: wg[k] += v * xw(site, to) for each product
// wr[k] * v that reaches output round `to`. Only rounds this block outputs count.
__device__ __forceinline__ void run(int s, int hf, const IN_T* __restrict__ xb, const Y_T* __restrict__ yb, float4 alpha, float4 beta,
                                    const float* __restrict__ addb, OUT_T* __restrict__ outb, float* sm,
                                    const float (&wr)[27], int T, int t0, int t_end, int y0, int c,
                                    float& ssum, float& ssq, const signed char* __restrict__ xwb, float (&wg)[27]) {
    const int frame = H * W * C;
    const int t_lo = t0 > 0 ? t0 - 1 : 0;
    const int t_hi = t_end < T ? t_end : T - 1;
    const int col = (hf + XPAR + s) & 1;
    const int sb = ((hf + 1) * WP + col + 1) * C + c, gb = ((y0 + hf) * W + col) * C + c;
#define SO(i) (sb + 2 * (i) * C)
#define GO(i) (gb + 2 * (i) * C)
    Frame<IN_T, Y_T, PRO> f(y0);
    f.load(xb, yb, t_lo);
    // The sums of the output rounds ti - 1, ti, ti + 1 in A[r], A[r + 1], A[r + 2] (indices mod 3)
    // at loop step ti with r = (ti - t0 + 1) % 3. The loop runs three steps per pass, so each step
    // names its arrays by constant indices and nothing moves between steps.
    float A[3][SPT];
#pragma unroll
    for (int i = 0; i < SPT; i++) { A[0][i] = 0.f; A[1][i] = 0.f; A[2][i] = 0.f; }
    // The codes at rounds ti - 1, ti, ti + 1 (zero outside [t0, t_end)) in X[r], X[r + 1], X[r + 2],
    // and the raw codes of round ti + 2.
    float X[3][WG ? SPT : 1];
    signed char xr[WG ? SPT : 1];
    if (WG) {
#pragma unroll
        for (int i = 0; i < SPT; i++) {
            const long g = (long)t0 * frame + GO(i);
            X[0][i] = 0.f;
            X[1][i] = 0.f;
            X[2][i] = (float)__ldg(xwb + g);
        }
    }
    auto step = [&](int ti, auto rc) {
        constexpr int R0 = decltype(rc)::v, R1 = (R0 + 1) % 3, R2 = (R0 + 2) % 3;
        if (WG) {
            const bool ok = ti + 2 < t_end;
#pragma unroll
            for (int i = 0; i < SPT; i++) {
                const long g = (long)(ti + 2) * frame + GO(i);
                xr[i] = ok ? __ldg(xwb + g) : (signed char)0;
            }
        }
        // The values of add at output round ti - 1, loaded before the round's compute hides their latency.
        float av[EPI ? SPT : 1];
        if (EPI && ti - 1 >= t0) {
#pragma unroll
            for (int i = 0; i < SPT; i++) av[i] = __ldg(addb + (long)(ti - 1) * frame + GO(i));
        }
        if (ti >= t_lo && ti <= t_hi) {
            __syncthreads();
            f.store(sm, alpha, beta);
            __syncthreads();
            if (ti < t_hi) f.load(xb, yb, ti + 1);
#pragma unroll
            for (int ky = 0; ky < 3; ky++) {
#pragma unroll
                for (int kx = 0; kx < 3; kx++) {
                    const int d = (SGN * (ky - 1) * WP + SGN * (kx - 1)) * C;
#pragma unroll
                    for (int i = 0; i < SPT; i++) {
                        const float v = sm[SO(i) + d];
#pragma unroll
                        for (int kt = 0; kt < 3; kt++) {
                            const int k = (kt * 3 + ky) * 3 + kx;
                            const float wv = wr[k];
                            const int to = SGN * (kt - 1);
                            if (to == 1) A[R0][i] = fmaf(wv, v, A[R0][i]);
                            else if (to == 0) A[R1][i] = fmaf(wv, v, A[R1][i]);
                            else A[R2][i] = fmaf(wv, v, A[R2][i]);
                            if (WG) {
                                if (to == 1) wg[k] = fmaf(v, X[R0][i], wg[k]);
                                else if (to == 0) wg[k] = fmaf(v, X[R1][i], wg[k]);
                                else wg[k] = fmaf(v, X[R2][i], wg[k]);
                            }
                        }
                    }
                }
            }
        }
        const int to = ti - 1;
        if (to >= t0) {
#pragma unroll
            for (int i = 0; i < SPT; i++) {
                const long g = (long)to * frame + GO(i);
                float o = A[R0][i];
                if (EPI) o += av[i];
                st(outb + g, o);
                if (STATS) {
                    const float q = rnd(outb, o);
                    ssum += q;
                    ssq += q * q;
                }
            }
        }
#pragma unroll
        for (int i = 0; i < SPT; i++) A[R0][i] = 0.f;
        if (WG) {
#pragma unroll
            for (int i = 0; i < SPT; i++) X[R0][i] = (float)xr[i];
        }
    };
#if WG || C % 32
    // One copy of the loop per block (see dwconv): three steps per pass.
    for (int ti = t0 - 1; ti <= t_end; ti += 3) {
        step(ti, IC<0>());
        if (ti + 1 <= t_end) step(ti + 1, IC<1>());
        if (ti + 2 <= t_end) step(ti + 2, IC<2>());
    }
#else
    // Four copies of the loop per block: each pass runs one step and moves the arrays down by one.
    for (int ti = t0 - 1; ti <= t_end; ti++) {
        step(ti, IC<0>());
#pragma unroll
        for (int i = 0; i < SPT; i++) {
            const float a = A[0][i];
            A[0][i] = A[1][i];
            A[1][i] = A[2][i];
            A[2][i] = a;
        }
        if (WG) {
#pragma unroll
            for (int i = 0; i < SPT; i++) {
                const float x = X[0][i];
                X[0][i] = X[1][i];
                X[1][i] = X[2][i];
                X[2][i] = x;
            }
        }
    }
#endif
}

extern "C" __global__ void __launch_bounds__(NT) dwconv(
        const IN_T* __restrict__ x, const float* __restrict__ w, OUT_T* __restrict__ out,
        const Y_T* __restrict__ y, const float* __restrict__ alpha_p, const float* __restrict__ beta_p,
        const float* __restrict__ add, float* __restrict__ stats, const signed char* __restrict__ xw,
        float* __restrict__ part, int T, int TCH) {
    __shared__ __align__(16) float sm[LROWS * WP * C];
    // RED4: one row of sums per group (NP > 1 below C = 64). Otherwise the groups of a site type add
    // their sums into red[type] one after another.
#define RED4 (NP > 1 && C < 64)
    __shared__ float red[WG ? (RED4 ? 4 : 2) : 1][WG ? 27 : 1][C];
    // warp: the group of C threads (a warp at C = 32); c: the thread's channel.
    const int c = threadIdx.x % C, warp = threadIdx.x / C;
#if NP > 1
    // Group warp owns part warp / 4 of the sites of group warp % 4: cs shifts its sites.
    const int s = (warp >> 1) & 1, cs = c + 2 * SPT * C * (warp >> 2);
#else
    const int s = warp >> 1, cs = c;
#endif
    const int nch = (T + TCH - 1) / TCH;
    // blockIdx.x is the band, so the bands of one shot run together and share their halo rows in L2.
    const long b = blockIdx.y / nch;
    const int t0 = (blockIdx.y % nch) * TCH;
    const int t_end = min(t0 + TCH, T);
    const int y0 = blockIdx.x * BH;
    for (int i = threadIdx.x; i < LROWS * WP * C; i += NT) sm[i] = 0.f;
    float wr[27];
#pragma unroll
    for (int k = 0; k < 27; k++) {
        const int ky = (k / 3) % 3, kx = k % 3;
        const int row = (SGN < 0 && ((ky + kx) & 1)) ? 1 - s : s;
        wr[k] = w[(row * 27 + k) * C + c];
    }
    float4 alpha = make_float4(0.f, 0.f, 0.f, 0.f), beta = alpha;
    if (PRO) {
        const int cg = 4 * (threadIdx.x % (C / 4));
        alpha = *(const float4*)&alpha_p[cg];
        beta = *(const float4*)&beta_p[cg];
    }
    const long base = b * T * (long)(H * W * C);
    float ssum = 0.f, ssq = 0.f;
    float wg[27];
#pragma unroll
    for (int k = 0; k < 27; k++) wg[k] = 0.f;
    const signed char* xwb = WG ? xw + base : xw;
#define RUN(s, hf) run(s, hf, x + base, y + base, alpha, beta, add + base, out + base, sm, wr, T, t0, t_end, y0, cs, ssum, ssq, xwb, wg)
    // The adjoint, and a width whose warps hold threads of two groups (C % 32 != 0), run one copy
    // of the loop for all four groups; the forward elsewhere runs a copy per group.
    if (WG || C % 32) {
        RUN(s, warp & 1);
    } else {
        switch (warp) {
            case 0: RUN(0, 0); break;
            case 1: RUN(0, 1); break;
            case 2: RUN(1, 0); break;
            default: RUN(1, 1); break;
        }
    }
    if (WG) {
        // Tap k of a site of type s belongs to kernel row s for even (ky + kx), else to row 1 - s.
        // part[block, r, k, c] adds the two groups whose taps belong to row r.
#if RED4
        // The parts of a group add their sums one after another.
        for (int p = 0; p < NP; p++) {
            if (warp >> 2 == p) {
#pragma unroll
                for (int k = 0; k < 27; k++) red[warp & 3][k][c] = (p ? red[warp & 3][k][c] : 0.f) + wg[k];
            }
            __syncthreads();
        }
#else
        // Part by part, group 2s + 1 adds its sums, then group 2s: at NP = 1,
        // red[s] = wg(2s) + wg(2s + 1).
        for (int p = 0; p < NP; p++) {
            for (int o = 1; o >= 0; o--) {
                if (warp >> 2 == p && (warp & 1) == o) {
#pragma unroll
                    for (int k = 0; k < 27; k++) red[s][k][c] = wg[k] + (p || !o ? red[s][k][c] : 0.f);
                }
                __syncthreads();
            }
        }
#endif
        float* pb = part + (long)(blockIdx.y * gridDim.x + blockIdx.x) * 2 * 27 * C;
        for (int i = threadIdx.x; i < 2 * 27 * C; i += NT) {
            const int r = i / (27 * C), k = (i / C) % 27, cc = i % C;
            const int ky = (k / 3) % 3, kx = k % 3;
            const int st = ((ky + kx) & 1) ? 1 - r : r;
#if RED4
            pb[i] = red[2 * st][k][cc] + red[2 * st + 1][k][cc];
#else
            pb[i] = red[st][k][cc];
#endif
        }
    }
    if (STATS) {
        const long p = ((long)(blockIdx.y * gridDim.x + blockIdx.x) * 4 + warp) * 2 * C;
        stats[p + c] = ssum;
        stats[p + C + c] = ssq;
    }
}
"""
)

# The channel counts C that the kernel handles.
WIDTHS = (16, 32, 48, 64)
# Parts per group (NP) of the adjoint with the weight gradient, where not 1: each of the 4 NP
# groups owns 1 / NP of a row's sites of one type.
ADJOINT_PARTS = {48: 2}
# The most rounds per block of the convolution with statistics and of the adjoint.
FWD_ROUNDS, ADJOINT_ROUNDS = 34, 46


def conv(
    x,
    w,
    out,
    y=None,
    alpha=None,
    beta=None,
    add=None,
    stats=None,
    transpose=False,
    rounds=FWD_ROUNDS,
    codes=None,
    part=None,
):
    """Launch the kernel. The tensors are channel-last (B, T, H, W, C) and contiguous.

    out = conv(x) or its adjoint (transpose). With y, the input is
    x + alpha + beta * y. With add, out adds it. With stats (shape
    (grid blocks * 4, 2, C)), each group of C threads writes the sum and the sum of squares
    of its stored outputs per channel. Each block owns two grid rows and at
    most `rounds` rounds.
    With codes and part (adjoint only; part of shape (grid blocks, 2, 27, C)),
    each block also writes its partial weight gradient of the forward
    convolution of the codes: the sums over its outputs of
    (x + alpha + beta * y)(t) * codes(t + dt) per tap. Their sum is the weight gradient.
    """
    _, t, h, wd, c = x.shape
    assert c in WIDTHS and h % 2 == 0 and wd % 2 == 0
    pro = y is not None
    wg = part is not None
    assert not wg or (transpose and codes is not None)
    defines = {
        "IN_T": runtime.CTYPE[x.dtype],
        "Y_T": runtime.CTYPE[y.dtype if pro else torch.float32],
        "OUT_T": runtime.CTYPE[out.dtype],
        "SGN": -1 if transpose else 1,
        "PRO": int(pro),
        "EPI": int(add is not None),
        "STATS": int(stats is not None),
        "WG": int(wg),
        "H": h,
        "W": wd,
        "C": c,
        "XPAR": SITE_X_PARITY,
    }
    parts = ADJOINT_PARTS.get(c, 1) if wg and wd % 4 == 0 else 1
    if parts > 1:
        defines["NP"] = parts
    fn = runtime.function(x.device, "dwconv", defines, _SRC)
    dummy = w
    ptrs = [
        x,
        w,
        out,
        y if pro else dummy,
        alpha if pro else dummy,
        beta if pro else dummy,
        add if add is not None else dummy,
        stats if stats is not None else dummy,
        codes if wg else dummy,
        part if wg else dummy,
    ]
    grid = _conv_grid(x.shape, rounds)
    runtime.launch(fn, grid, ptrs, [t, _chunk(t, rounds)], x.device, threads=4 * parts * c)


def _chunk(t, rounds):
    """Rounds per block: t split evenly into blocks of at most `rounds` rounds."""
    return -(-t // -(-t // rounds))


def _conv_grid(shape, rounds):
    return shape[2] // 2, shape[0] * -(-shape[1] // _chunk(shape[1], rounds))


def _stats_rows(shape, rounds) -> int:
    grid = _conv_grid(shape, rounds)
    return grid[0] * grid[1] * 4


def _conv_stats(codes, w):
    """(dw, stats): the convolution of the codes, and per-group (sum, sum of squares) of dw per channel."""
    dw = torch.empty(codes.shape, device=codes.device, dtype=torch.bfloat16)
    stats = torch.empty(
        (_stats_rows(codes.shape, FWD_ROUNDS), 2, codes.shape[-1]),
        device=codes.device,
        dtype=torch.float32,
    )
    conv(codes, w, dw, stats=stats, rounds=FWD_ROUNDS)
    return dw, stats


def _conv_stats_fake(codes, w):
    dw = codes.new_empty(codes.shape, dtype=torch.bfloat16)
    return dw, codes.new_empty(
        (_stats_rows(codes.shape, FWD_ROUNDS), 2, codes.shape[-1]), dtype=torch.float32
    )


conv_stats = runtime.op(
    "grid_conv_stats(Tensor codes, Tensor w) -> (Tensor, Tensor)",
    _conv_stats,
    _conv_stats_fake,
)


def _part_rows(shape) -> int:
    grid = _conv_grid(shape, ADJOINT_ROUNDS)
    return grid[0] * grid[1]


def _conv_backward(g, w, y, alpha, beta, add, codes):
    """(dx, part): dx = add + the adjoint convolution of g + alpha + beta * y; part holds
    partial weight gradients (see `conv`) for the convolution of the codes.

    One kernel computes both: the adjoint reads each value of g + alpha + beta * y
    that the weight gradient needs.
    """
    out = torch.empty(add.shape, device=add.device, dtype=torch.float32)
    part = torch.empty(
        (_part_rows(codes.shape), 2, 27, codes.shape[-1]), device=add.device, dtype=torch.float32
    )
    conv(
        g,
        w,
        out,
        y=y,
        alpha=alpha,
        beta=beta,
        add=add,
        transpose=True,
        rounds=ADJOINT_ROUNDS,
        codes=codes,
        part=part,
    )
    return out, part


def _conv_backward_fake(g, w, y, alpha, beta, add, codes):
    return (
        add.new_empty(add.shape, dtype=torch.float32),
        codes.new_empty((_part_rows(codes.shape), 2, 27, codes.shape[-1]), dtype=torch.float32),
    )


conv_backward = runtime.op(
    "grid_conv_backward(Tensor g, Tensor w, Tensor y, Tensor alpha, Tensor beta, "
    "Tensor add, Tensor codes) -> (Tensor, Tensor)",
    _conv_backward,
    _conv_backward_fake,
)
