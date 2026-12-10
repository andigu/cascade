// Relay-BP (arXiv 2506.01779) on the GPU: one persistent thread block per shot.
//
// The block decodes each shot globally: one window holds every check and variable of the
// DEM, relabeled by torus translations. The observables of the chosen solution's errors
// give the prediction.
//
// The host compiles this file with NVRTC and defines:
//   NVM  the window's number of variables
//   NCM  the window's number of checks
//   NVF  number of variables of the full DEM
//   NCF  number of checks of the full DEM
//   NT   threads per block
//   SW   32-bit sign words per check (edges per check <= 32 * SW)
//   DCM  largest number of edges of a variable
//   DRM  largest number of edges of a check
//   GG   number of torus translations
//   HALF if defined, post[] is fp16 (for the XYZ problems, which do not fit otherwise)
//   BIG  if defined, the check state lives in global memory (P.aux): cst[] with the
//        argmin in bits 2..9 of z, and the sign bits in sgw[NCM][SW]
//   POSTG if defined (with BIG), post[] also lives in global memory
// Shared memory per block:
//   post[NVM]   posterior log-likelihood ratio M_j of every window variable
//   cst[NCM]    check state, 16 bytes: x, y = the two smallest |v2c| times alpha
//               (min1, min2); z = bit 0 syndrome, bit 1 sign product S_i, bits 2..7
//               argmin position, bits 8..31 v2c sign bits of edges 32..55; w = v2c sign
//               bits of edges 0..31
//   best[NVMW], leg0[NVMW]  hard decisions of the best converged leg and of leg 0
//   syn[NCFW]   full syndrome
// A check-to-variable message is c2v(i, k) = (-1)^(S_i ^ sgn_i[k]) *
// (k == argmin_i ? min2_i : min1_i), so the block never stores per-edge messages.
// The variable-to-check message is v2c(i, j) = post_j - c2v(i, j).
//
// The algorithm matches relay_bp 0.2.2 (RelayDecoder, min-sum,
// stopping criterion NConv):
//   leg 0: memory strength gamma0 for all variables, T0 iterations;
//   legs 1..R: memory strengths from the gamma table, Tr iterations each;
//   every leg starts with v2c = prior and c2v = 0 but keeps the posteriors;
//   alpha = 1 - 2^-t, with t = 1, 2, ... restarting at every leg;
//   a leg converges when the hard decision (post <= 0) reproduces the syndrome;
//   the decoder stops after S converged legs and keeps the converged solution of
//   least weight sum(prior_j * e_j); without any converged leg it returns the
//   hard decision at the end of leg 0.

// The torus translations g (GG of them) map the window to itself. Check o * GG + g
// is the translate by g of check orbit o, and likewise for variables. The edge
// tables describe one member of each orbit; add[g][dg] composes translations.
struct Window {
    int nv, nc, noc;
    const int* det_of;    // [nc] detector id in the full DEM
    const int* cdeg;      // [check orbits] edges of each check
    const int* ctab;      // [check orbits][DRM] (variable orbit << 8) | dg of the k-th edge
    const int* vdeg;      // [variable orbits] edges of each variable
    const int* vtab;      // [variable orbits][DCM] (check orbit << 16) | (dg << 8) | k
    const int* gvar;      // [nv] variable id in the full DEM
    const float* prior;   // [nv] log((1 - p) / p)
    const float* gam;     // [R + 1][nv] memory strengths of legs 1..R (row 0 unused)
};

struct Params {
    const Window* window;
    // Full DEM.
    const int* f_col_ptr;    // [NVF + 1]
    const int* f_col_row;    // [EF]
    const float* prob;       // [NVF] error probability, for sampling
    const unsigned* obs;     // [NVF] observable mask of each variable
    float gamma0;
    int t0, tr, legs, stop_nconv;
    // Shot source: sampled in the kernel if syndromes == nullptr.
    const unsigned* syndromes;   // [shots][NCFW] bit-packed detectors
    const unsigned* true_obs;    // [shots]
    unsigned long long seed;
    int shots;
    int* next_shot;              // work counter
    // Outputs.
    unsigned* pred_obs;          // [shots] or nullptr
    int* iterations;             // [shots] or nullptr
    unsigned long long* counts;  // [0] failures, [1] shots, [2] iterations, [3] shots without a converged leg
    unsigned long long* aux;     // [blocks][AUX_WORDS] global scratch if BIG
    const unsigned char* addtab; // [GG][GG] index of translation g + dg
};

#define NCFW ((NCF + 31) / 32)
#define NVMW ((NVM + 31) / 32)
#ifdef POSTG
#define AUX_WORDS (2 * NCM + (NCM * SW + 1) / 2 + (NVM + 1) / 2)
#else
#define AUX_WORDS (2 * NCM + (NCM * SW + 1) / 2)
#endif

#include <cuda_fp16.h>
#ifdef HALF
typedef __half post_t;
#define LOADP(x) __half2float(x)
#define STOREP(x) __float2half_rn(x)
#else
typedef float post_t;
#define LOADP(x) (x)
#define STOREP(x) (x)
#endif

__device__ __forceinline__ unsigned long long mix64(unsigned long long x) {
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27; x *= 0x94d049bb133111ebULL;
    x ^= x >> 31; return x;
}

__device__ __forceinline__ float uniform01(unsigned long long seed, unsigned long long a, unsigned long long b) {
    unsigned long long h = mix64(seed ^ mix64(a * 0x9e3779b97f4a7c15ULL + b));
    return (float)(h >> 40) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ unsigned bit(const unsigned* a, int i) { return (a[i >> 5] >> (i & 31)) & 1u; }

extern "C" __global__ void __launch_bounds__(NT) relay_kernel(const Params* __restrict__ params) {
    const Params P = *params;
    extern __shared__ unsigned long long smem64[];
#ifdef BIG
    uint4* cst = (uint4*)(P.aux + (size_t)blockIdx.x * AUX_WORDS);  // [NCM]
    unsigned* sgw = (unsigned*)(cst + NCM);                          // [NCM * SW]
    unsigned* best = (unsigned*)smem64;               // [NVMW]
#define ARGMIN(z) (((z) >> 2) & 255)
#else
    uint4* cst = (uint4*)smem64;                      // [NCM] check state, see above
    unsigned* best = (unsigned*)(cst + NCM);          // [NVMW]
#define ARGMIN(z) (((z) >> 2) & 63)
#endif
    unsigned* leg0 = best + NVMW;                     // [NVMW]
    unsigned* syn = leg0 + NVMW;                      // [NCFW]
#ifdef POSTG
    post_t* post = (post_t*)(sgw + NCM * SW + ((NCM * SW) & 1));   // [NVM]
    unsigned char* add = (unsigned char*)(syn + NCFW); // [GG * GG]
#else
    post_t* post = (post_t*)(syn + NCFW);             // [NVM]
    unsigned char* add = (unsigned char*)(post + NVM); // [GG * GG]
#endif
    __shared__ int s_shot;
    __shared__ unsigned s_obs;
    __shared__ float s_weight;

    const int tid = threadIdx.x;
    for (int a = tid; a < GG * GG; a += NT) add[a] = P.addtab[a];
    for (;;) {
        if (tid == 0) s_shot = atomicAdd(P.next_shot, 1);
        __syncthreads();
        const int shot = s_shot;
        if (shot >= P.shots) return;

        // ---- Full syndrome and true observables.
        unsigned true_obs;
        if (P.syndromes) {
            for (int w = tid; w < NCFW; w += NT) syn[w] = P.syndromes[(size_t)shot * NCFW + w];
            true_obs = P.true_obs[shot];
        } else {
            for (int w = tid; w < NCFW; w += NT) syn[w] = 0;
            if (tid == 0) s_obs = 0;
            __syncthreads();
            unsigned my_obs = 0;
            for (int j = tid; j < NVF; j += NT) {
                if (uniform01(P.seed, shot, j) < P.prob[j]) {
                    my_obs ^= P.obs[j];
                    for (int e = P.f_col_ptr[j]; e < P.f_col_ptr[j + 1]; ++e) {
                        const int d = P.f_col_row[e];
                        atomicXor(&syn[d >> 5], 1u << (d & 31));
                    }
                }
            }
            if (my_obs) atomicXor(&s_obs, my_obs);
            __syncthreads();
            true_obs = s_obs;
        }
        __syncthreads();

        unsigned pred_obs = 0;
        int total_iter = 0, unconverged = 0;
        {
            const Window W = *P.window;
            for (int i = tid; i < W.nc; i += NT) cst[i] = make_uint4(0u, 0u, bit(syn, W.det_of[i]), 0u);
            for (int j = tid; j < W.nv; j += NT) post[j] = STOREP(W.prior[j]);
            __syncthreads();

            int num_conv = 0;
            float best_w = 3.4e38f;
            for (int leg = 0; leg <= P.legs; ++leg) {
                const int tmax = leg == 0 ? P.t0 : P.tr;
                const float* gam = W.gam + (size_t)leg * W.nv;
                bool conv = false;
                int t = 1;
                for (; t <= tmax + 1; ++t) {
                    // ---- Check phase. It also tests the previous hard decision.
                    const bool first = (t == 1);
                    const bool update = (t <= tmax);
                    const float alpha = 1.0f - exp2f(-(float)t);
                    int bad = 0;
                    for (int i = tid; i < W.nc; i += NT) {
                        const int oc = i / GG;
                        const unsigned char* addg = add + (i - oc * GG) * GG;
                        const int* ct = W.ctab + oc * DRM;
                        const int deg = W.cdeg[oc];
                        const uint4 st = cst[i];
                        const unsigned inf = st.z;
                        const float m1 = __uint_as_float(st.x), m2 = __uint_as_float(st.y);
#ifdef BIG
                        const unsigned* sg = sgw + (size_t)i * SW;
#else
                        const unsigned sg[2] = {st.w, st.z >> 8};
#endif
                        const int k1 = ARGMIN(inf);
                        const unsigned S = (inf >> 1) & 1u;
                        float n1 = 3.4e38f, n2 = 3.4e38f;
                        int nk = 0;
                        unsigned par = inf & 1u, hd = 0;
                        unsigned s_new[SW];
                        if (first) {
                            #pragma unroll
                            for (int w = 0; w < SW; ++w) {
                                unsigned sn = 0;
                                const int kend = min(32, deg - 32 * w);
                                for (int kk = 0; kk < kend; ++kk) {
                                    const int k = 32 * w + kk;
                                    const int e = ct[k];
                                    const int j = (e >> 8) * GG + addg[e & 255];
                                    hd ^= (LOADP(post[j]) <= 0.0f);
                                    const float v = W.prior[j];
                                    const unsigned neg = v < 0.0f;
                                    par ^= neg;
                                    sn |= neg << kk;
                                    const float a = fabsf(v);
                                    nk = a < n1 ? k : nk;
                                    n2 = fminf(n2, fmaxf(n1, a));
                                    n1 = fminf(n1, a);
                                }
                                s_new[w] = sn;
                            }
                        } else {
                            #pragma unroll
                            for (int w = 0; w < SW; ++w) {
                                unsigned so = sg[w] ^ (S ? 0xffffffffu : 0u), sn = 0;
                                const int kend = min(32, deg - 32 * w);
                                for (int kk = 0; kk < kend; ++kk) {
                                    const int k = 32 * w + kk;
                                    const int e = ct[k];
                                    const int j = (e >> 8) * GG + addg[e & 255];
                                    const float pj = LOADP(post[j]);
                                    hd ^= (pj <= 0.0f);
                                    // c2v of the previous check phase, with its sign bit.
                                    const float c = __uint_as_float(__float_as_uint(k == k1 ? m2 : m1) ^ ((so & 1u) << 31));
                                    so >>= 1;
                                    const float v = pj - c;
                                    const unsigned neg = v < 0.0f;
                                    par ^= neg;
                                    sn |= neg << kk;
                                    const float a = fabsf(v);
                                    nk = a < n1 ? k : nk;
                                    n2 = fminf(n2, fmaxf(n1, a));
                                    n1 = fminf(n1, a);
                                }
                                s_new[w] = sn;
                            }
                        }
                        bad |= (hd != (inf & 1u));
                        if (update) {
#ifdef BIG
                            cst[i] = make_uint4(__float_as_uint(alpha * n1), __float_as_uint(alpha * n2),
                                                (inf & 1u) | (par << 1) | ((unsigned)nk << 2), 0u);
                            unsigned* sgo = sgw + (size_t)i * SW;
                            #pragma unroll
                            for (int w = 0; w < SW; ++w) sgo[w] = s_new[w];
#else
                            const unsigned hi = SW > 1 ? s_new[SW - 1] << 8 : 0u;
                            cst[i] = make_uint4(__float_as_uint(alpha * n1), __float_as_uint(alpha * n2),
                                                (inf & 1u) | (par << 1) | ((unsigned)nk << 2) | hi, s_new[0]);
#endif
                        }
                    }
                    const bool converged = !first && !__syncthreads_or(bad);
                    if (first) __syncthreads();
                    if (converged) { conv = true; break; }
                    if (!update) break;
                    // ---- Variable phase.
                    for (int j = tid; j < W.nv; j += NT) {
                        const int vo = j / GG;
                        const unsigned char* addg = add + (j - vo * GG) * GG;
                        const int cdeg = W.vdeg[vo];
                        int ik[DCM];
                        #pragma unroll
                        for (int d = 0; d < DCM; ++d) ik[d] = d < cdeg ? W.vtab[vo * DCM + d] : 0;
                        const float g = leg == 0 ? P.gamma0 : gam[j];
                        const float pr = W.prior[j];
                        float m = (1.0f - g) * pr + g * LOADP(post[j]);
                        #pragma unroll
                        for (int d = 0; d < DCM; ++d) {
                            if (d < cdeg) {
                                const int i = (ik[d] >> 16) * GG + addg[(ik[d] >> 8) & 255], k = ik[d] & 255;
                                const uint4 st = cst[i];
                                const unsigned c = k == (int)ARGMIN(st.z) ? st.y : st.x;
#ifdef BIG
                                const unsigned word = sgw[(size_t)i * SW + (k >> 5)];
#else
                                const unsigned word = k < 32 ? st.w : st.z >> 8;
#endif
                                const unsigned sb = ((st.z >> 1) ^ (word >> (k & 31))) & 1u;
                                m += __uint_as_float(c ^ (sb << 31));
                            }
                        }
#ifdef HALF
                        // fp16 overflows past 65504 and inf - inf = NaN stops convergence.
                        // Posteriors this large only occur after convergence, so clamping
                        // them leaves the decisions unchanged.
                        m = fminf(fmaxf(m, -30000.0f), 30000.0f);
#endif
                        post[j] = STOREP(m);
                    }
                    __syncthreads();
                }
                total_iter += t - 1;
                // ---- Weight of the hard decision; keep it if it is the best so far.
                if (conv || leg == 0) {
                    if (tid == 0) s_weight = 0.0f;
                    __syncthreads();
                    float w = 0.0f;
                    for (int j = tid; j < W.nv; j += NT)
                        if (LOADP(post[j]) <= 0.0f) w += W.prior[j];
                    for (int off = 16; off > 0; off >>= 1) w += __shfl_xor_sync(0xffffffffu, w, off);
                    if ((tid & 31) == 0) atomicAdd(&s_weight, w);
                    __syncthreads();
                    const float wt = s_weight;
                    const bool keep_best = conv && wt < best_w;
                    // Pack the hard decision; one warp-ballot per 32 variables.
                    for (int base = (tid & ~31); base < W.nv; base += NT) {
                        const int j = base + (tid & 31);
                        const unsigned b = __ballot_sync(0xffffffffu, j < W.nv && LOADP(post[j]) <= 0.0f);
                        if ((tid & 31) == 0) {
                            if (leg == 0) leg0[base >> 5] = b;
                            if (keep_best) best[base >> 5] = b;
                        }
                    }
                    if (conv) {
                        ++num_conv;
                        if (keep_best) best_w = wt;
                    }
                    __syncthreads();
                    if (conv && num_conv >= P.stop_nconv) break;
                }
            }
            if (num_conv == 0) ++unconverged;
            // ---- The observables of the solution's errors.
            const unsigned* sol = num_conv ? best : leg0;
            unsigned my_obs = 0;
            for (int j = tid; j < W.nv; j += NT)
                if (bit(sol, j)) my_obs ^= P.obs[W.gvar[j]];
            for (int off = 16; off > 0; off >>= 1) my_obs ^= __shfl_xor_sync(0xffffffffu, my_obs, off);
            if (tid == 0) s_obs = 0;
            __syncthreads();
            if ((tid & 31) == 0 && my_obs) atomicXor(&s_obs, my_obs);
            __syncthreads();
            pred_obs ^= s_obs;
            __syncthreads();
        }
        if (tid == 0) {
            if (P.pred_obs) P.pred_obs[shot] = pred_obs;
            if (P.iterations) P.iterations[shot] = total_iter;
            atomicAdd(&P.counts[0], (unsigned long long)(pred_obs != true_obs));
            atomicAdd(&P.counts[1], 1ULL);
            atomicAdd(&P.counts[2], (unsigned long long)total_iter);
            atomicAdd(&P.counts[3], (unsigned long long)unconverged);
        }
        __syncthreads();
    }
}
