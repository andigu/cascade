"""CUDA kernel of one integer BB step, equal to `integer.QuantizedStep` bit for bit.

`half_step` runs the whole half-step in one launch: the Tanner depthwise, its
requant, the Monarch expand, its requant, the Monarch contract, and its
requant or, on the data-to-check half-step, the post-norm residual stage.
The expand requant is that of `integer.expand_requant` (a negative code
shifts right by 3, then the clamp to [-128, 127]). A
block of 8 warps owns 128 output rows; a row is one (shot, frame, site). Each
row reads its 12 inputs straight from global memory (L1 and L2 hold the
frames of a shot). The depthwise sums in int32 and requants in int64. Each
Monarch map runs as one dense INT8 matrix on the tensor cores (mma.m16n8k32,
exact int32 sums). The power-of-two requants are rounding shifts on the mma
accumulators in registers. The post-norm stage also runs on the contract accumulators in
registers; it reads the skip codes from global memory (or the embedding table). The block stages
its output tile in shared memory, then writes whole words.

With few Monarch blocks, an entry of the dense Monarch matrix sums several
products and can leave INT8. That matrix then runs as 128 D_hi + D_lo (`_split`, SPLIT_E and
SPLIT_C).
"""

import torch

from cascade.model.kernels import runtime
from cascade.model.kernels.integer.surface import INT8_MAX, _shift_form, _start_state
from cascade.model.kernels.runtime import num_sms, smem_limit

_HEAD = r"""
// C channels, E expand channels (a multiple of 32). Row strides in shared memory are padded
// by 4 bytes, so the 8 rows of an mma fragment fall into distinct banks.
#ifndef MINB
#define MINB 4
#endif
#ifndef MT
#define MT 1
#endif
#ifndef NW
#define NW 8
#endif
#define NT (32 * NW)
// A block of NW warps owns ROWS rows; warp w owns the 16-row tiles w, w + NW, ...
#define ROWS (16 * NW * MT)
#ifndef EMBED
#define EMBED 0
#endif
#ifndef EMBED_SKIP
#define EMBED_SKIP 0
#endif
// SPLIT_E, SPLIT_C: the expand (contract) matrix D has entries beyond INT8, so it runs as
// D = 128 D_hi + D_lo with INT8 D_hi and D_lo: the accumulator sums A D_hi, shifts left by 7,
// then sums A D_lo. Every partial sum is exact in int32.
#ifndef SPLIT_E
#define SPLIT_E 0
#endif
#ifndef SPLIT_C
#define SPLIT_C 0
#endif
#define ZS (C + 4)
#define XS (C + 4)
#define ES (E + 4)
#define KC (C / 32)
#define KE (E / 32)

__device__ __forceinline__ void mma(int (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// Post-norm residual stage of one channel: q = {M_skip, M_main, j_skip | j_main << 8 | k << 16}.
// |x * M_skip| < 2**23; the 64-bit sum is exact, and the shift by k rounds it half up.
__device__ __forceinline__ unsigned post(int x, int acc, int4 q, long long off) {
    const long long p = ((long long)(x * q.x) << (q.z & 0xff)) + ((long long)acc * q.y << ((q.z >> 8) & 0xff)) + off;
    return (unsigned)max(min(p >> (q.z >> 16), 127ll), -128ll) & 0xff;
}

"""

_SRC = (
    _HEAD
    + runtime.INT_OPS
    + r"""extern "C" __global__ void __launch_bounds__(NT, MINB) half_step(
    const signed char* __restrict__ x,     // (B, T_in, S_in, C), or codes (B, T_in, S_in) with EMBED
    const signed char* __restrict__ skip,  // (B, T_out, S_out, C), or codes with EMBED_SKIP; unused without RES
    const unsigned* __restrict__ emb,      // embedding (3, C) int8
    signed char* __restrict__ out,         // (B, T_out, S_out, C)
    const int* __restrict__ nbr,           // (S_out, 6)
    const unsigned* __restrict__ dw,       // depthwise B fragments (C/8, 3, 2 types, 32, 2)
    const int* __restrict__ dw_rq,         // (C,), each at most 2**28
    const unsigned* __restrict__ we,       // expand B fragments (KC, E/8, 32, 2)
    const int* __restrict__ e_off, const int* __restrict__ e_sh,  // (E,)
    const unsigned* __restrict__ wc,       // contract B fragments (KE, C/8, 32, 2)
    const int* __restrict__ c_off, const int* __restrict__ c_sh,  // (C,); unused with RES
    const int4* __restrict__ res,          // (C,) post-norm constants, see post(); RES only
    const long long* __restrict__ res_off, // (C,) post-norm offsets; RES only
    const unsigned* __restrict__ we_hi,    // expand D_hi B fragments as we; SPLIT_E only
    const unsigned* __restrict__ wc_hi,    // contract D_hi B fragments as wc; SPLIT_C only
    int R)
{
    constexpr int T_in = T_IN, T_out = T_OUT, S_in = S_IN, S_out = S_OUT, pad = PAD, residual = RES;
    extern __shared__ __align__(16) unsigned char smem[];
    int4* s_res = (int4*)smem;                               // C, RES only
    long long* s_roff = (long long*)(s_res + C);             // C, RES only
    unsigned* s_dw = (unsigned*)(smem + (residual ? 24 * C : 0)); // 48 C
    int* s_rq = (int*)(s_dw + 48 * C);                       // C
    unsigned* s_we = (unsigned*)(s_rq + C);                  // KC * E/8 * 64
    unsigned* s_wc = s_we + KC * (E / 8) * 64;               // KE * C/8 * 64
    unsigned* s_weh = s_wc + KE * (C / 8) * 64;              // KC * E/8 * 64, SPLIT_E only
    unsigned* s_wch = s_weh + SPLIT_E * KC * (E / 8) * 64;   // KE * C/8 * 64, SPLIT_C only
    int* s_eoff = (int*)(s_wch + SPLIT_C * KE * (C / 8) * 64); // E
    int* s_esh = s_eoff + E;
    int* s_coff = s_esh + E;                                 // C
    int* s_csh = s_coff + C;
    int* s_nbr = s_csh + C;                                  // 6 S_out
    unsigned char* s_z = (unsigned char*)(s_nbr + 6 * S_out); // ROWS x ZS
    unsigned* s_emb = (unsigned*)(s_z + ROWS * ZS);            // 3 C / 4
    unsigned char* s_x = (unsigned char*)(s_emb + 3 * C / 4); // NSLOT x S_in x XS
    // The expand output reuses the staged frames once the depthwise is done.
    unsigned char* s_e = s_x;                                 // ROWS x ES

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    for (int i = tid; i < 48 * C; i += NT) s_dw[i] = dw[i];
    for (int i = tid; i < C; i += NT) {
        s_rq[i] = dw_rq[i];
        if (residual) { s_res[i] = res[i]; s_roff[i] = res_off[i]; }
        else { s_coff[i] = c_off[i]; s_csh[i] = c_sh[i]; }
    }
    for (int i = tid; i < E; i += NT) { s_eoff[i] = e_off[i]; s_esh[i] = e_sh[i]; }
    for (int i = tid; i < KC * (E / 8) * 64; i += NT) s_we[i] = we[i];
    for (int i = tid; i < KE * (C / 8) * 64; i += NT) s_wc[i] = wc[i];
    if (SPLIT_E) for (int i = tid; i < KC * (E / 8) * 64; i += NT) s_weh[i] = we_hi[i];
    if (SPLIT_C) for (int i = tid; i < KE * (C / 8) * 64; i += NT) s_wch[i] = wc_hi[i];
    for (int i = tid; i < 6 * S_out; i += NT) s_nbr[i] = nbr[i];
    for (int i = tid; i < 3 * C / 4; i += NT) s_emb[i] = emb[i];
    __syncthreads();

    // Persistent blocks: the constants load once, then the block loops over row tiles.
    for (int row0 = blockIdx.x * ROWS; row0 < R; row0 += gridDim.x * ROWS) {
    const int half = S_out / 2;
    const int gid = lane >> 2, tig = lane & 3;
    // Depthwise on the tensor cores. For a group of 8 channels, the A matrix holds the
    // 12 gathered inputs of each row (k = 8 * tap + channel, tap = 6 * kt + neighbor) and
    // the B matrix holds the kernels of both target types, block-diagonal in the channel.
    // A thread reads the taps of one parity, 2j + tig / 2, for rows gid and gid + 8.
    // Stage the distinct input frames of this block's output frames in shared memory.
    // Output frames f0..f1 span at most two shots; fb is the first frame of the second.
    // Tap kt of output frame f reads slot f - f0 + kt + (f >= fb). Slots 0..n0 hold
    // input frames t(f0) - pad + j of the first shot; later slots hold the second shot.
    const int f0 = row0 / S_out, f1 = min(row0 + ROWS - 1, R - 1) / S_out;
    const int fb = (f0 / T_out + 1) * T_out, n0 = min(f1 + 1, fb) - f0;
    const int nslot = f1 - f0 + 2 + (f1 >= fb);
    for (int i = tid; i < nslot * S_in * (C / 4); i += NT) {
        const int slot = i / (S_in * (C / 4)), rem = i % (S_in * (C / 4));
        const int site = rem / (C / 4), w4 = rem % (C / 4);
        const int second = slot > n0;
        const int b = f0 / T_out + second;
        const int tin = second ? slot - n0 - 1 - pad : f0 % T_out + slot - pad;
        unsigned v = 0u;
        if (tin >= 0 && tin < T_in) {
            const size_t in_row = ((size_t)b * T_in + tin) * S_in + site;
            v = EMBED ? s_emb[x[in_row] * (C / 4) + w4] : __ldg((const unsigned*)(x + in_row * C) + w4);
        }
        *(unsigned*)(s_x + (slot * S_in + site) * XS + 4 * w4) = v;
    }
    __syncthreads();
    for (int mt = 0; mt < MT; mt++) {
    const int wr = (warp + NW * mt) * 16;
    const unsigned char* src[2][6];
    int type[2];
    #pragma unroll
    for (int h = 0; h < 2; h++) {
        const int r = min(row0 + wr + gid + 8 * h, R - 1);
        const int s = r % S_out, f = r / S_out;
        type[h] = s / half;
        #pragma unroll
        for (int j = 0; j < 6; j++) {
            const int tap = 2 * j + (tig >> 1), kt = tap / 6, k = tap % 6;
            src[h][j] = s_x + ((f - f0 + kt + (f >= fb)) * S_in + s_nbr[s * 6 + k]) * XS + (tig & 1) * 4;
        }
    }
    #pragma unroll 2
    for (int g = 0; g < C / 8; g++) {
        int d0[4] = {0, 0, 0, 0}, d1[4] = {0, 0, 0, 0};
        #pragma unroll
        for (int ks = 0; ks < 3; ks++) {
            unsigned a[4];
            a[0] = *(const unsigned*)(src[0][2 * ks] + 8 * g);
            a[1] = *(const unsigned*)(src[1][2 * ks] + 8 * g);
            a[2] = *(const unsigned*)(src[0][2 * ks + 1] + 8 * g);
            a[3] = *(const unsigned*)(src[1][2 * ks + 1] + 8 * g);
            const unsigned* bf = s_dw + ((g * 3 + ks) * 2 * 32 + lane) * 2;
            mma(d0, a, bf[0], bf[1]);
            mma(d1, a, bf[64], bf[65]);
        }
        const int c = 8 * g + 2 * tig;
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            const int v0 = type[h] ? d1[2 * h] : d0[2 * h];
            const int v1 = type[h] ? d1[2 * h + 1] : d0[2 * h + 1];
            // |v| < 2**19 and rq <= 2**28: the product fits 47 bits and the shifted result 19.
            const int z0 = clamp8((int)(((long long)v0 * s_rq[c] + (1ll << (WIDE_SHIFT - 1))) >> WIDE_SHIFT));
            const int z1 = clamp8((int)(((long long)v1 * s_rq[c + 1] + (1ll << (WIDE_SHIFT - 1))) >> WIDE_SHIFT));
            *(unsigned short*)(s_z + (wr + gid + 8 * h) * ZS + c) = (unsigned short)((z0 & 0xff) | ((z1 & 0xff) << 8));
        }
    }
    }
    __syncthreads();

    for (int mt = 0; mt < MT; mt++) {
    const int wr = (warp + NW * mt) * 16;
    // Expand: A fragments of z, then one n-tile of 8 columns at a time.
    unsigned za[KC][4];
    #pragma unroll
    for (int kb = 0; kb < KC; kb++) {
        const unsigned char* base = s_z + (wr + gid) * ZS + kb * 32 + tig * 4;
        za[kb][0] = *(const unsigned*)base;
        za[kb][1] = *(const unsigned*)(base + 8 * ZS);
        za[kb][2] = *(const unsigned*)(base + 16);
        za[kb][3] = *(const unsigned*)(base + 8 * ZS + 16);
    }
    #pragma unroll 4
    for (int nt = 0; nt < E / 8; nt++) {
        int d[4] = {0, 0, 0, 0};
        if (SPLIT_E) {
            #pragma unroll
            for (int kb = 0; kb < KC; kb++) {
                const unsigned* bf = s_weh + ((kb * (E / 8) + nt) * 32 + lane) * 2;
                mma(d, za[kb], bf[0], bf[1]);
            }
            #pragma unroll
            for (int i = 0; i < 4; i++) d[i] <<= 7;
        }
        #pragma unroll
        for (int kb = 0; kb < KC; kb++) {
            const unsigned* bf = s_we + ((kb * (E / 8) + nt) * 32 + lane) * 2;
            mma(d, za[kb], bf[0], bf[1]);
        }
        const int n = nt * 8 + tig * 2;
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            // The requant, then the leaky activation, then the clamp.
            const int v0 = clamp8(leaky((d[2 * h] + s_eoff[n]) >> s_esh[n]));
            const int v1 = clamp8(leaky((d[2 * h + 1] + s_eoff[n + 1]) >> s_esh[n + 1]));
            *(unsigned short*)(s_e + (wr + gid + 8 * h) * ES + n) = (unsigned short)((v0 & 0xff) | ((v1 & 0xff) << 8));
        }
    }
    __syncwarp();
    unsigned ea[KE][4];
    #pragma unroll
    for (int kb = 0; kb < KE; kb++) {
        const unsigned char* base = s_e + (wr + gid) * ES + kb * 32 + tig * 4;
        ea[kb][0] = *(const unsigned*)base;
        ea[kb][1] = *(const unsigned*)(base + 8 * ES);
        ea[kb][2] = *(const unsigned*)(base + 16);
        ea[kb][3] = *(const unsigned*)(base + 8 * ES + 16);
    }
    // The skip rows of this thread's two rows (the embedding row of the code with EMBED_SKIP).
    const signed char* skp[2];
    #pragma unroll
    for (int h = 0; h < 2; h++) {
        const int r = min(row0 + wr + gid + 8 * h, R - 1);
        skp[h] = !residual ? nullptr : EMBED_SKIP ? (const signed char*)s_emb + skip[r] * C : skip + (size_t)r * C;
    }
    // Contract; its requant or the post-norm stage replaces z in shared memory (this warp's rows only).
    #pragma unroll 4
    for (int nt = 0; nt < C / 8; nt++) {
        int d[4] = {0, 0, 0, 0};
        if (SPLIT_C) {
            #pragma unroll
            for (int kb = 0; kb < KE; kb++) {
                const unsigned* bf = s_wch + ((kb * (C / 8) + nt) * 32 + lane) * 2;
                mma(d, ea[kb], bf[0], bf[1]);
            }
            #pragma unroll
            for (int i = 0; i < 4; i++) d[i] <<= 7;
        }
        #pragma unroll
        for (int kb = 0; kb < KE; kb++) {
            const unsigned* bf = s_wc + ((kb * (C / 8) + nt) * 32 + lane) * 2;
            mma(d, ea[kb], bf[0], bf[1]);
        }
        const int n = nt * 8 + tig * 2;
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            unsigned v;
            if (residual) {
                const unsigned short sw = EMBED_SKIP ? *(const unsigned short*)(skp[h] + n) : __ldg((const unsigned short*)(skp[h] + n));
                v = post((signed char)(sw & 0xff), d[2 * h], s_res[n], s_roff[n])
                    | post((signed char)(sw >> 8), d[2 * h + 1], s_res[n + 1], s_roff[n + 1]) << 8;
            } else {
                const int v0 = clamp8((d[2 * h] + s_coff[n]) >> s_csh[n]);
                const int v1 = clamp8((d[2 * h + 1] + s_coff[n + 1]) >> s_csh[n + 1]);
                v = (v0 & 0xff) | ((v1 & 0xff) << 8);
            }
            *(unsigned short*)(s_z + (wr + gid + 8 * h) * ZS + n) = (unsigned short)v;
        }
    }
    }
    __syncthreads();

    // Store, one word of 4 channels per item.
    for (int item = tid; item < ROWS * (C / 4); item += NT) {
        const int rl = item / (C / 4), g = item % (C / 4);
        const int r = row0 + rl;
        if (r >= R) continue;
        *(unsigned*)(out + (size_t)r * C + 4 * g) = *(const unsigned*)(s_z + rl * ZS + 4 * g);
    }
    __syncthreads();
    }
}
"""
)


def b_fragments(w: torch.Tensor) -> torch.Tensor:
    """B fragments of mma.m16n8k32 for the (K, N) INT8 matrix w, shape (K/32, N/8, 32, 2) int32.

    Lane (g, q) = (lane / 4, lane % 4) holds column 8 * nt + g, rows 32 * kb + 4q + j (b0)
    and 32 * kb + 16 + 4q + j (b1), j = 0..3 in byte j.
    """
    k, n = w.shape
    wb = w.view(k // 32, 2, 4, 4, n // 8, 8).to(torch.int64) & 0xFF  # (kb, half, q, j, nt, g)
    word = sum(wb[:, :, :, j] << (8 * j) for j in range(4))  # (kb, half, q, nt, g)
    frag = word.permute(0, 3, 4, 2, 1).reshape(k // 32, n // 8, 32, 2)  # lane = 4g + q
    return frag.to(torch.int32).view(torch.int32).contiguous()


def depthwise_fragments(dw_w: torch.Tensor) -> torch.Tensor:
    """B fragments of the depthwise for each group of 8 channels, shape (C/8, 3, 2, 32, 2).

    dw_w is (C, type, kt, k). Group g has the (96, 16) matrix with row 8 * tap + i and
    column 8 * type + j, tap = 6 * kt + k: the weight of channel 8g + i where i = j.
    """
    c = dw_w.shape[0]
    w = dw_w.permute(1, 2, 3, 0).reshape(2, 12, c // 8, 8)  # (type, tap, g, i)
    eye = torch.eye(8, dtype=w.dtype, device=w.device)
    dense = torch.einsum("vtgi,ij->gtivj", w, eye).reshape(c // 8, 96, 16)
    return torch.stack([b_fragments(d) for d in dense]).view(c // 8, 3, 2, 32, 2).contiguous()


def _split(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
    """(D_lo, D_hi) with w = 128 D_hi + D_lo, both INT8; D_hi is None when w fits INT8."""
    if int(w.abs().max()) <= INT8_MAX:
        return w, None
    hi = torch.div(w.long() + 64, 128, rounding_mode="floor")
    assert int(hi.abs().max()) <= INT8_MAX, "a Monarch product does not fit 15 bits"
    return w.long() - 128 * hi, hi


def _monarch_form(m) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """(integer matrix, offset, right shift n) of a Monarch map for `HalfStepKernel`.

    The shift n replaces the multiplier rq (`surface._shift_form`). A map without a requant
    (the residual contract) has no offset and no shift.
    """
    dense = m.dense()
    if not hasattr(m, "rq"):
        return dense, None, None
    offset, n = _shift_form(m.bias, m.rq)
    return dense, offset.int(), n.int()


class HalfStepKernel:
    """Constants of one half-step in the layout of the kernel."""

    def __init__(self, step, monarch):
        (we, oe, ne), (wc, oc, nc) = monarch
        c, e = we.shape
        self.c, self.e, self.pad, self.residual = c, e, int(step.pad), bool(step.residual)
        if self.residual:
            shifts = step.skip_shift | step.main_shift << 8 | step.shift << 16
            assert int(step.skip_shift.max()) < 64 and int(step.main_shift.max()) < 64
            self.res = (
                torch.stack([step.skip_mult, step.mult, shifts, torch.zeros_like(shifts)], 1)
                .int()
                .contiguous()
            )
            self.res_off = step.offset.contiguous()
        self.nbr = step.neighbors.int().contiguous()
        self.dw = depthwise_fragments(step.dw_w)
        assert int(step.dw_rq.max()) <= 1 << 28
        self.dw_rq = step.dw_rq.int().contiguous()
        s_out = len(self.nbr)
        # A matrix beyond INT8 (several Monarch paths per entry) runs as 128 D_hi + D_lo.
        (we, we_hi), (wc, wc_hi) = _split(we), _split(wc)
        self.we, self.wc = b_fragments(we), b_fragments(wc)
        self.we_hi = self.we if we_hi is None else b_fragments(we_hi)
        self.wc_hi = self.wc if wc_hi is None else b_fragments(wc_hi)
        split = {"SPLIT_E": int(we_hi is not None), "SPLIT_C": int(wc_hi is not None)}
        self.e_off, self.e_sh = oe.int().contiguous(), ne.int().contiguous()
        if self.residual:
            self.c_off = self.c_sh = self.dw_rq  # unused
        else:
            self.c_off, self.c_sh = oc.int().contiguous(), nc.int().contiguous()
            self.res = self.res_off = self.dw_rq  # unused
        self.smem = (
            48 * c * 4
            + 2 * c * 4
            + (c // 32) * (e // 8) * 256
            + (e // 32) * (c // 8) * 256
            + 2 * e * 4
            + 2 * c * 4
            + 6 * s_out * 4
            + (24 * c if self.residual else 0)
        )
        self.fns = {}
        # Warps per block and 16-row tiles per warp.
        self.defines = {"NW": 8, "MT": 2, "MINB": 4} if c == 32 else {"NW": 8, "MT": 1, "MINB": 3}
        # The D_hi fragments in shared memory.
        self.smem += (
            split["SPLIT_E"] * (c // 32) * (e // 8) * 256
            + split["SPLIT_C"] * (e // 32) * (c // 8) * 256
        )
        self.defines |= {k: v for k, v in split.items() if v}

    def __call__(self, x, skip, emb=None):
        """x: int8 (B, T_in, S_in, C). Returns int8 (B, T_out, S_out, C).

        With emb (3, C) int8, an input of shape (B, T, S) holds syndrome codes,
        and the kernel reads their embedding.
        """
        embed = emb is not None and x.dim() == 3
        embed_skip = emb is not None and skip is not None and skip.dim() == 3
        if embed:
            (b, t_in, s_in), c = x.shape, emb.shape[1]
        else:
            b, t_in, s_in, c = x.shape
        t_out = t_in + 1 if self.pad else t_in - 1
        s_out = len(self.nbr)
        out = torch.empty((b, t_out, s_out, c), dtype=torch.int8, device=x.device)
        shape = {
            "T_IN": t_in,
            "T_OUT": t_out,
            "S_IN": s_in,
            "S_OUT": s_out,
            "PAD": self.pad,
            "RES": int(self.residual),
            "C": c,
            "E": self.e,
            "EMBED": int(embed),
            "EMBED_SKIP": int(embed_skip),
            **self.defines,
        }
        args = [x, skip if skip is not None else x, emb if emb is not None else self.nbr, out, self.nbr,
                self.dw, self.dw_rq, self.we, self.e_off, self.e_sh, self.wc, self.c_off, self.c_sh,
                self.res, self.res_off, self.we_hi, self.wc_hi]  # fmt: skip
        mt, nw = self.defines["MT"], self.defines["NW"]
        rows = 16 * nw * mt
        assert t_out * s_out >= rows, "a block's rows must span at most two shots"
        nslot = (rows - 1) // s_out + 4
        smem = self.smem + rows * (c + 4) + 3 * c + max(nslot * s_in * (c + 4), rows * (self.e + 4))
        fn = self.fns.get(tuple(shape.items()))
        if fn is None:
            fn = runtime.function(x.device, "half_step", shape, _SRC, smem)
            self.fns[tuple(shape.items())] = fn
        r = b * t_out * s_out
        sms = num_sms(x.device)
        per_sm = occupancy(fn, 32 * nw, smem)
        runtime.launch(
            fn,
            (min((r + rows - 1) // rows, sms * per_sm), 1),
            args,
            [r],
            x.device,
            smem,
            32 * nw,
        )
        return out


def occupancy(fn, threads: int, smem: int) -> int:
    """Blocks of `fn` that one SM holds at once."""
    import ctypes

    n = ctypes.c_int()
    runtime._load()[1].cuOccupancyMaxActiveBlocksPerMultiprocessor(
        ctypes.byref(n), fn, ctypes.c_int(threads), ctypes.c_size_t(smem)
    )
    return max(1, n.value)


def supported(q) -> bool:
    """Return True when the kernels handle this BB decoder.

    C must be at most 96, and C and the expand width must be multiples of 32.
    """
    if q.kind != "bb" or not q.embedding.is_cuda or not runtime.available() or not len(q.steps):
        return False
    c = q.embedding.shape[1]
    e = q.head.expand.bias.shape[0]
    return c <= 96 and c % 32 == 0 and e % 32 == 0


class BBKernels:
    """The integer BB decoder: one kernel per half-step and one for the head, then the fp32 tail
    of the pool sums as one kernel (`TailKernel`, None where it does not apply).
    """

    def __init__(self, q):
        self.steps = [
            HalfStepKernel(s, (_monarch_form(s.expand), _monarch_form(s.contract)))
            for s in [*q.steps, q.head]
        ]
        self.emb = q.embedding.to(torch.int8).contiguous()
        self.tail = TailKernel(q) if TailKernel.supports(q) else None

    def handles(self, frames: int) -> bool:
        """Return True when the kernels run syndrome codes of `frames` frames: every half-step
        has at least one block of rows per shot, so a block spans at most two shots."""
        t = frames
        for k in self.steps:
            t = t + 1 if k.pad else t - 1
            if t * len(k.nbr) < 16 * k.defines["NW"] * k.defines["MT"]:
                return False
        return True

    def head_output(self, x: torch.Tensor) -> torch.Tensor:
        """INT8 head output (B, T-1, S, C) of syndrome codes x (B, T, S) on the trunk sites.

        The first block reads the codes and their embedding in its kernels.
        """
        k, codes = self.steps, x.to(torch.int8).contiguous()
        h = k[1](k[0](codes, None, self.emb), codes, self.emb)
        for i in range(2, len(k) - 1, 2):
            h = k[i + 1](k[i](h, None), h)
        return k[-1](h, None)


_TAIL_SRC = r"""
// C pooled channels, M MLP units (the GRU input), H = 32 or 64 hidden units. A warp runs one
// (shot, logical) chain over all rounds; lane l owns the UH hidden units UH l .. UH l + UH - 1
// and MLP units l, l + 32, ... Every multiply and add rounds to nearest even and flushes
// subnormal results to zero (mul.rn.ftz, add.rn.ftz), as `integer.ftz` after each op. A dot
// product is a chain (`integer.fp32_chain_dot`): the sum starts at the bias and adds the products
// in column order. x0 is the pool sum as fp32 (exact); pre_w holds the pre-GRU weight with the
// dequant scale folded in (`integer.fold_dequant`). Lane 0 runs the readout chain over h.
#define UH (H / 32)
#define G (3 * H)
#define CP (C + 1)
#define MP (M + 1)
#define HP (H + 1)
// The per-warp vector holds the MLP input (C) or output (M).
#define VW (C > M ? C : M)
#ifndef WARPS
#define WARPS 4
#endif

__device__ __forceinline__ float fm(float a, float b) {
    float d; asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b)); return d;
}
__device__ __forceinline__ float fa(float a, float b) {
    float d; asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b)); return d;
}
__device__ __forceinline__ float fs(float a, float b) {
    float d; asm("sub.rn.ftz.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b)); return d;
}
// The chain dot product of w with the first N entries of v (L >= N), plus b.
template <int N, int L>
__device__ __forceinline__ float dot(const float* __restrict__ w, const float (&v)[L], float b) {
    static_assert(N <= L, "dot reads past v");
    float s = b;
    #pragma unroll
    for (int j = 0; j < N; j++) s = fa(s, fm(v[j], w[j]));
    return s;
}
__device__ __forceinline__ float lut(float x, const float* table, float step) {
    float i = rintf(x * step);
    i = fminf(fmaxf(i, -512.f), 511.f);
    return table[(int)i + 512];
}
template <int N, int L>
__device__ __forceinline__ void load_vec(float (&v)[L], const float* s) {
    static_assert(N <= L, "load_vec writes past v");
    #pragma unroll
    for (int j = 0; j < N; j += 4) {
        const float4 q = *(const float4*)(s + j);
        v[j] = q.x; v[j + 1] = q.y; v[j + 2] = q.z; v[j + 3] = q.w;
    }
}

extern "C" __global__ void __launch_bounds__(32 * WARPS) bb_tail(
    const int* __restrict__ pooled,   // (B, T, K, C) pool sums
    float* __restrict__ out,          // (B, T, K)
    float* __restrict__ state,        // (B K, H) GRU state: read at the first round, written after the last
    const float* __restrict__ params, // pre_w (rows padded to CP), w_ih (rows padded to MP),
                                      // w_hh (rows padded to HP), pre_b, b_ih, b_hh, ro_w, ro_b, sig, tanh
    int nchain, int T, int K)
{
    extern __shared__ __align__(16) float sp[];
    const int n_par = M * CP + G * MP + G * HP + M + G + G + H + 1 + 2048;
    for (int i = threadIdx.x; i < n_par; i += blockDim.x) sp[i] = params[i];
    const float* pre_w = sp;
    const float* w_ih = pre_w + M * CP;
    const float* w_hh = w_ih + G * MP;
    const float* pre_b = w_hh + G * HP;
    const float* b_ih = pre_b + M;
    const float* b_hh = b_ih + G;
    const float* ro_w = b_hh + G;
    const float* ro_b = ro_w + H;
    const float* sig = ro_b + 1;
    const float* tnh = sig + 1024;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    // Per-warp vectors, 16-byte aligned: the MLP input or output (VW) and h (H).
    float* s_v = sp + ((n_par + 3) & ~3) + warp * (VW + H);
    float* s_h = s_v + VW;
    __syncthreads();

    const float rb = ro_b[0];
    for (int chain = blockIdx.x * WARPS + warp; chain < nchain; chain += gridDim.x * WARPS) {
        const int b = chain / K, k = chain % K;
        float h_own[UH];
        #pragma unroll
        for (int u = 0; u < UH; u++) {
            h_own[u] = state[(size_t)chain * H + UH * lane + u];
            s_h[UH * lane + u] = h_own[u];
        }
        for (int t = 0; t < T; t++) {
            const int* frame = pooled + (((size_t)b * T + t) * K + k) * C;
            #pragma unroll
            for (int j = lane; j < C; j += 32) s_v[j] = (float)frame[j];
            __syncwarp();
            // v holds the MLP input, then the MLP output.
            float v[VW];
            load_vec<C>(v, s_v);
            float m_own[M / 32];
            #pragma unroll
            for (int u = 0; u < M / 32; u++) {
                const int o = lane + 32 * u;
                const float q = dot<C>(pre_w + o * CP, v, pre_b[o]);
                m_own[u] = q > 0.f ? q : fm(q, 0.125f);  // leaky, slope 1/8
            }
            __syncwarp();
            #pragma unroll
            for (int u = 0; u < M / 32; u++) s_v[lane + 32 * u] = m_own[u];
            __syncwarp();
            float hv[H];
            load_vec<M>(v, s_v);
            load_vec<H>(hv, s_h);
            #pragma unroll
            for (int u = 0; u < UH; u++) {
                const int o = UH * lane + u;
                const float ar = dot<M>(w_ih + o * MP, v, b_ih[o]);
                const float az = dot<M>(w_ih + (H + o) * MP, v, b_ih[H + o]);
                const float an = dot<M>(w_ih + (2 * H + o) * MP, v, b_ih[2 * H + o]);
                const float cr = dot<H>(w_hh + o * HP, hv, b_hh[o]);
                const float cz = dot<H>(w_hh + (H + o) * HP, hv, b_hh[H + o]);
                const float cn = dot<H>(w_hh + (2 * H + o) * HP, hv, b_hh[2 * H + o]);
                const float r = lut(fa(ar, cr), sig, SIG_STEP);
                const float z = lut(fa(az, cz), sig, SIG_STEP);
                const float n = lut(fa(an, fm(r, cn)), tnh, TANH_STEP);
                h_own[u] = fa(n, fm(z, fs(h_own[u], n)));
            }
            __syncwarp();
            #pragma unroll
            for (int u = 0; u < UH; u++) s_h[UH * lane + u] = h_own[u];
            __syncwarp();
            // Readout: the chain over h_0 .. h_{H-1}, on lane 0.
            if (lane == 0) {
                float p = rb;
                for (int j = 0; j < H; j++) p = fa(p, fm(s_h[j], ro_w[j]));
                out[((size_t)b * T + t) * K + k] = p;
            }
            __syncwarp();
        }
        #pragma unroll
        for (int u = 0; u < UH; u++) state[(size_t)chain * H + UH * lane + u] = h_own[u];
    }
}
"""


class TailKernel:
    """The fp32 tail of `QuantizedDecoder.tail` (BB) as one kernel, equal bit for bit."""

    @staticmethod
    def _smem(c: int, m: int, h: int, warps: int = 4) -> int:
        """Bytes of shared memory: the parameters (`params`), then per warp the vectors of `bb_tail`."""
        n = m * (c + 1) + 3 * h * (m + 1) + 3 * h * (h + 1) + m + 6 * h + h + 1 + 2048
        return ((n + 3) // 4 * 4 + warps * (max(c, m) + h)) * 4

    @staticmethod
    def supports(q) -> bool:
        """Return True when the kernel handles this tail.

        H must be 32 or 64, the pool width and the pre-GRU width multiples of 32,
        and the parameters must fit in shared memory.
        """
        (m, c), h = q.pre_gru_weight.shape, q.gru_weight_hh.shape[1]
        if not (h in (32, 64) and c % 32 == 0 and m % 32 == 0):
            return False
        limit = smem_limit(q.pre_gru_weight.device)
        return TailKernel._smem(c, m, h) <= limit

    def __init__(self, q):
        from cascade.model.quant.integer import fold_dequant
        from cascade.model.quant.qat import SIG_STEP, TANH_STEP

        (self.m, self.c), self.h = q.pre_gru_weight.shape, q.gru_weight_hh.shape[1]
        assert self.supports(q)
        pad = lambda w: torch.nn.functional.pad(w.float(), (0, 1)).flatten()
        self.params = torch.cat(
            [
                pad(fold_dequant(q.pre_gru_weight, q.dequant_scale)),
                pad(q.gru_weight_ih),
                pad(q.gru_weight_hh),
            ]
            + [
                t.float().flatten()
                for t in (
                    q.pre_gru_bias,
                    q.gru_bias_ih,
                    q.gru_bias_hh,
                    q.readout_weight,
                    q.readout_bias,
                    q.sig_table,
                    q.tanh_table,
                )
            ]
        ).contiguous()
        self.defines = {
            "C": self.c,
            "M": self.m,
            "H": self.h,
            "SIG_STEP": f"{SIG_STEP}.f",
            "TANH_STEP": f"{TANH_STEP}.f",
        }
        # Warps per block. Above C = 96 the parameters fill the shared memory of an SM, and one
        # block of 4 warps leaves the SM mostly idle.
        self.warps = 32 if self.c > 96 else 4
        if self.warps != 4:
            self.defines["WARPS"] = self.warps
        self.smem = self._smem(self.c, self.m, self.h, self.warps)
        self.fn = None

    def __call__(
        self, pooled: torch.Tensor, h0: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """pooled: int32 pool sums (B, T, K, C). Returns fp32 logits (B, T, K) and the final GRU
        state (B K, H). The state starts at h0, zero by default."""
        b, t, k, _ = pooled.shape
        out = torch.empty((b, t, k), dtype=torch.float32, device=pooled.device)
        n = b * k
        state = _start_state(h0, n, self.h, pooled.device)
        if b * t == 0:
            return out, state
        if self.fn is None:
            self.fn = runtime.function(pooled.device, "bb_tail", self.defines, _TAIL_SRC, self.smem)
        sms = num_sms(pooled.device)
        w = self.warps
        grid = min((n + w - 1) // w, sms * 4)
        runtime.launch(
            self.fn,
            (grid, 1),
            [pooled.contiguous(), out, state, self.params],
            [n, t, k],
            pooled.device,
            self.smem,
            32 * w,
        )
        return out, state
