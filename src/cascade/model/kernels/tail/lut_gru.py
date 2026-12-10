"""GRU scan with table gates on CUDA, for the GRU of `model.tail` under integer quantization.

`gru_scan(a, w_hh, b_hh, sig_table, tanh_table)` runs every round of the recurrence. `a` is the
input projection x @ W_ih^T + b_ih, of shape (B, T, 3H). With c = h @ W_hh^T + b_hh, each round
computes

    r = SIG(a_r + c_r), z = SIG(a_z + c_z), n = TANH(a_n + r * c_n),
    h = n + z * (h - n).

SIG and TANH give the table value forward and the gradient of the exact function backward, as
`quant.qat.lut_sigmoid` and `lut_tanh` do. The state starts at zero. The kernels need H = 32.

Forward (CUDA, `gru_cu_fwd`): one warp runs one batch row, and lane j owns hidden unit j. The
block stages W_hh in shared memory, then lane j keeps row j of each gate block in registers.
Shuffles broadcast h, so a round takes 96 fused multiply-adds per lane and no barrier. The inputs
of round t + PF load during round t (PF = 3). The gate math rounds as the reference does: each
add, multiply and divide is an IEEE round-to-nearest intrinsic. The forward saves 7 values per
round (NSAVE) for the backward.

Backward (Triton, `_bwd_kernel`): walks the rounds in reverse and writes the gradient of the gate
pre-activations of every round. The wrapper turns those into the gradients of a, W_hh and b_hh
with three plain tensor ops. The matrix products run in IEEE fp32.
"""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton

from cascade.model.kernels import runtime

# Batch rows and warps per program of the backward.
BB, NUM_WARPS = 16, 4
# Saved values per round: r, z, n (table values), c_n, and the exact sigmoid of the r and z
# inputs and exact tanh of the n input.
NSAVE = 7


@triton.jit
def _bwd_kernel(
    g_ptr, out_ptr, save_ptr, w_ptr, da_ptr, dc_ptr, B, T, H: tl.constexpr, BB: tl.constexpr
):
    """da, dc: the gradients of the gate inputs a and of c = h @ W_hh^T + b_hh, per round."""
    rows = tl.program_id(0) * BB + tl.arange(0, BB)
    m = (rows < B)[:, None]
    rows = rows.to(tl.int64)
    j = tl.arange(0, H)
    # W_g[j, k], row j of gate g.
    w = j[:, None] * H + j[None, :]
    w_r = tl.load(w_ptr + w)
    w_z = tl.load(w_ptr + H * H + w)
    w_n = tl.load(w_ptr + 2 * H * H + w)
    g_row = g_ptr + rows[:, None] * T * H + j[None, :]
    o_row = out_ptr + rows[:, None] * T * H + j[None, :]
    s_row = save_ptr + rows[:, None] * T * 7 * H + j[None, :]
    da_row = da_ptr + rows[:, None] * T * 3 * H + j[None, :]
    dc_row = dc_ptr + rows[:, None] * T * 3 * H + j[None, :]
    gh = tl.zeros((BB, H), tl.float32)
    for i in range(T):
        t = T - 1 - i
        gh += tl.load(g_row + t * H, mask=m, other=0.0)
        s = s_row + t * 7 * H
        r = tl.load(s, mask=m, other=0.0)
        z = tl.load(s + H, mask=m, other=0.0)
        n = tl.load(s + 2 * H, mask=m, other=0.0)
        c_n = tl.load(s + 3 * H, mask=m, other=0.0)
        s_r = tl.load(s + 4 * H, mask=m, other=0.0)
        s_z = tl.load(s + 5 * H, mask=m, other=0.0)
        t_n = tl.load(s + 6 * H, mask=m, other=0.0)
        h_prev = tl.load(o_row + (t - 1) * H, mask=m & (t > 0), other=0.0)
        d_xn = gh * (1.0 - z) * (1.0 - t_n * t_n)
        d_xr = d_xn * c_n * (1.0 - s_r) * s_r
        d_xz = gh * (h_prev - n) * (1.0 - s_z) * s_z
        d_cn = d_xn * r
        da = da_row + t * 3 * H
        tl.store(da, d_xr, mask=m)
        tl.store(da + H, d_xz, mask=m)
        tl.store(da + 2 * H, d_xn, mask=m)
        dc = dc_row + t * 3 * H
        tl.store(dc, d_xr, mask=m)
        tl.store(dc + H, d_xz, mask=m)
        tl.store(dc + 2 * H, d_cn, mask=m)
        gh = (
            gh * z
            + tl.dot(d_xr, w_r, input_precision="ieee")
            + tl.dot(d_xz, w_z, input_precision="ieee")
            + tl.dot(d_cn, w_n, input_precision="ieee")
        )


@triton_op("cascade::gru_scan_bwd", mutates_args={})
def gru_scan_bwd_op(
    g: torch.Tensor, out: torch.Tensor, save: torch.Tensor, w_hh: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (da, dc), each (B, T, 3H)."""
    b, t, h = out.shape
    da = torch.empty((b, t, 3 * h), device=out.device, dtype=torch.float32)
    dc = torch.empty((b, t, 3 * h), device=out.device, dtype=torch.float32)
    wrap_triton(_bwd_kernel)[(triton.cdiv(b, BB),)](
        g, out, save, w_hh, da, dc, b, t, H=h, BB=BB, num_warps=NUM_WARPS
    )
    return da, dc


_CU_SRC = r"""
// Defines: H (32, the warp width), SIG_STEP, TANH_STEP. One warp per batch row; lane j owns hidden
// unit j.
#define NW 4
// Rounds of prefetch: the loads of round t + PF issue in round t.
#define PF 3
#define NS 7

// The table value at round_half_even(x * step), clamped to the 1024 entries.
__device__ __forceinline__ float lut(float x, const float* __restrict__ t, float step) {
    const float i = fminf(fmaxf(rintf(__fmul_rn(x, step)), -512.f), 511.f);
    return __ldg(t + (int)i + 512);
}

extern "C" __global__ void __launch_bounds__(32 * NW) gru_cu_fwd(
        const float* __restrict__ a, const float* __restrict__ w, const float* __restrict__ bh,
        float* __restrict__ out, float* __restrict__ save, const float* __restrict__ sig_t,
        const float* __restrict__ tanh_t, int B, int T) {
    // W_hh (3H, H) in shared memory, by coalesced loads; row stride H + 1 keeps the per-lane row
    // reads free of bank conflicts.
    __shared__ float ws[3 * H][H + 1];
    for (int i = threadIdx.x; i < 3 * H * H; i += 32 * NW) ws[i / H][i % H] = w[i];
    __syncthreads();
    const int lane = threadIdx.x & 31, b = blockIdx.x * NW + (threadIdx.x >> 5);
    if (b >= B) return;
    // Row `lane` of each gate block: c_g[j] = sum_k W[g H + j, k] h[k].
    float wr[H], wz[H], wn[H];
#pragma unroll
    for (int k = 0; k < H; k++) {
        wr[k] = ws[lane][k];
        wz[k] = ws[H + lane][k];
        wn[k] = ws[2 * H + lane][k];
    }
    const float br = bh[lane], bz = bh[H + lane], bn = bh[2 * H + lane];
    const float* ab = a + (long)b * T * 3 * H + lane;
    float* ob = out + (long)b * T * H + lane;
    float* sb = save + (long)b * T * NS * H + lane;
    // A ring of the inputs of rounds t .. t + PF.
    float qr[PF + 1], qz[PF + 1], qn[PF + 1];
#pragma unroll
    for (int i = 0; i <= PF; i++) {
        const bool ok = i < T;
        qr[i] = ok ? ab[i * 3 * H] : 0.f;
        qz[i] = ok ? ab[i * 3 * H + H] : 0.f;
        qn[i] = ok ? ab[i * 3 * H + 2 * H] : 0.f;
    }
    float h = 0.f;
    for (int t = 0; t < T; t++) {
        const float ar = qr[0], az = qz[0], an = qn[0];
#pragma unroll
        for (int i = 0; i < PF; i++) {
            qr[i] = qr[i + 1];
            qz[i] = qz[i + 1];
            qn[i] = qn[i + 1];
        }
        if (t + PF + 1 < T) {
            const float* q = ab + (t + PF + 1) * 3 * H;
            qr[PF] = q[0];
            qz[PF] = q[H];
            qn[PF] = q[2 * H];
        }
        float cr = 0.f, cz = 0.f, cn = 0.f;
#pragma unroll
        for (int k = 0; k < H; k++) {
            const float hk = __shfl_sync(0xffffffffu, h, k);
            cr = fmaf(wr[k], hk, cr);
            cz = fmaf(wz[k], hk, cz);
            cn = fmaf(wn[k], hk, cn);
        }
        cr = __fadd_rn(cr, br);
        cz = __fadd_rn(cz, bz);
        cn = __fadd_rn(cn, bn);
        // x_r = a_r + c_r, the exact gate s, then s + (table value - s), as the reference forms
        // the table gate.
        const float xr = __fadd_rn(ar, cr), xz = __fadd_rn(az, cz);
        const float sr = __fdiv_rn(1.f, __fadd_rn(1.f, expf(-xr)));
        const float sz = __fdiv_rn(1.f, __fadd_rn(1.f, expf(-xz)));
        const float r = __fadd_rn(sr, __fsub_rn(lut(xr, sig_t, SIG_STEP), sr));
        const float z = __fadd_rn(sz, __fsub_rn(lut(xz, sig_t, SIG_STEP), sz));
        const float xn = __fadd_rn(an, __fmul_rn(r, cn));
        const float tn = tanhf(xn);
        const float n = __fadd_rn(tn, __fsub_rn(lut(xn, tanh_t, TANH_STEP), tn));
        h = __fadd_rn(n, __fmul_rn(z, __fsub_rn(h, n)));
        ob[t * H] = h;
        float* sv = sb + t * NS * H;
        sv[0] = r;
        sv[H] = z;
        sv[2 * H] = n;
        sv[3 * H] = cn;
        sv[4 * H] = sr;
        sv[5 * H] = sz;
        sv[6 * H] = tn;
    }
}
"""


def _cu_fwd(a, w_hh, b_hh, sig_table, tanh_table, sig_step, tanh_step):
    """(out (B, T, H), save (B, T, NSAVE H)) of `gru_cu_fwd`."""
    b, t, h3 = a.shape
    h = h3 // 3
    out = torch.empty((b, t, h), device=a.device, dtype=torch.float32)
    save = torch.empty((b, t, NSAVE * h), device=a.device, dtype=torch.float32)
    if b and t:
        defines = {"H": h, "SIG_STEP": f"{sig_step}.f", "TANH_STEP": f"{tanh_step}.f"}
        fn = runtime.function(a.device, "gru_cu_fwd", defines, _CU_SRC)
        ptrs = [a, w_hh, b_hh, out, save, sig_table, tanh_table]
        runtime.launch(fn, ((b + 3) // 4, 1), ptrs, [b, t], a.device, 0, 128)
    return out, save


def _cu_fwd_fake(a, w_hh, b_hh, sig_table, tanh_table, sig_step, tanh_step):
    b, t, h3 = a.shape
    return a.new_empty((b, t, h3 // 3)), a.new_empty((b, t, NSAVE * (h3 // 3)))


gru_cu_fwd = runtime.op(
    "gru_cu_fwd(Tensor a, Tensor w_hh, Tensor b_hh, Tensor sig_table, Tensor tanh_table, "
    "int sig_step, int tanh_step) -> (Tensor, Tensor)",
    _cu_fwd,
    _cu_fwd_fake,
)


class _Scan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, w_hh, b_hh, sig_table, tanh_table, sig_step, tanh_step):
        out, save = gru_cu_fwd(a, w_hh, b_hh, sig_table, tanh_table, sig_step, tanh_step)
        ctx.save_for_backward(out, save, w_hh)
        return out

    @staticmethod
    def backward(ctx, g):
        out, save, w_hh = ctx.saved_tensors
        da, dc = gru_scan_bwd_op(g.contiguous(), out, save, w_hh)
        h = out.shape[-1]
        h_prev = F.pad(out[:, :-1], (0, 0, 1, 0))
        d_whh = dc.reshape(-1, 3 * h).T @ h_prev.reshape(-1, h)
        return da, d_whh, dc.sum((0, 1)), None, None, None, None


def supported(x: torch.Tensor, hidden_size: int) -> bool:
    """Return True when the kernels run this GRU: fp32 input on CUDA and H = 32."""
    return x.is_cuda and x.dtype == torch.float32 and hidden_size == 32 and runtime.available()


def gru_scan(a, w_hh, b_hh, sig_table, tanh_table, sig_step: int, tanh_step: int) -> torch.Tensor:
    """Return the hidden state of every round, (B, T, H). a is the (B, T, 3H) input projection."""
    return _Scan.apply(
        a.contiguous(), w_hh.contiguous(), b_hh.contiguous(), sig_table, tanh_table,
        sig_step, tanh_step,
    )  # fmt: skip
