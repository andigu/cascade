"""The bit-exact integer decoder: what the FPGA computes, for the surface, BB and color codes.

`IntegerConstants.from_qat(model, code)` maps a rapids-preset `Decoder` trained with
quantization onto the constants of the integer datapath, using the learned activation scales
(`Decoder.params`). The constants are the arrays of the export (`to_arrays`, `from_arrays`);
docs/integer_spec.md lists every key. `QuantizedDecoder(constants)` runs them: its forward pass
computes exactly what the FPGA computes, so a logical error rate measured with it is the FPGA
error rate. `QuantizedDecoder.from_qat(model, code)` does both steps.

Datapath of one step, with every activation an INT8 value on one scale:

    x (INT8 @ s_in)
    -> stencil depthwise, INT8 weights, one scale per channel
    -> requant to s_z: a power-of-two multiplier and shift 28, with the
       BatchNorm gain folded into the weights
    -> Monarch expand, INT4 weights (+ INT32 bias; BatchNorm shift folded in)
    -> requant to s_e, power-of-two multiplier, shift 28, then the leaky
       activation: a negative code shifts right by 3 (`expand_requant`)
    -> Monarch contract, INT4 weights
    -> requant to s_out, power-of-two multiplier, shift 28 (no residual), or
       the post-norm residual stage (residual)

Every requant computes `clamp((acc * rq + 2**27) >> 28, -128, 127)`: an unsigned integer
multiply, a rounding offset, an arithmetic right shift, and a clamp. The result rounds
to nearest, with ties up. Every wide multiplier (shift 28) is a power of two, so the FPGA
shifts.

The residual stage rounds once. With x the INT8 skip code and acc the contract accumulator of
channel c:

    p    = ((x * M_skip[c]) << j_skip[c]) + ((acc * M_main[c]) << j_main[c]) + C[c]
    code = clamp(p >> k[c], -128, 127)

C[c] holds the BatchNorm shift and the rounding offset 2**(k[c] - 1). The constants come in one
of two forms, each fixed by its RTL:

- Surface and color (`snap_contract`): the contract rows snap so that the accumulator grid is
  s_skip / 2**j. Then M_skip = M_main = M, and at most one of j_skip, j_main is nonzero: the
  DSP58 pre-adder forms t = (x << j_skip) + (acc << j_main) exactly, and one multiplier
  (`RESIDUAL_M_BITS`) follows (`_residual_preadd`).
- BB: each term has its own 16-bit mantissa (`_residual_mantissas`).

The first Monarch factor quantizes each row with its own scale. The shuffle sends each row to
one column of the second factor, so the row scale folds into that column before the second
factor is quantized.

The head is one more step onto the data qubits, without a residual. The pool sums the INT8 head
outputs over the support of each basis logical (`code.z_basis`). The tail runs in fp32 with the
FPGA's arithmetic: every operation rounds to nearest even and flushes subnormal results to
zero, and sigmoid and tanh are table lookups. The pre-GRU activation is leaky: a negative value
v becomes ftz(v * 2**-3), its exponent less 3 with a subnormal result flushed to signed zero.
The dequant scale is `s_head / sqrt(weight)`. The decoders apply it and sum their dot products
in different orders:

- Surface and color: one fp32 multiply by the scale converts the sum to fp32. Each dot product
  sums its products in a balanced pairwise tree and adds the bias last (`fp32_dot`).
- BB: the sum converts to fp32 exactly, and the scale folds into the pre-GRU weight
  (`fold_dequant`). Each dot product starts at the bias and adds the products one at a time in
  column order (`fp32_chain_dot`).

The integer decoder takes the syndrome grid of `cascade.data.Dataset`, as `Decoder` does, and
returns one logit per round and basis logical.
"""

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import nn

from cascade.families import family_of
from cascade.model.presets import require_preset
from cascade.model.quant.hardware import (
    ACC_BITS,
    LEAKY_SHIFT,
    RESIDUAL_P_MAX,
    RESIDUAL_T_MAX,
    WIDE_SHIFT,
)
from cascade.model.quant.qat import (
    ACT_MAX,
    DW_WEIGHT_MAX,
    PW_WEIGHT_MAX,
    SIG_STEP,
    SIG_TABLE,
    TANH_STEP,
    TANH_TABLE,
    exp2_int,
    floor_log2,
    lut,
    monarch_shuffle,
    quant_monarch,
    row_scale,
)
from cascade.model.stencil import Grid, Hex, Stencil, Torus
from cascade.simulate.codes import ColorCode

if TYPE_CHECKING:
    from cascade.model.blocks.inverted import StepParams

# The pre-adder form of the residual stage (surface, color) runs on one DSP58: t on the
# pre-adder output, M on the multiplier port, the offset and the sum on the post-adder
# (`hardware`). Each shift k[c] puts |M[c]| in [2**RESIDUAL_M_MSB, 2**(RESIDUAL_M_MSB + 1)].
RESIDUAL_M_MSB = 21
# Largest skip shift: 128 << 18 = 2**25 leaves 2**25 of the 2**26 range for the accumulator.
RESIDUAL_J_MAX = 18
# A mantissa of the two-mantissa form (BB) has 16 bits: 2**MANTISSA_MSB <= |M| < 2**16.
MANTISSA_MSB = 15
FP32_MIN_NORMAL = 2.0**-126
# fp32 holds every integer of magnitude up to 2**24 exactly.
FP32_EXACT = 1 << 24
# The surface and color head RTL: every value that enters a requant fits ACC_BITS bits, and
# every requant shifts right by at most ACC_BITS.
HEAD_ACC_MAX, HEAD_RQ_MIN = 1 << (ACC_BITS - 1), 1 << (WIDE_SHIFT - ACC_BITS)
# The X sites of the surface stabilizer grid: (y + x) % 2 == SITE_X_PARITY.
SITE_X_PARITY = 0


def requant(acc: torch.Tensor, rq: torch.Tensor) -> torch.Tensor:
    """Round-to-nearest requant of an int64 accumulator to INT8 codes."""
    return ((acc * rq + (1 << (WIDE_SHIFT - 1))) >> WIDE_SHIFT).clamp(-ACT_MAX - 1, ACT_MAX)


def expand_requant(acc: torch.Tensor, rq: torch.Tensor) -> torch.Tensor:
    """Leaky expand activation and requant of an int64 accumulator (bias included) to INT8 codes.

    The requant r = (acc * rq + 2**27) >> 28 runs without a clamp. Then r >> 3 (a floor)
    replaces r where r < 0, and a clamp to [-128, 127] follows. The leak acts on the rounded
    code, so the RTL keeps its requant and adds a shift and a mux.
    """
    r = (acc * rq + (1 << (WIDE_SHIFT - 1))) >> WIDE_SHIFT
    return torch.where(r < 0, r >> LEAKY_SHIFT, r).clamp(-ACT_MAX - 1, ACT_MAX)


def _pow2_rq(ratio: torch.Tensor, name: str) -> torch.Tensor:
    """Power-of-two wide requant multiplier rq = 2**(28 - n); n = 0 (ratio 1) is a plain clamp."""
    rq = torch.round(ratio.double() * (1 << WIDE_SHIFT))
    if (rq > 1 << WIDE_SHIFT).any() or (rq < 1).any():
        raise ValueError(
            f"{name}: requant ratio out of range "
            f"[{ratio.min().item():.3g}, {ratio.max().item():.3g}]"
        )
    rq = rq.long()
    assert (rq & (rq - 1) == 0).all(), f"{name}: a requant multiplier is not a power of two"
    return rq


def _quant_rows(w: torch.Tensor, qmax: int, factor: float | None = None):
    """Quantize the last axis of `w` with one scale per row.

    With `factor` (s_in / s_out of the requant that follows), each row scale snaps up so that
    the requant multiplier is a power of two.
    """
    scale = row_scale(w, qmax, None if factor is None else torch.as_tensor(factor, dtype=w.dtype))
    q = torch.round(w / scale).clamp(-qmax, qmax)
    return q.long(), scale.squeeze(-1)


def ftz(x: torch.Tensor) -> torch.Tensor:
    """Flush fp32 subnormals to signed zero."""
    return torch.where(x.abs() < FP32_MIN_NORMAL, torch.zeros_like(x).copysign(x), x)


def leaky_fp32(x: torch.Tensor) -> torch.Tensor:
    """The fp32 leaky activation of the FPGA tail.

    A negative x keeps its sign and its exponent drops by 3; where the exponent field is at
    most 3 the result is -0. Zeros and positive values pass unchanged. Away from that flush, the
    result is x * 2**-3 exactly.
    """
    bits = x.view(torch.int32)
    field = (bits >> 23) & 0xFF
    lowered = torch.where(field <= LEAKY_SHIFT, torch.zeros_like(x).copysign(x),
                          (bits - (LEAKY_SHIFT << 23)).view(torch.float32))  # fmt: skip
    return torch.where(x < 0, lowered, x)


def fp32_dot(w: torch.Tensor, v: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """FPGA dot product of each row of w (out, n) with v (..., n), plus b (out,).

    Products first, then a balanced pairwise tree, then the bias. Every operation flushes
    subnormals. Each level of the tree adds adjacent pairs; a level of odd length passes its
    last term on unchanged (n = 96: 48, 24, 12, 6, 3, 2, 1 terms).
    """
    p = ftz(v[..., None, :] * w)
    while p.shape[-1] > 1:
        if p.shape[-1] % 2:
            p = torch.cat([ftz(p[..., 0:-1:2] + p[..., 1::2]), p[..., -1:]], -1)
        else:
            p = ftz(p[..., 0::2] + p[..., 1::2])
    return ftz(p[..., 0] + b)


def fp32_chain_dot(w: torch.Tensor, v: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """BB FPGA dot product of each row of w (out, n) with v (..., n), plus b (out,).

    A chain of n multiply-adds, one DSPFP32 each: the sum starts at the bias, then adds the
    products in column order 0 .. n-1. Each step rounds the product, then the sum (unfused),
    and flushes subnormals.
    """
    p = ftz(v[..., None, :] * w)
    s = b.expand(p.shape[:-1])
    for i in range(p.shape[-1]):
        s = ftz(s + p[..., i])
    return s


def fold_dequant(w: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Return the BB pre-GRU weight with the dequant scale folded in: ftz(fl(scale * w))."""
    return ftz(w * scale)


def depthwise(x: torch.Tensor, w: torch.Tensor, st: Stencil, nbr: torch.Tensor) -> torch.Tensor:
    """Stencil depthwise sum of x (B, T, S_in, C) with per-site weights w (C, S_out, kt, k).

    `nbr` is `st.neighbors` as a tensor on x's device; -1 reads an appended zero site. The sum
    is exact for int64 inputs, and for fp32 inputs while every partial sum stays below 2**24.
    Returns (B, T_out, S_out, C).
    """
    t_out = st.frames_out(x.shape[1])
    x = torch.nn.functional.pad(x, (0, 0, 0, 1, st.pad, st.pad))
    out = 0
    for k in range(st.taps):
        g = x[:, :, nbr[:, k]]
        for kt in range(st.time_taps):
            out = out + g[:, kt : kt + t_out] * w[:, :, kt, k].T
    return out


def _bn_fold(bn):
    """Return (gain, shift) with bn(x) = gain * x + shift in eval mode, in float64 on the CPU."""
    gain = bn.weight.detach().cpu().double() / torch.sqrt(bn.running_var.cpu().double() + bn.eps)
    return gain, bn.bias.detach().cpu().double() - bn.running_mean.cpu().double() * gain


def _monarch_vector(w1: torch.Tensor, w2: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Monarch product of float64 factors w1, w2 with one float64 vector v, shape (out,).

    Each dot product sums its terms in index order, so the result has the same bits on every
    platform.
    """

    def matvec(w, x):  # "boi,bi->bo"
        acc = w[..., 0] * x[:, None, 0]
        for i in range(1, w.shape[-1]):
            acc = acc + w[..., i] * x[:, None, i]
        return acc

    nb = w1.shape[0]
    return matvec(w2, monarch_shuffle(matvec(w1, v.unflatten(0, (nb, -1))), nb)).flatten()


def _bias_int(bias: torch.Tensor, acc_scale: torch.Tensor) -> torch.Tensor:
    """INT32 bias on the accumulator scale.

    A power-of-two requant divides the integer sum by 2**k and rounds half up. For an integer
    sum N and a bias b in accumulator units, N + floor(b) and N + b round to the same value, so
    floor makes the integer result the exact rounding of the real sum. Rounding b instead can
    move a sum across a tie. The floor needs k >= 1: with k = 0 the requant does not round.
    """
    return torch.floor(bias / acc_scale).long()


def _mantissa(a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(M, e) with M = round(a * 2**e) and 2**15 <= |M| < 2**16; (0, 15) where a = 0."""
    mag = torch.where(a == 0, torch.ones_like(a), a.abs())
    e = MANTISSA_MSB - floor_log2(mag)
    m = torch.round(a * exp2_int(e, a.dtype))
    # Rounding can reach 2**16. Halve M (exactly) and lower e by one.
    over = m.abs() >= 1 << (MANTISSA_MSB + 1)
    return torch.where(over, m / 2, m).long(), torch.where(over, e - 1, e).long()


def _cpu64(t: torch.Tensor) -> torch.Tensor:
    return t.detach().cpu().double()


def _quantize_monarch(w1, w2, s_in, s_out, bias, name, snap=True, requant=True) -> dict:
    """Quantize float64 factors that map values @ s_in to values @ s_out.

    `w2` already contains any per-row factor such as gamma. `bias` is a float vector added
    after the second factor, or None. With `snap`, each row scale of `w2` snaps so that
    s_in * s_row / s_out is a power of two. Without requant, the map has no rq: the
    accumulator feeds a residual stage, and s_out is the grid that the snap targets.
    The weights take the INT4 grid of `qat.quant_monarch`.

    Returns {w1, w2, bias, rq (with requant), acc_scale}: the integer constants of
    `QuantizedMonarch` and the accumulator scale of each output.
    """
    nb = w1.shape[0]
    qmax = PW_WEIGHT_MAX
    w1_int, s1 = _quant_rows(w1, qmax)
    w2_int, s2 = _quant_rows(
        w2 * monarch_shuffle(s1, nb).unsqueeze(1), qmax, s_in / s_out if snap else None
    )
    acc_scale = s_in * s2.flatten()
    bias_int = (
        torch.zeros_like(acc_scale, dtype=torch.long)
        if bias is None
        else _bias_int(bias, acc_scale)
    )
    out = {"w1": w1_int, "w2": w2_int, "bias": bias_int, "acc_scale": acc_scale}
    if requant:
        out["rq"] = _pow2_rq(acc_scale / s_out, name)
        # `_bias_int` is exact only when the requant shifts by at least 1.
        assert bias is None or (out["rq"] < 1 << WIDE_SHIFT).all(), (
            f"{name}: a biased requant has a shift of 0"
        )
    return out


class QuantizedMonarch(nn.Module):
    """Integer constants of one Monarch map, with its power-of-two requant or without one.

    w1 (nb, mid/nb, in/nb) and w2 (nb, out/nb, mid/nb) are the INT4 factors, bias (out,) the
    integer bias, and rq (out,) the requant multiplier; a map without a requant has no rq.
    """

    def __init__(self, w1, w2, bias, rq=None):
        super().__init__()
        self.register_buffer("w1", w1)
        self.register_buffer("w2", w2)
        self.register_buffer("bias", bias)
        if rq is not None:
            self.register_buffer("rq", rq)

    def accumulate(self, x: torch.Tensor) -> torch.Tensor:
        """Integer Monarch product plus bias. x is (..., in) int64."""
        nb = self.w1.shape[0]
        h = torch.einsum("boi,...bi->...bo", self.w1.double(), x.double().unflatten(-1, (nb, -1)))
        h = torch.einsum("boi,...bi->...bo", self.w2.double(), monarch_shuffle(h, nb))
        return h.flatten(-2).long() + self.bias

    def dense(self) -> torch.Tensor:
        """(in, out) integer matrix of the Monarch product, without the bias."""
        n_in = self.w1.shape[0] * self.w1.shape[2]
        eye = torch.eye(n_in, dtype=torch.long, device=self.bias.device)
        return self.accumulate(eye) - self.bias

    def bounds(self, x_max: int) -> tuple[int, int, torch.Tensor]:
        """Worst-case |partial sum| of the first factor, of the second, and per output row."""
        nb = self.w1.shape[0]
        stage1 = self.w1.abs().sum(-1) * x_max
        rows = (self.w2.abs() * monarch_shuffle(stage1, nb)[:, None, :]).sum(-1).flatten()
        return int(stage1.max()), int(rows.max()), rows


def _quantize_step(p: "StepParams", s_in: float, s_skip: float | None, name: str):
    """(constants, s_out): the integer constants of the step `p` (`QuantizedStep`) and its output
    scale. s_in is the input scale and s_skip the scale of the residual input.

    The constants are dw_w (C, types, kt, taps), dw_rq, the expand and contract maps
    (`_quantize_monarch`), and with a residual the `RESIDUAL_KEYS`.
    """
    s_z, s_e = p.dw_quant.export_scale(), p.expand_quant.export_scale()
    s_out = p.out_quant.export_scale()
    gain, shift = _bn_fold(p.norm)

    # Fold the BatchNorm gain into each output channel.
    # Each channel scale snaps up so that the requant is a shift.
    weight = _cpu64(p.weight)
    w = weight * gain.view(-1, *([1] * (weight.ndim - 1)))
    dw_w, dw_s = _quant_rows(w.flatten(1), DW_WEIGHT_MAX, s_in / s_z)
    dw_rq = _pow2_rq(s_in * dw_s / s_z, f"{name}.depthwise")
    # A power-of-two requant is a rounding shift in the RTL, down to a shift of 0
    # (dw_rq = 2**WIDE_SHIFT). The 26-bit limit of the DSP multiply does not apply to it.
    assert (dw_rq <= 1 << WIDE_SHIFT).all(), f"{name}: a depthwise requant exceeds 2**{WIDE_SHIFT}"
    c = {"dw_w": dw_w.view_as(w), "dw_rq": dw_rq}

    # The BatchNorm shift passes through the linear expand into its bias.
    w1, w2 = _cpu64(p.expand.w1), _cpu64(p.expand.w2)
    w1q, w2q = quant_monarch(w1, w2, torch.tensor(s_z / s_e, dtype=w1.dtype))
    shift_out = _monarch_vector(w1q, w2q, shift)
    c["expand"] = _quantize_monarch(
        w1, w2, s_z, s_e, shift_out + _cpu64(p.expand_bias), f"{name}.expand"
    )

    w1, w2 = _cpu64(p.contract.w1), _cpu64(p.contract.w2)
    if not p.residual:
        c["contract"] = _quantize_monarch(w1, w2, s_e, s_out, None, f"{name}.contract")
        return c, s_out
    w2 = w2 * _cpu64(p.gamma).view(w2.shape[0], -1, 1)
    preadd = p.snap_contract
    c["contract"] = _quantize_monarch(
        w1, w2, s_e, s_skip, None, f"{name}.contract", snap=preadd, requant=False
    )
    residual = _residual_preadd if preadd else _residual_mantissas
    c |= residual(c["contract"], p.post_norm, s_skip, s_out, name)
    return c, s_out


def _residual(skip_mult, skip_shift, mult, main_shift, h, shift) -> dict:
    """The residual constants; the offset is floor(h * 2**shift) + 2**(shift - 1)."""
    offset = torch.floor(h * exp2_int(shift, torch.float64)).long()
    offset = offset + torch.bitwise_left_shift(torch.ones_like(shift), shift - 1)
    values = (skip_mult, skip_shift, mult, main_shift, offset, shift)
    return {k: v.long() for k, v in zip(RESIDUAL_KEYS, values, strict=True)}


def _residual_preadd(contract: dict, bn, s_skip, s_out, name) -> dict:
    """Residual constants of the pre-adder form (surface, color): M_skip = M_main = M.

    The contract accumulator's scale is s_skip * 2**(a - j), with j, a >= 0 and at most one
    of them nonzero, so t = (x << j) + (acc << a) is an exact integer on the grid
    s_skip / 2**j. A channel whose accumulator is coarser than the stream (a > 0) shifts the
    accumulator up, not the skip. The output code is t * rho + h with
    rho = gain * s_skip / (2**j * s_out) and h = shift / s_out. M = round(rho * 2**k), with
    k chosen per channel so that |M| has RESIDUAL_M_MSB + 1 bits.
    C = floor(h * 2**k) + 2**(k-1): for an integer t * M, the floor keeps (t * M + C) >> k
    equal to the exact rounding (half up) of t * M / 2**k + h, as `_bias_int` explains.
    """
    ratio = contract["acc_scale"] / s_skip
    # The snap makes each ratio a power of two up to float rounding. Its exponent is
    # floor(log2(1.5 * ratio)), read exactly from the float bits.
    e = -floor_log2(1.5 * ratio)
    if not torch.allclose(ratio * exp2_int(e, ratio.dtype), torch.ones_like(ratio)):
        raise ValueError(f"{name}: contract scales are not s_skip times a power of two")
    # A row whose skip shift would pass RESIDUAL_J_MAX moves to a grid 2**r coarser, so that
    # t fits the pre-adder.
    r = (e - RESIDUAL_J_MAX).clamp(min=0)
    if (r > 0).any():
        rows = contract["w2"].view(-1, contract["w2"].shape[-1])
        scale = exp2_int(r, torch.float64)[:, None]
        rows.copy_(torch.round(rows.double() / scale).long())
        contract["acc_scale"] = contract["acc_scale"] * exp2_int(r, torch.float64)
        e = e - r
    j, a = e.clamp(min=0), (-e).clamp(min=0)
    gain, shift = _bn_fold(bn)
    rho = gain * s_skip / (exp2_int(j, torch.float64) * s_out)
    mag = torch.where(rho == 0, torch.ones_like(rho), rho.abs())
    k = RESIDUAL_M_MSB - floor_log2(mag)
    if (k < 1).any():
        raise ValueError(f"{name}: residual gain out of range [{rho.min():.3g}, {rho.max():.3g}]")
    mult = torch.round(rho * exp2_int(k, torch.float64))
    return _residual(mult, j, mult, a, shift / s_out, k)


def _residual_mantissas(contract: dict, bn, s_skip, s_out, name) -> dict:
    """Residual constants of the two-mantissa form (BB).

    The output code is x * a_skip + acc * a_main + h, with the BatchNorm (gain, shift),
    a_skip = gain * s_skip / s_out, a_main = gain * acc_scale / s_out, and h = shift / s_out.
    Each multiplier a = M / 2**e has a 16-bit mantissa M (`_mantissa`). With
    k = max(e_skip, e_main), the left shifts j = k - e put both products on the grid 2**-k
    exactly. The offset C = floor(h * 2**k) + 2**(k-1) makes p >> k the exact rounding
    (half up) of p / 2**k + h, as `_bias_int` explains.
    """
    gain, shift = _bn_fold(bn)
    m_skip, e_skip = _mantissa(gain * s_skip / s_out)
    m_main, e_main = _mantissa(gain * contract["acc_scale"] / s_out)
    k = torch.maximum(e_skip, e_main)
    if (k < 1).any():
        bad = torch.nonzero(k < 1).flatten().tolist()
        raise ValueError(f"{name}: post-norm gain too large in channels {bad}")
    return _residual(m_skip, k - e_skip, m_main, k - e_main, shift / s_out, k)


class QuantizedStep(nn.Module):
    """Integer constants of one inverted step, with its reference forward pass.

    `c` holds dw_w (C, types, kt, taps), dw_rq, the expand and contract maps as
    `QuantizedMonarch` arguments, and with a residual the `RESIDUAL_KEYS`. `preadd` says that
    the residual constants have the pre-adder form (`_residual_preadd`).
    """

    def __init__(self, stencil: Stencil, c: dict, preadd: bool):
        super().__init__()
        self.stencil = stencil
        self.residual = "shift" in c
        self.pad, self.preadd = stencil.pad, preadd
        self.register_buffer("neighbors", torch.from_numpy(stencil.neighbors).long())
        self.register_buffer("target_type", torch.from_numpy(stencil.target_type).long())
        self.register_buffer("dw_w", c["dw_w"])
        self.register_buffer("dw_rq", c["dw_rq"])
        self.expand = QuantizedMonarch(**c["expand"])
        self.contract = QuantizedMonarch(**c["contract"])
        for k in RESIDUAL_KEYS if self.residual else ():
            self.register_buffer(k, c[k])

    def post(self, x: torch.Tensor, acc: torch.Tensor) -> torch.Tensor:
        """Residual stage of int64 skip codes x and contract accumulators acc.

        In the pre-adder form M_skip = M_main, so p equals ((x << j_skip) + (acc << j_main)) * M,
        the DSP58 order, exactly.
        """
        p = (
            torch.bitwise_left_shift(x * self.skip_mult, self.skip_shift)
            + torch.bitwise_left_shift(acc * self.mult, self.main_shift)
            + self.offset
        )
        return torch.bitwise_right_shift(p, self.shift).clamp(-ACT_MAX - 1, ACT_MAX)

    def depthwise(self, x: torch.Tensor) -> torch.Tensor:
        """Exact stencil sum; x and the result are int64."""
        return depthwise(x, self.dw_w[:, self.target_type], self.stencil, self.neighbors)

    def forward(self, x, skip=None, trace: dict | None = None, name: str = ""):
        """x: INT8 input (B, T, S, C) int64; skip: the residual input. Returns INT8 codes in int64."""
        z = requant(self.depthwise(x), self.dw_rq)
        e = expand_requant(self.expand.accumulate(z), self.expand.rq)
        m = self.contract.accumulate(e)
        if self.residual:
            out = self.post(skip, m)
        else:
            out = requant(m, self.contract.rq)
        if trace is not None:
            trace[f"{name}_depthwise"], trace[f"{name}_expand"] = z, e
            trace[f"{name}_main"], trace[name] = m, out
        return out

    def accumulator_bounds(self, name: str) -> dict[str, int]:
        """Worst-case |partial sum| of each integer dot product, over all rows.

        Each bound is the sum of |weight| over a row times the largest input magnitude, 128
        for a signed INT8 input. Biases add in integers after the sum, so the bounds leave them
        out.
        """
        signed = ACT_MAX + 1
        bounds = {f"{name}.depthwise": int(self.dw_w.abs().flatten(1).sum(-1).max()) * signed}
        for part, m in (("expand", self.expand), ("contract", self.contract)):
            bounds[f"{name}.{part}.stage1"], bounds[f"{name}.{part}"], _ = m.bounds(signed)
        return bounds

    def requant_bounds(self, name: str) -> dict[str, int]:
        """Worst-case |value| that enters each requant of a step without a residual, bias included."""
        bounds = self.accumulator_bounds(name)
        return {
            f"{name}.depthwise": bounds[f"{name}.depthwise"],
            f"{name}.expand": bounds[f"{name}.expand"] + int(self.expand.bias.abs().max()),
            f"{name}.contract": bounds[f"{name}.contract"],
        }

    def residual_terms(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Worst-case |x| 2**j_skip and |acc| 2**j_main of each channel of the residual stage."""
        acc = self.contract.bounds(ACT_MAX + 1)[2].to(self.shift.device)
        one = torch.ones_like(self.shift)
        skip = (ACT_MAX + 1) * torch.bitwise_left_shift(one, self.skip_shift)
        return skip, acc * torch.bitwise_left_shift(one, self.main_shift)

    def residual_bounds(self, name: str) -> dict[str, tuple[int, int]]:
        """(worst case, limit) of each sum of the residual stage that the DSP58 ports bound."""
        skip, main = self.residual_terms()
        p = skip * self.skip_mult.abs() + main * self.mult.abs() + self.offset.abs()
        out = {f"{name}.residual_product": (int(p.max()), RESIDUAL_P_MAX)}
        if self.preadd:
            out[f"{name}.residual_sum"] = (int((skip + main).max()), RESIDUAL_T_MAX)
        return out


# The fp32 parameters of the tail, in export order, with their `TailParams` names.
TAIL_KEYS = {
    "pre_gru_weight": "pre_weight",
    "pre_gru_bias": "pre_bias",
    "gru_weight_ih": "gru_weight_ih",
    "gru_weight_hh": "gru_weight_hh",
    "gru_bias_ih": "gru_bias_ih",
    "gru_bias_hh": "gru_bias_hh",
    "readout_weight": "readout_weight",
    "readout_bias": "readout_bias",
}
RESIDUAL_KEYS = ("skip_mult", "skip_shift", "mult", "main_shift", "offset", "shift")


def export_surface_stencils(d: int, column: int) -> tuple[Stencil, Stencil]:
    """(trunk, head) stencils of the surface RTL on the (d + 1) x (d + 1) check grid.

    Trunk tap 3 ky + kx of site (y, x) reads site (y + ky - 1, x + kx - 1); the type is 0 on
    the X sites, 1 on the Z sites. The head writes the d data qubits of grid column `column`,
    row r first: tap 2 ky + kx reads site (r + ky, column + kx), and the type is the parity
    (r + column) % 2.
    """
    g = d + 1
    y, x = np.divmod(np.arange(g * g), g)
    nbr = np.full((g * g, 9), -1, dtype=np.int64)
    for ky in range(3):
        for kx in range(3):
            yy, xx = y + ky - 1, x + kx - 1
            ok = (yy >= 0) & (yy < g) & (xx >= 0) & (xx < g)
            nbr[ok, 3 * ky + kx] = (yy * g + xx)[ok]
    types = ((y + x) % 2 != SITE_X_PARITY).astype(np.int64)
    trunk = Stencil(nbr, types, 3, 1, Grid(g, g), snap_contract=True)
    r = np.arange(d)
    head = np.stack([(r + ky) * g + column + kx for ky in range(2) for kx in range(2)], 1)
    return trunk, Stencil(head, (r + column) % 2, 2, 0)


def _same_stencil(a: Stencil, b: Stencil) -> bool:
    return (
        np.array_equal(a.neighbors, b.neighbors)
        and np.array_equal(a.target_type, b.target_type)
        and (a.time_taps, a.pad, a.geometry, a.snap_contract)
        == (b.time_taps, b.pad, b.geometry, b.snap_contract)
    )


def _step_name(kind: str, block: int, step: int) -> str:
    """Trace name: block{i} (surface, color), block{i}_to_data / block{i}_to_check (BB)."""
    if kind != "bb":
        return f"block{block}"
    return f"block{block}_{'to_check' if step else 'to_data'}"


@dataclass
class IntegerConstants:
    """The constants of the integer decoder: the arrays of its export (docs/integer_spec.md).

    `from_qat` quantizes a trained model, `from_arrays` reads an export, and `to_arrays` writes
    one. `QuantizedDecoder` runs them, and `reference.np_decoder` runs their arrays.
    """

    arrays: dict[str, np.ndarray]

    @classmethod
    @torch.no_grad()
    def from_qat(cls, model, code) -> "IntegerConstants":
        """Quantize a rapids-preset `Decoder` trained with quantization, using its learned
        scales.

        The constants come from CPU float64 copies of the weights, so they are the same for
        every device. Raise if an accumulator or a residual sum can pass its limit.
        """
        require_preset(model.config, "rapids", "the integer decoder")
        if model.tail.down is not None:
            raise ValueError("the integer decoder needs a tail without a down layer")
        if not bool(model.scales_initialized):
            raise ValueError("the model's activation scales are not calibrated")
        kind = family_of(code).design
        if kind is None:
            raise ValueError(f"the code family of {code.name} has no integer design")
        p = model.params()
        s = p.embed_quant.export_scale()
        emb = torch.round(p.embedding.detach().cpu().double() / s)
        emb = emb.clamp(-ACT_MAX - 1, ACT_MAX).long()
        emb[0] = 0
        steps = []
        for i, block in enumerate(p.trunk):
            s_block = s
            for j, step in enumerate(block):
                name = _step_name(kind, i, j)
                c, s = _quantize_step(step, s, s_block if step.residual else None, name)
                steps.append((step.stencil, c))
        head, s_head = _quantize_step(p.head, s, None, "head")
        pool = p.pool_weight.cpu()[torch.tensor(code.z_basis.tolist())]
        support = [torch.nonzero(row).flatten() for row in pool]
        if len({len(r) for r in support}) != 1:
            raise ValueError("the integer pool needs basis logicals of one weight")
        pool_idx = torch.stack(support)
        dequant = torch.tensor(s_head / math.sqrt(pool_idx.shape[1]), dtype=torch.float32)

        steps.append((p.head.stencil, head))
        consts = [c for _, c in steps]
        res = [c for c in consts if "shift" in c]
        plain = [c for c in consts if "shift" not in c]
        dw_steps = consts if kind == "bb" else consts[:-1]

        def stack(name, dtype, subset):
            part, _, key = name.rpartition(".")
            get = (lambda c: c[part][key]) if part else (lambda c: c[key])
            return np.stack([get(c).numpy() for c in subset]).astype(dtype)

        tail = p.tail._asdict()
        out = {
            "decoder": np.array(kind),
            "code": np.array((code.l, code.m) if kind == "bb" else (code.d,), dtype=np.int32),
            "input_index": p.input_index.cpu().numpy().astype(np.int32),
            "embedding": emb.numpy().astype(np.int8),
            "depthwise_weight": np.flip(stack("dw_w", np.int8, dw_steps), 3).copy(),
            "depthwise_rq": stack("dw_rq", np.uint32, consts),
            # The shifts of the depthwise and the wide requants.
            "shifts": np.array([WIDE_SHIFT, WIDE_SHIFT], dtype=np.int8),
            "expand_w1": stack("expand.w1", np.int8, consts),
            "expand_w2": stack("expand.w2", np.int8, consts),
            "expand_bias": stack("expand.bias", np.int32, consts),
            "expand_rq": stack("expand.rq", np.uint32, consts),
            "contract_w1": stack("contract.w1", np.int8, consts),
            "contract_w2": stack("contract.w2", np.int8, consts),
            "residual_skip_mult": stack("skip_mult", np.int32, res),
            "residual_skip_shift": stack("skip_shift", np.uint8, res),
            "residual_mult": stack("mult", np.int32, res),
            "residual_main_shift": stack("main_shift", np.uint8, res),
            "residual_offset": stack("offset", np.int64, res),
            "residual_shift": stack("shift", np.uint8, res),
            "dequant_scale": np.array([dequant.item()], dtype=np.float32),
            **{
                key: ftz(tail[name].detach().cpu().float()).numpy()
                for key, name in TAIL_KEYS.items()
            },
        }
        out["readout_weight"] = out["readout_weight"][0]
        trunk, head_st = steps[0][0], p.head.stencil
        if kind == "bb":
            out |= {
                "c2d_neighbors": trunk.neighbors.astype(np.int32),
                "d2c_neighbors": steps[1][0].neighbors.astype(np.int32),
            }
        else:
            head_dw = head["dw_w"].numpy().astype(np.int8)
            if kind == "surface":
                out |= {
                    "site_x_parity": np.array([SITE_X_PARITY], dtype=np.int8),
                    "logical_column": np.array(
                        [int(head_st.neighbors[0, 0]) % (code.d + 1)], dtype=np.int32
                    ),
                }
            out["head_depthwise_weight"] = np.flip(head_dw, 2).copy()
            if kind == "color":
                out |= _color_tables(trunk, head_st, code.d)
        out |= {
            "contract_rq": stack("contract.rq", np.uint32, plain),
            "pool_support": pool_idx.numpy().astype(np.int32),
            "negative_slope_shift": np.array([LEAKY_SHIFT], dtype=np.int8),
        }
        # The export must describe the stencils that this decoder runs.
        export_trunk, export_head = _export_stencils(out)
        for st, ref in ((export_trunk[0], trunk), (export_head, head_st)):
            if not _same_stencil(st, ref):
                raise ValueError("the decoder's stencils differ from those of the export format")
        constants = cls(out)
        _check_bounds(QuantizedDecoder(constants))
        return constants

    @classmethod
    def from_arrays(cls, arrays: dict[str, np.ndarray]) -> "IntegerConstants":
        """The constants of an export (`to_arrays`). Raise on a shift that the datapath does not
        have."""
        shift = arrays.get("negative_slope_shift")
        if shift is None or int(shift[0]) != LEAKY_SHIFT:
            raise ValueError(f"negative_slope_shift {shift}: only {LEAKY_SHIFT} exists")
        if list(arrays["shifts"]) != [WIDE_SHIFT, WIDE_SHIFT]:
            raise ValueError(f"shifts {arrays['shifts']}: every requant shifts by {WIDE_SHIFT}")
        return cls(dict(arrays))

    def to_arrays(self) -> dict[str, np.ndarray]:
        """The export arrays (docs/integer_spec.md), as copies.

        Axis conventions: every time axis is newest first. Depthwise taps are
        [step][channel][target type][time tap][spatial tap k]. Monarch factors are
        [block][out][in]. Steps run in trunk order, and the head is the last step; BB step 2b is
        the check-to-data step of block b, 2b+1 its data-to-check step. The `residual_*` keys
        hold the residual steps; `contract_rq` the steps without a residual, the head last. The
        surface and color heads have their own stencils, so their depthwise taps have their own
        key, `head_depthwise_weight`. `negative_slope_shift` = [3] holds the shift of the
        leaky activation, after the expand and after the pre-GRU layer. `input_index` maps each
        trunk site to its cell of the flattened syndrome grid. A color export also holds its
        stencil tables and its tile coordinates.
        """
        return {k: v.copy() for k, v in self.arrays.items()}


def _color_tables(trunk: Stencil, head: Stencil, d: int) -> dict[str, np.ndarray]:
    """The stencil tables and the tile coordinates of a color export.

    Tiles are in code order; a coordinate is (x, y) in the brick coordinates of
    `cascade.simulate.codes.ColorCode`. Trunk tap k of a tile reads the tile at offset
    `stencil.TILE_NEIGHBORS[k]`, tap 0 the tile itself. Head tap k of a data qubit reads
    `head_tiles[head_neighbors[., k]]`. -1 reads zero.
    """
    tiles = np.unique(head.neighbors[head.neighbors >= 0])
    local = np.where(head.neighbors >= 0, np.searchsorted(tiles, head.neighbors), -1)
    coords = np.asarray(ColorCode(d).check_coords)[: len(trunk.neighbors)]
    return {
        "trunk_neighbors": trunk.neighbors.astype(np.int32),
        "head_tiles": tiles.astype(np.int32),
        "head_neighbors": local.astype(np.int32),
        "head_target_type": head.target_type.astype(np.int8),
        "tile_coords": coords.astype(np.int32),
    }


def _check_bounds(q: "QuantizedDecoder") -> None:
    """Raise if an accumulator of q can pass FP32_EXACT, a residual sum its DSP58 port, or a
    surface or color head its RTL limits."""
    bounds = q.accumulator_bounds()
    worst = max(bounds, key=bounds.get)
    assert bounds[worst] < FP32_EXACT, f"{worst}: |accumulator| can reach {bounds[worst]}"
    for name, (bound, limit) in q.residual_bounds().items():
        assert bound < limit, f"{name}: can reach {bound}, limit {limit}"
    if q.kind != "bb":
        # The surface and color heads share the constraints of the head RTL.
        head = q.head
        for name, bound in head.requant_bounds("head").items():
            assert bound < HEAD_ACC_MAX, f"{name}: |requant input| can reach {bound}"
        for name, rq in (("depthwise", head.dw_rq), ("expand", head.expand.rq),
                         ("contract", head.contract.rq)):  # fmt: skip
            assert (rq >= HEAD_RQ_MIN).all(), (
                f"head.{name}: a requant shifts by more than {ACC_BITS}"
            )


class QuantizedDecoder(nn.Module):
    """Bit-exact integer model of a rapids-preset `Decoder` on its basis logicals, on the CPU.

    It runs the `IntegerConstants` `constants`. `forward_rounds` takes the syndrome grid
    (B, T, *grid) and returns logits (B, T-1, k), one per basis logical `code.z_basis`;
    `forward` returns the final-round logits (B, k).
    """

    def __init__(self, constants: IntegerConstants):
        super().__init__()
        self.constants = constants
        arrays = constants.arrays

        def t(a, dtype=torch.long):
            return torch.from_numpy(np.ascontiguousarray(a)).to(dtype)

        def monarch(prefix, i, rq):
            n_out = arrays[f"{prefix}_w2"][i].shape[0] * arrays[f"{prefix}_w2"][i].shape[1]
            bias = arrays["expand_bias"][i] if prefix == "expand" else np.zeros(n_out)
            return {
                "w1": t(arrays[f"{prefix}_w1"][i]),
                "w2": t(arrays[f"{prefix}_w2"][i]),
                "bias": t(bias),
                "rq": None if rq is None else t(rq),
            }

        self.kind = str(arrays["decoder"])
        self.code = tuple(int(v) for v in arrays["code"])
        for name in TAIL_KEYS:
            self.register_buffer(name, t(arrays[name], torch.float32))
        self.readout_weight = self.readout_weight[None]
        self.register_buffer("sig_table", SIG_TABLE.clone(), persistent=False)
        self.register_buffer("tanh_table", TANH_TABLE.clone(), persistent=False)
        self.register_buffer("embedding", t(arrays["embedding"]))
        self.register_buffer("input_index", t(arrays["input_index"]))
        self.register_buffer("dequant_scale", t(arrays["dequant_scale"], torch.float32).reshape(()))
        trunk, head = _export_stencils(arrays)
        if self.kind == "surface":
            self.column = int(arrays["logical_column"][0])
        if self.kind == "color":
            self.register_buffer("head_tiles", t(arrays["head_tiles"]))
        depth = len(arrays["residual_shift"])
        self.steps_per_block = len(trunk)
        plan = [(st, st is trunk[-1]) for _ in range(depth) for st in trunk] + [(head, False)]
        steps, n_res, n_plain = [], 0, 0
        for i, (stencil, residual) in enumerate(plan):
            own_head = self.kind != "bb" and i == len(plan) - 1
            dw = arrays["head_depthwise_weight"] if own_head else arrays["depthwise_weight"][i]
            c = {"dw_w": t(np.flip(dw, 2)), "dw_rq": t(arrays["depthwise_rq"][i])}
            c["expand"] = monarch("expand", i, arrays["expand_rq"][i])
            if residual:
                c["contract"] = monarch("contract", i, None)
                c |= {k: t(arrays[f"residual_{k}"][n_res]) for k in RESIDUAL_KEYS}
                n_res += 1
            else:
                c["contract"] = monarch("contract", i, arrays["contract_rq"][n_plain])
                n_plain += 1
            steps.append(QuantizedStep(stencil, c, preadd=trunk[-1].snap_contract))
        self.head = steps.pop()
        self.register_buffer("pool_idx", t(arrays["pool_support"]))
        self.steps = nn.ModuleList(steps)

    @classmethod
    def from_qat(cls, model, code) -> "QuantizedDecoder":
        """The decoder of `IntegerConstants.from_qat(model, code)` on the model's device."""
        return cls(IntegerConstants.from_qat(model, code)).to(model.embedding.weight.device)

    def _name(self, block: int, step: int) -> str:
        return _step_name(self.kind, block, step)

    @property
    def depth(self) -> int:
        """Trunk blocks."""
        return len(self.steps) // self.steps_per_block

    def step_names(self) -> list[str]:
        n = self.steps_per_block
        return [self._name(i // n, i % n) for i in range(len(self.steps))]

    def accumulator_bounds(self) -> dict[str, int]:
        """Worst-case |partial sum| of every integer dot product, over all rows.

        The fast paths sum in fp32, which is exact in any order while every bound is below
        2**24.
        """
        bounds = {}
        for name, step in zip(self.step_names(), self.steps):
            bounds |= step.accumulator_bounds(name)
        return bounds | self.head.accumulator_bounds("head")

    def residual_bounds(self) -> dict[str, tuple[int, int]]:
        """(worst case, limit) of each residual-stage sum; the limits are the DSP58 port widths."""
        out = {}
        for name, step in zip(self.step_names(), self.steps):
            if step.residual:
                out |= step.residual_bounds(name)
        return out

    def sites(self, x: torch.Tensor) -> torch.Tensor:
        """Syndrome codes on the trunk sites (B, T, S) of the syndrome grid x (B, T, *grid)."""
        return x.flatten(2).long().index_select(2, self.input_index)

    @torch.no_grad()
    def trunk(self, x: torch.Tensor, trace: dict | None = None) -> torch.Tensor:
        """Integer trunk. x: syndrome codes on the trunk sites. Returns INT8 codes (B, T, S, C)."""
        h = self.embedding[x]
        n = self.steps_per_block
        for i in range(0, len(self.steps), n):
            skip = h
            for name, step in zip(self.step_names()[i : i + n], self.steps[i : i + n]):
                h = step(h, skip if step.residual else None, trace, name)
        return h

    @torch.no_grad()
    def pool(self, h: torch.Tensor, trace: dict | None = None) -> torch.Tensor:
        """Head and pool. Returns the integer sums (B, T-1, k, C) in int64."""
        u = self.head(h, trace=trace, name="head")
        return u[:, :, self.pool_idx].sum(3)

    def tail(
        self, pooled: torch.Tensor, trace: dict | None = None, h0: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """FPGA fp32 tail of each logical. pooled: (B, T, k, C) int64 sums.

        Returns the logits (B, T, k) and the final GRU state (B k, n). The state starts at h0,
        zero by default.

        BB: x0 = fp32(sum) (exact), the pre-GRU weight carries the dequant scale
        (`fold_dequant`), and every dot product is a chain (`fp32_chain_dot`). Surface and
        color: x0 = ftz(sum * scale), and every dot product is a pairwise tree (`fp32_dot`).
        With `trace`, it records x0, m (the pre-GRU output after the activation) and h, each
        (B, T, k, n).
        """
        b, t, k, c = pooled.shape
        x = pooled.permute(0, 2, 1, 3).reshape(b * k, t, c).float()
        if self.kind == "bb":
            dot, x0 = fp32_chain_dot, x
            w_p = fold_dequant(self.pre_gru_weight, self.dequant_scale)
        else:
            dot, x0 = fp32_dot, ftz(x * self.dequant_scale)
            w_p = self.pre_gru_weight
        m = leaky_fp32(dot(w_p, x0, self.pre_gru_bias))
        a_r, a_z, a_n = dot(self.gru_weight_ih, m, self.gru_bias_ih).chunk(3, dim=-1)
        h = m.new_zeros(m.shape[0], self.gru_weight_hh.shape[1]) if h0 is None else h0
        out = []
        for i in range(t):
            c_r, c_z, c_n = dot(self.gru_weight_hh, h, self.gru_bias_hh).chunk(3, dim=-1)
            r = lut(ftz(a_r[:, i] + c_r), self.sig_table, SIG_STEP)
            z = lut(ftz(a_z[:, i] + c_z), self.sig_table, SIG_STEP)
            n = lut(ftz(a_n[:, i] + ftz(r * c_n)), self.tanh_table, TANH_STEP)
            h = ftz(n + ftz(z * ftz(h - n)))
            out.append(h)
        hs = torch.stack(out, dim=1)
        if trace is not None:
            for key, v in (("x0", x0), ("m", m), ("h", hs)):
                trace[key] = v.view(b, k, t, -1).transpose(1, 2)
        logits = dot(self.readout_weight, hs, self.readout_bias)[..., 0]
        return logits.view(b, k, t).transpose(1, 2), h

    @torch.no_grad()
    def features(self, x: torch.Tensor) -> torch.Tensor:
        """Integer pool sums (B, T-1, k, C) in int64 of the syndrome grid x (B, T, *grid)."""
        return self.pool(self.trunk(self.sites(x)))

    @torch.no_grad()
    def forward_rounds(self, x: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=x.device.type, enabled=False):
            return self.tail(self.features(x))[0]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_rounds(x)[:, -1]


def _export_stencils(arrays: dict[str, np.ndarray]) -> tuple[tuple[Stencil, ...], Stencil]:
    """(trunk stencils of one block, head stencil) of an export, on the trunk sites."""
    kind = str(arrays["decoder"])
    if kind == "surface":
        trunk, head = export_surface_stencils(
            int(arrays["code"][0]), int(arrays["logical_column"][0])
        )
        return (trunk,), head
    if kind == "color":
        nbr = arrays["trunk_neighbors"].astype(np.int64)
        d = int(arrays["code"][0])
        trunk = Stencil(nbr, np.zeros(len(nbr), dtype=np.int64), 3, 1, Hex(d), snap_contract=True)
        local = arrays["head_neighbors"].astype(np.int64)
        tiles = arrays["head_tiles"].astype(np.int64)
        head_nbr = np.where(local >= 0, tiles[np.maximum(local, 0)], -1)
        types = arrays["head_target_type"].astype(np.int64)
        return (trunk,), Stencil(head_nbr, types, 2, 0)
    c2d_nbr = arrays["c2d_neighbors"].astype(np.int64)
    types = np.repeat([0, 1], len(c2d_nbr) // 2)
    torus = Torus(*(int(v) for v in arrays["code"]))
    c2d = Stencil(c2d_nbr, types, 2, 0, torus)
    d2c = Stencil(arrays["d2c_neighbors"].astype(np.int64), types, 2, 1, torus)
    return (c2d, d2c), c2d
