"""Quantization-aware training: the number grids of the integer datapath.

- The weight quantizers (`quant_rows`, `quant_monarch`) and `ActQuant` hold the integer grids.
- `pow2_snap` makes every wide requant a power of two, so the integer requant is a shift.
- The lookup tables give the table sigmoid and tanh of the integer GRU.
- `bn_affine` and `batch_norm_affine` compute BatchNorm as a per-channel gain and shift.

Every weight rounds to its INT8 or INT4 grid in the forward pass. Every activation that the
integer datapath stores as INT8 rounds to its grid with a learned scale. Gradients pass each
rounding unchanged (straight-through). BatchNorm uses batch statistics in training and running
statistics in evaluation.
"""

from decimal import Decimal, localcontext
from fractions import Fraction

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from cascade.model.quant.hardware import LEAKY_SHIFT, SIG_FRAC, TANH_FRAC

ACT_MAX = 127
DW_WEIGHT_MAX = 127  # depthwise weights: INT8
PW_WEIGHT_MAX = 7  # Monarch weights: INT4 in [-7, 7]
# Scale initialization: this quantile of |x| on the first batch maps to 127.
INIT_QUANTILE = 0.9999


def round_ste(x: torch.Tensor) -> torch.Tensor:
    """Round to nearest; the gradient passes unchanged."""
    return x + (torch.round(x) - x).detach()


def round_monarch(x: torch.Tensor) -> torch.Tensor:
    """Codes of x on the INT4 Monarch grid [-7, 7]; the gradient passes as is."""
    return round_ste(x).clamp(-PW_WEIGHT_MAX, PW_WEIGHT_MAX)


def _round_bf16_bits(x: torch.Tensor) -> torch.Tensor:
    """fp32 x rounded to the nearest bf16 value (ties to even), as fp32, by integer math on the bits."""
    bits = x.view(torch.int32)
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) & -65536).view(torch.float32)


class _RoundBF16(torch.autograd.Function):
    """x.to(torch.bfloat16).float() of an fp32 x, with the gradient rounded the same way."""

    @staticmethod
    def forward(ctx, x):
        return _round_bf16_bits(x)

    @staticmethod
    def backward(ctx, g):
        return _round_bf16_bits(g)


def round_to(x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """x.to(dtype).to(x.dtype): x with its values rounded to `dtype`, and its gradient too.

    torch.compile removes a pair of casts fp32 -> bf16 -> fp32, so the pair does not round
    there. For fp32 x and bf16, this function rounds on the float bits instead, and the compiled
    model rounds as the eager model does.
    """
    if x.dtype == torch.float32 and dtype == torch.bfloat16:
        return _RoundBF16.apply(x)
    return x.to(dtype).to(x.dtype)


def round_to_autocast(out: torch.Tensor) -> torch.Tensor:
    """fp32 `out` with its values rounded to the autocast dtype; the gradient stays fp32.

    The fused kernels store the depthwise output in the autocast dtype, and they add the
    gradient through the BatchNorm statistics to it in fp32.
    """
    dev = out.device.type
    if not torch.is_autocast_enabled(dev):
        return out
    return out + (round_to(out, torch.get_autocast_dtype(dev)) - out).detach()


# (integer dtype of the same width, mantissa bits, exponent bias) of each float dtype.
_FLOAT_BITS = {torch.float32: (torch.int32, 23, 127), torch.float64: (torch.int64, 52, 1023)}


def _exponent_mantissa(y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Unbiased exponent field and mantissa field of a positive normal float32 or float64."""
    int_dtype, mbits, bias = _FLOAT_BITS[y.dtype]
    bits = y.view(int_dtype)
    return (bits >> mbits) - bias, bits & ((1 << mbits) - 1)


def floor_log2(y: torch.Tensor) -> torch.Tensor:
    """floor(log2(y)) of a positive normal float, read from its exponent field (exact)."""
    return _exponent_mantissa(y)[0]


def exp2_int(e: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """2**e of an integer tensor e as a float of `dtype`, built from its bits (exact)."""
    int_dtype, mbits, bias = _FLOAT_BITS[dtype]
    return ((e.to(int_dtype) + bias) << mbits).view(dtype)


def pow2_snap(scale: torch.Tensor, factor: torch.Tensor) -> torch.Tensor:
    """Smallest scale' >= scale with scale' * factor a power of two.

    A wide requant multiplies by s_in * s_row / s_out. With factor = s_in / s_out, the snapped
    row scale makes that multiplier a power of two, so the integer requant is a shift. The
    exponent ceil(log2(scale * factor)) comes from the float bits, so it is exact on every
    platform.
    """
    y = scale * factor
    e, mantissa = _exponent_mantissa(y)
    return exp2_int(e + (mantissa != 0).to(e.dtype), y.dtype) / factor


def exp_f32(x: float) -> float:
    """exp(x), correctly rounded to float32 (nearest, ties to even), as a Python float.

    The `decimal` module evaluates exp in software and rounds it correctly, so the result is
    the same on every platform. Library exp functions can differ in the last bit.
    """
    with localcontext() as ctx:
        ctx.prec = 50
        v = Fraction(Decimal(x).exp())
    c = np.float32(float(v))
    candidates = [np.nextafter(c, np.float32(-np.inf)), c, np.nextafter(c, np.float32(np.inf))]
    # Nearest candidate; on a tie, the one with an even mantissa.
    best = min(
        candidates,
        key=lambda f: (abs(Fraction(float(f)) - v), int(np.array(f).view(np.int32)) & 1),
    )
    return float(best)


def row_scale(w: torch.Tensor, qmax: int, factor: torch.Tensor | None = None) -> torch.Tensor:
    """Scale of each row (last axis) of `w` on a symmetric grid [-qmax, qmax], shape (..., 1).

    With `factor` (broadcast against the rows), each row scale snaps up with `pow2_snap`.
    """
    scale = (w.abs().amax(-1, keepdim=True) / qmax).clamp(min=1e-12)
    return scale if factor is None else pow2_snap(scale, factor)


def quant_rows(w: torch.Tensor, qmax: int, factor: torch.Tensor | None = None) -> torch.Tensor:
    """Round each row (last axis) of `w` to a symmetric grid with its own scale (see `row_scale`)."""
    scale = row_scale(w.detach(), qmax, None if factor is None else factor.detach())
    return round_ste(w / scale).clamp(-qmax, qmax) * scale


def monarch_shuffle(t: torch.Tensor, nblocks: int) -> torch.Tensor:
    """Monarch shuffle on the last two axes (nblocks, n) -> (nblocks, n')."""
    return t.transpose(-1, -2).reshape(*t.shape[:-2], nblocks, -1)


def quant_monarch(w1: torch.Tensor, w2: torch.Tensor, factor: torch.Tensor | None = None):
    """INT4 grid for both Monarch factors, as the integer datapath stores them.

    The codes lie in [-7, 7] with row scale absmax / 7. Each row of `w1` has its own scale. The
    shuffle sends each row of `w1` to one column of `w2`, so that row scale multiplies the column
    before `w2` is quantized row by row. The result is the pair of dequantized factors.
    `factor` (s_in / s_out) snaps the row scales of `w2` with `pow2_snap`.
    """
    nb = w1.shape[0]
    s1 = row_scale(w1.detach(), PW_WEIGHT_MAX)
    w1q = round_monarch(w1 / s1) * s1
    col = monarch_shuffle(s1[..., 0], nb)[:, None, :]
    return w1q, quant_rows(w2 * col, PW_WEIGHT_MAX, factor) / col


def _table(fn, step: int) -> torch.Tensor:
    """1024-entry fp32 table of fn on [-512/step, 511/step] in steps of 1/step."""
    x = (np.arange(1024, dtype=np.float64) - 512) / step
    return torch.from_numpy(fn(x).astype(np.float32))


# The integer GRU evaluates sigmoid and tanh by table lookup. The input rounds (half to even)
# to a grid of 1/64 for sigmoid and 1/128 for tanh and saturates at the table ends.
SIG_STEP, TANH_STEP = 1 << SIG_FRAC, 1 << TANH_FRAC
SIG_TABLE = _table(lambda x: 1 / (1 + np.exp(-x)), SIG_STEP)
TANH_TABLE = _table(np.tanh, TANH_STEP)


def lut(x: torch.Tensor, table: torch.Tensor, step: int) -> torch.Tensor:
    """Table value of the fp32 input x."""
    idx = torch.round(x * step).clamp(-512, 511).long() + 512
    return table.to(x.device)[idx]


def lut_sigmoid(x: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    """Table sigmoid forward; the gradient of the exact sigmoid backward."""
    s = torch.sigmoid(x)
    return s + (lut(x, table, SIG_STEP) - s).detach()


def lut_tanh(x: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    """Table tanh forward; the gradient of the exact tanh backward."""
    t = torch.tanh(x)
    return t + (lut(x, table, TANH_STEP) - t).detach()


def bn_affine(
    bn: nn.Module, mean: torch.Tensor, var: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (gain, shift) with bn(y) = gain * y + shift, per channel, for statistics (mean, var)."""
    gain = bn.weight / torch.sqrt(var + bn.eps)
    return gain, bn.bias - mean * gain


@torch.library.custom_op("cascade::running_gain", mutates_args=())
def _running_gain(weight: torch.Tensor, var: torch.Tensor, eps: float) -> torch.Tensor:
    return weight / torch.sqrt(var + eps)


@_running_gain.register_fake
def _(weight, var, eps):  # the fake takes the op's arguments
    return torch.empty_like(weight)


def running_gain(bn: nn.Module) -> torch.Tensor:
    """Return the BatchNorm gain of the running statistics, without a gradient.

    The gain comes from one custom op, so torch.compile saves the gain for the backward and does
    not recompute it there from `running_var`, which `update_running_stats` changes in between.
    """
    return _running_gain(bn.weight.detach(), bn.running_var, bn.eps)


def update_running_stats(bn: nn.Module, mean: torch.Tensor, var: torch.Tensor, n: float) -> None:
    """Move the running statistics toward the batch statistics of n values per channel.

    `var` is the biased variance; the running variance takes the unbiased one.
    """
    with torch.no_grad():
        bn.running_mean.lerp_(mean, bn.momentum)
        bn.running_var.lerp_(var * n / max(n - 1, 1), bn.momentum)
        bn.num_batches_tracked += 1


def batch_norm_affine(bn: nn.Module, y: torch.Tensor, dims) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (gain, shift) with bn(y) = gain * y + shift, per channel.

    Training uses batch statistics and updates the running statistics. Evaluation uses the
    running statistics.
    """
    if bn.training:
        y32 = y.to(torch.promote_types(y.dtype, torch.float32))
        mean, var = y32.mean(dims), y32.var(dims, unbiased=False)
        update_running_stats(bn, mean, var, y.numel() / mean.numel())
    else:
        mean, var = bn.running_mean, bn.running_var
    return bn_affine(bn, mean, var)


class ActQuant(nn.Module):
    """Round an activation to an INT8 grid with a learned scale.

    The scale is exp(log_scale). The codes are [-128, 127]. The decoder's `init_scales` sets
    the first value.

    With `leaky`, the quantizer is the leaky activation of the integer datapath. It reads the
    pre-activation x, rounds it to the grid, and shifts a negative code right by LEAKY_SHIFT
    (a floor):

        r = clamp(round(x / s), -128 * 2**LEAKY_SHIFT, 127)
        code = floor(r / 2**LEAKY_SHIFT) where r < 0, else r

    The lower clamp makes the codes [-128, 127], as the integer clamp after the shift does. The
    gradient passes both roundings unchanged, so it is 1 where x >= 0 and 2**-LEAKY_SHIFT where
    x < 0, inside the clamp.
    """

    def __init__(self, leaky: bool = False):
        super().__init__()
        self.leaky = leaky
        self.log_scale = nn.Parameter(torch.zeros(()))
        self.calibration = None  # a list while the decoder's init_scales runs

    @property
    def scale(self) -> torch.Tensor:
        return self.log_scale.exp()

    def export_scale(self) -> float:
        """Return the scale of the integer models: exp(log_scale), correctly rounded to float32.

        `scale` evaluates exp in float32 with the device's library, which can differ in the
        last bit between platforms.
        """
        return exp_f32(float(self.log_scale.detach()))

    @property
    def rounding(self) -> bool:
        """True when forward rounds to the grid: no calibration running."""
        return self.calibration is None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.calibration is not None:
            if self.leaky:
                # The scale maps the activation, not the pre-activation, to 127.
                x = F.leaky_relu(x, 2.0**-LEAKY_SHIFT)
            v = x.detach().abs().flatten().float()
            v = v[torch.randint(0, v.numel(), (min(v.numel(), 1 << 20),), device=v.device)]
            self.calibration.append(v.quantile(INIT_QUANTILE))
            return x
        s = self.scale
        if self.leaky:
            r = round_ste(x / s).clamp((-ACT_MAX - 1) << LEAKY_SHIFT, ACT_MAX)
            v = torch.where(x.detach() < 0, r * 2.0**-LEAKY_SHIFT, r)
            return (v + (torch.floor(v) - v).detach()) * s
        return round_ste(x / s).clamp(-ACT_MAX - 1, ACT_MAX) * s
