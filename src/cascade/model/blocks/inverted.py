"""The inverted block: a step per stencil, the residual on the last step.

A step is stencil conv -> BatchNorm -> 1x1 expand -> act -> 1x1 contract. The stencil
convolution runs at the full width; the expand maps to width * expansion channels. On a code
with one trunk stencil (surface, color) a block is one step. On the BB code it is a
check-to-data step and a data-to-check step; the residual adds the block input on the checks.

The dense float form (the cascade preset) folds its BatchNorms for bf16 inference
(`fold_batchnorm_`). On CUDA its convolution runs on `kernels.conv` (`Step.conv`), and in
training its BatchNorms and 1x1 maps run on `kernels.pointwise.bn_mlp` with a bf16 residual
stream under autocast.

Integer quantization (`qat`, see `model.quant.qat`) needs Monarch maps and depthwise
convolutions. It uses INT8 activations with learned scales, INT8 depthwise weights with one scale
per channel, and INT4 Monarch weights. Every wide requant is a power of two. The depthwise
weights quantize with the running BatchNorm gain folded in, on a grid that makes the depthwise
requant a shift. The activation is the leaky quantizer: it shifts each negative code right by 3.
A residual step multiplies the contract output by the per-channel gamma, adds it to the skip input, and
normalizes the sum with a BatchNorm:

    x' = q(BN(x + gamma * f(x)); s_out)

The sum stays in floating point, so the output rounds once. A step without a residual rounds the
contract output to its grid.

With `Stencil.snap_contract` (the surface and color trunks), the contract rows of a residual
step snap so that the contract accumulator grid is s_skip / 2**j. The integer residual stage
then adds the skip and the accumulator on the DSP58 pre-adder and multiplies once. Without it
(BB), the stage multiplies each term by its own 16-bit mantissa.

In evaluation under quantization, the residual output is one requant of the skip codes and the
branch, as the integer model forms it (`_folded_requant`).
"""

import math
from dataclasses import dataclass

import torch
from torch import nn

from cascade.model import kernels
from cascade.model.blocks import (
    GAMMA_INIT,
    Block,
    ChannelAffine,
    Features,
    activation,
    channel_norm,
    conv_muon_shape,
    stream_dtype,
)
from cascade.model.blocks.pointwise import Monarch, pointwise, pointwise_muon_shapes
from cascade.model.presets import DecoderConfig
from cascade.model.quant.qat import (
    ACT_MAX,
    DW_WEIGHT_MAX,
    ActQuant,
    batch_norm_affine,
    bn_affine,
    quant_rows,
    round_ste,
    round_to_autocast,
    running_gain,
)
from cascade.model.stencil import Stencil, stencil_conv


@dataclass
class StepParams:
    """The parameters of a quantized step (`Step.params`): what the integer export
    (`quant.integer`) and the fused training ops (`kernels.fused`) read.

    weight is the depthwise weight (C, types, kt, taps). The step computes

        x' = out_quant(contract(expand_quant(expand(dw_quant(norm(conv(x, weight)))) + bias)))

    and a residual step adds the skip input to the contract output (rows times gamma) and
    normalizes the sum with post_norm before out_quant. gamma and post_norm are None without a
    residual. `kernel` and `factors` give the training-time grids that both the step and the
    fused ops use.
    """

    stencil: Stencil
    snap_contract: bool
    weight: torch.Tensor
    norm: nn.BatchNorm1d
    dw_quant: ActQuant
    expand: Monarch
    expand_bias: torch.Tensor
    expand_quant: ActQuant
    contract: Monarch
    out_quant: ActQuant
    gamma: torch.Tensor | None
    post_norm: nn.BatchNorm1d | None

    @property
    def residual(self) -> bool:
        return self.post_norm is not None

    def kernel(self, s_in: torch.Tensor) -> torch.Tensor:
        """The depthwise weight (C, types, kt, taps) on its INT8 grid for the input grid s_in,
        one scale per channel.

        The grid holds weight * gain, with the gain of the running statistics of `norm`, as the
        integer path folds it. Each channel scale snaps up so that the depthwise requant
        s_in / s_dw is a power of two (`pow2_snap`). The result divides by the gain again, so
        the BatchNorm that follows sees the scale of the raw weights; in evaluation its running
        gain cancels the division. The gain carries no gradient.
        """
        g = running_gain(self.norm).detach()[:, None]
        factor = s_in / self.dw_quant.scale
        w = self.weight
        return (quant_rows(w.flatten(1) * g, DW_WEIGHT_MAX, factor) / g).view_as(w)

    def factors(self, s_skip: torch.Tensor | None):
        """(f_e, f_c): the factors that the expand and contract row scales snap against.

        f_e = s_z / s_e makes the expand requant a shift. Without a residual, f_c = s_e / s_out
        makes the contract requant a shift. A residual step snaps its contract
        (f_c = s_e / s_skip) only with `snap_contract`.
        """
        s_e = self.expand_quant.scale
        f_e = self.dw_quant.scale / s_e
        if not self.residual:
            return f_e, s_e / self.out_quant.scale
        return f_e, s_e / s_skip if self.snap_contract else None


class Step(nn.Module):
    """Stencil conv -> BatchNorm -> 1x1 expand -> act -> 1x1 contract.

    `weight` is the stencil convolution weight of `stencil_conv`, (types, C, kt, taps, g). With
    QAT the convolution is depthwise (g = 1).
    """

    def __init__(self, c: DecoderConfig, stencil: Stencil, residual: bool):
        super().__init__()
        width, inner = c.width, c.width * c.expansion
        self.qat = c.integer
        self.stencil, self.residual = stencil, residual
        self.snap_contract = stencil.snap_contract
        g, kt, taps = c.group_width, stencil.time_taps, stencil.taps
        w = torch.randn(width, stencil.types, kt, taps, g) / math.sqrt(kt * taps * g)
        self.weight = nn.Parameter(w.transpose(0, 1).contiguous())
        self.register_buffer("neighbors", torch.from_numpy(stencil.neighbors), persistent=False)
        self.register_buffer("target_type", torch.from_numpy(stencil.target_type), persistent=False)
        self.dense = g == width
        self.plan = kernels.conv.plan(stencil) if self.dense else None  # `conv.stencil_conv` tables
        self.norm = nn.BatchNorm1d(width)
        self.expand = pointwise(width, inner, c.monarch, c.monarch_blocks, self.qat)
        self.expand_bias = nn.Parameter(torch.zeros(inner))
        self.contract = pointwise(inner, width, c.monarch, c.monarch_blocks, self.qat)
        if residual:
            self.gamma = nn.Parameter(torch.full((width,), GAMMA_INIT))
            self.post_norm = nn.BatchNorm1d(width)
        if self.qat:
            self.dw_quant = ActQuant()
            self.expand_quant = ActQuant(leaky=True)
            self.out_quant = ActQuant()
        else:
            self.act = activation(c.act)

    def conv(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """x: (B, T, S_in, C), w: (types, C, kt, taps, g). Returns (B, T_out, S_out, C).

        The sum runs in fp32 (fp64 for fp64 x). Under autocast the output values round to the
        autocast dtype, as the kernels store them (`round_to_autocast`). A dense convolution on
        CUDA runs on `conv.stencil_conv`, which reads x and w rounded to the autocast dtype.
        """
        if (out := kernels.conv.stencil_conv(x, w, self.plan)) is not None:
            return out
        dtype = torch.promote_types(x.dtype, torch.float32)
        with torch.autocast(device_type=x.device.type, enabled=False):
            out = stencil_conv(
                x.to(dtype), w.to(dtype), self.stencil, self.neighbors, self.target_type
            )
        return round_to_autocast(out)

    def forward(self, x: Features, skip: Features | None = None) -> Features:
        """x: the convolution input; skip: the residual input, x by default."""
        skip = x if skip is None else skip
        if not self.qat:
            return self._forward_float(x.values, skip.values)
        p = self.params()
        w = p.kernel(x.scale).transpose(0, 1)[..., None]
        dw = self.conv(x.values, w)
        gain, shift = batch_norm_affine(self.norm, dw, (0, 1, 2))
        z = self.dw_quant(dw * gain) + shift
        s_out = self.out_quant.scale
        f_e, f_c = p.factors(skip.scale)
        u = self.expand(z, factor=f_e) + self.expand_bias
        e = self.expand_quant(u)
        if not self.residual:
            # Under autocast the contract output is bf16. The division by the grid scale runs in
            # fp32, as in the kernels.
            m = self.contract(e, factor=f_c)
            y = self.out_quant(m.to(torch.promote_types(m.dtype, torch.float32)))
            if not self.out_quant.rounding:
                return Features(y, s_out)
            return Features(y, s_out, torch.round(y.detach() / s_out.detach()).to(torch.int8))
        m = self.contract(e, row_scale=self.gamma, factor=f_c)
        if not self.training and self.out_quant.rounding:
            return self._folded_requant(skip, m, s_out)
        y = skip.values + m
        gain, shift = batch_norm_affine(self.post_norm, y, (0, 1, 2))
        if not self.out_quant.rounding:
            return Features(self.out_quant(y * gain + shift), s_out)
        # out = clamp(round(y * k + h)) with k = gain / s_out and h = shift / s_out, as the fused
        # ops compute it.
        out = round_ste(y * (gain / s_out) + shift / s_out).clamp(-ACT_MAX - 1, ACT_MAX)
        return Features(out * s_out, s_out, out.detach().to(torch.int8))

    def _forward_float(self, x: torch.Tensor, skip: torch.Tensor) -> Features:
        """The float step. Under autocast the residual output, and so the residual stream
        between blocks, rounds to the autocast dtype; the sum and its BatchNorm run in fp32.

        `pointwise.bn_mlp` runs the BatchNorms and the 1x1 maps where its kernels run. They do
        not store the expanded activation, and they round the residual sum to the stream dtype
        before the post-norm."""
        dw = self.conv(x, self.weight)
        maps = (self.norm, self.expand, self.expand_bias, self.contract, self.act)
        if not self.residual:
            m = kernels.pointwise.bn_mlp(dw, *maps)
            return Features(self.contract(self._hidden(dw)) if m is None else m)
        dtype = stream_dtype(skip)
        out = kernels.pointwise.bn_mlp(dw, *maps, self.gamma, skip, self.post_norm, dtype)
        if out is None:
            y = skip.to(torch.promote_types(skip.dtype, torch.float32))
            y = y + self.contract(self._hidden(dw), row_scale=self.gamma)
            out = channel_norm(self.post_norm, y).to(dtype)
        return Features(out)

    def _hidden(self, dw: torch.Tensor) -> torch.Tensor:
        """act(expand(norm(dw)) + expand_bias)."""
        return self.act(self.expand(channel_norm(self.norm, dw)) + self.expand_bias)

    def _folded_requant(self, skip: Features, m: torch.Tensor, s_out: torch.Tensor) -> Features:
        """Return the evaluation output of the residual step, as the integer path forms it.

        The running statistics and the affine terms of `post_norm` fold into one requant per
        channel c:

            code = clamp(round(x * M_skip[c] + m * M_main[c] + B[c]))

        with x the skip codes, M_skip = s_skip * g / s_out, M_main = g / s_out,
        B = shift / s_out, and (g, shift) the BatchNorm gain and shift. Nothing rounds before
        the sum. In the integer path, m is the Monarch accumulator, and M_main also absorbs the
        accumulator scale.
        """
        pn = self.post_norm
        gain, shift = bn_affine(pn, pn.running_mean, pn.running_var)
        ss = skip.scale
        m_main = gain / s_out
        x = skip.codes.float() if skip.codes is not None else torch.round(skip.values / ss)
        m = m.to(torch.promote_types(m.dtype, torch.float32))
        v = x * (ss * m_main) + m * m_main + shift / s_out
        out = torch.round(v).clamp(-ACT_MAX - 1, ACT_MAX)
        return Features(out * s_out, s_out, out.to(torch.int8))

    @torch.no_grad()
    def fold_batchnorm_(self) -> None:
        """Fold the BatchNorms in place: the convolution norm into the expand map, the post-add
        norm into a per-channel affine. Call it in evaluation mode on a float step."""
        if self.qat:
            raise TypeError("a quantized step folds in its integer export, not here")
        s, b = bn_affine(self.norm, self.norm.running_mean, self.norm.running_var)
        w = self.expand.weight
        self.expand_bias.copy_(self.expand_bias + w @ b)
        w.copy_(w * s)
        self.norm = nn.Identity()
        if self.residual:
            pn = self.post_norm
            self.post_norm = ChannelAffine(*bn_affine(pn, pn.running_mean, pn.running_var))

    def params(self) -> StepParams:
        """The parameters of the quantized step; a float step has none."""
        if not self.qat:
            raise TypeError("a float step has no integer parameters")
        return StepParams(
            self.stencil, self.snap_contract, self.weight[..., 0].transpose(0, 1), self.norm,
            self.dw_quant, self.expand, self.expand_bias, self.expand_quant, self.contract,
            self.out_quant, self.gamma if self.residual else None,
            self.post_norm if self.residual else None,
        )  # fmt: skip


class Inverted(Block):
    """One `Step` per stencil; with `residual`, the last step adds the block input."""

    def __init__(self, c: DecoderConfig, stencils: tuple[Stencil, ...], residual: bool):
        super().__init__()
        last = len(stencils) - 1
        self.steps = nn.ModuleList(
            Step(c, st, residual and i == last) for i, st in enumerate(stencils)
        )

    def forward(self, x: Features) -> Features:
        h = x
        for step in self.steps:
            h = step(h, skip=x if step.residual else None)
        return h

    def muon_shapes(self) -> dict[str, tuple[int, int, int]]:
        shapes = {}
        for i, step in enumerate(self.steps):
            if (view := conv_muon_shape(step.weight)) is not None:
                shapes[f"steps.{i}.weight"] = view
            for name in ("expand", "contract"):
                shapes |= pointwise_muon_shapes(f"steps.{i}.{name}", getattr(step, name))
        return shapes

    def fold_batchnorm_(self) -> None:
        """Fold every BatchNorm of the steps in place (`Step.fold_batchnorm_`)."""
        for step in self.steps:
            step.fold_batchnorm_()

    def params(self) -> list[StepParams]:
        """The `Step.params` of each step, in order."""
        return [step.params() for step in self.steps]
