"""Residual blocks over a stencil.

Every block computes x' = BN(x + gamma * f(x)), where f is the block's main path and gamma a
learned per-channel scale. Block types differ only in f. A block without a residual (the head
step) returns f(x).
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from cascade.model.presets import DecoderConfig
from cascade.model.quant.hardware import LEAKY_SHIFT
from cascade.model.stencil import Stencil

GAMMA_INIT = 0.1


@dataclass
class Features:
    """Activations on a stencil's sites, shape (B, T, S, C).

    Under integer quantization `scale` is the activation grid and `codes` the int8 codes. While
    the scales calibrate, `codes` is None.
    """

    values: torch.Tensor
    scale: torch.Tensor | None = None
    codes: torch.Tensor | None = None


def activation(act: str):
    """The activation function of `act`: "silu" or "leaky" (slope 1/8)."""
    match act:
        case "silu":
            return F.silu
        case "leaky":
            return lambda x: F.leaky_relu(x, 2.0**-LEAKY_SHIFT)
    raise ValueError(f"unknown activation {act!r}")


def stream_dtype(x: torch.Tensor) -> torch.dtype:
    """The dtype of the residual stream at block outputs: the autocast dtype under autocast,
    else fp32 or wider."""
    if torch.is_autocast_enabled(x.device.type):
        return torch.get_autocast_dtype(x.device.type)
    return torch.promote_types(x.dtype, torch.float32)


class ChannelAffine(nn.Module):
    """x * scale + shift per channel (last axis): a BatchNorm folded for inference."""

    def __init__(self, scale: torch.Tensor, shift: torch.Tensor):
        super().__init__()
        self.register_buffer("scale", scale)
        self.register_buffer("shift", shift)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.scale + self.shift


def channel_norm(norm: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Apply a per-channel norm to the last axis of x."""
    return norm(x.reshape(-1, x.shape[-1])).view_as(x)


class Block(nn.Module):
    """Base of every block type. `residual=False` gives the head step."""

    def forward(self, x: Features) -> Features:
        raise NotImplementedError

    def muon_shapes(self) -> dict[str, tuple[int, int, int]]:
        """Map each Muon parameter name to its stack-of-matrices view (groups, rows, cols).

        The view is a reshape of the parameter: rows are outputs and cols are inputs.
        """
        raise NotImplementedError


def conv_muon_shape(weight: torch.Tensor) -> tuple[int, int, int] | None:
    """The Muon view (types * groups, rows, cols) of a stencil convolution weight.

    The weight has the `stencil_conv` layout (types, C, kt, taps, g) with C channels in and out,
    so each group is one (g, kt * taps * g) matrix. A depthwise weight (g = 1) returns None: it
    is not a Muon parameter.
    """
    types, c, kt, taps, g = weight.shape
    return None if g == 1 else (types * c // g, g, kt * taps * g)


def build_block(c: DecoderConfig, stencils: tuple[Stencil, ...], residual: bool) -> Block:
    """Build a block of shape `c.block`."""
    if c.block == "bottleneck":
        from cascade.model.blocks.bottleneck import Bottleneck

        return Bottleneck(c, stencils, residual)
    from cascade.model.blocks.inverted import Inverted

    return Inverted(c, stencils, residual)
