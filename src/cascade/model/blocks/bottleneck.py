"""The bottleneck block: 1x1 down, a stencil convolution per stencil, 1x1 up.

    f(x) = up(act(BN(conv_n(... act(BN(conv_1(act(BN(down(x))))))))))

The stencil convolutions run at the width C, and the residual stream at C * expansion. On CUDA
a dense convolution runs on `kernels.conv.stencil_conv`. In training mode on CUDA, the
BatchNorms run fused with the SiLU and the residual (`kernels.norm`). Elsewhere a dense
convolution on the surface-code grid runs on Conv3d, and every other convolution on
`stencil.stencil_conv`.

The residual sum and its BatchNorm run in fp32. Under autocast the block output rounds to the
autocast dtype, so the residual stream between blocks, and its gradient, is bf16.
"""

import math

import torch
import torch.nn.functional as F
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
from cascade.model.blocks.pointwise import pointwise, pointwise_muon_shapes
from cascade.model.presets import DecoderConfig
from cascade.model.quant.qat import bn_affine
from cascade.model.stencil import Grid, Stencil, stencil_conv


class Bottleneck(Block):
    """Bottleneck block of residual width width = C * expansion and convolution width mid = C.

    The weight of stencil convolution i has the `stencil_conv` layout
    (types, mid, time_taps, taps, g), with g the input channels per group.
    """

    def __init__(self, c: DecoderConfig, stencils: tuple[Stencil, ...], residual: bool):
        super().__init__()
        width, mid, g = c.residual_width, c.width, c.group_width
        self.stencils, self.residual, self.act = stencils, residual, activation(c.act)
        self.dense = g == mid
        self.down = pointwise(width, mid, c.monarch, c.monarch_blocks)
        self.norms = nn.ModuleList(nn.BatchNorm1d(mid) for _ in range(len(stencils) + 1))
        self.convs = nn.ParameterList()
        for i, st in enumerate(stencils):
            bound = 1 / math.sqrt(st.time_taps * st.taps * g)
            w = torch.empty(st.types, mid, st.time_taps, st.taps, g).uniform_(-bound, bound)
            self.convs.append(nn.Parameter(w))
            self.register_buffer(f"neighbors{i}", torch.from_numpy(st.neighbors), persistent=False)
            self.register_buffer(f"types{i}", torch.from_numpy(st.target_type), persistent=False)
            # plan{i}: the tables of `conv.stencil_conv` for stencil i, None without kernels.
            self.add_module(f"plan{i}", kernels.conv.plan(st) if self.dense else None)
        self.conv_biases = nn.ParameterList()  # (types, mid) each, once the norms fold
        self.up = pointwise(mid, width, c.monarch, c.monarch_blocks)
        if residual:
            self.gamma = nn.Parameter(torch.full((width,), GAMMA_INIT))
            self.post_norm = nn.BatchNorm1d(width)

    def conv(self, i: int, h: torch.Tensor) -> torch.Tensor:
        """Stencil convolution i of h (B, T, S, C)."""
        st, w = self.stencils[i], self.convs[i]
        bias = self.conv_biases[i] if len(self.conv_biases) else None
        types = getattr(self, f"types{i}")
        out = kernels.conv.stencil_conv(h, w, getattr(self, f"plan{i}"))
        if out is None and isinstance(st.geometry, Grid) and self.dense:
            return self._conv3d(h, w, bias, st, types)
        if out is None:
            out = stencil_conv(h, w, st, getattr(self, f"neighbors{i}"), types)
        return out if bias is None else out + bias[types]

    @staticmethod
    def _conv3d(h, w, bias, st: Stencil, types: torch.Tensor) -> torch.Tensor:
        """The 3 x 3 grid convolution as one cuDNN Conv3d with an output per target type."""
        b, t, _, c = h.shape
        g = st.geometry
        n_types, c_out, kt = w.shape[:3]
        # Tap k = 3 ky + kx is kernel entry [ky, kx]; (B, T, H, W, C) is channels_last_3d.
        weight = w.permute(0, 1, 4, 2, 3).reshape(n_types * c_out, c, kt, 3, 3)
        x = h.view(b, t, g.h, g.w, c).permute(0, 4, 1, 2, 3)
        out = F.conv3d(x, weight, None if bias is None else bias.flatten(), padding=(st.pad, 1, 1))
        out = out.unflatten(1, (n_types, c_out)).permute(0, 3, 4, 5, 1, 2).flatten(2, 3)
        return out.gather(3, types.view(1, 1, -1, 1, 1).expand(*out.shape[:3], 1, c_out))[
            :, :, :, 0
        ]

    def _norm_act(self, norm: nn.Module, h: torch.Tensor) -> torch.Tensor:
        """act(norm(h)), on `norm.bn_act` where its kernels run."""
        out = kernels.norm.bn_act(h, norm, self.act)
        return self.act(channel_norm(norm, h)) if out is None else out

    def forward(self, x: Features) -> Features:
        h = self._norm_act(self.norms[0], self.down(x.values))
        for i, bn in enumerate(self.norms[1:]):
            h = self._norm_act(bn, self.conv(i, h))
        m = self.up(h)
        if not self.residual:
            return Features(m)
        dtype = stream_dtype(x.values)
        out = kernels.norm.residual_bn(x.values, m, self.gamma, self.post_norm, dtype)
        if out is None:
            out = channel_norm(self.post_norm, x.values + self.gamma * m).to(dtype)
        return Features(out)

    def muon_shapes(self) -> dict[str, tuple[int, int, int]]:
        shapes = pointwise_muon_shapes("down", self.down) | pointwise_muon_shapes("up", self.up)
        for i, w in enumerate(self.convs):
            if (view := conv_muon_shape(w)) is not None:
                shapes[f"convs.{i}"] = view
        return shapes

    @torch.no_grad()
    def _folded(self) -> dict:
        """The weights with every BatchNorm folded in, in evaluation form. The 1x1 maps are dense.

        Keys: down_weight (mid, width), down_bias (mid); conv_weights and conv_biases, one
        (types, mid, time_taps, taps, g) and one (types, mid) per stencil; up_weight
        (width, mid); and with a residual gamma, post_scale and post_shift (width), with
        x' = (x + gamma * f(x)) * post_scale + post_shift.
        """

        def affine(norm: nn.Module, n: int, like: torch.Tensor):
            if isinstance(norm, nn.BatchNorm1d):
                return bn_affine(norm, norm.running_mean, norm.running_var)
            return like.new_ones(n), like.new_zeros(n)

        w = self.down.weight
        s, b = affine(self.norms[0], w.shape[0], w)
        down_bias = b if self.down.bias is None else s * self.down.bias + b
        p = {"down_weight": s[:, None] * w, "down_bias": down_bias, "up_weight": self.up.weight}
        p["conv_weights"], p["conv_biases"] = [], []
        for i, w in enumerate(self.convs):
            s, b = affine(self.norms[i + 1], w.shape[1], w)
            old = (
                self.conv_biases[i] if len(self.conv_biases) else torch.zeros_like(w[:, :, 0, 0, 0])
            )
            p["conv_weights"].append(w * s.view(1, -1, 1, 1, 1))
            p["conv_biases"].append(old * s + b)
        if self.residual:
            pn = self.post_norm
            if isinstance(pn, ChannelAffine):
                s, b = pn.scale, pn.shift
            else:
                s, b = bn_affine(pn, pn.running_mean, pn.running_var)
            p |= {"gamma": self.gamma, "post_scale": s, "post_shift": b}
        return {
            k: [t.clone() for t in v] if isinstance(v, list) else v.clone() for k, v in p.items()
        }

    @torch.no_grad()
    def fold_batchnorm_(self) -> None:
        """Fold every BatchNorm into the layer before it, in place. Call it in evaluation mode."""
        p = self._folded()
        mid, width = p["down_weight"].shape
        self.down = nn.Linear(width, mid, bias=True).to(p["down_weight"])
        self.down.weight.copy_(p["down_weight"])
        self.down.bias.copy_(p["down_bias"])
        for i, w in enumerate(p["conv_weights"]):
            self.convs[i].copy_(w)
        self.conv_biases = nn.ParameterList(nn.Parameter(b) for b in p["conv_biases"])
        self.norms = nn.ModuleList(nn.Identity() for _ in self.norms)
        if self.residual:
            self.post_norm = ChannelAffine(p["post_scale"], p["post_shift"])
