"""The tail: features per site (B, T, S, C) to one logit per logical, (B, K).

The pool sums each logical's sites. Each round's pooled features pass through a Linear and the
activation, then a Linear without bias from C down to the GRU input size P when P < C, then a
GRU. The readout maps the GRU state after the last round to the logit. The GRU state carries
the earlier rounds; no other round has a logit.

Every logical shares the weights. The products run in the autocast dtype under autocast, except
with the table GRU of the integer datapath, and in the weights' dtype otherwise; the logits
come out in the weights' dtype. On CUDA, the GRU runs on the kernels of `kernels.tail`.
"""

import math
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn

from cascade.model import kernels
from cascade.model.blocks import activation
from cascade.model.quant.qat import SIG_TABLE, TANH_TABLE, lut_sigmoid, lut_tanh


class TailParams(NamedTuple):
    """The weights of the tail (`Tail.params`): what the integer export (`quant.integer`) and
    the fused BB tail (`kernels.fused`) read.

    The readout weight holds the readout scale, so the readout is a plain linear map. down_weight
    is None without `down`; the table GRU has its sig_table and tanh_table, the exact GRU None.
    """

    pre_weight: torch.Tensor
    pre_bias: torch.Tensor
    down_weight: torch.Tensor | None
    gru_weight_ih: torch.Tensor
    gru_weight_hh: torch.Tensor
    gru_bias_ih: torch.Tensor
    gru_bias_hh: torch.Tensor
    readout_weight: torch.Tensor
    readout_bias: torch.Tensor
    sig_table: torch.Tensor | None
    tanh_table: torch.Tensor | None


class Tail(nn.Module):
    """The tail. The readout multiplies its input by readout_base / hidden, the muP output
    multiplier, so the readout scale is 1 at the GRU width readout_base.

    `gru_input` is the GRU input size P (None = width). With P < width, `down` maps the
    activated pool sums to P; otherwise `down` is None.
    """

    def __init__(
        self,
        width: int,
        hidden: int,
        act: str,
        lut: bool,
        readout_base: int,
        gru_input: int | None = None,
    ):
        super().__init__()
        p = width if gru_input is None else gru_input
        self.pre = nn.Linear(width, width)
        self.act = activation(act)
        # No bias: the GRU input biases absorb it.
        self.down = nn.Linear(width, p, bias=False) if p < width else None
        self.gru = GRU(p, hidden, lut=lut)
        self.readout = nn.Linear(hidden, 1)
        self.readout_scale = readout_base / hidden
        # muP init: the weight and bias draw from U(-1/sqrt(base), 1/sqrt(base)).
        with torch.no_grad():
            self.readout.weight.mul_(math.sqrt(hidden / readout_base))
            self.readout.bias.mul_(math.sqrt(hidden / readout_base))

    def readout_weight(self) -> torch.Tensor:
        """The readout weight (1, hidden) with the readout scale folded in."""
        return self.readout.weight * self.readout_scale

    def forward(
        self,
        u: torch.Tensor,
        pool_weight: torch.Tensor | None = None,
        h0: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the logits (B, K) and the final GRU state (B K, hidden) of features u.

        u (B, T, S, C) holds features per site. The pool sums the sites into K logicals:
        pooled = pool_weight @ u per round, with pool_weight (K, S). pool_weight None means that
        u holds pooled features (S = K). The pool and the Linear commute, so the Linear runs
        on the S sites before the pool, and the bias joins after it.

        The GRU starts at the state h0 (B K, hidden), zero by default. A stream of windows
        passes each window's final state as the next window's h0.
        """
        b, dtype = u.shape[0], self.dtype(u)
        cast = lambda w: w.to(dtype)
        with torch.autocast(device_type=u.device.type, enabled=False):
            x = u.to(dtype)
            if pool_weight is None:
                pre = F.linear(x.transpose(1, 2), cast(self.pre.weight), cast(self.pre.bias))
            else:
                v = x @ cast(self.pre.weight).T
                pre = torch.einsum("ks,btsp->bktp", cast(pool_weight), v) + cast(self.pre.bias)
            x = self.act(pre.flatten(0, 1))
            if self.down is not None:
                x = x @ cast(self.down.weight).T
            h = kernels.tail.last_state(self.gru, x, h0)
            if h is None:
                h = self.gru(x, h0)[:, -1]
            return self._readout(h, b), h

    def dtype(self, u: torch.Tensor) -> torch.dtype:
        """The dtype of the tail's products: the autocast dtype under autocast, except for the
        table GRU, and the dtype of the weights otherwise."""
        dev = u.device.type
        if not self.gru.lut and torch.is_autocast_enabled(dev):
            return torch.get_autocast_dtype(dev)
        return self.pre.weight.dtype

    def _readout(self, h: torch.Tensor, b: int) -> torch.Tensor:
        """The logits (B, K) of the final GRU states h (B K, hidden), in the weights' dtype."""
        w = self.readout_weight()
        return F.linear(h.to(w.dtype), w, self.readout.bias).view(b, -1)

    def params(self) -> TailParams:
        """The weights of the tail, with their gradients."""
        gru = self.gru
        return TailParams(
            self.pre.weight, self.pre.bias, None if self.down is None else self.down.weight,
            gru.weight_ih, gru.weight_hh, gru.bias_ih, gru.bias_hh, self.readout_weight(),
            self.readout.bias, *((gru.sig_table, gru.tanh_table) if gru.lut else (None, None)),
        )  # fmt: skip

    def muon_shapes(self) -> dict[str, tuple[int, int, int]]:
        h = self.gru.hidden_size
        down = {} if self.down is None else {"down.weight": (1, *self.down.weight.shape)}
        return down | {
            "pre.weight": (1, *self.pre.weight.shape),
            "gru.weight_ih": (3, h, self.gru.weight_ih.shape[1]),
            "gru.weight_hh": (3, h, h),
        }


class GRU(nn.Module):
    """GRU in the arithmetic order of the integer datapath.

    Gate rows are r, z, n, as in torch.nn.GRU:
        r = sig(W_ir x + b_ir + W_hr h + b_hr)
        z = sig(W_iz x + b_iz + W_hz h + b_hz)
        n = tanh(W_in x + b_in + r * (W_hn h + b_hn))
        h' = n + z * (h - n)
    With `lut`, sigmoid and tanh are the table
    functions of `quant.qat`; their gradient is the exact one.
    """

    def __init__(self, input_size: int, hidden_size: int, lut: bool):
        super().__init__()
        self.hidden_size = hidden_size
        self.lut = lut
        bound = 1 / math.sqrt(hidden_size)
        self.weight_ih = nn.Parameter(
            torch.empty(3 * hidden_size, input_size).uniform_(-bound, bound)
        )
        self.weight_hh = nn.Parameter(
            torch.empty(3 * hidden_size, hidden_size).uniform_(-bound, bound)
        )
        self.bias_ih = nn.Parameter(torch.empty(3 * hidden_size).uniform_(-bound, bound))
        self.bias_hh = nn.Parameter(torch.empty(3 * hidden_size).uniform_(-bound, bound))
        if lut:
            self.register_buffer("sig_table", SIG_TABLE.clone(), persistent=False)
            self.register_buffer("tanh_table", TANH_TABLE.clone(), persistent=False)

    def forward(self, x: torch.Tensor, h0: torch.Tensor | None = None) -> torch.Tensor:
        """x: (B, T, input). Returns the hidden state of every round, (B, T, hidden).

        The state starts at h0 (B, hidden), zero by default.
        """
        if (out := kernels.tail.gru_scan(self, x, h0)) is not None:
            return out
        if self.lut:
            sig = lambda v: lut_sigmoid(v, self.sig_table)
            tanh = lambda v: lut_tanh(v, self.tanh_table)
        else:
            sig, tanh = torch.sigmoid, torch.tanh
        w_ih, b_ih, w_hh, b_hh = (
            w.to(x.dtype) for w in (self.weight_ih, self.bias_ih, self.weight_hh, self.bias_hh)
        )
        a = (x @ w_ih.T + b_ih).chunk(3, dim=-1)
        h = x.new_zeros(x.shape[0], self.hidden_size) if h0 is None else h0
        out = []
        for t in range(x.shape[1]):
            c_r, c_z, c_n = (h @ w_hh.T + b_hh).chunk(3, dim=-1)
            r = sig(a[0][:, t] + c_r)
            z = sig(a[1][:, t] + c_z)
            n = tanh(a[2][:, t] + r * c_n)
            h = n + z * (h - n)
            out.append(h)
        return torch.stack(out, dim=1)
