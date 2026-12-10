"""The 1x1 maps of a block: a dense map or a Monarch map. Both take an optional `row_scale`."""

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from cascade.model.quant.qat import quant_monarch, round_to


class Linear(nn.Linear):
    """Dense map without a bias. `row_scale` multiplies the weight's output rows."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__(in_features, out_features, bias=False)

    def forward(self, x: torch.Tensor, row_scale: torch.Tensor | None = None) -> torch.Tensor:
        w = self.weight if row_scale is None else self.weight * row_scale[:, None]
        return F.linear(x, w)


def pointwise(
    in_features: int, out_features: int, monarch: bool, nblocks: int | None, quant: bool = False
) -> nn.Module:
    """A Monarch map with `nblocks` blocks if `monarch`, else a dense `Linear`.

    `quant` puts the Monarch weights on their INT4 grid.
    """
    if monarch:
        return Monarch(in_features, out_features, nblocks, quant)
    return Linear(in_features, out_features)


def pointwise_muon_shapes(prefix: str, m: nn.Module) -> dict[str, tuple[int, int, int]]:
    """The Muon views of the weights of a `pointwise` map, by parameter name."""
    if isinstance(m, Monarch):
        return {f"{prefix}.w1": tuple(m.w1.shape), f"{prefix}.w2": tuple(m.w2.shape)}
    return {f"{prefix}.weight": (1, *m.weight.shape)}


def balanced_nblocks(n: int) -> int:
    """Return the divisor of `n` that is closest to sqrt(n) from below."""
    a = math.isqrt(n)
    while n % a:
        a -= 1
    return a


class Monarch(nn.Module):
    """Pointwise map made of two block-diagonal factors and a channel shuffle.

    `w1` has shape (nblocks, mid/nblocks, in/nblocks) and `w2` has shape
    (nblocks, out/nblocks, mid/nblocks). The inputs are channel-last. Each factor block is a
    separate matrix for the optimizer.

    nblocks defaults to `balanced_nblocks(mid)` with mid = min(in, out). A given `nblocks` must
    divide in, out, and mid. The shuffle connects every output to every input only when
    mid/nblocks >= nblocks. With `quant`, the weights take the INT4 grid of `quant_monarch`.
    """

    def __init__(self, in_features: int, out_features: int, nblocks: int | None, quant: bool):
        super().__init__()
        mid = min(in_features, out_features)
        self.nblocks = nb = balanced_nblocks(mid) if nblocks is None else nblocks
        if in_features % nb or out_features % nb or mid % nb:
            raise ValueError(f"{nb} Monarch blocks do not divide {in_features} -> {out_features}")
        self.quant = quant
        self.w1 = nn.Parameter(
            torch.randn(nb, mid // nb, in_features // nb) / math.sqrt(in_features // nb)
        )
        self.w2 = nn.Parameter(
            torch.randn(nb, out_features // nb, mid // nb) / math.sqrt(mid // nb)
        )
        i1, i2 = monarch_paths(self.w1.shape, self.w2.shape)
        self.register_buffer("paths1", i1, persistent=False)
        self.register_buffer("paths2", i2, persistent=False)
        # The zeros appended to each flattened factor: one per padded path (see `monarch_paths`).
        self.zeros = max(1, int(i1.max()) + 1 - self.w1.numel())

    def factors(self, row_scale: torch.Tensor | None = None, factor: torch.Tensor | None = None):
        """(w1, w2) with `row_scale` multiplied into the output rows of w2, on the INT4 grid."""
        nb = self.w2.shape[0]
        w2 = self.w2 if row_scale is None else self.w2 * row_scale.view(nb, -1, 1)
        return quant_monarch(self.w1, w2, factor) if self.quant else (self.w1, w2)

    def forward(self, x, row_scale=None, factor=None) -> torch.Tensor:
        return x @ self.dense(row_scale, factor)

    def dense(
        self, row_scale: torch.Tensor | None = None, factor: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Return the Monarch product as one (in, out) matrix, built by gathers.

        Each dense entry is a sum of K (at most 2) products of factor entries. Under autocast
        the factors round to the autocast dtype first and the result rounds to it last, as
        matrix products do; the products and sums run in fp32.
        """
        w1, w2 = self.factors(row_scale, factor)
        dev = w1.device.type
        cast = torch.is_autocast_enabled(dev)
        dtype = torch.get_autocast_dtype(dev) if cast else w1.dtype
        with torch.autocast(device_type=dev, enabled=False):
            z = self.zeros
            f1 = F.pad(round_to(w1, dtype).flatten(), (0, z))
            f2 = F.pad(round_to(w2, dtype).flatten(), (0, z))
            return (f1[self.paths1] * f2[self.paths2]).sum(-1).to(dtype)


def monarch_paths(shape1, shape2) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather tables (I1, I2) of shape (in, out, K) with dense = sum_k w1[I1] * w2[I2].

    I1 and I2 index the flattened factors of shapes shape1 and shape2. Entry (i, o) of the dense
    matrix is the sum of the products along the Monarch paths from input i to output o, in
    order of the mid channel. A pair with fewer than K paths pads with indices past the factor:
    pad j selects appended zero j. Distinct pad indices keep the scatter of the gather's
    backward free of one hot index.
    """
    nb, mo, ib = shape1  # blocks, mid per block, input per block
    ob, mb = shape2[1:]  # output per block, mid per block after the shuffle
    n_in = nb * ib
    n = np.arange(n_in)
    # d1[n, b, o]: the w1 index that the first factor puts at (input n, block b, mid o), or -1.
    d1 = -np.ones((n_in, nb, mo), dtype=np.int64)
    d1[n, n // ib] = (n // ib * mo)[:, None] * ib + np.arange(mo) * ib + (n % ib)[:, None]
    sh = d1.transpose(0, 2, 1).reshape(n_in, nb, mb)  # monarch_shuffle
    valid = sh >= 0
    k = int(valid.sum(-1).max())
    mid = np.argsort(~valid, axis=-1, kind="stable")[..., :k]  # (n_in, nb, k): the valid i first
    ok = np.take_along_axis(valid, mid, -1)
    a = np.take_along_axis(sh, mid, -1)
    out = np.arange(nb)[:, None] * ob + np.arange(ob)  # (nb, ob)
    i1 = np.where(ok[:, :, None], a[:, :, None], -1).repeat(ob, 2).reshape(n_in, nb * ob, k)
    i2 = np.where(ok[:, :, None], out[None, :, :, None] * mb + mid[:, :, None], -1)
    i2 = i2.reshape(n_in, nb * ob, k)
    pad = i1 < 0
    i1[pad] = nb * mo * ib + np.arange(pad.sum())
    i2[pad] = nb * ob * mb + np.arange(pad.sum())
    return torch.from_numpy(i1), torch.from_numpy(i2)
