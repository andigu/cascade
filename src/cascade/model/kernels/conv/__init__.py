"""Stencil convolutions on CUDA.

Float training and evaluation (Triton): `plan(stencil)` holds the tables of a dense stencil, and
`stencil_conv(x, w, plan)` runs the convolution of `stencil.stencil_conv` on them. A stencil on
a `stencil.Torus` runs `bb.bb_conv`; every other stencil runs `stencil.stencil_conv`.

Rapids training (CUDA C++, NVRTC): the depthwise convolution of INT8 codes with its batch
statistics (`conv_stats`), and its adjoint with the kernel gradient (`conv_backward`). The stencil
travels as `geom` = [kind, a, b, shift]: kind GRID is the surface grid with (a, b) = (H, W);
kind TANNER is the BB torus with (a, b) = (l, m) and the time shift of `tanner` (0: check to
data, -1: data to check); kind HEX is the color tile lattice of `hex` with a = d. The head step
of the surface and color codes runs the kernels of `head`.
"""

import numpy as np
import torch
from torch import nn

from cascade.model.kernels import TRITON, runtime
from cascade.model.stencil import Grid, Hex, Stencil, Torus, conv_geometry

if TRITON:
    from cascade.model.kernels.conv import bb, grid, hex, stencil, tanner

GRID, TANNER, HEX = 0, 1, 2


class Lattice(nn.Module):
    """The torus geometry of a BB stencil for `bb.bb_conv`: l, m, src, pad, and the lattice
    offsets `deltas` (2, 2 taps) int32, dl then dm of each (type, tap) entry
    (`stencil.conv_geometry`)."""

    def __init__(self, st: Stencil):
        super().__init__()
        self.l, self.m = st.geometry.l, st.geometry.m
        self.src, dl, dm = conv_geometry(st, self.l, self.m)
        self.pad = st.pad
        deltas = torch.from_numpy(np.stack([dl.ravel(), dm.ravel()]))
        self.register_buffer("deltas", deltas, persistent=False)


def plan(st: Stencil) -> nn.Module | None:
    """The tables of `stencil_conv` for a dense convolution on `st`, or None without Triton."""
    if not TRITON:
        return None
    if isinstance(st.geometry, Torus) and st.time_taps == 2:
        return Lattice(st)
    return stencil.Plan(st)


def stencil_conv(x: torch.Tensor, w: torch.Tensor, p: nn.Module | None) -> torch.Tensor | None:
    """The dense stencil convolution of x (B, T, S_in, C) by w (types, C_out, kt, taps, C), or
    None where the kernels do not run: no plan, a CPU tensor, fp64, or `runtime.available` false.

    Under autocast the kernels read x rounded to the autocast dtype and write that dtype.
    """
    if p is None or not x.is_cuda or x.dtype == torch.float64 or not runtime.available():
        return None
    if torch.is_autocast_enabled("cuda"):
        x = x.to(torch.get_autocast_dtype("cuda"))
    if isinstance(p, Lattice):
        return bb.bb_conv(x, w, p.deltas, p.l, p.m, p.src, p.pad)
    return stencil.stencil_conv(x, w, p)


def geom(st: Stencil) -> list[int]:
    """The stencil `st` as `geom`: [kind, a, b, time shift]."""
    match st.geometry:
        case Grid(h, w):
            return [GRID, h, w, 0]
        case Hex(d):
            return [HEX, d, 0, 0]
        case Torus(l, m):
            return [TANNER, l, m, -st.pad]
    raise ValueError("the depthwise kernels need a grid, torus or hex stencil")


def depthwise_supports(st: Stencil, c: int) -> bool:
    """Return True when the depthwise kernel of the stencil `st` runs C channels: a width of
    `grid.WIDTHS` on the grid; on the torus, whole blocks of `tanner.CHANNEL_BLOCK` channels and
    two frames of a block in static shared memory (`tanner.fits`); multiples of 8 on the color
    tiles."""
    match st.geometry:
        case Grid():
            return c in grid.WIDTHS
        case Torus():
            return c % tanner.CHANNEL_BLOCK == 0 and tanner.fits(len(st.neighbors))
        case Hex():
            return c % 8 == 0
    return False


def _grid_view(t: torch.Tensor, geom) -> torch.Tensor:
    """(B, T, S, C) as (B, T, H, W, C) for the grid kernels."""
    _, h, w, _ = geom
    return t.view(*t.shape[:2], h, w, t.shape[-1])


def conv_stats(codes, kernel, geom):
    """(dw (bf16), per-program (sum, sum of squares) of dw): the stencil convolution of the
    codes."""
    kind, a, b, shift = geom
    if kind == GRID:
        dw, stats = grid.conv_stats(_grid_view(codes, geom), kernel)
        return dw.view(*codes.shape[:2], -1, codes.shape[-1]), stats
    if kind == HEX:
        return hex.conv_stats(codes, kernel, a)
    return tanner.conv_stats(codes, kernel, a, b, shift)


def conv_backward(g_dw, kernel, dw, alpha, beta, codes, add, geom, prev=None):
    """(dx, g_kernel): add plus the adjoint convolution of g_dw + alpha + beta * dw, and the
    kernel gradient of the convolution of the codes (not yet times s_in).

    With prev (a torus step with add; see `tanner.conv_backward_post`), the list ends with the
    post-norm sums of the previous block.
    """
    kind, a, b, shift = geom
    if prev is not None:
        assert kind == TANNER and add is not None
        return tanner.conv_backward_post(
            g_dw, kernel, dw, alpha, beta, codes, a, b, shift, add, *prev
        )
    if kind == GRID:
        v = lambda t: _grid_view(t, geom)
        dx, part = grid.conv_backward(v(g_dw), kernel, v(dw), alpha, beta, v(add), v(codes))
        return dx.view(codes.shape), part.sum(0)
    if kind == HEX:
        return hex.conv_backward(g_dw, kernel, dw, alpha, beta, codes, a, add)
    return tanner.conv_backward(g_dw, kernel, dw, alpha, beta, codes, a, b, shift, add)
