"""Stencils: which input sites and frames each output site of a convolution reads.

Output site s in frame t reads input site `neighbors[s, k]` in frame t + kt - pad, for each
spatial tap k and time tap kt. A neighbor of -1, or a frame outside the stream, reads zero. Each
output site has a target type, and each type has its own kernel. T input frames give
T + 2 * pad - time_taps + 1 output frames.

| Code | Stencil | Taps k | Types | Time taps | pad |
|--|--|--|--|--|--|
| surface | trunk | 3 x 3 window, k = 3 ky + kx | X / Z site (checkerboard) | 3 | 1 |
| surface | head | 2 x 2 checks of a data qubit, k = 2 ky + kx | data-qubit parity | 2 | 0 |
| BB | check to data | the 6 checks of a data qubit | L / R data | 2 | 0 |
| BB | data to check | the 6 data qubits of a check | X / Z check | 2 | 1 |
| color | trunk | the tile and its 6 neighbor tiles | one type | 3 | 1 |
| color | head | the 3 tiles of a data qubit | sublattice | 2 | 0 |

The trunk sites are the input sites of the decoder, read from the cells of
`cascade.layout.input_layout`. Surface: every cell of the (d + 1) x (d + 1) check grid,
y * (d + 1) + x, the cells without a check included. BB: the checks, in code order. Color: the
tiles, in the order of their first check. The head sites are the data qubits in the support of
some logical.

BB taps follow the term order of the code: tap k < 3 of an X check reads its L data qubit through
A_{k+1}, and tap k >= 3 its R data qubit through B_{k-2}.
"""

from dataclasses import dataclass

import numpy as np
import torch

from cascade.layout import Layout, input_layout
from cascade.simulate.codes import BivariateBicycle, Code, SurfaceCode
from cascade.simulate.codes.color import TILE_DATA, TILE_NEIGHBORS, is_tile_site


@dataclass(frozen=True)
class Grid:
    """An h x w grid of sites, site y * w + x (the surface check grid)."""

    h: int
    w: int


@dataclass(frozen=True)
class Torus:
    """Two types of l x m torus sites, site tp * l * m + x * m + y (the BB checks or data)."""

    l: int
    m: int


@dataclass(frozen=True)
class Hex:
    """The tiles of the color code of distance d, in the order of `color_stencils`."""

    d: int


@dataclass(frozen=True, eq=False)
class Stencil:
    """The tables of a stencil, and the lattice of its sites.

    `geometry` selects the fast kernels; None runs the PyTorch reference. `snap_contract` sets
    the residual arithmetic of an inverted step on the stencil (`model.blocks.inverted`).
    """

    neighbors: np.ndarray  # (num_out_sites, taps) int, -1 = zero
    target_type: np.ndarray  # (num_out_sites,) int
    time_taps: int
    pad: int
    geometry: Grid | Torus | Hex | None = None
    snap_contract: bool = False

    @property
    def taps(self) -> int:
        return self.neighbors.shape[1]

    @property
    def types(self) -> int:
        """Return the number of target types, and so of kernels."""
        return int(self.target_type.max()) + 1

    def frames_out(self, frames_in: int) -> int:
        return frames_in + 2 * self.pad - self.time_taps + 1


@dataclass(frozen=True, eq=False)
class CodeStencils:
    """The stencils of one code: the trunk steps of one block, and the head step onto data qubits.

    The decoder input is the syndrome grid of `cascade.data.Dataset`, in the input `layout`,
    flattened after the time axis. Trunk site s reads grid cell `input_index[s]`.
    """

    trunk: tuple[Stencil, ...]
    head: Stencil
    pool_weight: np.ndarray  # (K, num_head_sites): 1/sqrt(weight) on each logical's support
    input_index: np.ndarray  # (num_trunk_sites,)
    layout: Layout


def offset_table(target_xy: np.ndarray, source_xy: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """neighbors[s, k]: the source site at target_xy[s] + offsets[s, k], or -1 if there is none.

    `offsets` has shape (taps, dims) or (num_targets, taps, dims).
    """
    index = {tuple(xy): i for i, xy in enumerate(source_xy.tolist())}
    want = target_xy[:, None, :] + np.broadcast_to(offsets, (len(target_xy), *offsets.shape[-2:]))
    return np.array([[index.get(tuple(p), -1) for p in row] for row in want.tolist()])


def _head_sites(code: Code) -> np.ndarray:
    return np.flatnonzero(np.asarray(code.z_logicals).any(axis=0))


def _pool_weight(code: Code, head_sites: np.ndarray) -> np.ndarray:
    z = np.asarray(code.z_logicals, dtype=np.float32)
    return z[:, head_sites] / np.sqrt(z.sum(axis=1, keepdims=True))


def surface_stencils(code: SurfaceCode) -> CodeStencils:
    g = code.d + 1
    y, x = np.divmod(np.arange(g * g), g)
    sites = np.stack([x, y], axis=1)
    window = np.array([(kx - 1, ky - 1) for ky in range(3) for kx in range(3)])
    nbr = offset_table(sites, sites, window)
    trunk = Stencil(nbr, (x + y) % 2, 3, 1, Grid(g, g), snap_contract=True)
    head_sites = _head_sites(code)
    data = np.asarray(code.data_coords)[head_sites]
    # Data qubit (x, y) sits between check columns x, x + 1 and check rows y, y + 1.
    corners = np.array([(kx, ky) for ky in range(2) for kx in range(2)])
    head = Stencil(offset_table(data, sites, corners), data.sum(axis=1) % 2, 2, 0)
    layout = input_layout(code)
    if layout.shape != (g, g):
        raise ValueError(f"the surface trunk needs a {g} x {g} input grid, not {layout.shape}")
    return CodeStencils((trunk,), head, _pool_weight(code, head_sites), np.arange(g * g), layout)


def bb_stencils(code: BivariateBicycle) -> CodeStencils:
    """Check-to-data and data-to-check stencils; sites as the code numbers its checks and data."""
    lm = code.l * code.m
    # Entry i of A_k is the L data qubit of X check i through A_k.
    a, b = code.a_terms, code.b_terms
    inv = np.argsort
    # d2c[c, k]: data qubit of check c on tap k. X checks: A1..A3 (L), B1..B3 (R).
    # Z checks: A1^T..A3^T (R), B1^T..B3^T (L).
    d2c_x = np.stack([*a, *(lm + bk for bk in b)], axis=1)
    d2c_z = np.stack([*(lm + inv(ak) for ak in a), *(inv(bk) for bk in b)], axis=1)
    # c2d[q, k]: check of data qubit q on tap k. L data: X via A1..A3, Z via B1^T..B3^T.
    # R data: X via B1..B3, Z via A1^T..A3^T.
    c2d_l = np.stack([*(inv(ak) for ak in a), *(lm + bk for bk in b)], axis=1)
    c2d_r = np.stack([*(inv(bk) for bk in b), *(lm + ak for ak in a)], axis=1)
    types = np.repeat([0, 1], lm)
    torus = Torus(code.l, code.m)
    c2d = Stencil(np.concatenate([c2d_l, c2d_r]), types, 2, 0, torus)
    d2c = Stencil(np.concatenate([d2c_x, d2c_z]), types, 2, 1, torus)
    head_sites = _head_sites(code)
    # The head is a torus stencil only when every data qubit is in some logical's support.
    whole = len(head_sites) == 2 * lm
    head = Stencil(c2d.neighbors[head_sites], types[head_sites], 2, 0, torus if whole else None)
    layout = input_layout(code)
    return CodeStencils((c2d, d2c), head, _pool_weight(code, head_sites), layout.cells, layout)


def color_stencils(code: Code) -> CodeStencils:
    """Tile stencils of the color code: one site per tile holds its X and Z checks."""
    coords = np.asarray(code.check_coords)[:, :2]
    _, first = np.unique(coords, axis=0, return_index=True)
    first = np.sort(first)
    tiles = coords[first]
    types = np.zeros(len(tiles), dtype=np.int64)
    nbr = offset_table(tiles, tiles, TILE_NEIGHBORS)
    trunk = Stencil(nbr, types, 3, 1, Hex(code.d), snap_contract=True)
    head_sites = _head_sites(code)
    data = np.asarray(code.data_coords)[head_sites, :2]
    # A data qubit is a corner of 3 tiles, some outside the patch. The two sublattices of the
    # honeycomb see their 3 tiles at different offsets, so the target type is the sublattice.
    on = is_tile_site(data[:, None, :] - TILE_DATA)
    if not (on.sum(axis=1) == 3).all():
        raise ValueError("every data qubit must touch 3 tile sites")
    # Type 0 is the sublattice whose offset set comes first in TILE_DATA order.
    keys = [tuple(np.flatnonzero(row)) for row in on]
    kinds = sorted(set(keys))
    target_type = np.array([kinds.index(k) for k in keys])
    offsets = np.stack([-TILE_DATA[row] for row in on])
    head = Stencil(offset_table(data, tiles, offsets), target_type, 2, 0)
    layout = input_layout(code)
    return CodeStencils((trunk,), head, _pool_weight(code, head_sites), layout.cells[first], layout)


def code_stencils(code: Code) -> CodeStencils:
    """The stencils of `code`, from the builder of its family (`cascade.families`)."""
    from cascade.families import family_of

    return family_of(code).stencils(code)


def stencil_conv(
    x: torch.Tensor,
    weight: torch.Tensor,
    stencil: Stencil,
    neighbors: torch.Tensor,
    target_type: torch.Tensor,
) -> torch.Tensor:
    """Grouped stencil convolution of x (B, T, S_in, C_in): the PyTorch reference.

    `weight` has shape (types, C_out, time_taps, taps, g), with g the input channels per group:
    g = 1 is depthwise (C_out = C_in) and g = C_in is dense. Output channel o reads input group
    o // (C_out * g / C_in). `neighbors` and `target_type` are `stencil.neighbors` and
    `stencil.target_type` as tensors on x's device, so the call copies nothing from the host.
    Returns (B, T_out, S_out, C_out).
    """
    _, c_out, kt, taps, g = weight.shape
    groups = x.shape[-1] // g
    t_out = stencil.frames_out(x.shape[1])
    x = torch.nn.functional.pad(x, (0, 0, 0, 1, stencil.pad, stencil.pad))  # zero site at -1
    w = weight[target_type]  # (S_out, C_out, kt, taps, g)
    w = w.unflatten(1, (groups, c_out // groups))
    out = 0
    for k in range(taps):
        xk = x[:, :, neighbors[:, k]].unflatten(-1, (groups, g))  # (B, T_in + 2 pad, S_out, G, g)
        for j in range(kt):
            out = out + torch.einsum("btsgi,sgoi->btsgo", xk[:, j : j + t_out], w[:, :, :, j, k])
    return out.flatten(-2)


def conv_geometry(stencil: Stencil, l: int, m: int) -> tuple[int, np.ndarray, np.ndarray]:
    """(src, dl, dm) of a BB stencil: tap d of type tp reads type (src >> (taps tp + d)) & 1 at
    lattice site (x - dl[tp, d]) % l, (y - dm[tp, d]) % m of target site (x, y).

    Raises ValueError unless every site of a type sees the same source type and offset.
    """
    lm = l * m
    nb = stencil.neighbors
    taps = nb.shape[1]
    src = 0
    dl = np.zeros((2, taps), dtype=np.int32)
    dm = np.zeros((2, taps), dtype=np.int32)
    for tp in range(2):
        rows = np.flatnonzero(stencil.target_type == tp)
        if not np.array_equal(rows, tp * lm + np.arange(lm)):
            raise ValueError("the kernels need the sites of type tp at tp * l * m + x * m + y")
        x, y = np.divmod(rows - tp * lm, m)
        for d in range(taps):
            j = nb[rows, d]
            layer, (xs, ys) = j // lm, np.divmod(j % lm, m)
            offs = {(int(a), int(b), int(c)) for a, b, c in zip(layer, (x - xs) % l, (y - ys) % m)}
            if len(offs) != 1:
                raise ValueError("the stencil is not translation invariant")
            s, dl[tp, d], dm[tp, d] = offs.pop()
            src |= s << (taps * tp + d)
    return src, dl, dm
