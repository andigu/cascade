import numpy as np
import pytest
import torch
import torch.nn.functional as F
from helpers import CODES, stencil_tables

from cascade.layout import input_layout
from cascade.model.stencil import Grid, Hex, Torus, code_stencils, stencil_conv
from cascade.simulate.codes import BB_CODES, BivariateBicycle, ColorCode, SurfaceCode


def check_sites(code, stencils) -> np.ndarray:
    """The trunk site of each check: the site whose input cell is the check's grid cell."""
    cells = input_layout(code).cells
    site_of_cell = {int(c): s for s, c in enumerate(stencils.input_index)}
    return np.array([site_of_cell[int(c)] for c in cells])


def test_surface_trunk_matches_conv3d():
    """The dense stencil convolution on the surface grid equals Conv3d with one kernel per
    checkerboard sublattice."""
    d, c_in, c_out = 3, 3, 4
    trunk = code_stencils(SurfaceCode(d)).trunk[0]
    g = torch.Generator().manual_seed(0)
    x = torch.randn(2, 5, (d + 1) ** 2, c_in, generator=g, dtype=torch.float64)
    w = torch.randn(2, c_out, 3, 9, c_in, generator=g, dtype=torch.float64)
    out = stencil_conv(x, w, trunk, *stencil_tables(trunk))

    grid = x.view(2, 5, d + 1, d + 1, c_in).permute(0, 4, 1, 2, 3)
    # Tap 3 ky + kx of frame kt is the Conv3d kernel entry (kt, ky, kx).
    kernels = w.view(2, c_out, 3, 3, 3, c_in).permute(0, 1, 5, 2, 3, 4)
    expected = [F.conv3d(grid, k, padding=1) for k in kernels]
    yy, xx = np.divmod(np.arange((d + 1) ** 2), d + 1)
    x_site = torch.from_numpy((yy + xx) % 2 == 0).view(d + 1, d + 1)
    expected = torch.where(x_site, expected[0], expected[1]).permute(0, 2, 3, 4, 1).flatten(2, 3)
    torch.testing.assert_close(out, expected, rtol=0, atol=1e-12)  # fp64 sums of 81 terms


# One code per family: the surface grid, the BB Tanner graph and the color tiles.
FAMILIES = ["surface_d3", "bb72", "color_d3"]


@pytest.mark.parametrize("name", FAMILIES)
def test_neighbors_are_the_tanner_graph(name):
    """Every stencil reads exactly the sites that the Tanner graph connects."""
    code = CODES[name]
    st = code_stencils(code)
    site = check_sites(code, st)
    tanner = np.asarray(code.tanner).astype(bool)
    head_data = np.flatnonzero(np.asarray(code.z_logicals).any(axis=0))
    head = [set(row[row >= 0].tolist()) for row in st.head.neighbors]
    checks_of_data = [set(site[tanner[:, q]].tolist()) for q in head_data]
    if isinstance(code, BivariateBicycle):
        c2d, d2c = st.trunk
        assert [set(r) for r in c2d.neighbors.tolist()] == [
            set(np.flatnonzero(col)) for col in tanner.T
        ]
        assert [set(r) for r in d2c.neighbors.tolist()] == [set(np.flatnonzero(r)) for r in tanner]
        assert head == checks_of_data
        return
    # Surface and color: the head reads a data qubit's checks; the surface window also reads
    # grid sites without a check, which hold no detector.
    if isinstance(code, SurfaceCode):
        assert all(c <= h and len(h) == 4 for c, h in zip(checks_of_data, head))
    else:
        assert head == checks_of_data
    trunk = st.trunk[0].neighbors
    shares_data = (tanner.astype(int) @ tanner.T.astype(int)) > 0
    for c in range(code.num_checks):
        reads = set(trunk[site[c]].tolist()) - {-1}
        partners = set(site[shares_data[c]].tolist())
        assert partners <= reads
        if not isinstance(code, SurfaceCode):
            assert reads == partners


def torus_xy(code, index: np.ndarray, coords: np.ndarray) -> np.ndarray:
    """(block, i, j) of BB checks or data qubits; site (x, y) is (j, block * l + i)."""
    x, y = coords[index].T
    return np.stack([y // code.l, y % code.l, x], axis=1)


def test_bb_taps_are_translation_invariant():
    """Within a target type, tap k reads one source block at one torus offset."""
    code = CODES["bb72"]
    c2d, d2c = code_stencils(code).trunk
    for st, tgt, src in ((c2d, code.data_coords, code.check_coords),
                         (d2c, code.check_coords, code.data_coords)):  # fmt: skip
        n = len(st.neighbors)
        t = torus_xy(code, np.arange(n), np.asarray(tgt))
        for k in range(6):
            s = torus_xy(code, st.neighbors[:, k], np.asarray(src))
            off = (s[:, 1:] - t[:, 1:]) % (code.l, code.m)
            key = np.concatenate([s[:, :1], off], axis=1)
            for typ in (0, 1):
                assert len(np.unique(key[st.target_type == typ], axis=0)) == 1


def test_bb_taps_name_the_same_term_in_both_directions():
    """Tap k of c2d and the tap of d2c on the reverse edge label the same term (A_k or B_k)."""
    code = CODES["bb72"]
    lm = code.l * code.m
    c2d, d2c = code_stencils(code).trunk
    # (data block, c2d tap) -> d2c tap of the check: L data: X via A_k (tap k), Z via B_k^T
    # (tap 3 + k); R data: X via B_k (tap 3 + k), Z via A_k^T (tap k).
    reverse = {(0, k): k for k in range(3)} | {(0, 3 + k): 3 + k for k in range(3)}
    reverse |= {(1, k): 3 + k for k in range(3)} | {(1, 3 + k): k for k in range(3)}
    for q in range(code.num_data):
        for k in range(6):
            assert d2c.neighbors[c2d.neighbors[q, k], reverse[q // lm, k]] == q
    # X checks read L data on taps 0-2 and R data on taps 3-5.
    assert (d2c.neighbors[:lm, :3] < lm).all() and (d2c.neighbors[:lm, 3:] >= lm).all()


def test_surface_types_are_check_bases():
    """The trunk type of a check's site is its basis."""
    code = SurfaceCode(5)
    st = code_stencils(code)
    assert np.array_equal(st.trunk[0].target_type[check_sites(code, st)], code.check_basis)


@pytest.mark.parametrize("g", [1, 2])
def test_grouped_conv_equals_dense_with_zero_blocks(g):
    """Group size g equals the dense convolution whose weights vanish outside each group."""
    code = CODES["bb72"]
    st = code_stencils(code).trunk[1]
    c = 4
    gen = torch.Generator().manual_seed(1)
    x = torch.randn(2, 4, code.num_data, c, generator=gen, dtype=torch.float64)
    w = torch.randn(2, c, 2, 6, g, generator=gen, dtype=torch.float64)
    dense = torch.zeros(2, c, 2, 6, c, dtype=torch.float64)
    per_group = c // (c // g)  # output channels per group
    for o in range(c):
        group = o // per_group
        dense[:, o, :, :, group * g : (group + 1) * g] = w[:, o]
    tables = stencil_tables(st)
    torch.testing.assert_close(
        stencil_conv(x, w, st, *tables), stencil_conv(x, dense, st, *tables), rtol=0, atol=1e-12
    )


@pytest.mark.parametrize("name", FAMILIES)
def test_pool_weight_sums_each_logical_over_sqrt_weight(name):
    """Pooling ones over the head sites gives sqrt(weight) for each logical."""
    code = CODES[name]
    st = code_stencils(code)
    z = np.asarray(code.z_logicals)
    head_data = np.flatnonzero(z.any(axis=0))
    np.testing.assert_allclose(st.pool_weight @ np.ones(len(head_data)), np.sqrt(z.sum(axis=1)))
    assert np.array_equal(st.pool_weight > 0, z[:, head_data] == 1)


def _torus_site(geometry: Torus, coords: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(site index tp l m + x m + y, (x, y)) of BB checks or data qubits at code coordinates;
    code site (j, block l + i) is torus site (i, j) of type block."""
    j, row = np.asarray(coords).T
    block, i = np.divmod(row, geometry.l)
    return block * geometry.l * geometry.m + i * geometry.m + j, np.stack([i, j], axis=1)


GEOMETRY_CODES = [SurfaceCode(3), SurfaceCode(6), *BB_CODES.values(), ColorCode(3), ColorCode(7)]


@pytest.mark.parametrize("code", GEOMETRY_CODES, ids=lambda c: c.name)
def test_the_declared_geometry_places_every_site_on_its_lattice(code):
    """Each trunk stencil's geometry indexes its sites as the code's coordinates do, and every
    tap of a target type reads one lattice offset (the layout the fast kernels assume)."""
    st = code_stencils(code)
    for stencil in st.trunk:
        g, nbr = stencil.geometry, stencil.neighbors
        if isinstance(code, SurfaceCode):
            assert isinstance(g, Grid) and (g.h, g.w) == (code.d + 1, code.d + 1)
            y, x = np.divmod(np.arange(len(nbr)), g.w)
            for k in range(9):
                yy, xx = y + k // 3 - 1, x + k % 3 - 1
                inside = (yy >= 0) & (yy < g.h) & (xx >= 0) & (xx < g.w)
                assert np.array_equal(nbr[:, k], np.where(inside, yy * g.w + xx, -1))
        elif isinstance(code, ColorCode):
            assert isinstance(g, Hex) and g.d == code.d
            assert 8 * len(nbr) == 3 * (g.d**2 - 1)  # the tiles of the distance-d color code
        else:
            assert isinstance(g, Torus)
            data, checks = np.asarray(code.data_coords), np.asarray(code.check_coords)
            tgt, src = (data, checks) if stencil.pad == 0 else (checks, data)
            index, xy = _torus_site(g, tgt)
            assert np.array_equal(index, np.arange(len(nbr)))
            src_index, src_xy = _torus_site(g, src)
            order = np.argsort(src_index)
            for k in range(nbr.shape[1]):
                read = order[nbr[:, k]]
                block = src_index[read] // (g.l * g.m)
                offset = (src_xy[read] - xy) % (g.l, g.m)
                for t in (0, 1):
                    key = np.c_[block, offset][stencil.target_type == t]
                    assert len(np.unique(key, axis=0)) == 1
