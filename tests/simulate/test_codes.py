import numpy as np
import pytest

from cascade.simulate.codes import BB_CODES, BivariateBicycle, ColorCode, SurfaceCode


def gf2_rank(rows: np.ndarray) -> int:
    """Rank over GF(2), by elimination on Python integers (one bit per column)."""
    basis: dict[int, int] = {}  # leading bit -> row
    for row in rows:
        v = int("".join(map(str, row.astype(int))) or "0", 2)
        while v:
            lead = v.bit_length() - 1
            if lead not in basis:
                basis[lead] = v
                break
            v ^= basis[lead]
    return len(basis)


CODES = [SurfaceCode(3), *BB_CODES.values(), ColorCode(3)]


@pytest.mark.parametrize("code", CODES, ids=lambda c: c.name)
def test_checks_commute_logicals_are_nontrivial_and_sites_are_unique(code):
    hx = code.tanner[code.check_basis == 0].astype(int)
    hz = code.tanner[code.check_basis == 1].astype(int)
    assert not ((hx @ hz.T) % 2).any()
    # Every Z logical commutes with the X checks and is not a product of Z checks.
    assert not ((hx @ code.z_logicals.T) % 2).any()
    for logical in code.z_logicals:
        assert gf2_rank(np.vstack([hz, logical])) == gf2_rank(hz) + 1
    sites = {(*xy, c) for xy, c in zip(code.check_coords.tolist(), code.check_basis.tolist())}
    assert len(sites) == code.num_checks
    assert len({tuple(xy) for xy in code.data_coords.tolist()}) == code.num_data


@pytest.mark.parametrize(
    ("name", "n", "d"), [("bb72", 72, 6), ("bb144", 144, 12), ("bb288", 288, 18)]
)
def test_bb_parameters_and_basis(name, n, d):
    code = BB_CODES[name]
    hx = code.tanner[code.check_basis == 0]
    hz = code.tanner[code.check_basis == 1]
    assert code.num_data == n
    assert n - gf2_rank(hx) - gf2_rank(hz) == 12
    assert len(code.z_basis) == 12
    # The cache holds minimum-weight logicals: weight d, the code distance.
    assert set(code.z_logicals.sum(axis=1)) == {d} and code.d == d
    # The basis is the greedy one: each row joins it exactly when it is independent of the Z
    # checks and the earlier rows.
    rank_hz = gf2_rank(hz)
    for i in range(code.z_basis[-1] + 1):
        independent = gf2_rank(np.vstack([hz, code.z_logicals[: i + 1]])) > gf2_rank(
            np.vstack([hz, code.z_logicals[:i]])
        )
        assert independent == (i in code.z_basis)
    # The basis spans every cached logical modulo the Z checks.
    assert gf2_rank(np.vstack([hz, code.z_logicals])) == rank_hz + 12


@pytest.mark.parametrize("d", [3, 5])
def test_surface_code_counts(d):
    code = SurfaceCode(d)
    assert code.num_checks == d * d - 1
    assert (code.check_basis == 1).sum() == (d * d - 1) // 2
    assert set(code.tanner.sum(axis=1)) == {2, 4}
    # The Z logical is the central data column.
    (support,) = np.nonzero(code.z_logicals[0])
    assert set(code.data_coords[support, 0]) == {d // 2}
    assert len(support) == d


@pytest.mark.parametrize("code", [SurfaceCode(5), *BB_CODES.values()], ids=lambda c: c.name)
def test_row_major_sites_list_the_nodes_in_index_order(code):
    # x is the column and y the row, so the row-major index of a site is the node's index.
    width = code.d if isinstance(code, SurfaceCode) else code.m
    x, y = code.data_coords.T
    assert np.array_equal(y * width + x, np.arange(code.num_data))
    if isinstance(code, BivariateBicycle):
        x, y = code.check_coords.T
        assert np.array_equal(y * width + x, np.arange(code.num_checks))


@pytest.mark.parametrize("d", [3, 5, 7])
def test_color_code_parameters(d):
    code = ColorCode(d)
    hx = code.tanner[code.check_basis == 0]
    assert code.num_data == (3 * d * d + 1) // 4
    assert code.num_data - 2 * gf2_rank(hx) == 1
    assert np.array_equal(hx, code.tanner[code.check_basis == 1])  # self-dual
    # The lightest rotation-symmetric logical has weight d, or d + 2 when d mod 6 = 5.
    assert code.z_logicals.sum() == d + 2 * (d % 6 == 5)
    # Tiles that share a data qubit have different colours (colour = y mod 3).
    colour = code.check_coords[:, 1] % 3
    for a, b in zip(*np.nonzero(hx @ hx.T)):
        assert a == b or colour[a] != colour[b]
