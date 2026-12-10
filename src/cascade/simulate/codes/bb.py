"""Bivariate bicycle (BB) codes and the depth-8 schedule of Bravyi et al."""

from functools import cached_property
from pathlib import Path

import numpy as np

from cascade.simulate.codes.base import Schedule
from cascade.simulate.gf2 import independent_rows

_CACHE_DIR = Path(__file__).parent / "cache"


def _translation_classes(codewords: np.ndarray, l: int, m: int) -> np.ndarray:
    """Label each codeword by its class under lattice translations.

    Two codewords share a class when one is a translation of the other, with the same shift on
    the L and R blocks. Classes are numbered in order of first appearance.
    """
    blocks = codewords.reshape(len(codewords), 2, l, m)
    keys = np.stack(
        [
            np.roll(blocks, (dx, dy), axis=(2, 3)).reshape(len(codewords), -1)
            for dx in range(l)
            for dy in range(m)
        ],
        axis=1,
    )
    # The lexicographically smallest translate identifies the class.
    canonical = [min(row.tobytes() for row in shifts) for shifts in keys]
    labels: dict[bytes, int] = {}
    return np.array([labels.setdefault(key, len(labels)) for key in canonical])


class BivariateBicycle:
    """Bivariate bicycle code with check matrices H_X = [A | B] and H_Z = [B^T | A^T].

    A and B are sums of three monomials in the cyclic shifts x (order l) and y (order m), after
    Bravyi et al., Nature 627, 778 (2024). Monomials are strings such as "x3" or "y1". Data
    qubits 0 to lm - 1 form the L block and lm to 2lm - 1 the R block. Checks 0 to lm - 1 are
    the X checks and lm to 2lm - 1 the Z checks. Node (i, j) of block b (L or X = 0, R or Z = 1)
    has index b * lm + i * m + j and site (x, y) = (j, b * l + i), so a frame indexed [y, x]
    lists the nodes in index order. The Z logicals load from a precomputed file in `codes/cache`,
    sorted by translation class. `d` is the code distance from Bravyi et al.; the code does not compute it.
    """

    def __init__(self, l: int, m: int, a: tuple[str, str, str], b: tuple[str, str, str], d: int):
        self.l, self.m, self.d = l, m, d
        lm = l * m
        self.name = f"bb{2 * lm}"
        self.num_data = self.num_checks = 2 * lm
        shift = {
            "x": np.kron(np.roll(np.eye(l, dtype=np.int64), 1, axis=1), np.eye(m, dtype=np.int64)),
            "y": np.kron(np.eye(l, dtype=np.int64), np.roll(np.eye(m, dtype=np.int64), 1, axis=1)),
        }

        # The permutation of each monomial, in term order: entry i is the column of the 1 in row i.
        # Entry i of a_terms[k] is the L data qubit of X check i through A_k.
        def perm(t: str) -> np.ndarray:
            return np.argmax(np.linalg.matrix_power(shift[t[0]], int(t[1:])), axis=1)

        self.a_terms = [perm(t) for t in a]
        self.b_terms = [perm(t) for t in b]
        rows = np.arange(lm)
        self.tanner = np.zeros((2 * lm, 2 * lm), dtype=np.uint8)
        for a_k, b_k in zip(self.a_terms, self.b_terms):
            self.tanner[rows, a_k] = self.tanner[rows, lm + b_k] = 1
            self.tanner[lm + b_k, rows] = self.tanner[lm + a_k, lm + rows] = 1
        self.check_basis = np.repeat([0, 1], lm)
        sites = np.stack(np.divmod(np.arange(2 * lm), m)[::-1], axis=1)
        self.check_coords = self.data_coords = sites

        self._cache = _CACHE_DIR / f"l{l}-m{m}-c{'-'.join(a)}-d{'-'.join(b)}.npz"
        for array in (self.tanner, self.check_basis, sites):
            array.setflags(write=False)

    @cached_property
    def z_logicals(self) -> np.ndarray:
        """The cached minimum-weight Z logicals, sorted by translation class."""
        with np.load(self._cache) as cache:
            z_logicals = cache["Z_logicals"].astype(np.uint8)
        # A stable sort keeps the cache order within each class.
        z_logicals = z_logicals[
            np.argsort(_translation_classes(z_logicals, self.l, self.m), kind="stable")
        ]
        z_logicals.setflags(write=False)
        return z_logicals

    @cached_property
    def z_basis(self) -> np.ndarray:
        """The first rows of z_logicals that are independent modulo the Z checks."""
        basis = independent_rows(self.z_logicals, self.tanner[self.l * self.m :])
        basis.setflags(write=False)
        return basis

    def schedule(self, name: str | None = None) -> Schedule:
        """Return the depth-8 schedule of Bravyi et al. (arXiv:2308.07915), the only one.

        X check i controls CX gates onto L data A_k(i) and R data B_k(i). Z check i is the target
        of CX gates from L data B_k^T(i) and R data A_k^T(i). Bravyi et al. reset the Z checks in
        their last layer; this round resets them first.
        """
        if name not in (None, "depth8"):
            raise ValueError(f"Unknown BB schedule {name!r}")
        lm, n = self.l * self.m, self.num_data
        x_anc, z_anc = n + np.arange(lm), n + lm + np.arange(lm)
        pairs = {}
        for k in range(3):
            # argsort inverts a permutation: Z check i acts on the data j with a_k[j] = i.
            pairs[f"A{k + 1}"] = np.stack([x_anc, self.a_terms[k]], axis=1)
            pairs[f"B{k + 1}"] = np.stack([x_anc, lm + self.b_terms[k]], axis=1)
            pairs[f"A{k + 1}T"] = np.stack([lm + np.argsort(self.a_terms[k]), z_anc], axis=1)
            pairs[f"B{k + 1}T"] = np.stack([np.argsort(self.b_terms[k]), z_anc], axis=1)

        def cx(*names: str) -> tuple[str, np.ndarray]:
            return ("CX", np.concatenate([pairs[k] for k in names]))

        data = np.arange(n)
        return Schedule(
            round=(
                ("R", z_anc), ("RX", x_anc), cx("A1T"), ("I", data[:lm]),
                cx("A2", "A3T"), cx("B2", "B1T"), cx("B1", "B2T"), cx("B3", "B3T"), cx("A1", "A2T"),
                cx("A3"), ("M", z_anc), ("I", data[lm:]), ("MX", x_anc), ("I", data),
            )
        )  # fmt: skip


# The BB codes of Bravyi et al.; the comments give [[n, k, d]].
BB_CODES = {
    "bb72": BivariateBicycle(6, 6, ("x3", "y1", "y2"), ("y3", "x1", "x2"), d=6),  # [[72, 12, 6]]
    "bb144": BivariateBicycle(12, 6, ("x3", "y1", "y2"), ("y3", "x1", "x2"), d=12),
    "bb288": BivariateBicycle(12, 12, ("x3", "y2", "y7"), ("y3", "x1", "x2"), d=18),
}
