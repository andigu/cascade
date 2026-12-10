"""The triangular 6.6.6 color code and its superdense CZ schedule."""

from functools import cached_property

import numpy as np

from cascade.simulate.codes.base import Schedule

# Tile geometry in (x, y): the data qubits of the tile whose X ancilla sits at q, as offsets
# from q, and the offsets of a tile and its 6 neighbor tiles, counterclockwise from +x.
TILE_DATA = np.array([(-1, 0), (0, -1), (0, 1), (1, -1), (1, 1), (2, 0)])
TILE_NEIGHBORS = np.array([(0, 0), (2, 1), (0, 2), (-2, 1), (-2, -1), (0, -2), (2, -1)])
_TILE = [complex(x, y) for x, y in TILE_DATA]
# The data qubit that each CZ layer couples to the X ancilla (at q) and the Z ancilla (at q + 1).
_LAYER_X = {"A": -1j, "B": 1j, "C": -1}
_LAYER_Z = {"A": -1j, "B": 1j, "C": 1}


def is_tile_site(xy: np.ndarray) -> np.ndarray:
    """Return whether each (x, y) in the last axis of `xy` is the X-ancilla site of a tile."""
    x, y = xy[..., 0], xy[..., 1]
    return (x % 2 == 1) & (y % 2 == (x // 2) % 2)


class ColorCode:
    """Triangular 6.6.6 color code of odd distance d, in the superdense layout.

    The layout follows Gidney and Jones (arXiv:2312.08813). A tile at q = x + iy has its X
    ancilla at q, its Z ancilla at q + 1, and data qubits at q + {-1, -i, i, 1 - i, 1 + i, 2}.
    The triangle's base row is y = 0, and the tile color is y mod 3. Data qubits are numbered in
    order of (y, x). Check k < T is the X check of tile k, and check T + k its Z check, where T
    is the number of tiles. Both checks of a tile have the tile's site (x, y).

    The only Z logical is the lightest Y-shaped string-net through the centre that the
    120-degree rotation of the triangle maps onto itself.
    """

    def __init__(self, d: int):
        if d < 3 or d % 2 == 0:
            raise ValueError("d must be odd and at least 3")
        self.d = d
        self.name = f"color_d{d}"
        w = 2 * d - 1

        def inside(q: complex) -> bool:
            x, y = q.real, q.imag
            return 0 <= x < w and 0 <= y < w and 2 * y <= 3 * x and 2 * y <= 3 * (w - x)

        tiles = []
        for x in range(-1, w, 2):
            for y in range((x // 2) % 2, w, 2):
                q = complex(x, y)
                support = [q + o for o in _TILE if inside(q + o)]
                if len(support) >= 4:
                    tiles.append((q, support))
        self._tiles = tiles
        self._data = sorted({z for _, s in tiles for z in s}, key=lambda z: (z.imag, z.real))
        self._index = index = {z: i for i, z in enumerate(self._data)}
        self.num_data = len(self._data)
        self.num_checks = 2 * len(tiles)
        self.data_coords = np.array([(z.real, z.imag) for z in self._data], dtype=np.int64)
        tile_coords = np.array([(q.real, q.imag) for q, _ in tiles], dtype=np.int64)
        self.check_coords = np.tile(tile_coords, (2, 1))
        self.check_basis = np.repeat([0, 1], len(tiles))
        support = np.zeros((len(tiles), self.num_data), dtype=np.uint8)
        for k, (_, s) in enumerate(tiles):
            support[k, [index[z] for z in s]] = 1
        self.tanner = np.tile(support, (2, 1))
        self.z_basis = np.array([0])
        for array in (self.data_coords, self.check_coords, self.check_basis, self.tanner,
                      self.z_basis):  # fmt: skip
            array.setflags(write=False)

    def _rotation(self) -> dict[complex, complex]:
        """Return the 120-degree rotation of the triangle as a map on its data qubits.

        The map (x, y) -> (sqrt(3) x / 4, y / 2) sends the tile centres to a regular triangular
        lattice. A data qubit sits at the centroid of the three tile centres around it, tiles
        outside the patch included.
        """

        pos = {}
        for z in self._data:
            xy = np.array([z.real, z.imag], dtype=np.int64) - TILE_DATA
            centres = xy[is_tile_site(xy)]
            pos[z] = sum(complex(3**0.5 * x / 4, y / 2) for x, y in centres) / 3
        centroid = sum(pos.values()) / len(pos)
        turn = complex(-0.5, 3**0.5 / 2)
        rotation = {}
        for z in self._data:
            target = centroid + (pos[z] - centroid) * turn
            rotation[z] = min(self._data, key=lambda u: abs(pos[u] - target))
            assert abs(pos[rotation[z]] - target) < 1e-6
        return rotation

    @cached_property
    def z_logicals(self) -> np.ndarray:
        """The lightest rotation-symmetric Z logical, as a (1, num_data) array.

        The search runs over unions of rotation orbits of data qubits, in order of weight. A
        union with odd weight and no syndrome on any tile is a nontrivial logical. Its weight is
        d for d mod 6 in {1, 3} and d + 2 for d mod 6 = 5. Of the solutions of least weight, the
        first in orbit order wins.
        """
        rotation = self._rotation()
        orbits, seen = [], set()
        for z in self._data:
            if z not in seen:
                orbit = {z, rotation[z], rotation[rotation[z]]}
                seen |= orbit
                orbits.append(orbit)
        support = self.tanner[: len(self._tiles)]
        index = self._index
        syndromes = [support[:, [index[z] for z in o]].sum(axis=1) % 2 for o in orbits]
        syndromes = [int("".join(map(str, s)), 2) for s in syndromes]

        def search(start: int, left: int, syndrome: int) -> list[int] | None:
            if left == 0:
                return [] if syndrome == 0 else None
            for k in range(start, len(orbits)):
                if len(orbits[k]) <= left:
                    rest = search(k + 1, left - len(orbits[k]), syndrome ^ syndromes[k])
                    if rest is not None:
                        return [k, *rest]
            return None

        for weight in range(self.d, 3 * self.d, 2):
            found = search(0, weight, 0)
            if found is not None:
                logical = np.zeros((1, self.num_data), dtype=np.uint8)
                logical[0, [index[z] for k in found for z in orbits[k]]] = 1
                logical.setflags(write=False)
                return logical
        raise RuntimeError(f"no rotation-symmetric logical below weight {3 * self.d}")

    def schedule(self, name: str | None = None) -> Schedule:
        """Return the superdense CZ schedule of AlphaQubit 2 (arXiv:2512.07737), the only one.

        Round: H on the ancillas; CZ between the X and Z ancillas; H on the X ancillas; CZ
        layers A, B, C; H on every qubit; CZ layers A, B, C; H on the Z ancillas; CZ between the
        ancillas; H on every qubit; M and R on the ancillas. Layer A couples
        each ancilla to its data qubit at -i, layer B to the one at +i, and layer C to its
        horizontal neighbour (q - 1 for the X ancilla, q + 2 for the Z ancilla).
        """
        if name not in (None, "superdense"):
            raise ValueError(f"Unknown color-code schedule {name!r}")
        n, num_tiles = self.num_data, len(self._tiles)
        index = self._index
        x_anc, z_anc = n + np.arange(num_tiles), n + num_tiles + np.arange(num_tiles)
        ancillas = np.concatenate([x_anc, z_anc])
        every = np.arange(n + self.num_checks)

        def layer(name: str) -> np.ndarray:
            pairs = [(a, index[q + _LAYER_X[name]]) for a, (q, _) in zip(x_anc, self._tiles)
                     if q + _LAYER_X[name] in index]  # fmt: skip
            pairs += [(a, index[q + 1 + _LAYER_Z[name]]) for a, (q, _) in zip(z_anc, self._tiles)
                      if q + 1 + _LAYER_Z[name] in index]  # fmt: skip
            return np.array(pairs)

        pair = np.stack([x_anc, z_anc], axis=1)
        abc = [("CZ", layer(name)) for name in "ABC"]
        return Schedule(
            prepare=(("R", ancillas),),
            round=(
                ("H", ancillas), ("CZ", pair), ("H", x_anc), *abc, ("H", every), *abc,
                ("H", z_anc), ("CZ", pair), ("H", every), ("M", ancillas), ("R", ancillas),
            ),
        )  # fmt: skip
