"""The rotated surface code and its CX, CZ and XZZX schedules."""

import numpy as np

from cascade.simulate.codes.base import Schedule

X, Z = 0, 1
# Data corners of a check, as (row, col) offsets: 0 top-left, 1 top-right, 2 bottom-left,
# 3 bottom-right.
_CORNERS = ((-1, -1), (-1, 0), (0, -1), (0, 0))
# Order in which each check basis visits its corners.
_CORNER_ORDER = {X: (2, 0, 3, 1), Z: (2, 3, 0, 1)}


class SurfaceCode:
    """Rotated surface code of distance d.

    Data qubit (row, col) has id row * d + col and site (col, row). Checks sit on a (d + 1) x
    (d + 1) grid of plaquette centres. Check (row, col) acts on data rows row - 1 and row, and
    data columns col - 1 and col. It is an X check when row + col is even. The four corners and
    the boundary sites that would act on two data qubits of the wrong basis have no check.
    Checks are numbered row by row. The lattice follows New J. Phys. 20, 043038 (2018).

    The only Z logical is the central data column.
    """

    def __init__(self, d: int):
        self.d = d
        self.name = f"surface_d{d}"
        self.num_data = d * d
        rows, cols = np.divmod(np.arange(d * d), d)
        self.data_coords = np.stack([cols, rows], axis=1)

        check_coords, edges = [], []  # edges: (check, data, corner)
        for row in range(d + 1):
            for col in range(d + 1):
                on_top_bottom, on_left_right = row in (0, d), col in (0, d)
                if on_top_bottom and (on_left_right or (row + col) % 2 == 0):
                    continue
                if on_left_right and (row + col) % 2 == 1:
                    continue
                for corner, (dr, dc) in enumerate(_CORNERS):
                    if 0 <= row + dr < d and 0 <= col + dc < d:
                        edges.append((len(check_coords), (row + dr) * d + col + dc, corner))
                check_coords.append((col, row))
        self.check_coords = np.array(check_coords)
        self.num_checks = len(check_coords)
        self.check_basis = (self.check_coords.sum(axis=1) % 2).astype(np.int64)
        self._edges = np.array(edges)
        self.tanner = np.zeros((self.num_checks, self.num_data), dtype=np.uint8)
        self.tanner[self._edges[:, 0], self._edges[:, 1]] = 1

        self.z_logicals = (cols == d // 2).astype(np.uint8)[None]
        self.z_basis = np.array([0])
        for array in (self.data_coords, self.check_coords, self.check_basis, self.tanner,
                      self.z_logicals, self.z_basis):  # fmt: skip
            array.setflags(write=False)

    def _steps(self) -> list[np.ndarray]:
        """Return the (ancilla, data) pairs of each of the four two-qubit gate layers."""
        check, data, corner = self._edges.T
        order = np.array([_CORNER_ORDER[b] for b in self.check_basis[check]])
        return [
            np.stack([self.num_data + check, data], axis=1)[corner == order[:, k]] for k in range(4)
        ]

    def schedule(self, name: str | None = None) -> Schedule:
        """Return the "cx" (default), "cz" or "xzzx" schedule.

        - cx: X-check ancillas start and end with H; CX gates couple ancillas and data.
        - cz: every ancilla starts and ends with H. H on the data qubit of each X-check pair
          turns its CZ into a CX from the ancilla.
        - xzzx: H on the data qubits with odd row + col turns the code into the XZZX code. Every
          ancilla starts and ends with H, and every data qubit gets H after CZ layers 1 and 3.
          The ancillas reset after their measurement.

        The cx and cz rounds start with an idle layer on the data qubits.
        """
        data = np.arange(self.num_data)
        ancillas = self.num_data + np.arange(self.num_checks)
        steps = self._steps()
        match name or "cx":
            case "cx":
                x_ancillas = ancillas[self.check_basis == X]
                cx = [np.where(self.check_basis[s[:, :1] - self.num_data] == Z, s[:, ::-1], s)
                      for s in steps]  # fmt: skip
                return Schedule(
                    round=(
                        ("I", data), ("R", ancillas), ("H", x_ancillas),
                        *(("CX", pairs) for pairs in cx),
                        ("H", x_ancillas), ("M", ancillas),
                    )
                )  # fmt: skip
            case "cz":
                layers = []
                for pairs in steps:
                    x_data = pairs[self.check_basis[pairs[:, 0] - self.num_data] == X, 1]
                    layers += [("H", x_data), ("CZ", pairs), ("H", x_data)]
                return Schedule(
                    round=(
                        ("I", data), ("R", ancillas), ("H", ancillas),
                        *((n, t) for n, t in layers if len(t)),
                        ("H", ancillas), ("M", ancillas),
                    )
                )  # fmt: skip
            case "xzzx":
                odd = data[self.data_coords.sum(axis=1) % 2 == 1]
                return Schedule(
                    prepare=(("R", ancillas), ("H", odd)),
                    round=(
                        ("H", ancillas), ("CZ", steps[0]), ("H", data), ("CZ", steps[1]),
                        ("CZ", steps[2]), ("H", data), ("CZ", steps[3]), ("H", ancillas),
                        ("M", ancillas), ("R", ancillas),
                    ),
                    readout=(("H", odd),),
                )  # fmt: skip
            case _:
                raise ValueError(f"Unknown surface-code schedule {name!r}")
