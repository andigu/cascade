"""The input layout: where each check's syndrome code sits in a frame of the decoder input.

`cascade.data.Dataset` writes this layout, and `cascade.model.decoder.Decoder` reads it.
"""

from dataclasses import dataclass

import numpy as np

# The merged code of a cell is X_WEIGHT * x + z, with x and z the codes of its X and Z checks.
X_WEIGHT = 3


@dataclass(frozen=True, eq=False)
class Layout:
    """One frame of the decoder input: a grid of `shape` = (H, W) cells, indexed [y, x].

    Check i writes its syndrome code to the flat cell `cells[i]`, the cell of its site
    `code.check_coords[i]`. A code is 0 (no detector), 1 (no detection event) or 2 (detection
    event). When an X check and a Z check share a site (`merged`, the color code), their cell
    holds X_WEIGHT * x + z, with x the code of the basis-0 check and z that of the other.
    """

    shape: tuple[int, int]
    cells: np.ndarray  # (num_checks,) int
    basis: np.ndarray  # (num_checks,) int, `code.check_basis`
    merged: bool

    @property
    def embed_rows(self) -> int:
        """The number of cell codes: 0 to 2, or 0 to X_WEIGHT * 2 + 2 when merged."""
        return X_WEIGHT * 2 + 3 if self.merged else 3

    def weights(self) -> np.ndarray:
        """The factor of each check's code in its cell: X_WEIGHT for a merged basis-0 check."""
        return np.where(self.merged & (self.basis == 0), X_WEIGHT, 1)


def input_layout(code) -> Layout:
    """Return the input layout of `code`."""
    coords = np.asarray(code.check_coords)
    if not np.array_equal(coords, np.round(coords)):
        raise ValueError("check coordinates must be integers")
    x, y = coords[:, :2].astype(np.int64).T
    basis = np.asarray(code.check_basis, dtype=np.int64)
    shape = (int(y.max()) + 1, int(x.max()) + 1)
    cells = np.ravel_multi_index((y, x), shape)
    merged = len(np.unique(cells)) < len(cells)
    if len(np.unique(np.stack([cells, basis]), axis=1).T) < len(cells):
        raise ValueError("two checks of one basis share a site")
    return Layout(shape, cells, basis, merged)
