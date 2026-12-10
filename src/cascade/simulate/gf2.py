"""Linear algebra over GF(2) on 0/1 numpy arrays."""

import numpy as np


def row_reduce(m: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """Return the reduced row echelon form of m and its pivot columns."""
    m = (np.asarray(m) & 1).astype(np.uint8)
    pivots: list[int] = []
    for col in range(m.shape[1]):
        r = len(pivots)
        if r == len(m):
            break
        candidates = r + np.flatnonzero(m[r:, col])
        if not len(candidates):
            continue
        m[[r, candidates[0]]] = m[[candidates[0], r]]
        others = np.flatnonzero(m[:, col])
        m[others[others != r]] ^= m[r]
        pivots.append(col)
    return m, pivots


def independent_rows(rows: np.ndarray, span: np.ndarray) -> np.ndarray:
    """Return the indices of the rows that are independent of `span` and of the earlier rows."""
    _, pivots = row_reduce(np.concatenate([span, rows]).T)
    return np.array([p - len(span) for p in pivots if p >= len(span)], dtype=np.int64)
