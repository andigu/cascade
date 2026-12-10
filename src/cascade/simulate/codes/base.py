"""The code protocol and the syndrome-extraction schedule."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np

# One circuit layer: a gate name and its targets. Two-qubit gates have targets of shape (n, 2).
Op = tuple[str, np.ndarray]


@dataclass(frozen=True)
class Schedule:
    """The gate layers of a Z-basis memory experiment, apart from the data reset and readout.

    The memory builder groups the layers into moments; see `cascade.simulate.noise`.

    Attributes:
        round: one syndrome round. Its measurements fix the value of every check at the start
            and at the end of the round.
        prepare: layers after the data reset, before the first round. They may change the frame
            of the data qubits.
        readout: layers after the last round, before the data measurement. They undo the frame
            change of `prepare`.
    """

    round: tuple[Op, ...]
    prepare: tuple[Op, ...] = ()
    readout: tuple[Op, ...] = ()


class Code(Protocol):
    """A CSS code with a fixed lattice geometry.

    Qubits 0 to num_data - 1 are the data qubits. Qubit num_data + c is the ancilla of check c.
    Coordinates are integer lattice sites (x, y), with x the column and y the row. No two data
    qubits share a site, and no two checks of one basis share a site.
    """

    name: str
    num_data: int
    num_checks: int
    tanner: np.ndarray  # (num_checks, num_data) uint8
    check_basis: np.ndarray  # (num_checks,) 0 = X, 1 = Z
    check_coords: np.ndarray  # (num_checks, 2)
    data_coords: np.ndarray  # (num_data, 2)
    z_logicals: np.ndarray  # (K, num_data) uint8, minimum-weight Z logicals in label order
    # (k,) rows of z_logicals that form a basis; circuit observable i is row z_basis[i]
    z_basis: np.ndarray

    def schedule(self, name: str | None = None) -> Schedule:
        """Return the named syndrome-extraction schedule, or the default one."""
        ...
