"""The training dataset: syndrome samples in the model's input layout."""

from collections.abc import Callable, Iterator
from functools import partial
from pathlib import Path

import numpy as np
from torch.utils.data import IterableDataset, get_worker_info

from cascade.data.curriculum import CurriculumReader
from cascade.layout import input_layout
from cascade.simulate.circuits import MemoryCircuit
from cascade.simulate.codes import Code

Batch = tuple[np.ndarray, np.ndarray, float]


def detector_checks(code: Code, coords: np.ndarray) -> np.ndarray:
    """Return the check of each detector.

    `coords` holds the integer coordinates (x, y, t, c) of each detector: (x, y) is the site of
    its check and c the check's basis.
    """
    if not np.array_equal(coords, np.round(coords)):
        raise ValueError("detector coordinates must be integers")
    x, y, _, c = coords.astype(np.int64).T
    sites = np.asarray(code.check_coords, dtype=np.int64)[:, :2]
    check = {
        (int(a), int(b), int(k)): i for i, ((a, b), k) in enumerate(zip(sites, code.check_basis))
    }
    try:
        return np.array([check[key] for key in zip(x.tolist(), y.tolist(), c.tolist())])
    except KeyError as e:
        raise ValueError(f"detector at (x, y, basis) = {e.args[0]} has no check") from e


class Dataset(IterableDataset):
    """Infinite stream of (syndrome codes, labels, p) batches from one memory experiment.

    Syndrome codes are int8, of shape (T, H, W): one frame per round t of the detectors, in the
    layout `cascade.layout.input_layout(code)`. Each frame cell holds the code of its check, 0
    (no detector), 1 (no detection event) or 2 (detection event), or the merged code of the X
    and Z checks of a shared site.

    Labels are uint8, one column per row of `code.z_logicals`. The circuit carries every row as
    an observable, and the labels are its observable flips.

    Each worker seeds its sampler from (seed, rank, worker id, restart, stream). `restart` differs
    between launches of one run, and `stream` differs between the loaders of one launch. The error
    rate is `p`, or the rate in the `curriculum` file when one is given.
    """

    def __init__(
        self,
        code: Code,
        circuit: Callable[[float], MemoryCircuit],
        batch_size: int,
        p: float,
        *,
        seed: int = 0,
        rank: int = 0,
        restart: int = 0,
        stream: int = 0,
        curriculum: Path | None = None,
    ):
        """Build the circuit at rate p once to fix the input layout.

        Args:
            code: the code. Its logicals set the labels.
            circuit: maps an error rate and the keyword `observables` to the memory circuit, for
                example a `functools.partial` of `cascade.simulate.circuits.memory`.
            batch_size: shots per batch.
            p: the error rate, or the rate until the curriculum file holds one.
            seed, rank, restart, stream: the sampler seed, see the class docstring.
            curriculum: the curriculum file.
        """
        super().__init__()
        self.circuit = partial(circuit, observables=code.z_logicals)
        self.batch_size = batch_size
        self.p = p
        self.seed, self.rank, self.restart, self.stream = seed, rank, restart, stream
        self.curriculum = curriculum

        layout = input_layout(code)
        coords = self.circuit(p).detector_coords
        checks = detector_checks(code, coords)
        self._t = coords[:, 2].astype(np.int64)
        self._cell = layout.cells[checks]
        self._weight = layout.weights()[checks].astype(np.int8)
        self._basis = layout.basis[checks]
        if len(np.unique(np.stack([self._t, checks]), axis=1).T) < len(checks):
            raise ValueError("two detectors of one round share a check")
        self.sample_shape = (int(self._t.max()) + 1, *layout.shape)

    def format(self, detection_events: np.ndarray) -> np.ndarray:
        """Scatter bool detection events (shots, detectors) into syndrome codes."""
        t, frames = self.sample_shape[0], self.sample_shape[1:]
        x = np.zeros((len(detection_events), t, int(np.prod(frames))), dtype=np.int8)
        codes = self._weight * (detection_events + np.int8(1))
        # The checks of one basis fill distinct cells; a merged cell sums its two checks.
        for b in np.unique(self._basis):
            m = self._basis == b
            x[:, self._t[m], self._cell[m]] += codes[:, m]
        return x.reshape(len(x), *self.sample_shape)

    def __iter__(self) -> Iterator[Batch]:
        info = get_worker_info()
        worker = 0 if info is None else info.id
        rng = np.random.default_rng([self.seed, self.rank, worker, self.restart, self.stream])
        reader = None if self.curriculum is None else CurriculumReader(self.curriculum, self.p)
        sample, sample_p = None, None
        while True:
            p = self.p if reader is None else reader.current_p()
            if sample is None or p != sample_p:
                sample = self.circuit(p).sampler(seed=int(rng.integers(2**63)))
                sample_p = p
            detection_events, observable_flips = sample(self.batch_size)
            yield (
                self.format(detection_events),
                observable_flips.astype(np.uint8),
                p,
            )
