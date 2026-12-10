"""The Lightning data module."""

from collections.abc import Callable, Sequence
from pathlib import Path

import lightning as L
from threadpoolctl import threadpool_limits
from torch.utils.data import DataLoader

from cascade.data.dataset import Dataset


def _single_threaded(_worker_id: int) -> None:
    """Limit a loader worker to one BLAS/OpenMP thread."""
    threadpool_limits(1)


class DecoderDataModule(L.LightningDataModule):
    """Serves one training stream, and one validation stream per validation error rate.

    `make_dataset` maps the keyword arguments `batch_size`, `p`, `seed`, `rank`, `restart`,
    `stream` and `curriculum` to a `Dataset`; it fixes the code and the circuit, for example as
    a `functools.partial`. The datasets batch internally, so the loaders use `batch_size=None`.

    The training stream is stream 0. Its restart value is the global step at which training
    starts, so a resumed run draws new samples. Validation stream i + 1 has the rate `val_p[i]`
    and restart 0, so every validation draws the same samples.
    """

    def __init__(
        self,
        make_dataset: Callable[..., Dataset],
        batch_size: int,
        p: float,
        *,
        seed: int = 0,
        curriculum: Path | None = None,
        val_p: Sequence[float] = (),
        val_batch_size: int,
        num_workers: int = 0,
        prefetch_factor: int,
    ):
        super().__init__()
        self.make_dataset = make_dataset
        self.batch_size = batch_size
        self.p = p
        self.seed = seed
        self.curriculum = curriculum
        self.val_p = tuple(val_p)
        self.val_batch_size = val_batch_size
        self.num_workers = num_workers
        self.prefetch_factor = prefetch_factor

    def _dataset(self, stream: int, restart: int, **kwargs) -> Dataset:
        rank = 0 if self.trainer is None else self.trainer.global_rank
        return self.make_dataset(
            seed=self.seed, rank=rank, restart=restart, stream=stream, **kwargs
        )

    def _loader(self, dataset: Dataset) -> DataLoader:
        if self.num_workers == 0:
            return DataLoader(dataset, batch_size=None, pin_memory=True)
        return DataLoader(
            dataset,
            batch_size=None,
            pin_memory=True,
            num_workers=self.num_workers,
            worker_init_fn=_single_threaded,
            prefetch_factor=self.prefetch_factor,
            persistent_workers=True,
        )

    def train_dataloader(self) -> DataLoader:
        step = 0 if self.trainer is None else self.trainer.global_step
        dataset = self._dataset(
            0, step, batch_size=self.batch_size, p=self.p, curriculum=self.curriculum
        )
        return self._loader(dataset)

    def val_dataloader(self) -> list[DataLoader]:
        return [
            self._loader(self._dataset(i + 1, 0, batch_size=self.val_batch_size, p=p))
            for i, p in enumerate(self.val_p)
        ]
