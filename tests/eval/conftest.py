import pytest
import torch
from helpers import build

from cascade.builders import dataset_factory


def _syndromes(code, rounds: int, shots: int, p: float = 0.01, seed: int = 0) -> torch.Tensor:
    """Syndrome codes (shots, rounds + 1, *grid) of a depolarizing memory experiment."""
    ds = dataset_factory(code, rounds, "depolarizing", None)(batch_size=shots, p=p, seed=seed)
    x, _, _ = next(iter(ds))
    return torch.from_numpy(x).long()


def _random_decoder(preset: str, code, seed: int = 0, depth: int = 2, **fields):
    """A small random decoder of a preset in evaluation mode, with its QAT scales set."""
    model = build(preset, code, seed, depth, **fields)
    model.init_scales(_syndromes(code, 4, 8, seed=seed + 1))
    return model.eval()


@pytest.fixture
def syndromes():
    return _syndromes


@pytest.fixture
def random_decoder():
    return _random_decoder
