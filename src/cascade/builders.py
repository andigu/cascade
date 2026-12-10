"""The objects of a training config: the code, the decoder and the dataset factory.

Training, evaluation, export and the bench build them here. `random_model` and `random_export`
build seeded random calibrated rapids decoders and their exports, for tests and RTL work.
"""

from collections.abc import Callable
from functools import partial

import numpy as np
import torch
from omegaconf import DictConfig
from torch.utils.data import IterableDataset


def build_code(cfg: DictConfig):
    """Return the code of `cfg.code`, built by its family (`cascade.families.FAMILIES`):
    surface (d), color (d) or bb (name)."""
    from cascade.families import FAMILIES

    if cfg.family not in FAMILIES:
        raise ValueError(f"unknown code family {cfg.family!r}; known: {', '.join(FAMILIES)}")
    return FAMILIES[cfg.family].build(cfg)


def build_model(cfg: DictConfig):
    """Return the decoder of a training config."""
    from cascade.model.decoder import Decoder
    from cascade.model.presets import DecoderConfig

    return Decoder(build_code(cfg.code), DecoderConfig(**cfg.decoder))


def dataset_factory(
    code, rounds: int, noise: str, schedule: str | None
) -> Callable[..., IterableDataset]:
    """Return a factory of `cascade.data.Dataset` streams of one memory experiment.

    The factory takes the keyword arguments `batch_size`, `p`, `seed`, `rank`, `restart`,
    `stream` and `curriculum` of `Dataset`.
    """
    from cascade.data import Dataset
    from cascade.simulate.circuits import memory

    return partial(Dataset, code, partial(memory, code, rounds, noise, schedule=schedule))


def make_dataset(cfg: DictConfig) -> Callable[..., IterableDataset]:
    """Return the dataset factory of a training config, as `cascade.data.DecoderDataModule`
    takes it."""
    code = build_code(cfg.code)
    return dataset_factory(code, cfg.circuit.rounds, cfg.noise.model, cfg.circuit.schedule)


@torch.no_grad()
def random_model(code, seed: int, *, shots: int = 16, frames: int = 6, batches: int = 4, **config):
    """A seeded random calibrated rapids decoder of `code`, for tests and `random_export`.

    `config` sets `DecoderConfig` fields. Width 32 and depth 2 are the defaults.
    Calibration runs on random syndrome codes, uniform over the embedding rows:

    1. `init_scales` sets the activation scales.
    2. Every BatchNorm gets a random affine: weight U(0.5, 1.5), bias U(-0.3, 0.3). Every expand
       bias gets N(0, 0.5**2), and every residual gamma U(0.3, 1).
    3. `recalibrate` on `batches` batches sets the running statistics.
    4. A second `init_scales` in evaluation sets the scales for those statistics. The expand
       scales then spread by exp(0.5 N(0, 1)), so the expand requant shifts take several values.

    Returns the model in evaluation mode.
    """
    from cascade.export import recalibrate
    from cascade.model.decoder import Decoder
    from cascade.model.presets import DecoderConfig

    torch.manual_seed(seed)
    config = {"width": 32, "depth": 2, **config}
    model = Decoder(code, DecoderConfig("rapids", **config))
    rows = model.embedding.num_embeddings
    g = torch.Generator().manual_seed(seed)

    def batch():
        return torch.randint(0, rows, (shots, frames, *model.grid), generator=g)

    model.eval()
    model.init_scales(batch())
    for m in model.modules():
        if isinstance(m, torch.nn.BatchNorm1d):
            m.weight.uniform_(0.5, 1.5, generator=g)
            m.bias.uniform_(-0.3, 0.3, generator=g)
    for name, p in model.named_parameters():
        if name.endswith("expand_bias"):
            p.copy_(0.5 * torch.randn(p.shape, generator=g))
        if name.endswith("gamma"):
            p.uniform_(0.3, 1.0, generator=g)
    recalibrate(model, (batch() for _ in range(batches)))
    model.init_scales(batch())
    for name, p in model.named_parameters():
        if name.endswith("expand_quant.log_scale"):
            p.add_(0.5 * torch.randn(p.shape, generator=g))
    return model


@torch.no_grad()
def random_export(design: str, seed: int, *, d: int = 5, **config) -> dict[str, np.ndarray]:
    """The integer export of `random_model` for `design`.

    `design` is "surface" or "color" (distance d) or "bb" (the [[144, 12, 12]] code; d unused).
    The export must rebuild the decoder bit for bit (`IntegerConstants.from_arrays`).
    """
    from cascade.export import integer_export
    from cascade.families import FAMILIES
    from cascade.model.quant.integer import IntegerConstants, QuantizedDecoder

    family = next(f for f in FAMILIES.values() if f.design == design)
    code = family.build(DictConfig({"d": d, "name": "bb144"}))
    model = random_model(code, seed, **config)
    export = integer_export(model, code)
    q = QuantizedDecoder.from_qat(model, code)
    shape = (16, 6, *model.grid)
    x = torch.randint(0, len(q.embedding), shape, generator=torch.Generator().manual_seed(seed))
    want = q.forward_rounds(x).view(torch.int32)
    rebuilt = QuantizedDecoder(IntegerConstants.from_arrays(export))
    if not torch.equal(rebuilt.forward_rounds(x).view(torch.int32), want):
        raise RuntimeError("the export does not reproduce the decoder")
    return export
