"""The `standins` fixture that trains the stand-in decoder on a toy stream."""

import pytest
from helpers import TinyDecoder, ToyStream


@pytest.fixture
def standins(monkeypatch):
    """Train the stand-in decoder on the toy stream. Returns the list of built streams."""
    from cascade import builders
    from cascade.train import run

    def build_model(cfg):
        return TinyDecoder()

    def make_dataset(cfg):
        def make(**kwargs):
            streams.append(ToyStream(fixed=cfg.get("toy_fixed", False), **kwargs))
            return streams[-1]

        return make

    streams = []

    for module in (run, builders):
        monkeypatch.setattr(module, "build_model", build_model)
        monkeypatch.setattr(module, "make_dataset", make_dataset)
    return streams
