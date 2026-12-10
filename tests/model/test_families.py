"""A code family registered from outside the package: the steps of "Add your own code" in
docs/architecture.md, on a surface code whose trunk reads the 5-site cross instead of the 3 x 3
window."""

import dataclasses

import numpy as np
import torch
from helpers import make_config, random_syndromes

from cascade.builders import build_model
from cascade.families import FAMILIES, Family
from cascade.model.decoder import Decoder
from cascade.model.presets import DecoderConfig
from cascade.model.stencil import CodeStencils, Stencil, offset_table, surface_stencils
from cascade.simulate.codes import SurfaceCode
from cascade.train.run import train

# The taps of the 3 x 3 surface window (k = 3 ky + kx) that the cross keeps.
CROSS = [1, 3, 4, 5, 7]


class CrossCode(SurfaceCode):
    """The rotated surface code under another name, so that it gets its own family."""

    def __init__(self, d: int):
        super().__init__(d)
        self.name = f"cross_d{d}"


def cross_stencils(code: CrossCode) -> CodeStencils:
    """The surface stencils with the cross as the trunk window. No geometry: the reference
    convolution runs it."""
    g = code.d + 1
    y, x = np.divmod(np.arange(g * g), g)
    sites = np.stack([x, y], axis=1)
    window = np.array([(0, -1), (-1, 0), (0, 0), (1, 0), (0, 1)])
    trunk = Stencil(offset_table(sites, sites, window), (x + y) % 2, 3, 1)
    return dataclasses.replace(surface_stencils(code), trunk=(trunk,))


CROSS_FAMILY = Family(CrossCode, lambda c: CrossCode(c.d), cross_stencils, rounds_per_d=2)


def test_a_registered_family_builds_its_decoder_from_its_own_stencils(monkeypatch):
    """The decoder of a registered code runs the family's stencils: its logits equal those of
    the surface decoder whose 3 x 3 kernels are zero off the cross."""
    monkeypatch.setitem(FAMILIES, "cross", CROSS_FAMILY)
    config = DecoderConfig("cascade", width=16, depth=2, gru_hidden=16)
    torch.manual_seed(0)
    cross = Decoder(CrossCode(3), config).eval()
    surface = Decoder(SurfaceCode(3), config).eval()
    state = cross.state_dict()
    for name, w in state.items():
        if w.ndim == 5 and name.startswith("trunk."):
            assert w.shape[3] == len(CROSS), name
            full = torch.zeros(*w.shape[:3], 9, w.shape[4])
            full[:, :, :, CROSS] = w
            state[name] = full
    surface.load_state_dict(state)
    x = random_syndromes(SurfaceCode(3), 4, seed=0)
    with torch.no_grad():
        # Exact: the zero taps add exact zeros to the same sums in the same order.
        torch.testing.assert_close(cross(x), surface(x), rtol=0, atol=0)


def test_a_registered_family_trains_from_a_config(monkeypatch, tmp_path):
    """code.family selects the registered family: the config takes its default rounds
    (rounds_per_d * d), and one CPU training step on its circuits moves every parameter."""
    monkeypatch.setitem(FAMILIES, "cross", CROSS_FAMILY)
    cfg = make_config(
        None, tmp_path, "code.family=cross", "code.d=3", "code.name=cross_d3",
        "train.max_steps=1", "train.shots_per_step=16", "decoder.width=16", "decoder.depth=1",
        "curriculum.enabled=false", "ema.enabled=false",
    )  # fmt: skip
    assert cfg.circuit.rounds == 6
    torch.manual_seed(0)
    initial = build_model(cfg).state_dict()
    model = train(cfg).model
    assert model.trunk[0].steps[0].stencil.taps == len(CROSS)
    for name, p in model.named_parameters():
        assert not torch.equal(p.detach().cpu(), initial[name]), f"{name} did not train"
