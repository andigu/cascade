"""Each preset trains and decodes on the surface, BB and color codes at small size."""

from functools import partial

import numpy as np
import pytest
import torch
from helpers import CODES, build, random_syndromes

from cascade.data import Dataset
from cascade.layout import input_layout
from cascade.model.presets import PRESETS, DecoderConfig, require_preset
from cascade.model.quant.integer import QuantizedDecoder
from cascade.simulate.circuits import memory
from cascade.simulate.codes import ColorCode, SurfaceCode

INTEROP = ["surface_d3", "bb72", "color_d3"]
# The presets and off-preset combinations of the block knobs: (preset, fields). At width 16 the
# convolutions have 16 channels.
OFF_PRESET = {"integer": False}
BOTTLENECK = {"block": "bottleneck"}
CONFIGS = {
    **{p: (p, {}) for p in PRESETS},
    "bottleneck": ("cascade", BOTTLENECK),
    "bottleneck_monarch_depthwise": (
        "cascade",
        {**BOTTLENECK, "monarch": True, "groups": -1, **OFF_PRESET},
    ),
    "bottleneck_grouped": ("cascade", {**BOTTLENECK, "groups": 2, **OFF_PRESET}),
    "inverted_dense": ("rapids", {"monarch": False, "groups": 1, **OFF_PRESET}),
}


@pytest.mark.parametrize("name", INTEROP)
@pytest.mark.parametrize("config", list(CONFIGS))
def test_config_trains_on_code(config, name):
    """Forward gives one logit per logical; backward reaches every parameter."""
    preset, fields = CONFIGS[config]
    model = build(preset, name, **fields)
    code = CODES[name]
    x = random_syndromes(code, 4, seed=1)
    model.init_scales(x)
    model.train()
    logits = model(x)
    assert logits.shape == (4, len(code.z_logicals))
    labels = torch.randint(0, 2, logits.shape, generator=torch.Generator().manual_seed(0))
    torch.nn.functional.binary_cross_entropy_with_logits(logits, labels.float()).backward()
    for pname, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), pname
        assert p.grad.abs().sum() > 0, pname


@pytest.mark.parametrize("config", list(CONFIGS))
def test_optimizer_groups_partition_the_parameters(config):
    preset, fields = CONFIGS[config]
    model = build(preset, "bb72", **fields)
    groups = model.optimizer_groups()
    ids = [id(p) for g in groups.values() for p in g]
    assert sorted(ids) == sorted(id(p) for p in model.parameters())
    assert len(ids) == len(set(ids))
    for p, (g, rows, cols) in groups["muon"].items():
        assert g * rows * cols == p.numel()
    if config == "rapids":
        assert len(groups["scales"]) == len(
            [n for n, _ in model.named_parameters() if n.endswith("log_scale")]
        )


def _trunk_site(code, x: int, y: int) -> int:
    """The trunk site of the check at (x, y), as the stencils number the sites: the grid cell
    y (d + 1) + x on the surface code, the check id on the BB code, and the tile in the order of
    its first check on the color code."""
    sites = [tuple(c) for c in np.asarray(code.check_coords)[:, :2].tolist()]
    if isinstance(code, SurfaceCode):
        return y * (code.d + 1) + x
    if isinstance(code, ColorCode):
        return list(dict.fromkeys(sites)).index((x, y))
    return sites.index((x, y))


@pytest.mark.parametrize("name", INTEROP)
def test_each_detection_event_reaches_the_trunk_site_of_its_check(name):
    """Dataset.format then Decoder.sites puts detector j's event at its round and its check's
    trunk site, and nowhere else."""
    code = CODES[name]
    rounds = 3
    ds = Dataset(code, partial(memory, code, rounds, "depolarizing"), 1, 0.0)
    coords = ds.circuit(0.0).detector_coords.astype(int)
    n = len(coords)
    codes = build("cascade", name).sites(torch.from_numpy(ds.format(np.eye(n, dtype=bool))))
    # A merged color cell holds 3 x + z; an event is a code of 2 in either check.
    event = (codes // 3 == 2) | (codes % 3 == 2) if isinstance(code, ColorCode) else codes == 2
    for j, (x, y, t, _) in enumerate(coords):
        assert torch.nonzero(event[j]).tolist() == [[t, _trunk_site(code, x, y)]], j


@pytest.mark.parametrize("name", INTEROP)
@pytest.mark.parametrize("preset", list(PRESETS))
def test_evaluation_is_per_sample(preset, name):
    """In evaluation, decoding a batch equals decoding each shot alone.

    The rapids preset decodes with the integer `QuantizedDecoder`. Its trunk sums integers
    exactly, and its tail adds in a fixed order for every row, so the logits are equal bit for
    bit. The cascade preset decodes in fp64. Its matmuls may sum in an order that depends on the
    batch size, which moves a logit by a few ulp of 2**-52 per layer. The tolerance 1e-10 holds
    that with a wide margin, and a shot that reads another shot moves a logit far more.
    """
    model = build(preset, name)
    if preset == "cascade":
        model = model.double()
    code = CODES[name]
    x = random_syndromes(code, 5, seed=2)
    model.init_scales(x)
    model.train()
    with torch.no_grad():
        model(x)  # move the BatchNorm statistics
    model.eval()
    decode = QuantizedDecoder.from_qat(model, code) if preset == "rapids" else model
    with torch.no_grad():
        batch = decode(x)
        single = torch.cat([decode(x[i : i + 1]) for i in range(5)])
    if preset == "rapids":
        assert torch.equal(batch, single)
    else:
        torch.testing.assert_close(batch, single, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("preset", list(PRESETS))
def test_bb_trunk_commutes_with_torus_translation(preset):
    """Translating the syndrome on the torus translates the trunk features."""
    model = build(preset, "bb72")
    code = CODES["bb72"]
    x = random_syndromes(code, 3, seed=3)
    model.init_scales(x)
    model.eval()
    l, m = code.l, code.m
    # Translation (b, i, j) -> (b, i + 1, j) of check b * lm + i * m + j.
    perm = np.roll(np.arange(code.num_checks).reshape(2, l, m), -1, axis=1).reshape(-1)
    cells = input_layout(code).cells
    shifted = torch.zeros_like(x).flatten(2)
    shifted[:, :, cells[perm]] = x.flatten(2)[:, :, cells]
    shifted = shifted.view_as(x)

    def trunk(inp):
        h = model.embed(model.sites(inp))
        for block in model.trunk:
            h = block(h)
        return h.values

    with torch.no_grad():
        torch.testing.assert_close(trunk(shifted)[:, :, perm], trunk(x), rtol=1e-5, atol=1e-5)


def test_features_of_round_t_read_no_frame_after_t_plus_depth_plus_one():
    """Each trunk block looks one frame ahead and the head one more."""
    model = build("cascade", "surface_d3")
    model.eval()
    code = CODES["surface_d3"]
    x = torch.cat([random_syndromes(code, 2, seed=4), random_syndromes(code, 2, seed=5)], dim=1)
    y = x.clone()
    y[:, -1] = torch.where(x[:, -1] > 0, 3 - x[:, -1], 0)  # flip every event of the last frame
    with torch.no_grad():
        fa, fb = model.features(x), model.features(y)
        a, b = model(x), model(y)
    last = x.shape[1] - 1
    first_reader = last - (model.config.depth + 1)
    torch.testing.assert_close(fa[:, :first_reader], fb[:, :first_reader], rtol=0, atol=0)
    assert not torch.equal(fa[:, first_reader], fb[:, first_reader])
    assert not torch.equal(a, b)


def test_require_accepts_only_the_unchanged_preset():
    """`require_preset` passes the preset and refuses another preset or a changed preset
    field. Groups equal to the channel count are the depthwise preset; sizes are free."""
    cfg = DecoderConfig("rapids", width=16, depth=2)
    require_preset(cfg, "rapids", "the export")
    with pytest.raises(ValueError):
        require_preset(cfg, "cascade", "the export")
    mixed = DecoderConfig("rapids", width=16, depth=2, integer=False)
    assert mixed.changed() == ["integer"]
    with pytest.raises(ValueError):
        require_preset(mixed, "rapids", "the export")
    require_preset(DecoderConfig("rapids", width=16, depth=2, groups=16), "rapids", "the export")
    require_preset(
        DecoderConfig("rapids", width=16, depth=2, gru_hidden=16), "rapids", "the export"
    )
    for field, value in (("expansion", 4), ("readout_base", 128)):
        assert DecoderConfig("rapids", width=16, depth=2, **{field: value}).changed() == [field]


@pytest.mark.parametrize(
    "fields",
    [{"preset": "cascade", "integer": True}, {"preset": "rapids", "groups": 4, "act": "silu"},
     {"preset": "cascade", "expansion": 0}, {"preset": "rapids", "groups": 3, "integer": False},
     {"preset": "rapids", "groups": 0, "integer": False}],
)  # fmt: skip
def test_unsupported_configs_raise(fields):
    with pytest.raises(ValueError):
        DecoderConfig(width=16, depth=2, **fields)


@pytest.mark.parametrize("preset", list(PRESETS))
def test_embedding_row_zero_gets_no_gradient(preset):
    """Row 0 (no detector) of the embedding table gets no gradient, while the rows that the
    input reads do."""
    model = build(preset, "surface_d3")
    x = random_syndromes(CODES["surface_d3"], 4, seed=1)
    x[:, 0] = 0  # the first frame reads row 0 at every site
    model.init_scales(x)
    model.train()
    model(x).sum().backward()
    grad = model.embedding.weight.grad
    assert torch.equal(grad[0], torch.zeros_like(grad[0]))
    assert (grad[1:].abs().sum(1) > 0).all()
