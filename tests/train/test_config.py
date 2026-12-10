"""Hydra composition of the training config: the decoder of each recipe and the code, rounds and
noise of a composed experiment."""

from dataclasses import asdict
from pathlib import Path

import pytest

from cascade.config import compose
from cascade.model.presets import DecoderConfig

RECIPES = sorted(p.stem for p in (Path(__file__).parents[2] / "src/cascade/conf/recipe").iterdir())


@pytest.mark.parametrize(
    "overrides", [[f"+recipe={r}"] for r in RECIPES] + [["preset=cascade"], ["preset=rapids"]]
)
def test_hydra_and_python_build_the_same_preset_decoder(overrides):
    """A composed config's decoder equals `DecoderConfig(preset, sizes)` in every field, and it
    is its preset. The recipes set the sizes width, depth and monarch_blocks."""
    composed = DecoderConfig(**compose(*overrides).decoder)
    sizes = ("width", "depth", "monarch_blocks")
    python = DecoderConfig(composed.preset, **{k: getattr(composed, k) for k in sizes})
    assert asdict(composed) == asdict(python)
    assert composed.is_preset(composed.preset)


@pytest.mark.parametrize(
    "overrides,rounds",
    [
        (["code=surface", "code.d=7"], 7),
        (["code=color", "code.d=5"], 15),
        (["code=bb"], 6),
        (["code=bb", "code.name=bb144"], 12),
        (["code=bb", "code.name=bb288"], 18),
        (["code=color", "code.d=5", "circuit.rounds=4"], 4),
        (["+recipe=rapids_bb144"], 36),
    ],
)
def test_rounds_default_to_the_codes_and_follow_a_code_change(overrides, rounds):
    """Without `circuit.rounds`, a memory experiment runs d rounds on the surface and BB codes
    and 3 d on the color code, for the code the overrides select. A set value wins."""
    assert compose(*overrides).circuit.rounds == rounds


@pytest.mark.parametrize("overrides", [["code.name=bb144"], ["code=color", "code.name=surface_d5"]])
def test_a_code_name_that_is_not_the_built_codes_fails_at_composition(overrides):
    """`code.name`, which names the run, is the name of the code that training builds."""
    with pytest.raises(ValueError, match="code.name"):
        compose(*overrides)


@pytest.mark.parametrize(
    "overrides,runs",
    [
        (["noise=na10"], True),
        (["noise=na10", "circuit.schedule=xzzx"], True),
        (["code=color", "noise=na10"], True),
        (["noise=na10", "circuit.schedule=cx"], False),
        (["code=bb", "noise=na10"], False),
        (["code=bb", "circuit.schedule=cz"], False),
    ],
)
def test_composition_refuses_a_noise_or_schedule_that_the_code_cannot_run(overrides, runs):
    """na10 needs a CZ circuit: the surface code takes the cz schedule from it, the color code
    runs CZ gates, and the BB code has only its CX schedule."""
    if runs:
        assert compose(*overrides).noise.model == "na10"
    else:
        with pytest.raises(ValueError, match="noise.model|circuit.schedule"):
            compose(*overrides)
