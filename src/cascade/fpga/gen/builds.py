"""The final FPGA builds of builds.json.

An entry names the training recipe whose decoder it runs (`recipe`, with optional Hydra
`overrides`), its code (`design`), the arguments of its generator (`args`), and its chips. Each
chip names its part of a two-FPGA build (`part`: a, b or null) and the Vivado environment of each
stage (`synth`, `place`, `route`; cascade/fpga/flow.py). A two-FPGA build gives the clock cycles
of the link between its parts (`link_cycles`), which `flow cosim` models as a fixed delay. When
the two chips of a two-FPGA decoder need different generator arguments, each is a build of its
own. The export is an argument of every command that runs the generator.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from cascade.fpga import FPGA_DIR, generated_dir

BUILDS = FPGA_DIR / "builds.json"


def _all() -> dict[str, dict]:
    return json.loads(BUILDS.read_text())


def names() -> list[str]:
    """The build keys."""
    return list(_all())


def gen_dir(name: str, gen: str | None = None) -> Path:
    """The generated directory of build `name`: `gen` if given, else BUILD/gen/<name>."""
    return Path(gen).resolve() if gen else generated_dir(name)


def load(name: str) -> dict:
    """The build `name`."""
    builds = _all()
    if name not in builds:
        raise KeyError(f"no build {name!r} in {BUILDS}; known: {', '.join(builds)}")
    return builds[name]


def training(name: str) -> list[str]:
    """The Hydra overrides of the training run that build `name` expects."""
    b = load(name)
    return [f"+recipe={b['recipe']}", *b.get("overrides", [])]


def expected_config(name: str) -> dict:
    """The code name and the `DecoderConfig` fields of build `name`'s training recipe, as the
    `config` key of an export holds them (`cascade.export.integer_export`)."""
    from dataclasses import asdict

    from cascade.builders import build_code
    from cascade.config import compose
    from cascade.model.presets import DecoderConfig

    cfg = compose(*training(name))
    return {"code": build_code(cfg.code).name, "decoder": asdict(DecoderConfig(**cfg.decoder))}


def check(name: str, params: Path) -> None:
    """Raise unless the export `params` holds the decoder of build `name`'s training recipe:
    the same code and the same `DecoderConfig` fields."""
    with np.load(params) as archive:
        if "config" not in archive.files:
            raise ValueError(
                f"the export {params} records no decoder config; write it again with "
                "`python -m cascade.export integer` or `finalize --export`"
            )
        got = json.loads(str(archive["config"]))
    want = expected_config(name)
    got = {"code": got["code"], **got["decoder"]}
    want = {"code": want["code"], **want["decoder"]}
    bad = [k for k in sorted(got.keys() | want.keys()) if got.get(k) != want.get(k)]
    if bad:
        diff = ", ".join(f"{k} is {got.get(k)!r}, the build expects {want.get(k)!r}" for k in bad)
        raise ValueError(
            f"the export {params} does not fit build {name} (training: {' '.join(training(name))})"
            f": {diff}"
        )


def command(name: str, params: Path) -> tuple[list[str], list[str]]:
    """The generator command (after `python -m`) and its options for build `name` on the export
    `params`."""
    r = load(name)
    return ["cascade.fpga.gen", r["design"]], ["--export", str(params), *r["args"]]
