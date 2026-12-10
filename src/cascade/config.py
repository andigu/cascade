"""Hydra composition of a training config, and the checks that a composed config must pass."""

from pathlib import Path

from omegaconf import DictConfig, OmegaConf


def compose(*overrides: str) -> DictConfig:
    """Return the training config of Hydra overrides, such as `+recipe=rapids_surface_d3`.
    `check` raises on a config whose code, noise and circuit do not fit."""
    from hydra import compose, initialize_config_dir

    with initialize_config_dir(str(Path(__file__).resolve().parent / "conf"), version_base=None):
        cfg = compose("config", overrides=list(overrides))
    check(cfg)
    return cfg


def default_rounds(*, _root_: DictConfig) -> int:
    """The `${default_rounds:}` resolver of the code groups: the rounds of the memory experiment
    that leaves `circuit.rounds` unset: `Family.rounds_per_d` times d, so 3 d on the color code
    and d on the others."""
    from cascade.builders import build_code
    from cascade.families import FAMILIES

    return FAMILIES[_root_.code.family].rounds_per_d * build_code(_root_.code).d


OmegaConf.register_new_resolver("default_rounds", default_rounds)


def check(cfg: DictConfig) -> None:
    """Raise unless `code.name` names the code that `cfg.code` builds, and the noise model has a
    rule for every operation of the circuit schedule. Training calls it before it starts."""
    from cascade.builders import build_code
    from cascade.simulate.circuits import memory

    code = build_code(cfg.code)
    if cfg.code.name != code.name:
        raise ValueError(
            f"code.name={cfg.code.name!r} is not the code that code.family={cfg.code.family!r} "
            f"builds ({code.name}); select a BB code with code=bb code.name=NAME"
        )
    try:
        memory(code, 1, cfg.noise.model, cfg.noise.p, schedule=cfg.circuit.schedule)
    except ValueError as e:
        raise ValueError(
            f"noise.model={cfg.noise.model!r} with circuit.schedule={cfg.circuit.schedule!r} does "
            f"not run on {code.name}: {e}"
        ) from e
