"""Build the decoder, data and trainer from a config, and run Lightning `fit`."""

import logging
from datetime import timedelta
from pathlib import Path

import lightning as L
import torch
from lightning.pytorch.callbacks import Callback, LearningRateMonitor
from lightning.pytorch.loggers import CSVLogger, Logger
from omegaconf import DictConfig, OmegaConf

from cascade.builders import build_model, make_dataset
from cascade.config import check
from cascade.train.checkpoint import Checkpoint
from cascade.train.ema import EMA
from cascade.train.module import DecoderModule

log = logging.getLogger(__name__)

# Config keys that a resumed run may change: they do not change what the run trains.
RESUME_FREE = (
    "ckpt_path", "output_dir", "run_name", "hardware", "wandb", "compile", "checkpoint", "val",
    "bench", "train.max_steps", "train.log_every_n_steps",
)  # fmt: skip


def _torch_setup(cfg: DictConfig) -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.deterministic = bool(cfg.train.deterministic)
    torch.set_float32_matmul_precision("high")
    torch._dynamo.config.optimize_ddp = False
    import torch._inductor.config as inductor

    inductor.coordinate_descent_tuning = cfg.compile.coordinate_descent_tuning
    inductor.combo_kernels = cfg.compile.combo_kernels


def _loggers(cfg: DictConfig, output_dir: Path) -> list[Logger]:
    # One version_<n>/ folder per launch.
    loggers: list[Logger] = [CSVLogger(save_dir=output_dir / "logs", name="")]
    if cfg.wandb.enabled:
        from lightning.pytorch.loggers import WandbLogger  # needs the "wandb" extra

        wandb = WandbLogger(
            project=cfg.wandb.project, entity=cfg.wandb.entity, name=cfg.run_name,
            save_dir=str(output_dir),
        )  # fmt: skip
        wandb.log_hyperparams(OmegaConf.to_container(cfg, resolve=True))
        loggers.append(wandb)
    return loggers


def per_device_batch(shots_per_step: int, world_size: int) -> int:
    """Return the shots per device of a step. Raise unless the devices split the shots evenly."""
    if shots_per_step % world_size:
        raise ValueError(
            f"train.shots_per_step={shots_per_step} does not divide over {world_size} devices"
        )
    return shots_per_step // world_size


def resolve_ckpt(ckpt_path: str | None, output_dir: Path) -> Path | None:
    """Return the checkpoint to resume from. "last" means the run's last.ckpt if it exists."""
    if ckpt_path is None:
        return None
    if ckpt_path == "last":
        last = output_dir / "checkpoints" / "last.ckpt"
        return last if last.is_file() else None
    return Path(ckpt_path)


def _flat(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        out |= _flat(v, f"{key}.") if isinstance(v, dict) else {key: v}
    return out


def check_resume(cfg: DictConfig, ckpt: Path) -> None:
    """Raise unless `cfg` equals the config that trained `ckpt`, but for the RESUME_FREE keys."""
    saved = torch.load(ckpt, map_location="cpu", weights_only=True, mmap=True)
    old = _flat(saved["hyper_parameters"]["cfg"])
    new = _flat(OmegaConf.to_container(cfg, resolve=True))
    free = lambda k: any(k == f or k.startswith(f"{f}.") for f in RESUME_FREE)
    diff = [k for k in sorted(old.keys() | new.keys()) if not free(k) and old.get(k) != new.get(k)]
    if diff:
        changes = "; ".join(f"{k}: {old.get(k)!r} -> {new.get(k)!r}" for k in diff)
        raise ValueError(
            f"{ckpt} was trained with another config ({changes}). Use another output_dir, "
            "or delete its checkpoints/ and final.ckpt to start over in this one."
        )
    log.info("Resuming from step %d of %s", saved["global_step"], ckpt)


def train(cfg: DictConfig) -> DecoderModule:
    """Train a decoder as `cfg` sets out, and return the trained module."""
    check(cfg)
    _torch_setup(cfg)
    L.seed_everything(cfg.seed, workers=True)
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = resolve_ckpt(cfg.ckpt_path, output_dir)
    if ckpt_path is not None:
        check_resume(cfg, ckpt_path)
    elif any((output_dir / "checkpoints").glob("*.ckpt")) or (output_dir / "final.ckpt").exists():
        raise FileExistsError(
            f"{output_dir} holds the checkpoints of another run. Use another output_dir, or "
            "delete its checkpoints/ and final.ckpt to start over in this one."
        )
    curriculum_path = output_dir / "curriculum.json" if cfg.curriculum.enabled else None

    module = DecoderModule(cfg, build_model(cfg), curriculum_path)
    t, hw, val = cfg.train, cfg.hardware, cfg.val

    callbacks: list[Callback] = []
    # EMA comes before the checkpoint, so the final checkpoint holds the copied average.
    if cfg.ema.enabled:
        callbacks.append(EMA(cfg.ema.start_step, cfg.ema.decay, cuda_graph=t.cuda_graph))
    callbacks.append(
        Checkpoint(
            dirpath=output_dir / "checkpoints",
            filename="{step}",
            save_last=True,
            save_top_k=-1,
            train_time_interval=timedelta(minutes=cfg.checkpoint.every_minutes),
            enable_version_counter=False,
        )
    )
    callbacks.append(LearningRateMonitor())
    accelerator = hw.accelerator
    if accelerator == "auto":
        # Never MPS: the metrics use fp64.
        accelerator = "cuda" if torch.cuda.is_available() else "cpu"
    trainer = L.Trainer(
        accelerator=accelerator,
        devices=hw.devices,
        num_nodes=hw.num_nodes,
        strategy=hw.strategy,
        benchmark=hw.benchmark,
        precision=t.precision,
        max_steps=t.max_steps,
        log_every_n_steps=t.log_every_n_steps,
        logger=_loggers(cfg, output_dir),
        callbacks=callbacks,
        enable_model_summary=False,
        val_check_interval=val.every_n_steps if val.enabled else None,
        check_val_every_n_epoch=None if val.enabled else 1,
        limit_val_batches=val.num_batches if val.enabled else 0,
        num_sanity_val_steps=0,
    )
    from cascade.data import DecoderDataModule

    # The loaders build after the checkpoint restores, so a resumed run draws new samples.
    data = DecoderDataModule(
        make_dataset(cfg),
        per_device_batch(t.shots_per_step, trainer.num_nodes * trainer.num_devices),
        cfg.noise.p if module.curriculum is None else module.curriculum.start,
        seed=cfg.seed,
        curriculum=curriculum_path,
        val_p=list(val.p) if val.enabled else [],
        val_batch_size=val.batch_size,
        num_workers=hw.num_workers,
        prefetch_factor=hw.prefetch_factor,
    )
    # The training stream is endless, so the run is one epoch that max_steps ends.
    trainer.fit(module, datamodule=data, ckpt_path=ckpt_path, weights_only=True)
    return module
