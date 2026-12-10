"""Training checkpoints: find the checkpoint of a run directory and load its trained decoder.

A run directory is the `output_dir` of a training run. It holds `checkpoints/last.ckpt` and,
after `python -m cascade.export finalize`, `final.ckpt`.
"""

import hashlib
import warnings
from dataclasses import dataclass
from pathlib import Path

import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import IterableDataset

from cascade.simulate.codes import Code


def _step(ckpt: Path) -> int | None:
    """The training step of a checkpoint, or None if it records none."""
    step = torch.load(ckpt, map_location="cpu", weights_only=True, mmap=True).get("global_step")
    return None if step is None else int(step)


def run_dir(path: str | Path) -> Path:
    """The run directory of a checkpoint or of a run directory: `path` itself if it is a
    directory, the parent of `checkpoints/` for a file in it, else the file's directory."""
    path = Path(path)
    if path.is_dir():
        return path
    return path.parent.parent if path.parent.name == "checkpoints" else path.parent


def find_checkpoint(path: str | Path, final: bool = True) -> Path:
    """Return `path` if it is a file. For a run directory, return its `final.ckpt` if present
    and `final` is set, else its `checkpoints/last.ckpt`.

    Training that resumes after `finalize` leaves a `final.ckpt` of an earlier step than
    `checkpoints/last.ckpt`. Then the function warns and returns `checkpoints/last.ckpt`.
    """
    path = Path(path)
    if path.is_file():
        return path
    last = path / "checkpoints" / "last.ckpt"
    if final and (path / "final.ckpt").is_file():
        ckpt = path / "final.ckpt"
        if last.is_file():
            old, new = _step(ckpt), _step(last)
            if old is not None and new is not None and new > old:
                warnings.warn(
                    f"{ckpt} holds step {old}, but training went on to step {new} in {last}; "
                    f"this command reads {last}. Run `python -m cascade.export finalize {path}` "
                    "to finalize the new step", stacklevel=2,
                )  # fmt: skip
                return last
        return ckpt
    for ckpt in (last, path / "last.ckpt"):
        if ckpt.is_file():
            return ckpt
    raise FileNotFoundError(f"no checkpoint in {path}")


@dataclass
class Run:
    """A trained decoder and its experiment, loaded from a training checkpoint (`load_run`).

    `model` is the training module in evaluation mode on `device`. `finalization` is the record
    of `python -m cascade.export finalize`, or None for a checkpoint that it did not write.
    """

    path: Path
    cfg: DictConfig
    code: Code
    model: torch.nn.Module
    finalization: dict | None
    device: torch.device

    @property
    def finalized(self) -> bool:
        return self.finalization is not None

    def dataset(self, rounds: int | None = None, **kwargs) -> IterableDataset:
        """A `cascade.data.Dataset` stream of the run's memory experiment over `rounds` (default:
        the training length). `kwargs` are those of `Dataset`: `batch_size` and `p` are
        required; `seed` defaults to the training seed."""
        from cascade.builders import dataset_factory

        c = self.cfg
        rounds = c.circuit.rounds if rounds is None else rounds
        kwargs.setdefault("seed", c.seed)
        return dataset_factory(self.code, rounds, c.noise.model, c.circuit.schedule)(**kwargs)

    def form(self, which: str = "deployed"):
        """The form `which` of the trained decoder (`cascade.eval.forms.form`). The integer form
        warns unless `finalize` wrote the checkpoint: the integer constants fold the BatchNorm
        statistics that it recalibrates."""
        from cascade.eval.forms import form

        f = form(self.model, self.code, which)
        if f.name == "int":
            self.warn_unfinalized()
        return f

    def warn_unfinalized(self) -> None:
        """Warn unless `finalize` wrote the checkpoint."""
        if not self.finalized:
            warnings.warn(
                f"{self.path} is not finalized; `python -m cascade.export finalize` recalibrates "
                "the BatchNorm statistics that the integer constants fold", stacklevel=3
            )  # fmt: skip

    def decoder_name(self, form: str) -> str:
        """The sinter decoder name of a form: nn_, the start of the checkpoint's SHA-256, the
        form."""
        digest = hashlib.sha256(self.path.read_bytes()).hexdigest()[:12]
        return f"nn_{digest}_{form}"


def load_run(path: str | Path, device: str | torch.device = "cpu") -> Run:
    """Load the trained decoder of a checkpoint, or of a run directory (`find_checkpoint`).

    The model takes the averaged weights once the EMA has averaged a step, else the current
    weights. At the end of training the EMA copies the averaged weights into the model, so the
    model has the weights that training ends with.
    """
    from cascade.builders import build_code, build_model

    path = find_checkpoint(path)
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    cfg = OmegaConf.create(ckpt["hyper_parameters"]["cfg"])
    averaged = "averaging_state" in ckpt and ckpt["averaging_state"]["n_averaged"].item() > 0
    state = ckpt["state_dict"] if averaged else ckpt.get("current_model_state", ckpt["state_dict"])
    model = build_model(cfg)
    model.load_state_dict({k.removeprefix("model."): v for k, v in state.items()})
    device = torch.device(device)
    return Run(path, cfg, build_code(cfg.code), model.to(device).eval(), ckpt.get("finalization"),
               device)  # fmt: skip
