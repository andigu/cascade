"""The three-stage noise curriculum, and the file that carries its rate to the data workers.

The training process writes the current error rate to the curriculum file, and the data workers
read it. The file holds one JSON object `{"p": float}`.
"""

import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from omegaconf import DictConfig

# The stage-1 rate as a fraction of the target rate, when the config gives no start.
START_FRACTION = 0.3


def write_curriculum(path: Path, p: float) -> None:
    """Write the error rate to `path` in one atomic replace."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"p": p}))
    os.replace(tmp, path)


class CurriculumReader:
    """Reads the current error rate of the curriculum in a data worker.

    The reader checks the file on every call and parses it when its inode, mtime or size
    changes. Until the file holds a valid rate, the reader returns `default_p`.
    """

    def __init__(self, path: Path, default_p: float):
        self.path = Path(path)
        self.p = default_p
        self._signature = None

    def current_p(self) -> float:
        """Return the latest error rate that the training process wrote."""
        try:
            stat = self.path.stat()
            signature = (stat.st_ino, stat.st_mtime_ns, stat.st_size)
            if signature != self._signature:
                p = float(json.loads(self.path.read_text())["p"])
                if not (math.isfinite(p) and p >= 0):
                    raise ValueError(f"invalid curriculum rate {p}")
                self.p, self._signature = p, signature
        except (OSError, ValueError, KeyError, TypeError):
            # A missing or half-written file keeps the previous rate.
            pass
        return self.p


@dataclass
class Curriculum:
    """Physical error rate p as a function of the optimizer step.

    Stage 1 holds p = `start` for `stage1_steps` steps. It ends early once the running
    inaccuracy reaches `inacc_target` (see `end_stage1`). Stage 2 steps p through `levels` evenly
    spaced rates from `start` to `end` over `stage2_steps` steps, so the data workers rebuild their
    circuit at most `levels` times. Stage 3 holds `end`. The only state is the step at which
    stage 1 ended early.
    """

    start: float
    end: float
    stage1_steps: int
    stage2_steps: int
    levels: int
    inacc_target: float | None = None
    stage1_end: int | None = None

    def __post_init__(self) -> None:
        if self.stage1_steps <= 0 or self.stage2_steps <= 0:
            raise ValueError("stage1_steps and stage2_steps must be positive")
        if self.levels < 2:
            raise ValueError("levels must be at least 2")
        if not 0 < self.start < self.end:
            raise ValueError("the curriculum needs 0 < start < end")
        if self.inacc_target is not None and self.inacc_target <= 0:
            raise ValueError("inacc_target must be positive")

    def _stage1_end(self) -> int:
        return self.stage1_steps if self.stage1_end is None else self.stage1_end

    def stage(self, step: int) -> int:
        """Return the stage (1, 2 or 3) of `step`."""
        if step < self._stage1_end():
            return 1
        if step < self._stage1_end() + self.stage2_steps:
            return 2
        return 3

    def p(self, step: int) -> float:
        """Return the physical error rate at `step`."""
        match self.stage(step):
            case 1:
                return self.start
            case 2:
                level = (step - self._stage1_end()) * self.levels // self.stage2_steps
                return float(np.linspace(self.start, self.end, self.levels)[level])
        return self.end

    def can_end_stage1(self, step: int) -> bool:
        """Return whether stage 1 can still end early at `step`."""
        return self.inacc_target is not None and self.stage1_end is None and self.stage(step) == 1

    def end_stage1(self, step: int) -> None:
        """End stage 1 at `step`."""
        if not self.can_end_stage1(step):
            raise RuntimeError(f"stage 1 cannot end early at step {step}")
        self.stage1_end = step

    def _settings(self) -> dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if k != "stage1_end"}

    def state_dict(self) -> dict[str, Any]:
        """Return the state for a checkpoint, with the settings it belongs to."""
        return {"settings": self._settings(), "stage1_end": self.stage1_end}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore the state of `state_dict`. Raise if the checkpoint has other settings."""
        settings = self._settings()
        if state["settings"] != settings:
            raise ValueError(
                f"the checkpoint's curriculum {state['settings']} differs from {settings}"
            )
        self.stage1_end = state["stage1_end"]


def curriculum_from_config(cfg: DictConfig) -> Curriculum | None:
    """Return the curriculum of a training config, or None when it is off.

    The curriculum ends at `noise.p`. It starts at `curriculum.start`, or at START_FRACTION of
    `noise.p` when that is null.
    """
    c, p = cfg.curriculum, cfg.noise.p
    if not c.enabled:
        return None
    start = START_FRACTION * p if c.start is None else c.start
    return Curriculum(start, p, c.stage1_steps, c.stage2_steps, c.levels, c.inacc_target)
