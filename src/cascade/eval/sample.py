"""Score a form of a trained decoder at one point (p, rounds) of its memory experiment.

    run = load_run("runs/rapids_surface_d3")
    stats = evaluate(run.form(), run, p=0.003, rounds=3, stop=Stop(max_shots=10_000))

A shot fails when any basis observable is wrong. A point stops at `Stop.max_shots`, or when it
reaches `Stop.target_errors` errors and the relative standard error of its per-round rate is at
most `Stop.target_rel` (`cascade.eval.rates.done`). The precision rule holds for one observable
only; with several, a point stops on its errors.

With `out`, the point appends sinter rows to OUT/rank_<rank>.csv: one every `flush_seconds` and
one at the end, each with the shots since the previous row. A point that the file already holds
raises `PointExists` unless `resume` is set; then the point starts from the shots and errors of
its saved rows, and the sampler takes the number of saved rows as its restart counter, so it
draws new shots.
"""

import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import sinter
import torch
from torch.utils.data import DataLoader

from cascade.checkpoints import Run
from cascade.eval import rates
from cascade.eval.forms import BATCH_SIZE
from cascade.eval.tasks import rows_file, saved_rows, task

# Point i of a command samples stream EVAL_STREAM + i of the training seed. Training and
# validation sample streams below EVAL_STREAM, so evaluation never replays the shots of a run.
EVAL_STREAM = 1 << 32


class PointExists(FileExistsError):
    """The rows file already holds the point, and `resume` is not set."""


@dataclass(frozen=True)
class Stop:
    """The stopping rule of a point (see the module docstring)."""

    max_shots: int = 10**9
    target_errors: int = 25
    target_rel: float = math.inf


def evaluate(
    decode: Callable[[torch.Tensor], torch.Tensor], run: Run, p: float, rounds: int, *,
    name: str | None = None, batch_size: int = BATCH_SIZE, stop: Stop | None = None, rank: int = 0,
    stream: int = 0, workers: int = 0, out: Path | None = None, resume: bool = False,
    flush_seconds: float = 60.0,
) -> sinter.TaskStats:  # fmt: skip
    """Decode shots of the point (p, rounds) of `run`'s experiment until it stops; return its
    totals.

    `decode` maps syndrome codes (B, T, *grid) on `run.device` to the logits of the basis
    logicals (B, len(code.z_basis)): a form (`Run.form`) or its `Streamer`. `name` is the sinter
    decoder name (default: `run.decoder_name(decode.name)`). The shots come from the training
    seed, rank `rank` and stream EVAL_STREAM + `stream`; `workers` loader processes sample them.
    `out`, `resume` and `flush_seconds` set the rows file (see the module docstring).
    """
    stop = Stop() if stop is None else stop
    code, cfg, device = run.code, run.cfg, run.device
    name = run.decoder_name(decode.name) if name is None else name
    noise, schedule = cfg.noise.model, cfg.circuit.schedule
    t = task(code, rounds, noise, p, schedule, name)
    sid, meta = t.strong_id(), t.json_metadata
    del t
    path = None if out is None else rows_file(Path(out), rank)
    saved = [] if path is None else saved_rows(path, sid)
    if saved and not resume:
        raise PointExists(
            f"{path} already holds {sum(s['shots'] for s in saved)} shots of the point p={p}, "
            f"R={rounds}; pass --resume to add new shots, or use another --rank"
        )
    ds = run.dataset(rounds, batch_size=batch_size, p=p, rank=rank, restart=len(saved),
                     stream=EVAL_STREAM + stream)  # fmt: skip
    loader = DataLoader(ds, batch_size=None, num_workers=workers)
    basis = torch.tensor(code.z_basis, device=device)
    target_rel = stop.target_rel if len(code.z_basis) == 1 else math.inf
    shots = saved_shots = sum(s["shots"] for s in saved)
    errors = saved_errors = sum(s["errors"] for s in saved)
    seconds = sum(s["seconds"] for s in saved)
    t0 = saved_t = time.monotonic()

    def flush() -> None:
        nonlocal saved_shots, saved_errors, saved_t
        if path is None or shots == saved_shots:
            return
        now = time.monotonic()
        row = sinter.TaskStats(strong_id=sid, decoder=name, json_metadata=meta,
                               shots=shots - saved_shots, errors=errors - saved_errors,
                               seconds=now - saved_t)  # fmt: skip
        with path.open("a") as f:
            f.write(row.to_csv_line() + "\n")
        saved_shots, saved_errors, saved_t = shots, errors, now

    def done() -> bool:
        return shots >= stop.max_shots or rates.done(
            shots, errors, rounds, stop.target_errors, target_rel
        )

    if not done():
        for x, labels, _ in loader:
            x = x.to(device)
            y = labels.to(device)[:, basis].bool()
            with torch.no_grad():
                wrong = ((decode(x) > 0) != y).any(1)
            shots += len(x)
            errors += int(wrong.sum())
            if done():
                break
            if time.monotonic() - saved_t >= flush_seconds:
                flush()
    flush()
    return sinter.TaskStats(strong_id=sid, decoder=name, json_metadata=meta, shots=shots,
                            errors=errors, seconds=seconds + time.monotonic() - t0)  # fmt: skip
