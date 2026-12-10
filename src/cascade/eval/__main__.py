"""Logical error rates of trained decoders.

Subcommands:

- `sweep CKPT`: score a form of a checkpoint's decoder over physical error rates p and round
  counts in sinter rows.
- `long sample CKPT`: score a form of a checkpoint's decoder on memory experiments far longer
  than the training length, one window of rounds at a time (`cascade.eval.streaming`).
- `long estimate`: estimate the shots the stopping rule needs at a guessed per-round rate.
- `summarize DIR`: report per-shot and per-round rates of the sinter rows in DIR.

`--form` picks the form (`cascade.eval.forms`): `deployed` (default) is the decoder that ships,
the integer decoder (`int`) for the rapids preset and the BatchNorm-folded module under bf16
autocast (`bf16`) for the cascade preset; `train` is the training module in fp32. Each row's
decoder name ends with the form. `--batch-size` defaults to the recipe's `bench.batch_size`.

`python -m cascade.baselines` runs the baselines on the same experiments.

CKPT is a run directory or a checkpoint; a checkpoint uses its training experiment: the code,
noise model and schedule from its config. A shot fails when any circuit observable is wrong.
Each process appends rows to OUT/rank_<rank>.csv (`cascade.eval.sample`); OUT defaults to
<run>/eval (sweep) or <run>/long (long sample). Processes with different --rank values sample
different shots. A point already in OUT/rank_<rank>.csv stops the command; --resume continues it
from its rows with new shots.

A point stops at --max-shots, or when it reaches --target-errors errors and the relative standard
error of its per-round rate is at most --target-rel. For one observable with shot failure rate P
over R rounds, the per-round rate is (1 - (1 - 2 P)^(1 / R)) / 2; near P = 1/2 the rule needs many
more shots (`long estimate`).

Usage:
    python -m cascade.eval sweep RUN --rank 0
    python -m cascade.eval long sample RUN --p 0.0015 --rounds 120,1000
    python -m cascade.eval summarize RUN/eval
"""

import argparse
import math
from pathlib import Path

import sinter
import torch

from cascade.checkpoints import load_run, run_dir
from cascade.cli import add_ckpt, add_device, device_of
from cascade.eval import rates
from cascade.eval.forms import BATCH_SIZE, FORMS, batch_size_of
from cascade.eval.sample import PointExists, Stop, evaluate
from cascade.eval.streaming import Streamer


def _setup(args, default_out: str):
    """Turn TF32 off and load the run of `args.ckpt`; set `args.out` (default <run>/NAME).
    Return the run and its form `args.form`."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    run = load_run(args.ckpt, device=device_of(args.device))
    args.out = args.out or run_dir(run.path) / default_out
    try:
        form = run.form(args.form)
    except ValueError as e:
        raise SystemExit(f"{run.path}: {e}") from e
    args.name = run.decoder_name(form.name)
    return run, form


def _score(decode, run, args, p: float, rounds: int, i: int, batch: int) -> None:
    stop = Stop(args.max_shots, args.target_errors, args.target_rel)
    try:
        stats = evaluate(decode, run, p, rounds, name=args.name, batch_size=batch, stop=stop,
                         rank=args.rank, stream=i, workers=args.workers, out=args.out,
                         resume=args.resume, flush_seconds=args.flush_seconds)  # fmt: skip
    except PointExists as e:
        raise SystemExit(str(e)) from e
    rates.report(stats)


def points(ps: list[float], rounds: list[int]) -> list[tuple[float, int]]:
    """(p, rounds) of every point: each p with each number of rounds."""
    return [(p, r) for p in ps for r in rounds]


def sweep(args) -> None:
    run, form = _setup(args, "eval")
    batch = batch_size_of(run.cfg, args.batch_size)
    grid = points(rates.p_grid(args), args.rounds or [run.cfg.circuit.rounds])
    for i, (p, rounds) in enumerate(grid):
        _score(form, run, args, p, rounds, i, batch)


def long_sample(args) -> None:
    run, form = _setup(args, "long")
    stream = Streamer(form, run.code, args.chunk_rounds)
    print(f"{run.code.name} on {run.device}: receptive field {stream.past} past and "
          f"{stream.future} future rounds; windows of {args.chunk_rounds} rounds", flush=True)  # fmt: skip
    for i, (p, rounds) in enumerate(points(args.p, args.rounds)):
        batch = max(1, min(args.batch_size or BATCH_SIZE, args.rounds_per_batch // rounds))
        _score(stream, run, args, p, rounds, i, batch)


def long_estimate(args) -> None:
    """Print the shots and rounds that the stopping rule needs per point at a guessed rate."""
    print(f"stopping rule: {args.target_errors} errors and relative error {args.target_rel} on "
          f"the per-round rate; guessed per-round rate {args.guess:.2e}")  # fmt: skip
    print(f"  {'p':>8} {'R':>6} {'P_shot':>9} {'shots':>10} {'rounds':>10}")
    for p, rounds in points(args.p, args.rounds):
        p_shot = rates.shot_rate(args.guess, rounds)
        n = rates.shots_for(args.guess, rounds, args.target_errors, args.target_rel)
        shots = "saturated" if math.isinf(n) else f"{n:.3g}"
        total = "" if math.isinf(n) else f"{n * rounds:.3g}"
        print(f"  {p:8.5f} {rounds:>6} {p_shot:9.3g} {shots:>10} {total:>10}")


def summarize(args) -> None:
    stats = sinter.read_stats_from_csv_files(*sorted(args.dir.glob("*.csv")))
    key = lambda m: (m["code"], m["noise"], m["schedule"] or "", m["p"], m["rounds"])
    for s in sorted(stats, key=lambda s: (s.decoder, *key(s.json_metadata))):
        rates.report(s)


def add_sampling(p: argparse.ArgumentParser, batch_help: str, out: str) -> None:
    add_ckpt(p)
    p.add_argument("--form", choices=FORMS, default="deployed",
                   help="deployed: the decoder that ships (default); train: the training module "
                   "in fp32; bf16: the folded module under bf16 autocast; int: the integer "
                   "decoder")  # fmt: skip
    p.add_argument("--out", type=Path,
                   help=f"folder of the rank_<rank>.csv rows (default: <run>/{out})")  # fmt: skip
    p.add_argument("--rank", type=int, default=0,
                   help="process index: picks the rows file and the sampler seed (default 0)")  # fmt: skip
    p.add_argument("--resume", action="store_true",
                   help="continue the points that the rows file already holds")  # fmt: skip
    add_device(p)
    p.add_argument("--batch-size", type=int, help=batch_help)
    p.add_argument("--workers", type=int, default=4, help="loader workers; 0 samples in process")
    p.add_argument("--flush-seconds", type=float, default=60.0,
                   help="seconds between saved rows of one point")  # fmt: skip


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m cascade.eval", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )  # fmt: skip
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("sweep", help="a decoder over p, in sinter rows")
    add_sampling(
        p,
        f"shots per batch; the default is the recipe's bench.batch_size, else {BATCH_SIZE}",
        "eval",
    )
    rates.add_p_grid(p)
    p.add_argument("--rounds", type=rates.ints,
                   help="rounds, comma-separated; the default is the training length")  # fmt: skip
    rates.add_stopping(p, 25, math.inf)
    p.set_defaults(fn=sweep)

    p = sub.add_parser("long", help="memory experiments far longer than the training length")
    long = p.add_subparsers(dest="long_cmd", required=True)

    def add_points(s: argparse.ArgumentParser, target_errors: int, target_rel: float) -> None:
        s.add_argument("--p", type=rates.floats, required=True,
                       help="physical error rates, comma-separated")  # fmt: skip
        s.add_argument("--rounds", type=rates.ints, required=True, help="rounds, comma-separated")
        rates.add_stopping(s, target_errors, target_rel)

    s = long.add_parser("sample", help="the decoder of a checkpoint, streamed")
    add_sampling(s, f"most shots per batch; the default is {BATCH_SIZE}", "long")
    add_points(s, 25, 0.2)
    s.add_argument("--rounds-per-batch", type=int, default=1 << 18,
                   help="most shots per batch times rounds")  # fmt: skip
    s.add_argument("--chunk-rounds", type=int, default=512, help="rounds per trunk window")
    s.set_defaults(fn=long_sample)

    s = long.add_parser("estimate", help="shots per point at a guessed per-round rate")
    add_points(s, 100, 0.1)
    s.add_argument("--guess", type=float, default=1e-6, help="guessed per-round rate")
    s.set_defaults(fn=long_estimate)

    p = sub.add_parser("summarize", help="rates per shot and per round of the sinter rows in DIR")
    p.add_argument("dir", type=Path)
    p.set_defaults(fn=summarize)
    return ap


def main(argv: list[str] | None = None) -> None:
    args = parser().parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
