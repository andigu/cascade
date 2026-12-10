"""Baseline decoders on the memory experiments of cascade.simulate.

    python -m cascade.baselines matching --d 11 --out runs/matching
    python -m cascade.baselines matching --d 19 --rounds 120,1000 --p 0.0015 --target-rel 0.1 \\
        --out runs/matching
    python -m cascade.baselines uf --d 15 --rounds 45 --out runs/uf
    CUDA_VISIBLE_DEVICES=0 python -m cascade.baselines relay --code bb144 --rounds 12 --p 0.003 \\
        --out runs/relay --rank 0

Each command appends sinter rows to OUT/rank_<rank>.csv, as `python -m cascade.eval` does. A
point already in that file stops the command; --resume continues it with new shots.

- `matching`: pymatching (MWPM) and correlated pymatching on the surface-code memory experiment.
  The experiment is whole, with no windowing, and its observable is the central Z column, which
  the neural decoder also predicts. sinter runs the shots in parallel and saves them to the rows file. Each
  (decoder, p, rounds) point stops at --max-shots, or when it has --target-errors errors and
  the relative standard error of its per-round rate is at most --target-rel
  (`cascade.eval.rates`). With --resume, a point continues from its saved rows.
- `uf`: the same sweep with the union-find decoder uf_helios (uf.py, ported from Helios, weight 2
  on every edge).
- `relay`: GPU Relay-BP (baselines/relay, the `baselines` extra) on the BB-code memory
  experiment, one process per GPU. The decoder samples the shots of the detector error model in
  the kernel. The DEM keeps the Z-check detectors, or every detector with --xyz; its observables
  are the basis Z logicals. A point stops by the same rule as `matching`. --rank picks the rows file
  and keeps the shots of processes apart.
"""

from __future__ import annotations

import argparse
import math
import os
import time
from pathlib import Path

import sinter

from cascade.baselines.matching import CorrelatedMatching
from cascade.eval import rates
from cascade.eval.tasks import metadata, rows_file, task
from cascade.simulate.circuits import memory
from cascade.simulate.codes import BB_CODES, SurfaceCode
from cascade.simulate.noise import NOISE_MODELS

# The wall time of one chunk of Relay-BP shots.
CHUNK_SECONDS = 30.0
MATCHING = ("pymatching", "correlated_pymatching")


def saved(path: Path, sid: str, resume: bool) -> list[sinter.TaskStats]:
    """The rows of the point `sid` in the rows file `path`. Without `resume`, exit if it holds
    any."""
    have = [s for s in sinter.read_stats_from_csv_files(path) if s.strong_id == sid]
    if have and not resume:
        raise SystemExit(
            f"{path} already holds {sum(s.shots for s in have)} shots of a point of this sweep; "
            "pass --resume to add new shots, or use another --rank"
        )
    return have


def run_point(t: sinter.Task, decoder: str, args, custom: dict) -> sinter.TaskStats:
    """Collect shots of one task until it stops, doubling the shots of each sinter call."""
    rounds = t.json_metadata["rounds"]
    sid = t.strong_id()
    path = rows_file(args.out, args.rank)
    saved(path, sid, args.resume)
    while True:
        have = saved(path, sid, True)
        shots, errors = sum(s.shots for s in have), sum(s.errors for s in have)
        if shots >= args.max_shots or rates.done(
            shots, errors, rounds, args.target_errors, args.target_rel
        ):
            return sinter.TaskStats(strong_id=sid, decoder=decoder, json_metadata=t.json_metadata,
                                    shots=shots, errors=errors)  # fmt: skip
        # Aim at the rule from the current estimate, else from the guess; at least double.
        rate = rates.per_round(errors / shots, rounds) if errors else args.guess
        goal = rates.shots_for(rate, rounds, args.target_errors, args.target_rel)
        goal = min(max(goal, 2 * shots, args.min_shots), args.max_shots)
        # Until the point has its target errors, sinter stops there too; then it runs to the goal.
        max_errors = args.target_errors if errors < args.target_errors else None
        sinter.collect(num_workers=args.workers, tasks=[t], decoders=[decoder],
                       max_shots=int(goal), max_errors=max_errors,
                       save_resume_filepath=str(path),
                       print_progress=False, custom_decoders=custom)  # fmt: skip


def sweep(args: argparse.Namespace, decoders: list[str]) -> None:
    custom: dict[str, sinter.Decoder] = {"correlated_pymatching": CorrelatedMatching()}
    if "uf_helios" in decoders:
        from cascade.baselines.uf import DECODERS, build

        build()
        custom |= DECODERS
    ps = rates.p_grid(args)
    if args.point is not None:
        ps = [ps[i] for i in args.point]
    code = SurfaceCode(args.d)
    for decoder in decoders:
        for p in ps:
            for rounds in args.rounds or [3 * args.d]:
                t = task(code, rounds, args.noise, float(p), args.schedule, decoder)
                rates.report(run_point(t, decoder, args, custom))


def relay_task(
    code: str, rounds: int, noise: str, p: float, xyz: bool, decoder: str
) -> sinter.Task:
    """The sinter task of a BB memory experiment for Relay-BP: its Z-check detectors, or every
    detector with `xyz`."""
    mc = memory(BB_CODES[code], rounds, noise, p)
    circuit = mc.circuit if xyz else mc.keep_detectors(1)
    meta = metadata(BB_CODES[code], rounds, noise, p, None, len(mc.observables))
    return sinter.Task(circuit=circuit, detector_error_model=circuit.detector_error_model(),
                       json_metadata=meta, decoder=decoder)  # fmt: skip


def relay(args: argparse.Namespace) -> None:
    """Decode chunks of shots of each point with Relay-BP until the point stops."""
    from cascade.baselines.relay.relay_gpu import RelayGPU

    decoder = f"relay{args.solutions}_gpu" + ("_xyz" if args.xyz else "")
    path = rows_file(args.out, args.rank)
    for p in rates.p_grid(args):
        for rounds in args.rounds:
            t = relay_task(args.code, rounds, args.noise, float(p), args.xyz, decoder)
            sid, meta = t.strong_id(), t.json_metadata
            have = saved(path, sid, args.resume)
            shots, errors = sum(s.shots for s in have), sum(s.errors for s in have)
            target_rel = args.target_rel if meta["observables"] == 1 else math.inf
            dec = RelayGPU(t.detector_error_model, stop_nconv=args.solutions)
            # The seed of each chunk: --rank, the point, and the chunk index (saved rows first).
            chunk, index = 5000, len(have)
            while shots < args.max_shots and not rates.done(
                shots, errors, rounds, args.target_errors, target_rel
            ):
                n = min(chunk, args.max_shots - shots)
                start = time.perf_counter()
                counts, _, _ = dec.run(n, seed=(args.rank << 48) + (int(sid[:8], 16) << 16) + index)
                seconds = time.perf_counter() - start
                row = sinter.TaskStats(
                    strong_id=sid, decoder=decoder, json_metadata=meta, shots=int(counts[1]),
                    errors=int(counts[0]), seconds=seconds,
                )  # fmt: skip
                with path.open("a") as f:
                    f.write(row.to_csv_line() + "\n")
                shots, errors, index = shots + row.shots, errors + row.errors, index + 1
                chunk = max(1000, int(chunk * min(4.0, CHUNK_SECONDS / max(seconds, 1e-3))))
            rates.report(sinter.TaskStats(strong_id=sid, decoder=decoder, json_metadata=meta,
                                          shots=shots, errors=errors))  # fmt: skip


def add_rows(p: argparse.ArgumentParser) -> None:
    p.add_argument("--out", type=Path, required=True, help="folder of the rank_<rank>.csv rows")
    p.add_argument("--rank", type=int, default=0,
                   help="process index: picks the rows file (relay: also the seed; default 0)")  # fmt: skip
    p.add_argument("--resume", action="store_true",
                   help="continue the points that the rows file already holds")  # fmt: skip


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m cascade.baselines",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("matching", "uf"):
        p = sub.add_parser(
            name, help="pymatching sweeps" if name == "matching" else "uf_helios sweeps"
        )
        p.add_argument("--d", type=int, required=True, help="surface-code distance")
        p.add_argument("--rounds", type=rates.ints, help="rounds, comma-separated (default: 3d)")
        p.add_argument("--noise", default="si1000", choices=NOISE_MODELS)
        p.add_argument("--schedule", default=None, help="surface-code schedule (default: cx)")
        rates.add_p_grid(p)
        p.add_argument("--point", type=int, nargs="+", help="run only these indices of the rates")
        rates.add_stopping(p, 400, math.inf)
        p.add_argument("--min-shots", type=int, default=1000, help="shots of the first sinter call")
        p.add_argument("--guess", type=float, default=1e-6,
                       help="per-round rate that sizes the first sinter call")  # fmt: skip
        p.add_argument("--workers", type=int, default=os.cpu_count())
        add_rows(p)
        if name == "matching":
            p.add_argument("--decoders", nargs="+", default=list(MATCHING), choices=MATCHING)
            p.set_defaults(run=lambda a: sweep(a, a.decoders))
        else:
            p.set_defaults(run=lambda a: sweep(a, ["uf_helios"]))
    p = sub.add_parser("relay", help="GPU Relay-BP sweeps of a BB code")
    p.add_argument("--code", default="bb144", choices=sorted(BB_CODES))
    p.add_argument("--rounds", type=rates.ints, required=True, help="rounds, comma-separated")
    p.add_argument("--noise", default="depolarizing", choices=NOISE_MODELS)
    rates.add_p_grid(p)
    rates.add_stopping(p, 100, math.inf)
    p.add_argument("--xyz", action="store_true", help="keep the X and Z detectors")
    p.add_argument("--solutions", type=int, default=5,
                   help="converged legs at which a shot stops (default %(default)s)")  # fmt: skip
    add_rows(p)
    p.set_defaults(run=relay)
    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
