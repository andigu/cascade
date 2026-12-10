"""Logical error rates per shot and per round, the stopping rule of the sweeps, and the
command-line options that the sweeps of `cascade.eval` and `cascade.baselines` share.

A shot of R rounds fails with probability P. Two per-round rates follow from P:

- `per_round`, the parity form, for one observable: the observable flips in each round with
  probability r, and the shot fails when it flips an odd number of times, so
  P = (1 - (1 - 2 r)^R) / 2.
- `per_round_any`, for several observables: each round fails with probability r, and the shot
  fails when any round fails, so P = 1 - (1 - r)^R.
"""

import argparse
import math

import numpy as np
import sinter


def per_round(shot_rate: float, rounds: int) -> float:
    """Return the per-round rate r of a shot failure rate P: (1 - (1 - 2 P)^(1 / R)) / 2.

    Above P = 1/2 the rate mirrors, r(P) = 1 - r(1 - P), as in sinter.
    """
    return sinter.shot_error_rate_to_piece_error_rate(shot_rate, pieces=rounds)


def shot_rate(round_rate: float, rounds: int) -> float:
    """Return the shot failure rate P of a per-round rate r: (1 - (1 - 2 r)^R) / 2."""
    return (1 - (1 - 2 * round_rate) ** rounds) / 2


def per_round_any(shot_rate: float, rounds: int) -> float:
    """Return the per-round rate r of a shot that fails when any round fails: 1 - (1 - P)^(1 / R)."""
    return 1 - (1 - shot_rate) ** (1 / rounds)


def _slope(p: float, rounds: int) -> float:
    """Return dr/dP, the slope of the per-round rate r in the shot rate P."""
    return (1 - 2 * p) ** (1 / rounds - 1) / rounds


def rel_error(shots: int, errors: int, rounds: int) -> float:
    """Return the relative standard error of `per_round(errors / shots, rounds)`.

    The delta method gives the error from the binomial error of P and the slope dr/dP. The
    result is inf with no errors, with only errors, and at or past P = 1/2.
    """
    p = errors / shots
    if errors == 0 or 1 - 2 * p <= 0:
        return math.inf
    return _slope(p, rounds) * math.sqrt(p * (1 - p) / shots) / per_round(p, rounds)


def shots_for(round_rate: float, rounds: int, target_errors: int, target_rel: float) -> float:
    """Return the shots that meet the stopping rule at a per-round rate.

    The result is inf where P is within 1e-6 of 1/2: there a shot tells almost nothing about r.
    """
    p = shot_rate(round_rate, rounds)
    if 1 - 2 * p <= 1e-6:
        return math.inf
    for_rel = (_slope(p, rounds) / round_rate) ** 2 * p * (1 - p) / target_rel**2
    return max(target_errors / p, for_rel)


def done(shots: int, errors: int, rounds: int, target_errors: int, target_rel: float) -> bool:
    """Return whether a point has `target_errors` errors and a relative error of at most
    `target_rel` on its per-round rate. An infinite `target_rel` counts errors only."""
    if errors < target_errors:
        return False
    return math.isinf(target_rel) or rel_error(shots, errors, rounds) <= target_rel


def report(s: sinter.TaskStats) -> None:
    """Print a point's shots, errors and rates.

    The per-round rate is `per_round` (printed as per_round_parity) for one observable and
    `per_round_any` for several.
    The parity form is nan from P = 1/2 on, where a shot tells nothing about the rate.
    """
    rounds, k = s.json_metadata["rounds"], s.json_metadata["observables"]
    per_shot = s.errors / s.shots if s.shots else math.nan
    if k == 1:
        name = "per_round_parity"
        rate = per_round(per_shot, rounds) if per_shot < 0.5 else math.nan
        rel = f" rel_err={rel_error(s.shots, s.errors, rounds):.2f}" if s.shots else ""
    else:
        name, rate, rel = "per_round_any", per_round_any(per_shot, rounds), ""
    meta = s.json_metadata
    print(f"{s.decoder:20s} {meta['code']} {meta['noise']} schedule={meta['schedule'] or 'default'} "
          f"p={meta['p']:.5g} R={rounds:<6d} "
          f"shots={s.shots} errors={s.errors} per_shot={per_shot:.3e} {name}={rate:.3e}{rel}",
          flush=True)  # fmt: skip


def floats(text: str) -> list[float]:
    """The values of a comma-separated command-line list of floats."""
    return [float(v) for v in text.split(",") if v]


def ints(text: str) -> list[int]:
    """The values of a comma-separated command-line list of integers."""
    return [int(v) for v in text.split(",") if v]


def add_stopping(p: argparse.ArgumentParser, target_errors: int, target_rel: float) -> None:
    """Add the options of the stopping rule, with these defaults."""
    p.add_argument("--target-errors", type=int, default=target_errors,
                   help="errors at which a point stops, with --target-rel (default %(default)s)")  # fmt: skip
    p.add_argument("--target-rel", type=float, default=target_rel,
                   help="relative standard error of the per-round rate at which a point stops")  # fmt: skip
    p.add_argument("--max-shots", type=int, default=10**9,
                   help="shots at which a point stops, whatever its errors")  # fmt: skip


def add_p_grid(p: argparse.ArgumentParser) -> None:
    """Add the options of the physical error rates: --p, else a log-spaced grid."""
    p.add_argument("--p", type=floats, help="physical error rates, comma-separated")
    p.add_argument("--p-min", type=float, default=0.001, help="lowest rate without --p")
    p.add_argument("--p-max", type=float, default=0.01, help="highest rate without --p")
    p.add_argument("--points", type=int, default=11, help="log-spaced rates without --p")


def p_grid(args: argparse.Namespace) -> list[float]:
    """The rates of `add_p_grid`: --p, else --points log-spaced rates from --p-min to --p-max."""
    return args.p or np.geomspace(args.p_min, args.p_max, args.points).tolist()
