"""Bit-exact co-simulation of the BB decoder RTL against an integer reference.

    python -m cascade.fpga.cosim bb [--reference MODULE:FUNCTION] [--gen-dir DIR]
                                 [--shots N] [--rounds N] [--seed N] [--gaps] [--round N]
                                 [--link N] [harness options]

The run streams seeded syndrome codes through `tb_bb_cosim` (Verilator, `make -C rtl verilate
DESIGN=bb`), back to back, in the stream order of the generator (stream_order.npz). It compares
every stage of every half-step (depthwise, expand, the contract accumulators of the residual
half-steps, output), the pool, and the FP32 tail (x0, m, h, logits). With --gaps, the stream pauses
between frames at random. --round sets the cycles between frame starts (default: the round_cycles
of the generated directory).

A generated directory with a split (`--split K` of the generator) runs as two FPGAs: the first
holds half-steps 0 to K - 1, the second the rest, and a link of --link cycles (default 1) joins them. The decision latency
is that of the last shot; None with --gaps.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import harness

DEFAULTS = {"shots": 3, "rounds": 6}

# Bits per channel of each probe kind.
WIDTHS = {
    "dw": 8,
    "exp": 8,
    "acc": 24,
    "out": 8,
    "pool": 16,
    "x0": 32,
    "m": 32,
    "h": 32,
    "logit": 32,
}
# The probes with one row per logical and frame.
LOGICAL_PROBES = ("pool", *harness.FLOAT_PROBES)
# A per-logical row that the RTL did not send: no probe value equals it.
MISSING = -(1 << 62)


def add_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--gaps", action="store_true", help="random gaps between frames")
    parser.add_argument("--round", type=int,
                        help="fewest cycles between frame starts (default: the manifest's round_cycles)")  # fmt: skip


def prepare(
    args: argparse.Namespace, generated: Path, manifest: dict, arrays: dict, out: Path
) -> harness.Prepared:
    """Write the seeded codes of rounds + 1 check frames per shot, in the stream order."""
    l, m = (int(v) for v in arrays["code"])
    sites = 2 * l * m
    frames = args.rounds + 1
    with np.load(generated / "stream_order.npz") as o:
        order = {"check": o["check"], "data": o["data"]}
    codes = harness.stimulus_codes(args, arrays, (args.shots, frames, 2, l, m))
    stimulus = out / "stimulus.mem"
    harness.write_mem(stimulus, codes.reshape(args.shots, frames, sites)[..., order["check"]])
    round_cycles = manifest["round_cycles"] if args.round is None else args.round
    info = {"gaps": args.gaps, "round_cycles": round_cycles, "code": [l, m]}
    return harness.Prepared(
        frames=frames, stimulus=stimulus, codes=codes, plusargs=[f"+gaps={int(args.gaps)}"],
        make_vars=[f"ROUND={round_cycles}"], build_key=f"_r{round_cycles}", edges_per_run=1,
        no_latency=args.gaps, info=info, state=(order, sites),
    )  # fmt: skip


def expected(
    prepared: harness.Prepared, arrays: dict, trace: dict, logits: np.ndarray
) -> dict[str, np.ndarray]:
    """Every probe of the reference in shot, frame, site (stream order) or logical order.

    The check-to-data half-steps and the head emit data frames; the residual data-to-check
    half-steps emit check frames.
    """
    order, sites = prepared.state
    depth = len(arrays["residual_shift"])
    out = {}
    for i in range(2 * depth + 1):
        name = "head" if i == 2 * depth else f"block{i // 2}_{'to_check' if i % 2 else 'to_data'}"
        probes = {"dw": f"{name}_depthwise", "exp": f"{name}_expand", "out": name}
        if i % 2:
            probes["acc"] = f"{name}_main"
        kind = "check" if i % 2 else "data"
        for probe, key in probes.items():
            v = np.asarray(trace[key], dtype=np.int64)
            out[f"s{i}_{probe}"] = v.reshape(-1, sites, v.shape[-1])[:, order[kind]].reshape(
                -1, v.shape[-1]
            )
    out["pool"] = np.asarray(trace["pooled"], dtype=np.int64).reshape(-1, trace["pooled"].shape[-1])
    for key in ("x0", "m", "h"):
        out[key] = harness.float_bits(trace[key]).reshape(-1, trace[key].shape[-1])
    out["logit"] = harness.float_bits(logits).reshape(-1, 1)
    return out


def key_by_logical(table: np.ndarray, logicals: list[int]) -> np.ndarray:
    """The rows of a per-logical probe at row frame * 12 + logical, as the reference orders them.

    The pool sends the logicals of a frame in completion order. The frame of a row is the number of
    earlier rows of its logical. A (frame, logical) that the RTL did not send holds MISSING, so it
    counts as a mismatch.
    """
    seen = [0] * 12
    out = np.full((12 * max(len(logicals), 1), table.shape[1]), MISSING, dtype=np.int64)
    for row, k in zip(table, logicals):
        if not 0 <= k < 12:
            raise ValueError(f"logical {k} in the RTL trace")
        out[12 * seen[k] + k] = row
        seen[k] += 1
    return out[: 12 * max(seen)]


def parse(
    prepared: harness.Prepared, path: Path, expected: dict, args: argparse.Namespace
) -> dict[str, np.ndarray]:
    """RTL rows per probe, pad frames dropped; per-logical rows keyed by (frame, logical)."""
    rows: dict[str, list[int]] = {}
    metas: dict[str, list[int]] = {}
    for line in path.read_text().splitlines():
        if line.startswith("#"):
            continue
        key, meta, data = line.split()
        if key not in LOGICAL_PROBES and int(meta, 16) & 2:
            continue
        if any(c in (meta + data).lower() for c in "xz"):
            raise SystemExit(f"{key}: undefined bits in the RTL trace: {line[:120]}")
        rows.setdefault(key, []).append(int(data, 16))
        metas.setdefault(key, []).append(int(meta, 16))
    out = {}
    for key, values in rows.items():
        signed = key not in harness.FLOAT_PROBES
        table = harness.unpack(values, WIDTHS[key.split("_")[-1]], expected[key].shape[1], signed)
        if key in LOGICAL_PROBES:
            table = key_by_logical(table, [m >> 1 for m in metas[key]])
        out[key] = table
    return out
