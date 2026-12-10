"""Bit-exact co-simulation of the surface decoder RTL against an integer reference.

    python -m cascade.fpga.cosim surface [--reference MODULE:FUNCTION] [--gen-dir DIR]
                                 [--shots N] [--rounds N] [--seed N] [--link N] [harness options]

The run uses the parameters and cores in the generated directory and simulates `tb_decoder_cosim`
with Verilator (`make -C rtl verilate`). It compares every stage: the embedding; per layer the
depthwise output, the contract accumulators and the block output; per data qubit of the head the
depthwise output, the contract accumulators and the head output; the pool; and the FP32 tail (x0,
m, h, the logit and the decision bit). The testbench needs at least 2 shots and 3 rounds and holds
at most 65,536 sites: keep shots x rounds x (d + 1)^2 at or below that.

A generated directory with a split (`--split K` of the generator) runs as two FPGAs: the first
holds the controller, the embedding and layers 0 to K - 1, the second the rest, and a link of
--link cycles (default 1) joins them. One Verilator build serves every link delay.

cosim/harness.py holds the options that every code shares, the build, the run and the decision
latency.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import harness

DEFAULTS = {"shots": 4, "rounds": 8}

# RTL stage -> (probe, bits per channel, signed).
STAGES = {
    "embedding": ("emb", 8, True),
    "head_depthwise": ("head_dw", 8, True),
    "head_main": ("head_main", 24, True),
    "head_out": ("head_out", 8, True),
    "pool": ("pool", 16, True),
    "x0": ("x0", 32, False),
    "m": ("m", 32, False),
    "h": ("h", 32, False),
    "logit": ("logit", 32, False),
}
# Layer stage block{k}[_kind] -> probe l{k}_{kind}.
LAYER_KINDS = {"": "out", "depthwise": "dw", "main": "main"}


def _stage(name: str) -> tuple[str, int, bool]:
    if name in STAGES:
        return STAGES[name]
    layer, _, kind = name.removeprefix("block").partition("_")
    return f"l{layer}_{LAYER_KINDS[kind]}", 24 if kind == "main" else 8, True


def add_options(parser: argparse.ArgumentParser) -> None:
    """The surface co-simulation has no options beyond the harness's."""


def prepare(
    args: argparse.Namespace, generated: Path, manifest: dict, arrays: dict, out: Path
) -> harness.Prepared:
    """Write the seeded syndrome stimulus: (shots, rounds, d + 1, d + 1) codes."""
    if args.shots < 2 or args.rounds < 3:
        raise SystemExit("the surface co-simulation needs at least 2 shots and 3 rounds")
    grid = int(arrays["code"][0]) + 1
    codes = harness.stimulus_codes(args, arrays, (args.shots, args.rounds, grid, grid))
    stimulus = out / "stimulus.mem"
    harness.write_mem(stimulus, codes)
    return harness.Prepared(frames=args.rounds, stimulus=stimulus, codes=codes, state=grid * grid)


def expected(
    prepared: harness.Prepared, arrays: dict, trace: dict, logits: np.ndarray
) -> dict[str, np.ndarray]:
    """Every probe of the reference in the RTL's row order: shot, round, then site or data qubit."""
    depth = len(arrays["depthwise_weight"])
    sites = prepared.state
    out = {
        "emb": arrays["embedding"]
        .astype(np.int64)[prepared.codes]
        .reshape(-1, sites, arrays["embedding"].shape[1])
    }
    for i in range(depth):
        out[f"l{i}_dw"] = trace[f"block{i}_depthwise"]
        out[f"l{i}_main"] = trace[f"block{i}_main"]
        out[f"l{i}_out"] = trace[f"block{i}"]
    out["head_dw"] = trace["head_depthwise"]
    out["head_main"] = trace["head_main"]
    out["head_out"] = trace["head"]
    out["pool"] = trace["pooled"]
    result = {k: np.asarray(v, dtype=np.int64).reshape(-1, np.shape(v)[-1]) for k, v in out.items()}
    for key in ("x0", "m", "h"):
        result[key] = harness.float_bits(trace[key]).reshape(-1, trace[key].shape[-1])
    result["logit"] = harness.float_bits(logits).reshape(-1, 1)
    result["decision"] = harness.fp32_positive(result["logit"]).astype(np.int64)
    return result


def parse(
    prepared: harness.Prepared, path: Path, expected: dict, args: argparse.Namespace
) -> dict[str, np.ndarray]:
    """RTL rows per probe; trunk probes keep their real rounds."""
    words: dict[str, list[int]] = {}
    decision: list[int] = []
    for number, line in enumerate(path.read_text().splitlines(), start=1):
        if not line or line.startswith("#"):
            continue
        stage, _, value, aux = line.split("\t")
        if any(c in value.lower() for c in "xz"):
            raise SystemExit(f"{path}:{number}: undefined bits in {stage}")
        words.setdefault(stage, []).append(int(value, 16))
        if stage == "logit":
            decision.append(int(aux))
    depth = sum(1 for k in expected if k.endswith("_out") and k[0] == "l")
    rows = {}
    for stage, values in words.items():
        probe, width, signed = _stage(stage)
        lanes = expected[probe].shape[1] if probe in expected else 1
        table = harness.unpack(values, width, lanes, signed)
        if probe == "emb" or (probe[0] == "l" and probe[1].isdigit()):
            lag = 0 if probe == "emb" else int(probe[1 : probe.index("_")]) + 1
            table = harness.real_rounds(
                table, args.shots, prepared.frames, depth, prepared.state, lag
            )
        rows[probe] = table
    rows["decision"] = np.array(decision, dtype=np.int64).reshape(-1, 1)
    return rows
