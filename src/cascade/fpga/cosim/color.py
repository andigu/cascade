"""Bit-exact co-simulation of the color decoder RTL against an integer reference.

    python -m cascade.fpga.cosim color [--reference MODULE:FUNCTION] [--gen-dir DIR]
                                 [--shots N] [--rounds N] [--seed N] [--link N] [harness options]

The run streams seeded tile codes through `tb_color_cosim` (Verilator, `make -C rtl verilate
DESIGN=color`), in the stream order of the generator (stream_order.npz). It compares every stage:
the embedding; per layer the depthwise output, the contract accumulators and the output; per head
data qubit, in fire order, the depthwise output, the contract accumulators and the output; the
pool; and the FP32 tail (x0, m, h, logits).

A generated directory with a split (`--split K` of the generator) runs as two FPGAs: the first
holds the controller, the embedding and layers 0 to K - 1, the second the rest, and a link of
--link cycles (default 1) joins them.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import harness

DEFAULTS = {"shots": 2, "rounds": 6}

# Bits per channel of each probe kind.
WIDTHS = {
    "emb": 8,
    "dw": 8,
    "main": 24,
    "out": 8,
    "pool": 16,
    "x0": 32,
    "m": 32,
    "h": 32,
    "logit": 32,
}


def _kind(probe: str) -> str:
    return probe.split("_")[-1] if "_" in probe else probe


def add_options(parser: argparse.ArgumentParser) -> None:
    """The color co-simulation has no options beyond the harness's."""


def prepare(
    args: argparse.Namespace, generated: Path, manifest: dict, arrays: dict, out: Path
) -> harness.Prepared:
    """Write the seeded tile codes in the generator's stream order: rounds + 1 frames per shot."""
    with np.load(generated / "stream_order.npz") as saved:
        order, fire = saved["order"], saved["fire_order"]
    with np.load(generated / "serial_offsets.npz") as offsets:
        k_c = offsets["contract"]
    frames = args.rounds + 1
    codes = harness.stimulus_codes(args, arrays, (args.shots, frames, len(order)))
    stimulus = out / "stimulus.mem"
    harness.write_mem(stimulus, codes[..., order])
    info = {"round_cycles": manifest["round_cycles"], "code_distance": int(arrays["code"][0])}
    return harness.Prepared(frames=frames, stimulus=stimulus, codes=codes, info=info,
                            state=(order, fire, k_c))  # fmt: skip


def expected(
    prepared: harness.Prepared, arrays: dict, trace: dict, logits: np.ndarray
) -> dict[str, np.ndarray]:
    """Every probe of the reference in the RTL's row order: trunk probes by stream position, head
    probes by fire order."""
    order, fire, _ = prepared.state
    depth = len(arrays["depthwise_weight"])
    out = {"emb": arrays["embedding"].astype(np.int64)[prepared.codes][:, :, order]}
    for i in range(depth):
        out[f"l{i}_dw"] = trace[f"block{i}_depthwise"][:, :, order]
        out[f"l{i}_main"] = trace[f"block{i}_main"][:, :, order]
        out[f"l{i}_out"] = trace[f"block{i}"][:, :, order]
    out["head_dw"] = trace["head_depthwise"][:, :, fire]
    out["head_main"] = trace["head_main"][:, :, fire]
    out["head_out"] = trace["head"][:, :, fire]
    out["pool"] = trace["pooled"]
    result = {k: np.asarray(v, dtype=np.int64).reshape(-1, v.shape[-1]) for k, v in out.items()}
    for key in ("x0", "m", "h"):
        result[key] = harness.float_bits(trace[key]).reshape(-1, trace[key].shape[-1])
    result["logit"] = harness.float_bits(logits).reshape(-1, 1)
    return result


def parse(
    prepared: harness.Prepared, path: Path, expected: dict, args: argparse.Namespace
) -> dict[str, np.ndarray]:
    """RTL rows per probe; trunk probes keep their real rounds."""
    order, _, k_c = prepared.state
    words: dict[str, list[int]] = {}
    for line in path.read_text().splitlines():
        if line.startswith("#"):
            continue
        key, data = line.split()
        if any(c in data.lower() for c in "xz"):
            raise SystemExit(f"{key}: undefined bits in the RTL trace: {line[:120]}")
        words.setdefault(key, []).append(int(data, 16))
    depth = len(k_c)
    rows = {}
    for key, values in words.items():
        table = harness.unpack(
            values,
            WIDTHS[_kind(key)],
            expected[key].shape[1],
            _kind(key) not in harness.FLOAT_PROBES,
        )
        if key == "emb" or (key[0] == "l" and key[1].isdigit()):
            layer = -1 if key == "emb" else int(key[1 : key.index("_")])
            if _kind(key) == "main":
                # The serial trunk's contract accumulators lack k M(1) (gen/color.py); add it back.
                table = table + k_c[layer]
            table = harness.real_rounds(
                table, args.shots, prepared.frames, depth, len(order), layer + 1
            )
        rows[key] = table
    return rows
