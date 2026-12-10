"""The co-simulation harness of every decoder: options, stimulus, Verilator build, run, comparison.

    python -m cascade.fpga.cosim surface|color|bb [--reference MODULE:FUNCTION]
                                 [--gen-dir DIR] [--shots N] [--rounds N] [--seed N]
                                 [--link N] [--out DIR]
                                 [--codes FILE.npy]
                                 [--plusarg +NAME=VALUE]
                                 [code options]

`main` runs one co-simulation. The stimulus holds seeded random syndrome codes: every code of the
embedding table at every site. The reference (default `cascade.model.quant.reference:np_decoder`)
is a function `reference(arrays, codes)` of the export
arrays (generated/params.npz) and the codes in model order. It returns the integer trace (keys
`block{i}_depthwise`, `_expand`, `_main`, `block{i}`, `head_*`, `pooled`, `x0`, `m`, `h`) and the
logits (shots, rounds, logicals). `_main` holds the contract accumulators. The code module
(`surface.py`, `color.py`, `bb.py`) supplies:

- `DEFAULTS`: the default --shots, --rounds and --seed;
- `add_options(parser)`: its own options (BB: --gaps, --round);
- `prepare(args, generated, manifest, arrays, out)`: writes the stimulus and returns a
  `Prepared` with the codes in model order;
- `expected(prepared, arrays, trace, logits)`: every probe of the RTL as (rows, channels) int64, in
  the order the RTL writes its rows;
- `parse(prepared, path, expected, args)`: the rows of every probe of the RTL trace.

The harness builds the testbench with `make -C rtl verilate DESIGN=<code>` (build.log), runs it
(simulation.log), compares every probe value for value, and writes comparison.json in --out. FP32
probes compare raw words. Each testbench takes the plusargs +stim, +trace, +shots, +frames and
+link.

Split builds: a generated directory with a split runs as two FPGAs, joined by a link of --link
clock cycles (default 1), a fixed delay.

The decision latency: each testbench includes rtl/tb/latency_probe.svh, which writes one line
`#edges <in> <out>` per shot (BB: for the last shot). The in-edge is the rising clock edge at which
the DUT registers the shot's last input word; the out-edge is the last rising edge at which a
register can capture a decision with its valid high. `decision_latency_clocks` is out - in: one
value if every shot agrees, else the list per shot. BB with --gaps reports None: random gaps also
delay the flush frames.

--codes replaces the random stimulus and --plusarg passes one more plusarg to the testbench (the
ASIC replay, asic/README.md).

The status is PASS when every probe matches, the simulation finishes, it prints no Verilator error
or warning, and the trace holds every expected #edges line with one latency.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from cascade.fpga import BUILD, DESIGNS, RTL_DIR, generated_dir

# The co-simulation testbench of each code (COSIM_TB of rtl/Makefile).
TESTBENCH = {"surface": "tb_decoder_cosim", "color": "tb_color_cosim", "bb": "tb_bb_cosim"}
REFERENCE = "cascade.model.quant.reference:np_decoder"
FLOAT_PROBES = ("x0", "m", "h", "logit")


@dataclass
class Prepared:
    """What a code module's `prepare` hands to the harness and to its `expected` and `parse`."""

    frames: int  # input frames per shot (+frames)
    stimulus: Path  # the readmemh file (+stim)
    codes: np.ndarray  # the syndrome codes in model order, the reference's input
    plusargs: list[str] = field(default_factory=list)  # more plusargs of the testbench
    make_vars: list[str] = field(default_factory=list)  # more make variables (BB: ROUND)
    build_key: str = ""  # more of the build directory's name (BB: the round)
    edges_per_run: int | None = None  # #edges lines of the trace; None: one per shot
    no_latency: bool = False  # report no latency (BB --gaps)
    info: dict = field(default_factory=dict)  # more fields of comparison.json
    state: Any = None  # the code module's own data


Reference = Callable[[dict[str, np.ndarray], np.ndarray], tuple[dict, np.ndarray]]


def load_reference(spec: str) -> Reference:
    """The function `module:function`."""
    module, _, name = spec.partition(":")
    if not name:
        sys.exit(f"--reference takes MODULE:FUNCTION, found {spec!r}")
    return getattr(importlib.import_module(module), name)


def stimulus_codes(
    args: argparse.Namespace, arrays: dict[str, np.ndarray], shape: tuple[int, ...]
) -> np.ndarray:
    """The codes of --codes, else seeded codes uniform over the rows of the embedding table."""
    if args.codes is not None:
        codes = np.load(args.codes).astype(np.int64)
        if codes.shape != shape:
            sys.exit(f"--codes holds shape {codes.shape}; this run takes {shape}")
        return codes
    rows = len(arrays["embedding"])
    return np.random.default_rng(args.seed).integers(0, rows, size=shape, dtype=np.int64)


def write_mem(path: Path, values: np.ndarray) -> None:
    """One hex word per line, for $readmemh."""
    path.write_text("".join(f"{int(v):x}\n" for v in values.reshape(-1)), encoding="ascii")


def float_bits(values: np.ndarray) -> np.ndarray:
    """The raw words of FP32 values as int64."""
    return np.ascontiguousarray(values, dtype=np.float32).view(np.uint32).astype(np.int64)


def unpack(values: list[int], width: int, lanes: int, signed: bool) -> np.ndarray:
    """Packed words as (rows, lanes) int64: lane c in bits [width c +: width], two's complement if signed."""
    mask = (1 << width) - 1
    table = np.array(
        [[(v >> (width * c)) & mask for c in range(lanes)] for v in values], dtype=np.int64
    ).reshape(len(values), lanes)
    if signed:
        table = np.where(table >= 1 << (width - 1), table - (1 << width), table)
    return table


def real_rounds(
    rows: np.ndarray, shots: int, frames: int, flush: int, sites: int, lag: int
) -> np.ndarray:
    """The rows of a trunk probe in real rounds.

    Each shot streams frames + flush frames through every trunk stage. A stage with lag k (layer
    k - 1; 0 at the embedding) emits real round t as stream frame t + k. A table of the wrong
    length comes back unchanged, so the comparison reports its count.
    """
    if len(rows) != shots * (frames + flush) * sites:
        return rows
    table = rows.reshape(shots, frames + flush, sites, -1)
    return table[:, lag : lag + frames].reshape(-1, rows.shape[1])


def compare_probes(expected: dict[str, np.ndarray], rtl: dict[str, np.ndarray]) -> dict:
    """Per probe: rows on each side, mismatched values, and the first mismatch (row, channel)."""
    report = {}
    for key, want in expected.items():
        got = rtl.get(key, np.zeros((0, want.shape[1]), dtype=np.int64))
        n = min(len(want), len(got))
        bad = np.argwhere(want[:n] != got[:n])
        entry = {
            "expected_rows": len(want),
            "rtl_rows": len(got),
            "mismatches": len(bad) + abs(len(want) - len(got)) * want.shape[1],
        }
        if len(bad):
            row, ch = (int(v) for v in bad[0])
            entry["first"] = {
                "row": row,
                "channel": ch,
                "expected": int(want[row, ch]),
                "rtl": int(got[row, ch]),
            }
        report[key] = entry
    return report


def fp32_positive(words: np.ndarray) -> np.ndarray:
    """The decision of each FP32 logit word: 1 when the logit is above zero."""
    words = np.asarray(words, dtype=np.int64) & 0xFFFFFFFF
    return ((words & 0x80000000) == 0) & ((words & 0x7FFFFFFF) != 0)


def verilate(design: str, make_vars: list[str], out: Path) -> float:
    """Build the testbench of `design` with `make verilate`; return the seconds it took."""
    t0 = time.time()
    make = subprocess.run(["make", "-C", str(RTL_DIR), "verilate", f"DESIGN={design}", *make_vars],
                          capture_output=True, text=True, check=False)  # fmt: skip
    (out / "build.log").write_text(make.stdout + make.stderr)
    if make.returncode:
        sys.exit(f"Verilator build failed; see {out / 'build.log'}\n{make.stdout[-3000:]}")
    return time.time() - t0


def run_binary(command: list[str], log: Path) -> dict:
    """Run a testbench binary with its output in `log`; return rc and seconds."""
    t0 = time.time()
    with log.open("w") as handle:
        rc = subprocess.run(
            command, stdout=handle, stderr=subprocess.STDOUT, check=False
        ).returncode
    return {"returncode": rc, "sim_s": round(time.time() - t0, 1)}


def rtl_errors(text: str) -> list[str]:
    """The Verilator errors and warnings of a simulation's output."""
    return [line for line in text.splitlines() if "%Error" in line or "%Warning" in line]


def edges(trace: Path) -> list[tuple[int, int]]:
    """The (in-edge, out-edge) pairs of the #edges lines of a trace (latency_probe.svh)."""
    pairs = []
    for line in trace.read_text().splitlines():
        if line.startswith("#edges"):
            _, a, b = line.split()
            pairs.append((int(a), int(b)))
    return pairs


def _code_module(design: str):
    if design not in DESIGNS:
        sys.exit(f"the design must be surface, color or bb, found {design!r}")
    return importlib.import_module(f"cascade.fpga.cosim.{design}")


def main(argv: list[str] | None, design: str) -> None:
    """Run the co-simulation of `design` with the options `argv`; exit non-zero unless it passes."""
    code = _code_module(design)
    defaults = code.DEFAULTS
    parser = argparse.ArgumentParser(
        prog=f"python -m cascade.fpga.cosim {design}",
        description=code.__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--reference", default=REFERENCE,
                        help="MODULE:FUNCTION, the integer reference (default %(default)s)")  # fmt: skip
    parser.add_argument("--gen-dir", type=Path, default=generated_dir(design),
                        help="the generated directory (default BUILD/gen/<design>)")  # fmt: skip
    parser.add_argument("--shots", type=int, default=defaults["shots"],
                        help="shots (default %(default)s)")  # fmt: skip
    parser.add_argument("--rounds", type=int, default=defaults["rounds"],
                        help="rounds per shot (default %(default)s)")  # fmt: skip
    parser.add_argument(
        "--seed", type=int, default=0, help="seed of the stimulus (default %(default)s)"
    )
    parser.add_argument("--codes", type=Path,
                        help="a .npy of syndrome codes in model order, in place of the random stimulus")  # fmt: skip
    parser.add_argument(
        "--plusarg", action="append", default=[], help="one more plusarg of the testbench"
    )
    parser.add_argument("--link", type=int, default=1,
                        help="link cycles between the FPGAs of a split run (default %(default)s)")  # fmt: skip
    parser.add_argument("--out", type=Path, default=BUILD / f"cosim_{design}",
                        help="the run directory (default BUILD/cosim_<design>)")  # fmt: skip
    code.add_options(parser)
    args = parser.parse_args(argv)
    reference = load_reference(args.reference)

    generated = args.gen_dir.resolve()
    if not (generated / "manifest.json").is_file():
        sys.exit(f"{generated} is missing; run the generator of {design} first")
    manifest = json.loads((generated / "manifest.json").read_text())
    with np.load(generated / "params.npz", allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in archive.files}
    split = manifest.get("split") or None
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    prepared = code.prepare(args, generated, manifest, arrays, out)
    trace_ref, logits = reference(arrays, prepared.codes)
    expected = code.expected(prepared, arrays, trace_ref, logits)

    # One build per generated directory, cut and round: make tracks sources by time only.
    key = (
        generated.name
        + "-"
        + hashlib.sha1(str(generated).encode()).hexdigest()[:8]
        + prepared.build_key
    )
    key += f"_s{split}" if split else ""
    simdir = BUILD / f"sim_{design}" / key
    make_vars = [f"GEN={generated}", f"SIMDIR={simdir}", f"SPLIT={split or ''}", f"PYTHON={sys.executable}",
                 *prepared.make_vars]  # fmt: skip
    build_s = verilate(design, make_vars, out)

    trace = out / "rtl_trace.txt"
    trace.unlink(missing_ok=True)
    binary = simdir / "verilator" / TESTBENCH[design] / "Vtb"
    plusargs = [f"+stim={prepared.stimulus}", f"+trace={trace}", f"+shots={args.shots}",
                f"+frames={prepared.frames}", f"+link={args.link}", *prepared.plusargs, *args.plusarg]  # fmt: skip
    log = out / "simulation.log"
    run = run_binary([str(binary), *plusargs], log)
    sim_text = log.read_text(errors="replace")
    if run["returncode"] != 0 or not trace.is_file():
        sys.exit(f"simulation failed; see {log}\n{sim_text[-3000:]}")

    probes = compare_probes(expected, code.parse(prepared, trace, expected, args))
    failed = [k for k, e in probes.items() if e["mismatches"]]
    pairs = edges(trace)
    want_edges = args.shots if prepared.edges_per_run is None else prepared.edges_per_run
    every = [b - a for a, b in pairs]
    latency: int | list[int] | None = every[0] if len(set(every)) == 1 else every
    latency_ok = len(pairs) == want_edges and len(set(every)) == 1
    errors = rtl_errors(sim_text)
    passed = not failed and not errors and latency_ok
    comparison = {
        "status": "PASS" if passed else "FAIL",
        "design": design,
        "failed_probes": failed,
        "decision_latency_clocks": None if prepared.no_latency else latency,
        "latency_edges": pairs,
        "run": run,
        "rtl_errors": errors[:20],
        "shots": args.shots,
        "rounds": args.rounds,
        "seed": args.seed,
        "split": split,
        "link_cycles": args.link if split else None,
        **prepared.info,
        "build_s": round(build_s, 1),
        "probes": probes,
        "manifest": manifest,
    }
    (out / "comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")

    for name, entry in probes.items():
        flag = "ok" if not entry["mismatches"] else "MISMATCH"
        print(f"{name:16s} rows {entry['rtl_rows']:7d}/{entry['expected_rows']:7d}  {flag}"
              + (f"  first {entry['first']}" if "first" in entry else ""))  # fmt: skip
    for line in errors[:5]:
        print(line)
    if not latency_ok:
        print(f"  #edges lines: {pairs} (expected {want_edges} with one latency)")
    print(f"  decision latency: {comparison['decision_latency_clocks']} clocks")
    if split:
        print(f"  two FPGAs: split at {split}, link {args.link} cycles")
    print(
        f"{comparison['status']}: {design}, build {build_s:.0f} s, sim {run['sim_s']:.0f} s; output {out}"
    )
    sys.exit(0 if passed else 1)
