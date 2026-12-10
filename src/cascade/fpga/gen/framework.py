"""The generator framework: one run of a design's generator, from the command line to the output tree.

A design (surface.py, color.py, bb.py) is a `Design` subclass. It holds only the code layout and
the code package section; `generate` does the rest:

1. parse the common options (`COMMON`, the subset in `Design.options`) and the design's own;
2. `Design.load` reads the export and `Design.layout` checks the options and plans the layout;
3. `output.begin` opens a staging copy of the output directory;
4. `Design.write_data` writes the data files (params.npz and the code's tables);
5. `cores.compile_cores` writes the Monarch cores of `Design.core_specs` on one process pool
   (`--jobs`), and `monarch_select` writes cores/select/monarch_select.v;
6. `Design.package_section` gives decoder_params_pkg.sv;
7. `floorplan.write` writes the floorplan data of each chip (`Design.floorplan_options`);
8. `output.finish` writes `Design.manifest` and swaps the staging copy in.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import sys
from pathlib import Path

from . import cores, floorplan, output
from .params import ACC_BITS


def _counts(text: str) -> tuple[int, ...]:
    return tuple(int(n) for n in text.split(","))


# The options that more than one design takes: (flags, argparse keywords).
COMMON = {
    "export": (("--export",), {"type": Path, "help": "the export .npz"}),
    "gen_dir": (("--gen-dir",), {"type": Path, "help": "the generated directory (default %(default)s)"}),
    "jobs": (("--jobs",), {"type": int, "default": 1, "help": "cores compiled in parallel (default %(default)s)"}),
    "split": (("--split",), {"type": int, "metavar": "K", "help": "two FPGAs: the first trunk block of part b"}),
    "slr_split": (("--slr-split",), {"type": _counts, "help": "trunk blocks per SLR, for example 5,4,4 (default: "
                                    "larger half in SLR0, rest in SLR1); with --split, part a's blocks"}),
    "slr_split_b": (("--slr-split-b",), {"type": _counts, "help": "part b's blocks per SLR, for example 3,2,1; a "
                                        "last count of 0 puts the head and the tail alone in that SLR"}),
    "slr_order": (("--slr-order",), {"choices": ("up", "down"), "default": "up", "help": "up: the first SLR "
                                    "of --slr-split is SLR0; down: the top SLR that the chip uses (default %(default)s)"}),
    "slr_order_b": (("--slr-order-b",), {"choices": ("up", "down"), "default": "up",
                                        "help": "--slr-order for part b (default %(default)s)"}),
    "round_cycles": (("--round-cycles",), {"type": int, "help": "clock cycles per round"}),
    "rerun": (("--rerun",), {"action": "store_true", "help": "take the inputs from GEN_DIR/manifest.json, if it exists"}),
}  # fmt: skip


class Design:
    """One code's generator: its options, layout, data files, cores, package and manifest.

    `generate` sets `parser` and `args` before it calls `load`. A subclass keeps the state of the
    run on the instance.
    """

    generator = ""  # the module that `python -m` runs; the generated files name it
    default_out: Path
    options: tuple[str, ...] = ("export", "gen_dir", "jobs")  # keys of COMMON
    required: tuple[str, ...] = ()  # common options the design requires
    parser: argparse.ArgumentParser
    args: argparse.Namespace

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        """Add the design's own options."""

    def rerun(self, manifest: dict) -> None:
        """Take the inputs of a previous run (--rerun) from its manifest."""

    def load(self) -> None:
        """Read the export."""
        raise NotImplementedError

    def layout(self) -> None:
        """Check the options against the export and plan the code layout."""

    def write_data(self, staging: Path) -> None:
        """Write the data files of the tree (params.npz and the code's tables)."""
        raise NotImplementedError

    def core_specs(self) -> list[cores.CoreSpec]:
        """The Monarch cores: monarch_e<k> and monarch_c<k> per block, in block order."""
        raise NotImplementedError

    def select_shape(self) -> tuple[int, int, int, int]:
        """Blocks with a select branch, channels, expanded channels, and input lane bits."""
        raise NotImplementedError

    def package_section(self, latencies: dict[str, int]) -> str:
        """The text of decoder_params_pkg.sv."""
        raise NotImplementedError

    def floorplan_options(self) -> dict:
        """The design name and the floorplan options of the run (cascade/fpga/gen/floorplan.py `chips`)."""
        raise NotImplementedError

    def record(self) -> dict:
        """The design's options and layout choices, as manifest.json records them."""
        raise NotImplementedError

    def manifest(self, latencies: dict[str, int]) -> dict:
        """The export and its hash, the design's record, the core latencies and the tool versions."""
        params = getattr(self.args, "export", None)
        origin = {}
        if params is not None:
            origin = {
                "params": str(params.resolve()),
                "params_sha256": hashlib.sha256(params.read_bytes()).hexdigest(),
            }
        return {
            **origin,
            **self.record(),
            "latency_cutoff": cores.LATENCY_CUTOFF,
            "stage_max_fanout": cores.STAGE_MAX_FANOUT,
            "latencies": latencies,
            "da4ml": importlib.metadata.version("da4ml"),
            "numpy": importlib.metadata.version("numpy"),
        }

    def summary(self, out: Path) -> str:
        return f"wrote {out}"


def monarch_select(
    generator: str, blocks: int, channels: int, expanded: int, lane_bits: int
) -> str:
    """Modules monarch_e_sel and monarch_c_sel: each instantiates the expand or contract core of block BLOCK_IDX."""

    def module(kind: str, inputs: int, outputs: int) -> str:
        branches = "\n".join(
            f"    {'if' if block == 0 else 'else if'} (BLOCK_IDX == {block}) begin : g_b{block}\n"
            f"      monarch_{kind}{block} u_core_{kind} (.clk(clk), .model_inp(model_inp), "
            f".model_out(model_out));\n    end"
            for block in range(blocks)
        )
        return f"""module monarch_{kind}_sel #(parameter integer BLOCK_IDX = 0) (
  input clk,
  input [{lane_bits * inputs - 1}:0] model_inp,
  output [{ACC_BITS * outputs - 1}:0] model_out
);
  generate
{branches}
    else begin : g_bad
      initial $error("monarch_{kind}_sel: no core for BLOCK_IDX %0d", BLOCK_IDX);
    end
  endgenerate
endmodule
"""

    return f"// Generated by `python -m {generator}`. Do not edit.\n\n" + "\n".join(
        [module("e", channels, expanded), module("c", expanded, channels)]
    )


def generate(design: Design, argv: list[str] | None = None, prog: str | None = None) -> None:
    """Run `design`'s generator with the command line `argv`; `prog` names the command in its
    usage (default `python -m <generator>`)."""
    parser = argparse.ArgumentParser(
        prog=prog or f"python -m {design.generator}",
        description=sys.modules[type(design).__module__].__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    for key in design.options:
        flags, kwargs = COMMON[key]
        if key == "gen_dir":
            kwargs = {**kwargs, "default": design.default_out}
        parser.add_argument(
            *flags, **kwargs, **({"required": True} if key in design.required else {})
        )
    design.add_arguments(parser)
    args = parser.parse_args(argv)
    design.parser, design.args = parser, args
    previous = args.gen_dir / "manifest.json"
    if getattr(args, "rerun", False) and previous.is_file():
        design.rerun(json.loads(previous.read_text()))
    design.load()
    design.layout()

    out = args.gen_dir.resolve()
    staging = output.begin(out)
    design.write_data(staging)
    latencies = cores.compile_cores(design.core_specs(), staging / "cores", args.jobs)
    (staging / "decoder_params_pkg.sv").write_text(
        design.package_section(latencies), encoding="ascii"
    )
    select = staging / "cores" / "select"
    select.mkdir(parents=True)
    (select / "monarch_select.v").write_text(
        monarch_select(design.generator, *design.select_shape()), encoding="ascii"
    )
    fp = design.floorplan_options()
    floorplan.write(staging, fp["design"], fp)
    output.finish(staging, out, design.manifest(latencies))
    print(design.summary(out))
