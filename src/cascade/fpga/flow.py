"""The flow of the final builds of builds.json: generate, synthesize, co-simulate.

    python -m cascade.fpga.flow gen <build> --export EXPORT.npz [--gen-dir DIR] [--jobs N]
    python -m cascade.fpga.flow tasks <build|all> --stage synth|place|route [--chip X] [--work DIR] [--gen-dir DIR]
    python -m cascade.fpga.flow cosim|signoff <build> [--reference MODULE:FUNCTION] [--gen-dir DIR] [--link N] [--out DIR]
    python -m cascade.fpga.flow status <build|all> [--work DIR]

A build is a key of builds.json (`cascade.fpga.gen.builds`). Every path defaults to a directory
under BUILD (`cascade.fpga.BUILD`: $CASCADE_BUILD/fpga, else build/fpga).

gen      checks that EXPORT holds the decoder of the build's training recipe (`builds.check`;
         if not, it exits with a message naming the differing field), then runs
         `python -m cascade.fpga.gen <design>` on EXPORT with the build's options. It writes the
         build's generated directory (default BUILD/gen/<build>).
tasks    prints the task lines of scripts/slurm/vivado.sbatch for one stage of the build's chips
         (`all`: every build). A line is `<chip>-<stage>|<env>|<script>`. The env holds
         CASCADE_DESIGN, the chip's CASCADE_PART (a two-FPGA build), CASCADE_GEN_DIR,
         CASCADE_FPGA_WORK (<work>/<build>/<chip>/<stage>, default work
         CASCADE_FPGA_WORK_ROOT/flow, else BUILD/flow) and the chip's environment of that stage.
         The synth stage runs cascade/fpga/synth/common/synth.tcl, place and route run impl.tcl
         (CASCADE_STAGE, CASCADE_SYNTH_DCP, CASCADE_PLACED_FROM: the place stage's work
         directory). A chip without a place stage places and routes in its route task
         (CASCADE_STAGE=all).
cosim    co-simulates the generated directory with 2 shots of 6 rounds (`python -m cascade.fpga.cosim
         <design>`, cosim/harness.py) against the integer reference --reference; signoff with 2
         shots of 3d rounds. A two-FPGA build joins its parts with a link of the build's
         `link_cycles` clock cycles, or of N cycles with --link N. BB runs with gaps at its round.
status   prints, per chip, the stages whose checkpoint exists in the work directory.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from cascade.fpga import BUILD, SYNTH_DIR
from cascade.fpga.cosim.harness import REFERENCE
from cascade.fpga.gen import builds

STAGES = ("synth", "place", "route")
# The checkpoint that each stage writes (synth.tcl, impl.tcl).
CHECKPOINTS = {"synth": "synth.dcp", "place": "placed_physopt.dcp", "route": "routed.dcp"}


def _builds(name: str) -> list[str]:
    if name == "all":
        return builds.names()
    if name not in builds.names():
        sys.exit(f"unknown build {name!r}; known: all, {', '.join(builds.names())}")
    return [name]


def work_root(work: str | None = None) -> Path:
    if work:
        return Path(work).resolve()
    if os.environ.get("CASCADE_FPGA_WORK_ROOT"):
        return Path(os.environ["CASCADE_FPGA_WORK_ROOT"]) / "flow"
    return BUILD / "flow"


def chip_dir(build: str, chip: str, stage: str, work: str | None = None) -> Path:
    """CASCADE_FPGA_WORK of one stage of one chip: <work>/<build>/<chip>/<stage>."""
    return work_root(work) / build / chip / stage


def stage_env(
    build: str, chip: str, stage: str, gen: str | None = None, work: str | None = None
) -> dict:
    """The environment of one stage of one chip: the flow variables, then the chip's own."""
    r = builds.load(build)
    c = r["chips"][chip]
    if stage not in c:
        raise KeyError(f"{chip} has no {stage} stage")
    design = r["design"]
    env = {"CASCADE_DESIGN": design}
    if c["part"]:
        env["CASCADE_PART"] = c["part"]
    env["CASCADE_GEN_DIR"] = str(builds.gen_dir(build, gen))
    env["CASCADE_FPGA_WORK"] = str(chip_dir(build, chip, stage, work))
    own = dict(c[stage])
    if stage != "synth":
        env["CASCADE_STAGE"] = stage if "place" in c else "all"
        if env["CASCADE_STAGE"] != "route":
            synth = chip_dir(build, chip, "synth", work)
            env["CASCADE_SYNTH_DCP"] = str(synth / CHECKPOINTS["synth"])
        if env["CASCADE_STAGE"] == "route":
            own["CASCADE_PLACED_FROM"] = str(chip_dir(build, chip, "place", work))
    return {**env, **own}


def task_lines(build: str, stage: str, chip: str | None = None, gen: str | None = None,
               work: str | None = None) -> list[str]:  # fmt: skip
    """The vivado.sbatch task lines of one stage of the chips of `build` (or of `chip` alone)."""
    script = SYNTH_DIR / "common" / ("synth.tcl" if stage == "synth" else "impl.tcl")
    lines = []
    for name, c in builds.load(build)["chips"].items():
        if chip and name != chip:
            continue
        if stage not in c:
            continue  # a chip without a place stage places in its route task
        env = stage_env(build, name, stage, gen, work)
        bad = [k for k, v in env.items() if not v or " " in v or "|" in v]
        if bad:
            raise ValueError(f"{name}: values of {bad} must be non-empty words")
        lines.append(f"{name}-{stage}|{' '.join(f'{k}={v}' for k, v in env.items())}|{script}")
    return lines


def _package_int(generated: Path, name: str) -> int:
    text = (generated / "decoder_params_pkg.sv").read_text()
    return int(re.search(rf"localparam int {name} = (\d+);", text)[1])


def cosim_command(build: str, signoff: bool, reference: str, gen: str | None = None,
                  link: int | None = None, out: str | None = None) -> list[str]:  # fmt: skip
    """The co-simulation of the generated directory of `build` (arguments after `python -m`)."""
    r = builds.load(build)
    generated = builds.gen_dir(build, gen)
    manifest = json.loads((generated / "manifest.json").read_text())
    if r["design"] == "bb":
        d = 12  # [[144,12,12]]
    else:
        d = _package_int(generated, "PARAM_CODE_DISTANCE")
    rounds = 3 * d if signoff else 6
    command = [
        "cascade.fpga.cosim",
        r["design"],
        "--gen-dir",
        str(generated),
        "--shots",
        "2",
        "--rounds",
        str(rounds),
        "--reference",
        reference,
    ]
    if r["design"] == "bb":
        command += ["--gaps"]
    if manifest.get("split") is not None:
        command += ["--link", str(r["link_cycles"] if link is None else link)]
    stage = "signoff" if signoff else "cosim"
    return [*command, "--out", str(Path(out).resolve() if out else work_root() / build / stage)]


def status(build: str, work: str | None = None) -> list[str]:
    """One line per chip: the stages whose checkpoint exists."""
    lines = []
    for chip in builds.load(build)["chips"]:
        done = []
        for stage in STAGES:
            d = chip_dir(build, chip, stage, work)
            if (d / CHECKPOINTS[stage]).exists():
                done.append(stage)
        lines.append(f"{build} {chip}: {' '.join(done) or 'none'}")
    return lines


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m cascade.fpga.flow",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("gen", help="run the generator of a build")
    p.add_argument("build")
    p.add_argument("--export", type=Path, required=True, help="the export .npz")
    p.add_argument("--gen-dir", help="the generated directory (default BUILD/gen/<build>)")
    p.add_argument("--jobs", type=int, default=1)
    p = sub.add_parser("tasks", help="print the vivado.sbatch task lines of a stage")
    p.add_argument("build")
    p.add_argument("--stage", choices=STAGES, required=True)
    p.add_argument("--chip", help="only this chip of the build")
    p.add_argument(
        "--work", help="the work root (default CASCADE_FPGA_WORK_ROOT/flow, else BUILD/flow)"
    )
    p.add_argument("--gen-dir", help="the generated directory (default BUILD/gen/<build>)")
    for name in ("cosim", "signoff"):
        p = sub.add_parser(name, help=f"run the {name} co-simulation of a build")
        p.add_argument("build")
        p.add_argument("--reference", default=REFERENCE,
                       help="MODULE:FUNCTION, the integer reference (default %(default)s)")  # fmt: skip
        p.add_argument("--gen-dir", help="the generated directory (default BUILD/gen/<build>)")
        p.add_argument("--link", type=int,
                       help="link cycles of a two-FPGA build (default: its link_cycles)")  # fmt: skip
        p.add_argument(
            "--out", help="the run directory (default <work root>/<build>/<cosim|signoff>)"
        )
    p = sub.add_parser("status", help="print the finished stages of each chip")
    p.add_argument("build")
    p.add_argument("--work", help="the work root, as in tasks")
    args = parser.parse_args(argv)

    if args.command == "gen":
        _builds(args.build)
        try:
            builds.check(args.build, args.export)
        except ValueError as e:
            sys.exit(str(e))
        command, options = builds.command(args.build, args.export)
        options += ["--gen-dir", str(builds.gen_dir(args.build, args.gen_dir))]
        # The check loads torch. The generator runs in its own process: on macOS the OpenMP
        # runtimes of torch and da4ml cannot load into one process.
        sys.exit(
            subprocess.call([sys.executable, "-m", *command, *options, "--jobs", str(args.jobs)])
        )
    if args.command == "tasks":
        if args.build != "all" and args.chip and args.chip not in builds.load(args.build)["chips"]:
            sys.exit(f"{args.build} has no chip {args.chip}")
        for build in _builds(args.build):
            for line in task_lines(build, args.stage, args.chip, args.gen_dir, args.work):
                print(line)
        return
    if args.command in ("cosim", "signoff"):
        command = cosim_command(args.build, args.command == "signoff", args.reference, args.gen_dir, args.link,
                                args.out)  # fmt: skip
        sys.exit(subprocess.call([sys.executable, "-m", *command]))
    for build in _builds(args.build):
        print("\n".join(status(build, args.work)))


if __name__ == "__main__":
    main()
