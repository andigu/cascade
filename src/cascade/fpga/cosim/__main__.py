"""Run the bit-exact co-simulation of a decoder RTL against its reference.

    python -m cascade.fpga.cosim surface|color|bb [options]

The design picks the code. The harness (cascade/fpga/cosim/harness.py) runs every code;
`python -m cascade.fpga.cosim DESIGN --help` lists the options of that code. For a final build
of builds.json, `python -m cascade.fpga.flow cosim BUILD` runs it with the build's options.
"""

from __future__ import annotations

import argparse

from cascade.fpga import DESIGNS

from .harness import main as run


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m cascade.fpga.cosim",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("design", choices=DESIGNS)
    parser.add_argument("options", nargs=argparse.REMAINDER, help="the harness options")
    args = parser.parse_args(argv)
    run(args.options, args.design)


if __name__ == "__main__":
    main()
