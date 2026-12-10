"""Generate the RTL inputs of a decoder design from an export.

    python -m cascade.fpga.gen surface|color|bb --export EXPORT.npz [options]

The design picks the generator; `python -m cascade.fpga.gen DESIGN --help` lists its options.
The output goes to --gen-dir (default BUILD/gen/<design>). For a final build of builds.json,
`python -m cascade.fpga.flow gen BUILD --export EXPORT.npz` runs the generator with the build's
options.
"""

from __future__ import annotations

import argparse
import importlib

from cascade.fpga import DESIGNS


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m cascade.fpga.gen",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("design", choices=DESIGNS)
    parser.add_argument("options", nargs=argparse.REMAINDER, help="the generator's options")
    args = parser.parse_args(argv)
    prog = f"python -m cascade.fpga.gen {args.design}"
    importlib.import_module(f"cascade.fpga.gen.{args.design}").main(args.options, prog)


if __name__ == "__main__":
    main()
