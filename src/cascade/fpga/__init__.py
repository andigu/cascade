"""Streaming FPGA decoders: generators, RTL, co-simulation, and the Vivado and ASIC flows.

The package directory holds the hand-written sources. Generated files and simulation builds go
to BUILD: `cascade.BUILD`/fpga ($CASCADE_BUILD/fpga, else build/fpga in the working directory).
$CASCADE_FPGA_RTL points the simulation at another RTL tree, such as the ASIC port of
asic/port.sh.
"""

import os
from pathlib import Path

import cascade

FPGA_DIR = Path(__file__).resolve().parent
RTL_DIR = Path(os.environ.get("CASCADE_FPGA_RTL", FPGA_DIR / "rtl")).resolve()
SYNTH_DIR = FPGA_DIR / "synth"
BUILD = cascade.BUILD / "fpga"
DESIGNS = ("surface", "color", "bb")


def generated_dir(name: str) -> Path:
    """BUILD/gen/<name>: the default output of the generator of a design or a build."""
    return BUILD / "gen" / name
