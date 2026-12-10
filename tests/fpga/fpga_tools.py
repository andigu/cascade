"""Helpers of the FPGA tests: subprocess runs of the package modules."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[2] / "src"


def environment(build: Path) -> dict:
    """The environment of a subprocess: CASCADE_BUILD at `build`, the package source on
    PYTHONPATH."""
    parts = [str(SRC), os.environ.get("PYTHONPATH", "")]
    return {
        **os.environ,
        "CASCADE_BUILD": str(build),
        "PYTHONPATH": os.pathsep.join(p for p in parts if p),
    }


def run_module(module: str, *args, env: dict) -> subprocess.CompletedProcess:
    """Run `python -m module args` and return the finished process (output captured)."""
    return subprocess.run(
        [sys.executable, "-m", module, *map(str, args)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def generate(design: str, out: Path, env: dict, *args) -> Path:
    """Run the generator of `design` into `out`; fail the test with its output on an error."""
    done = run_module("cascade.fpga.gen", design, "--gen-dir", out, *args, env=env)
    assert done.returncode == 0, done.stdout + done.stderr
    return out


def save_npz(arrays: dict[str, np.ndarray], path: Path) -> Path:
    """Save `arrays` to the .npz file `path` and return it."""
    np.savez(path, **arrays)
    return path
