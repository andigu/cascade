"""The output directory of a generator: write into a staging copy, then swap it in.

An interrupted run therefore never leaves a mix of old and new files.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path


def begin(out: Path) -> Path:
    """Make an empty staging directory beside `out` (out.tmp) and return it."""
    staging = out.with_name(out.name + ".tmp")
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    return staging


def finish(staging: Path, out: Path, manifest: dict) -> None:
    """Write manifest.json into `staging`, then replace `out` with `staging`."""
    (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    shutil.rmtree(out, ignore_errors=True)
    staging.rename(out)
