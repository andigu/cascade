"""The decoder RTL against the NumPy integer oracle, bit for bit (`pytest -m cosim`).

Each case generates the RTL of a random calibrated export and co-simulates seeded random
syndrome codes (`python -m cascade.fpga.cosim`). Every probe must match the oracle exactly: the
embedding, every trunk stage, every head stage, the pool, and the FP32 tail (x0, m, h, logits).
Two-chip cases join the parts with a fixed link delay. The RTL also elaborates under Verilator lint,
and the unit testbenches of rtl/ pass on a random surface export.
"""

import json
import subprocess
import sys

import pytest
from fpga_tools import generate, run_module, save_npz

from cascade.builders import random_export
from cascade.fpga import RTL_DIR

# name: (design, export layout, generator arguments, cosim arguments)
CASES = {
    "surface": ("surface", {"d": 5, "width": 32, "depth": 2}, ("--round-cycles", "120"), ()),
    "surface_two_chip": ("surface", {"d": 5, "width": 32, "depth": 3},
                         ("--round-cycles", "120", "--split", "2"), ("--link", "37")),
    # The folded GRU at its shortest round (gen/tail.py tail_folded_round_cycles: 163 at C = 32).
    "surface_fold_gru": ("surface", {"d": 5, "width": 32, "depth": 2},
                         ("--fold-gru", "--round-cycles", "163"), ()),
    "color": ("color", {"d": 5, "width": 32, "depth": 2}, ("--ii", "4"), ()),
    "color_ii1": ("color", {"d": 5, "width": 32, "depth": 3}, ("--ii", "1"), ()),
    # The default round: one cycle per site of a frame, 144 on the [[144, 12, 12]] code.
    "bb": ("bb", {"width": 32, "depth": 1}, (), ("--gaps",)),
    "bb_two_chip": ("bb", {"width": 32, "depth": 2}, ("--round-cycles", "144", "--split", "2"),
                    ("--link", "37")),
    # The widths of the other BB builds: 64 on one chip, 128 on two with the padded depthwise.
    "bb_w64": ("bb", {"width": 64, "depth": 1, "monarch_blocks": 8}, ("--round-cycles", "144"),
               ("--gaps",)),
    "bb_w128_two_chip": ("bb", {"width": 128, "depth": 2, "monarch_blocks": 8},
                         ("--round-cycles", "144", "--split", "2", "--dw-pad", "1"),
                         ("--link", "37")),
}  # fmt: skip


@pytest.mark.cosim
@pytest.mark.parametrize("name", list(CASES))
def test_rtl_matches_the_oracle(name, tmp_path, fpga_env):
    design, layout, gen_args, cosim_args = CASES[name]
    export = save_npz(random_export(design, seed=7, **layout), tmp_path / "export.npz")
    generated = generate(design, tmp_path / "gen", fpga_env, "--export", export, *gen_args)
    done = run_module("cascade.fpga.cosim", design,
                      "--gen-dir", generated, "--out", tmp_path / "cosim", "--shots", "2",
                      "--rounds", "5", *cosim_args, env=fpga_env)  # fmt: skip
    comparison = json.loads((tmp_path / "cosim" / "comparison.json").read_text())
    assert done.returncode == 0 and comparison["status"] == "PASS", done.stdout[-3000:]
    assert comparison["failed_probes"] == []
    for probe in ("pool", "logit", "m", "h"):
        assert comparison["probes"][probe]["expected_rows"] > 0, probe
    if "--split" in gen_args:
        assert comparison["link_cycles"] == 37


@pytest.mark.cosim
@pytest.mark.parametrize("design", ["surface", "color", "bb"])
def test_rtl_elaborates(design, tmp_path, fpga_env):
    """Verilator lint elaborates the top of each design without an error."""
    export = save_npz(random_export(design, seed=7, width=32, depth=1, d=5), tmp_path / "e.npz")
    args = {"surface": ("--round-cycles", "120"), "bb": ("--round-cycles", "144")}.get(design, ())
    generated = generate(design, tmp_path / "gen", fpga_env, "--export", export, *args)
    done = subprocess.run(["make", "-C", str(RTL_DIR), "lint", f"DESIGN={design}", f"GEN={generated}",
                           f"SIMDIR={tmp_path / 'sim'}"], env=fpga_env, capture_output=True, text=True, check=False)  # fmt: skip
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    assert "%Error" not in done.stdout + done.stderr


@pytest.mark.cosim
def test_unit_testbenches_pass(tmp_path, fpga_env):
    """Every unit testbench of rtl/tb passes on the surface package that `make test` generates
    from its default random export, with the GRU vectors it writes."""
    generated = tmp_path / "gen"
    make = ["make", "-C", str(RTL_DIR), f"GEN={generated}", f"SIMDIR={tmp_path / 'sim'}",
            f"PYTHON={sys.executable}"]  # fmt: skip
    done = subprocess.run(
        [*make, "test"], env=fpga_env, capture_output=True, text=True, check=False
    )
    assert done.returncode == 0 and "SUITE: PASS" in done.stdout, done.stdout[-4000:]
