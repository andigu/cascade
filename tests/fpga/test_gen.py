"""The generators: deterministic output, the split rules, the BB frame banks, and the build check
of `flow gen`."""

from pathlib import Path

import numpy as np
import pytest
from fpga_tools import generate, run_module, save_npz

from cascade.builders import random_export
from cascade.fpga.gen import builds
from cascade.fpga.gen.bb import BBParameters
from cascade.fpga.gen.split import split_boundaries
from cascade.simulate.codes.bb import BB_CODES


def _tree(root: Path) -> dict[str, bytes]:
    return {
        str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()
    }


@pytest.mark.parametrize(
    ("design", "args"),
    [
        ("surface", ("--round-cycles", "200")),
        ("color", ("--ii", "4")),
        ("bb", ("--round-cycles", "144")),
    ],
    ids=["surface", "color", "bb"],
)
def test_generator_is_deterministic(design, args, tmp_path, fpga_env):
    """Two runs on one export write the same bytes."""
    pytest.importorskip("da4ml", reason="needs the fpga extra")
    export = save_npz(random_export(design, seed=1), tmp_path / "export.npz")
    a = generate(design, tmp_path / "a", fpga_env, "--export", export, *args)
    b = generate(design, tmp_path / "b", fpga_env, "--export", export, *args)
    assert _tree(a) == _tree(b)


# (part a counts, part b counts, surface rule, boundaries or None where the counts are refused)
# of 9 layers split after 4. Surface: part a may take one count; a 0 may only end a list of
# three counts. Color: part a takes 2 to 4 counts; a 0 may end any list of 2 to 4 counts.
@pytest.mark.parametrize(
    ("a", "b", "surface", "expected"),
    [
        pytest.param((4,), (2, 3, 0), True, ((4, 4, 4), (6, 9, 9), 2), id="surface"),
        pytest.param((3,), (2, 3, 0), True, None, id="surface-a-misses-the-split"),
        pytest.param(None, (5, 0), True, None, id="surface-short-zero-end"),
        pytest.param(None, (5, 0), False, ((2, 4, 4), (9, 9, 9), 1), id="color"),
        pytest.param((4,), None, False, None, id="color-a-one-count"),
    ],
)
def test_split_rules(a, b, surface, expected):
    if expected is None:
        with pytest.raises(ValueError):
            split_boundaries(9, 4, a, b, head_alone_third_only=surface)
    else:
        assert split_boundaries(9, 4, a, b, head_alone_third_only=surface) == expected


def test_build_takes_only_an_export_of_its_training_recipe(tmp_path, fpga_env):
    """surface_compact_d3 runs the decoder of rapids_surface_d3 (d = 3, width 16, depth 3). It
    takes an export of that layout, refuses one of another depth or distance, and writes nothing.
    The overrides of a build set its decoder: bb144_w64nb8 (rapids_bb144 at width 64 with 8
    Monarch blocks) takes its export, and bb144_w32nb4 refuses it. An export without the
    decoder config is refused."""
    pytest.importorskip("da4ml", reason="needs the fpga extra")
    arrays = random_export("surface", 2, d=3, width=16, depth=3)
    builds.check("surface_compact_d3", save_npz(arrays, tmp_path / "r.npz"))
    # The bare arrays of `IntegerConstants.to_arrays()` do not say which decoder they hold.
    bare = {k: v for k, v in arrays.items() if k != "config"}
    with pytest.raises(ValueError):
        builds.check("surface_compact_d3", save_npz(bare, tmp_path / "bare.npz"))
    for name, layout in (("depth", {"d": 3, "width": 16, "depth": 2}),
                         ("distance", {"d": 5, "width": 16, "depth": 3})):  # fmt: skip
        wrong = save_npz(random_export("surface", 2, **layout), tmp_path / f"{name}.npz")
        with pytest.raises(ValueError):
            builds.check("surface_compact_d3", wrong)
        done = run_module("cascade.fpga.flow", "gen", "surface_compact_d3", "--export", wrong,
                          "--gen-dir", tmp_path / "gen", env=fpga_env)  # fmt: skip
        assert done.returncode != 0, name
        assert not (tmp_path / "gen").exists()
    w64 = random_export("bb", 3, width=64, depth=8, monarch_blocks=8)
    path = save_npz(w64, tmp_path / "w64.npz")
    builds.check("bb144_w64nb8", path)
    with pytest.raises(ValueError):
        builds.check("bb144_w32nb4", path)


@pytest.mark.parametrize(("width", "need"), [(32, 163), (64, 195)])
def test_fold_gru_refuses_a_round_below_the_folded_tail_minimum(width, need, tmp_path, fpga_env):
    """--fold-gru takes rounds of at least max(unfolded minimum + 2G - 2, IN + W_ih dot + 3G + 3).
    By hand, at G = 32 and FP_LAT = 4: IN = 32 gives max(101 + 62, 32 + 28 + 96 + 3) = 163;
    IN = 64 gives max(105 + 62, 64 + 32 + 96 + 3) = 195. The generator accepts that round and
    refuses one cycle less with a message that names the minimum."""
    pytest.importorskip("da4ml", reason="needs the fpga extra")
    export = save_npz(random_export("surface", 1, width=width, depth=1), tmp_path / "e.npz")
    args = ("surface", "--export", export, "--fold-gru", "--round-cycles")
    short = run_module(
        "cascade.fpga.gen", *args, need - 1, "--gen-dir", tmp_path / "s", env=fpga_env
    )
    assert short.returncode != 0, short.stderr
    done = run_module("cascade.fpga.gen", *args, need, "--gen-dir", tmp_path / "ok", env=fpga_env)
    assert done.returncode == 0, done.stderr


def test_bb_banks_hold_the_six_neighbours_of_every_site():
    """In the fold order, the 6 neighbours of every [[144,12,12]] site (from the code's Tanner
    graph) sit in the 6 different frame banks, in both directions: checks read by data, data read
    by checks."""
    code = BB_CODES["bb144"]
    p = BBParameters(code.l, code.m, {})
    for kind, adjacency in (("check", code.tanner.T), ("data", code.tanner)):
        bank, _ = p.site_bank(kind)
        position = np.argsort(p.stream_order(kind))  # the stream position of each site
        neighbours = np.array([np.flatnonzero(row) for row in adjacency])
        banks = np.sort(bank[position[neighbours]], axis=1)
        assert (banks == np.arange(6)).all(), kind
