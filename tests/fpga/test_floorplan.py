"""The floorplan data of each final chip (gen/floorplan.py) against the intent table.

`INTENT` holds, per chip of builds.json, the device SLR of each trunk layer (surface, color) or
half-step (BB), of the controller, the head (the tail for BB) and the pool, the SLR order, the
straddled layers (front SLR), and the SLL spread. The test builds each chip's package values from
the generator arguments of its build (`split.slr_boundaries`, `split.split_boundaries`) and the
decoder layout of the build's training recipe, runs the rule function, and reads the intent back
from its sets.
"""

import re
from typing import NamedTuple

import pytest

from cascade.config import compose
from cascade.fpga.gen import builds, floorplan
from cascade.fpga.gen.split import slr_boundaries, split_boundaries


def _rep(*runs: tuple[int, int]) -> list[int]:
    return [slr for slr, n in runs for _ in range(n)]


# chip: (layers or half-steps: device SLR each, ctrl, head, pool, extra) with extra holding
# "straddle" {layer: front SLR}, "spread" (BB part b) and "first" (the first layer or half-step).
INTENT = {
    "surface_compact_d3": (_rep((0, 2), (1, 1)), 0, 2, 1, {}),
    "surface_compact_d7": (_rep((0, 3), (1, 2)), 0, 2, 1, {}),
    "surface_compact_d11": (_rep((0, 5), (1, 4)), 0, 2, 1, {}),
    "surface_compact_d15": (_rep((0, 5), (1, 5), (2, 3)), 0, 2, 2, {}),
    "surface_compact_d19": (_rep((0, 5), (1, 5), (2, 4), (3, 3)), 0, 3, 3, {}),
    "surface_fast_d7": (_rep((0, 3), (1, 2)), 0, 2, 1, {}),
    "surface_fast_d11": (_rep((0, 3), (1, 3), (2, 3)), 0, 2, 2, {}),
    "surface_fast_d15_a": (_rep((0, 3), (1, 2), (2, 2)), 0, None, None, {}),
    "surface_fast_d15_b": (_rep((0, 3), (1, 2), (2, 1)), None, 2, 2, {"first": 7}),
    "surface_fast_d19_a": (
        _rep((0, 2), (1, 2), (2, 3), (3, 2)),
        0,
        None,
        None,
        {"straddle": {2: 0, 4: 1}},
    ),
    # Part b runs its SLRs downward: Pblock 0 in SLR3, the head in SLR0.
    "surface_fast_d19_b": (_rep((3, 2), (2, 2), (1, 2), (0, 2)), None, 0, 0, {"first": 9}),
    "color_compact_d3": (_rep((0, 2), (1, 1)), 0, 2, None, {}),
    "color_compact_d7": (_rep((0, 4), (1, 3)), 0, 2, None, {}),
    "color_compact_d11": (_rep((0, 6), (1, 5)), 0, 2, None, {}),
    "color_compact_d15": (_rep((0, 5), (1, 4), (2, 4), (3, 2)), 0, 3, None, {}),
    "color_fast_d3": (_rep((0, 2), (1, 1)), 0, 2, None, {}),
    "color_fast_d7": (_rep((0, 4), (1, 3)), 0, 2, None, {}),
    "color_fast_d11": (_rep((0, 3), (1, 3), (2, 3), (3, 2)), 0, 3, None, {}),
    "color_fast_d15_a": (_rep((0, 2), (1, 2), (2, 2), (3, 2)), 0, None, None, {}),
    "color_fast_d15_b": (_rep((0, 2), (1, 2), (2, 2), (3, 1)), None, 3, None, {"first": 8}),
    "bb_w32": (_rep((1, 9), (0, 8)), 1, 0, 0, {}),
    "bb_w64": (_rep((2, 6), (1, 6), (0, 5)), 2, 0, 0, {}),
    "bb_w128_a": (_rep((3, 2), (2, 2), (1, 2), (0, 4)), 3, None, None, {}),
    "bb_w128_b": (_rep((3, 2), (2, 2), (1, 3)), None, 0, 1, {"first": 10, "spread": 4}),
}


class Layout(NamedTuple):
    """The decoder layout of a build. BB builds run the [[144,12,12]] code; their depth counts
    trunk blocks of two half-steps."""

    d: int
    width: int
    depth: int


def _layout(key: str) -> Layout:
    """The layout of the decoder of build `key`'s training recipe."""
    cfg = compose(*builds.training(key))
    d = 12 if cfg.code.family == "bb" else cfg.code.d
    return Layout(d, cfg.decoder.width, cfg.decoder.depth)


def _chips():
    for key in builds.names():
        r = builds.load(key)
        layout = _layout(key)
        for chip, stages in r["chips"].items():
            yield chip, r["design"], r["args"], layout, stages["part"] or ""


def _arg(args, flag, default=None):
    return args[args.index(flag) + 1] if flag in args else default


def _counts(text):
    return tuple(int(n) for n in text.split(",")) if text else None


def _package(design, args, model):
    """The package values that the floorplan rules read, from the generator arguments."""
    depth = model.depth
    split = _arg(args, "--split")
    a, b = _counts(_arg(args, "--slr-split")), _counts(_arg(args, "--slr-split-b"))
    v = {"PARAM_NUM_LAYERS": depth, "PARAM_CHANNELS": model.width, "PARAM_GRU_HIDDEN": 32,
         "PARAM_CODE_DISTANCE": model.d, "MONARCH_LAT": 10, "COLOR_SLICE_CH": model.width,
         "COLOR_HEAD_FOLD": 2, "COLOR_II": 4}  # fmt: skip
    if split is None:
        v.update(
            zip(
                ("PARAM_SLR01_LAYER", "PARAM_SLR12_LAYER", "PARAM_SLR23_LAYER"),
                slr_boundaries(depth, a),
            )
        )
    else:
        sa, sb, head = split_boundaries(
            depth, int(split), a, b, head_alone_third_only=design == "surface"
        )
        v.update(zip(("PARAM_SLR01_LAYER", "PARAM_SLR12_LAYER", "PARAM_SLR23_LAYER"), sa))
        v.update(zip(("PARAM_B_SLR01_LAYER", "PARAM_B_SLR12_LAYER", "PARAM_B_SLR23_LAYER"), sb))
        v.update(PARAM_SPLIT_LAYER=int(split), PARAM_HEAD_SLR=head)
    v["PARAM_SITES_PER_CLK"] = int(_arg(args, "--sites-per-clock", 1))
    v["PARAM_STRADDLE_MASK"] = sum(1 << k for k in _counts(_arg(args, "--straddle-layers")) or ())
    v["PARAM_SITE_STRADDLE_MASK"] = sum(
        1 << k for k in _counts(_arg(args, "--site-straddle-layers")) or ()
    )
    v["PARAM_EXTRA_COPIES"] = int("--extra-copies" in args)
    v["PARAM_RELAXED_RESID_MASK"] = (1 << 0) | (1 << 6)
    v["LB_VALID_LANES"] = 16 if model.width % 16 == 0 else 8
    cases = "".join(f"      {k}: return 10;\n" for k in range(depth))
    lat = f"  function automatic int monarch_core_lat(input int block);\n    case (block)\n{cases}    endcase\n  endfunction\n"
    return floorplan.Package("".join(f"localparam int {k} = {n};\n" for k, n in v.items()) + lat)


def _intent(data):
    """(layers, ctrl, head, pool, extra) of a chip's floorplan data, in device SLRs."""
    slr = {p["name"]: p["slr"] for p in data["pblocks"]}
    sets = {s["id"]: s for s in data["sets"]}

    def at(*ids):
        for i in ids:
            if i in sets:
                return slr[sets[i]["pblock"]]
        return None

    extra = {}
    if data["design"] == "bb":
        steps = sorted(int(i.split()[1]) for i in sets if i.startswith("half-step "))
        layers = [at(f"half-step {k}") for k in steps]
        ctrl, head, pool = at("controller"), at("tail"), at("pool")
        spread = {p["cols"][1] for p in data["pblocks"] if "cols" in p}
        if spread:
            extra["spread"] = spread.pop()
    else:
        roots = [re.fullmatch(r"(conv|layer)(\d+)( datapath| straddle)?", i) for i in sets]
        steps = sorted(int(m[2]) for m in roots if m and (m[1] == "layer") == (m[3] is None))
        layers = []
        for k in steps:
            s = sets.get(f"conv{k} straddle")
            if s:
                layers.append(slr[s["q"]["rules"][0][1]])
                extra.setdefault("straddle", {})[k] = slr[s["q"]["default"]]
            else:
                layers.append(at(f"conv{k} datapath", f"layer{k}"))
        ctrl = at("control")
        head = at("check-to-data head", "u_head")
        pool = at("head stream-marker delay")
    if steps and steps[0]:
        extra["first"] = steps[0]
    return layers, ctrl, head, pool, extra


def _data(design, args, model, part):
    """The floorplan data of one chip, from the generator arguments of its build."""
    opts = {"slr_order": _arg(args, "--slr-order", "up"), "slr_order_b": _arg(args, "--slr-order-b", "up"),
            "slr_split": _counts(_arg(args, "--slr-split")), "slr_split_b": _counts(_arg(args, "--slr-split-b")),
            "sll_spread_b": int(_arg(args, "--sll-spread-b", 1))}  # fmt: skip
    if design == "bb":
        pkg = floorplan.Package(f"localparam int PARAM_NUM_LAYERS = {2 * model.depth + 1};\n")
        opts["split"] = int(_arg(args, "--split")) if "--split" in args else None
    else:
        pkg = _package(design, args, model)
    return floorplan.chips(design, pkg, opts)[
        f"floorplan_{part}.json" if part else "floorplan.json"
    ]


@pytest.mark.parametrize(
    "chip,design,args,model,part", [pytest.param(*c, id=c[0]) for c in _chips()]
)
def test_floorplan_intent(chip, design, args, model, part):
    assert _intent(_data(design, args, model, part)) == INTENT[chip], chip
