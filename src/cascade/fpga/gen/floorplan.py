"""The floorplan data of each chip: the Pblocks, the cell queries of each Pblock, the SLL registers, the crossing nets, the unlock list and the count checks.

The generator writes one file per chip into its output tree: `floorplan.json` for a build on one FPGA,
`floorplan_a.json` and `floorplan_b.json` for a build on two. `cascade/fpga/synth/common/floorplan.tcl` applies
a file to a synthesized design; `cascade/fpga/synth/common/checks.tcl` checks its counts. The rule functions
(`surface`, `color`, `bb`) read the generated package (`Package`) and the floorplan options of the
generator; nothing here reads a netlist.

A file holds:

- `pblocks`: name, `slr` (the device SLR), and either the whole SLR or one clock-region row at its
  edge toward SLR `row_toward`, optionally the column group `cols` [g, k] (group g of k);
  `soft` sets IS_SOFT when present.
- `sets`: the cell queries, in order. Each has an `id`, a query `q`, the Pblock it fills (`pblock`,
  or null for a set that only counts), and the expected size (`count`) or `nonempty`, both checked
  by checks.tcl: a renamed cell then fails the check instead of leaving its Pblock. A Pblock that
  the file does not declare drops its cells (they still count as claimed).
- `leftover`: the Pblock of each top-level primitive that no set claimed: the first matching
  regular expression of `rules`, else `default`.
- `sll` (USER_SLL_REG), `crossing` (USER_CROSSING_SLR on the output net of each register of the
  sets, `nets` nets in all), `unlock` (registers whose DONT_TOUCH the place stage clears).
- `checks`: DSP counts per Pblock or in total, the frame-memory RAM style, the structural checks of
  synthesis (`synth`) and of every stage (`always`): counts, maximum fanouts, DSP modes, dynamic
  reset nets and fanout-one register chains (checks.tcl `fp_check_design`), and the BB per-SLR cell
  report (`slr_report`: the stream-pipe stage name pattern).

Query kinds (`q.kind`), with the Vivado call of floorplan.tcl:

    region      one root cell (get_cells -regexp ROOT), else its primitives (-hierarchical -regexp
                -filter IS_PRIMITIVE LEAVES); more than one root, or nothing, is an error
    one         exactly one cell: get_cells -regexp RE, or get_cells GLOB
    re          get_cells -regexp RE (top level)
    re_hier, re_hier_prim, re_hier_seq, re_prim
                get_cells [-hierarchical] -regexp [-filter IS_PRIMITIVE | IS_SEQUENTIAL] RE
    fdre        get_cells -hierarchical -filter "REF_NAME == FDRE && NAME =~ GLOB", per glob
    prim_glob   get_cells -hierarchical -filter "IS_PRIMITIVE && NAME =~ GLOB"
    glob        get_cells GLOBS (full names); empty is an error
    cells       get_cells GLOB (full name); may be empty
    filter      get_cells -hierarchical -filter F
    bits        the cells of GLOB, sorted by their last [index], group g of k; empty is an error
    children    the child cells of the one root ROOT, without those matching SKIP (string match):
                each goes to the Pblock of the first matching rule, else `default`; every Pblock
                in `require` must get a child
A query with `guard` is empty unless get_cells GUARD finds a cell.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

from .tail import tail_dspfp

SCHEMA = 1


class Package:
    """The integer localparams of a generated decoder_params_pkg.sv (as common.tcl package_int)."""

    def __init__(self, text: str):
        self.text = text
        self.ints = {m[1]: int(m[2]) for m in re.finditer(r"localparam int (\w+) = (\d+);", text)}

    def case(self, func: str, k: int) -> int:
        """Case k of an int function of the package."""
        start = self.text.index(f"function automatic int {func}(")
        body = self.text[start : self.text.index("endfunction", start)]
        return int(re.search(rf"\b{k}: return (\d+);", body)[1])

    def __call__(self, name: str, default: int | None = None) -> int:
        if name in self.ints:
            return self.ints[name]
        if default is None:
            raise KeyError(f"{name} not in the package")
        return default


def _q(kind: str, **kw) -> dict:
    return {"kind": kind, **kw}


class _Plan:
    """Collects the sets of one chip in order."""

    def __init__(self):
        self.sets: list[dict] = []

    def add(
        self, id: str, q: dict, pblock: str | None, count: int | None = None, nonempty: bool = False
    ) -> str:
        self.sets.append(
            {
                "id": id,
                "q": q,
                "pblock": pblock,
                "count": count,
                **({"nonempty": True} if nonempty else {}),
            }
        )
        return id


def _gru_dspfp(pkg: Package) -> int:
    """DSPFP32 of gru_cell (`tail.tail_dspfp`); the folded gates (PARAM_GRU_FOLD) take 2C + 2G + 10."""
    c, g = pkg("PARAM_CHANNELS"), pkg("PARAM_GRU_HIDDEN")
    if pkg("PARAM_GRU_FOLD", 0):
        return 2 * c + 2 * g + 10
    return tail_dspfp(
        c,
        g,
        pkg("PARAM_TAIL_P_ENGINES", 1),
        pkg("PARAM_TAIL_H_LANES", 0) or 1,
        ih_on_p=bool(pkg("PARAM_TAIL_IH_ON_P", 0)),
        fast_loop=bool(pkg("PARAM_TAIL_FAST_LOOP", 0)),
        ih_fold=bool(pkg("PARAM_TAIL_IH_FOLD", 0)),
    )


def _fp_tail_dspfp(pkg: Package, has_head: bool) -> int:
    """DSPFP32 of the FP32 tail: gru_cell, the dequant and the readout.

    The dequant takes C and the readout 2G, or PARAM_TAIL_DEQ_LANES and PARAM_TAIL_RO_LANES when
    not 0. The folded tail takes 8 and 4 by default.
    """
    if not has_head:
        return 0
    c, g = pkg("PARAM_CHANNELS"), pkg("PARAM_GRU_HIDDEN")
    fold = pkg("PARAM_GRU_FOLD", 0)
    gru = _gru_dspfp(pkg)
    deq = pkg("PARAM_TAIL_DEQ_LANES", 0) or (8 if fold else c)
    ro = pkg("PARAM_TAIL_RO_LANES", 0) or (4 if fold else 2 * g)
    return gru + deq + ro


def _folded_layer_dsp58(k: int, out: int, f: int) -> int:
    return (out // f) * ((k + 2) // 3 + 1)


def _slr_pblocks(prefix: str, n: int, reverse: bool) -> list[dict]:
    return [
        {"name": f"{prefix}{s}", "slr": (n - 1 - s) if reverse else s, "soft": False}
        for s in range(n)
    ]


# Surface ---------------------------------------------------------------------------------------

# The registers whose DONT_TOUCH the place stage clears (the control fanout; impl.tcl fp_unlock).
SURFACE_UNLOCK = [
    "*round_real_r_reg*", "*layer_pixel_q_reg*", "*layer_*_tb_bank_q_reg*", "*g_preserved*sr_reg*",
    "*resid_bank_q_reg*", "*u_cv/real_q_reg*", "*real_en_q_reg*", "*u_tb/tm*_valid_q_reg*",
    "*temporal_tm*_q_reg*", "*u_res/vsr_reg*", "*fs_d_reg*", "*u_lb*/valid_r_reg*",
    "*temporal_valid_q_reg*", "*u_lb*/frame_start_r_reg*", "*u_lb*/adv_shared_q_reg*",
    "*u_lb*/site_type_out_reg*", "*u_wa_fsd/*sr_reg*",
]  # fmt: skip

# The back of a straddled layer (u_mono, u_res, residual endpoint banks, crossing RX and
# distribution, the inter-layer pipe); a site-straddled layer keeps site 0's back in the front.
SURFACE_BACK = (
    r"^g_conv\[{k}\]\.(g_ilp\.|u_cv/(u_mono|u_res|g_site\[\d+\]\.(u_mono|u_res)|g_resid_bank\[\d+\]\.)"
    r"|u_cv/g_straddle\.g_slr\d\d\.u_pipe/g_st\[[12]\]\.)"
)
SURFACE_SITE_BACK = (
    r"^g_conv\[{k}\]\.(g_ilp\.|u_cv/(g_site\[[1-9]\d*\]\.(u_mono|u_res)|g_resid_bank\[[2-3]\]\.)"
    r"|u_cv/g_straddle\.g_slr\d\d\.u_pipe/g_st\[[12]\]\.)"
)


def _part_layers(pkg: Package, part: str) -> tuple[int, int, int, int, int, int]:
    """Return the trunk layers lo to hi - 1 of chip `part` ("", "a" or "b") and the layer count L.

    Also return the first layers s01, s12 and s23 of SLR1, SLR2 and SLR3.
    """
    L = pkg("PARAM_NUM_LAYERS")
    split = pkg("PARAM_SPLIT_LAYER", L)
    if (split < L) != (part != ""):
        raise ValueError(f"part {part!r} does not fit split layer {split} of {L}")
    lo = split if part == "b" else 0
    hi = split if part == "a" else L
    pre = "PARAM_B_" if part == "b" else "PARAM_"
    s01, s12, s23 = (pkg(pre + f"SLR{n}_LAYER") for n in ("01", "12", "23"))
    return lo, hi, L, s01, s12, s23


def surface(pkg: Package, part: str = "", reverse: bool = False) -> dict:
    """The floorplan of a surface chip (part "", "a" or "b"); `reverse` puts Pblock 0 in the top SLR."""
    lo, hi, _, s01, s12, s23 = _part_layers(pkg, part)
    has_ctrl, has_head = part != "b", part != "a"
    c, p = pkg("PARAM_CHANNELS"), pkg("PARAM_SITES_PER_CLK", 1)
    grid_w = pkg("PARAM_CODE_DISTANCE") + 1
    smask, ssmask = pkg("PARAM_STRADDLE_MASK", 0), pkg("PARAM_SITE_STRADDLE_MASK", 0)
    ilp = pkg("PARAM_INTERLAYER_PIPE", 0)
    ilp_post = pkg("PARAM_ILP_AFTER_CROSSING", 0) != 0

    def layer_slr(k: int) -> int:
        return 0 if k < s01 else 1 if k < s12 else 2 if k < s23 else 3

    def straddle(k: int) -> int:
        return (smask >> k) & 1

    def site_straddle(k: int) -> int:
        return straddle(k) & ((ssmask >> k) & 1)

    def front(k: int) -> int:
        return layer_slr(k) - straddle(k)

    trunk01 = s01 < hi
    trunk12 = trunk01 and s12 < hi
    trunk23 = trunk12 and s23 < hi
    head_slr = (
        -1 if not has_head else pkg("PARAM_HEAD_SLR") if part == "b" else (3 if trunk23 else 2)
    )
    trunk_last = layer_slr(hi - 1)
    head_cross = has_head and head_slr > trunk_last
    last = head_slr if has_head else trunk_last
    pb = [f"p_decoder_slr{s}" for s in range(4)]

    def site_words(straddled: int, k: int) -> int:
        return p * (1 + straddled) - (site_straddle(k) if straddled else 0)

    bank01 = 8 * c * site_words(trunk01 and straddle(s01), s01) + 1 if trunk01 else 0
    if trunk12:
        bank12 = 8 * c * site_words(straddle(s12), s12) + 1
    elif head_cross:
        bank12 = 8 * c * p + 3
    else:
        bank12 = 0
    bank23 = 8 * c * site_words(straddle(s23), s23) + 1 if trunk23 else 0
    extra_copies = part == "b" and pkg("PARAM_EXTRA_COPIES", 0) != 0
    link_x = int(not has_ctrl and extra_copies)

    plan = _Plan()
    region = lambda name: _q("region", root=f"^{name}$", leaves=f"^{name}/.*")
    if has_ctrl:
        plan.add("control", region(r"g_ctrl\.u_ctrl"), pb[0])
        plan.add("embedding", region(r"g_ctrl\.u_emb"), pb[0])
    if has_head:
        pool = pb[1] if head_cross else pb[head_slr]
        plan.add("head stream-marker delay", region(r"g_head\.u_pool_ssd"), pool)
        plan.add("head pad-marker delay", region(r"g_head\.u_pool_pdd"), pool)
        for label, name in (("check-to-data head", "u_head"), ("FP32 tail", "u_tail")):
            plan.add(label, region(rf"g_head\.{name}"), pb[head_slr])
    if part:
        px = 8 * c * p
        groups = (
            {"g_link_out.u_link_tx/g_st?0?.g_reg.d_q": px, "g_link_out.u_link_tx/g_st?0?.g_reg.v_q": 1,
             "g_link_out.tx_mark_q": 4, "g_link_out.mk_aligned": 4}
            if part == "a"
            else {"g_link_in.u_link_rx/g_st?0?.g_reg.d_q": px, "g_link_in.u_link_rx/g_st?1?.g_reg.d_q": px,
                  "g_link_in.u_link_rx/g_st?0?.g_reg.v_q": 1, "g_link_in.u_link_rx/g_st?1?.g_reg.v_q": 1,
                  "g_link_in.rx_mark_q": 4}
        )  # fmt: skip
        dest = pb[trunk_last] if part == "a" else pb[0]
        for group, n in groups.items():
            plan.add(f"link {group}", _q("fdre", globs=[f"{group}_reg*"]), dest, n)
        plan.add("link-in stage 2", _q("prim_glob", glob="g_link_in.u_link_rx/g_st?2?.*"), pb[0])
        plan.add(
            "link-marker delays",
            _q("re_hier_prim", re=r"^g_link_out\.g_mk\[[0-9]+\]\.u_dly/.*"),
            pb[trunk_last],
        )
    for k in range(lo, hi):
        plan.add(f"conv{k} skip FIFO", _q("re_hier", re=rf"^g_conv\[{k}\]\.u_cv/u_sk$"), None, 1)
        if not straddle(k):
            plan.add(f"conv{k} datapath", region(rf"g_conv\[{k}\]\.u_cv"), pb[layer_slr(k)])
        else:
            back = (SURFACE_SITE_BACK if site_straddle(k) else SURFACE_BACK).format(k=k)
            plan.add(
                f"conv{k} straddle",
                _q("children", root=rf"^g_conv\[{k}\]\.u_cv$", skip="*/g_straddle.g_slr*.u_pipe",
                   rules=[[back, pb[layer_slr(k)]]], default=pb[front(k)],
                   require=[pb[layer_slr(k)], pb[front(k)]]),
                None,
            )  # fmt: skip
    # The marker chain of layer k (marker_chain u_mk) starts at layer k - 1: it sits in layer
    # k - 1's SLR. Its early-marker copies (u_mk taps, EXTRA_COPIES) sit beside the layer's
    # temporal-buffer banks.
    for k in range(lo, hi):
        plan.add(f"conv{k} marker delays", _q("re_hier_prim", re=rf"^g_conv\[{k}\]\.u_mk/g_mk\[[0-9]+\]\.u_dly/.*"),
                 pb[front(max(k - 1, 0))], nonempty=k > lo)  # fmt: skip
    for k in range(lo, hi):
        plan.add(
            f"conv{k} marker taps",
            _q("re_hier_prim", re=rf"^g_conv\[{k}\]\.u_mk/g_tap\..*"),
            pb[front(k)],
        )

    # surface_pkg layer_lat: the stencil, the Monarch stage, the post-norm and the interlayer pipe.
    def layer_lat(k: int) -> int:
        return pkg.case("monarch_core_lat", k) + 22 + 5 + grid_w // p + ilp

    tail = 2 if has_head else 4
    ctrl_regs = tail * (layer_lat(hi - 1) - 1) + 4 * link_x
    for k in range(lo, hi):
        if k > lo:
            ctrl_regs += 4 * (layer_lat(k - 1) - 1)
        ctrl_regs += 4 * straddle(k) * ilp
    plan.add(
        "preserved control registers", _q("fdre", globs=["*g_preserved*sr_reg*"]), None, ctrl_regs
    )

    def bank(boundary: str, stage: int) -> dict:
        return _q(
            "fdre",
            globs=[f"*{boundary}*u_pipe*g_st?{stage}?.g_reg.{r}_reg*" for r in ("d_q", "v_q")],
        )

    for boundary, n, (tx, rx) in (
        ("g_slr01", bank01, (0, 1)),
        ("g_slr12", bank12, (1, 2)),
        ("g_slr23", bank23, (2, 3)),
    ):
        plan.add(f"{boundary} tx", bank(boundary, 0), pb[tx], n)
        plan.add(f"{boundary} rx", bank(boundary, 1), pb[rx], n)
        plan.add(f"{boundary} dist", bank(boundary, 2), pb[rx], n)
    for name, live, (tx, rx) in (
        ("ctrl3", trunk23, (2, 3)),
        ("ctrl", trunk01, (0, 1)),
        ("ctrl2", trunk12, (1, 2)),
    ):
        n = 4 if live else 0
        for stage, slr in (("tx", tx), ("rx", rx), ("dist", rx)):
            plan.add(f"{name} {stage}", _q("fdre", globs=[f"*{name}_slr_{stage}_reg*"]), pb[slr], n)
    for k in range(lo, hi):
        # With PARAM_ILP_AFTER_CROSSING the pipe of a layer before an SLR boundary pipe sits in the next SLR.
        post = ilp_post and k + 1 < hi and layer_slr(k + 1) != layer_slr(k) and not straddle(k + 1)
        plan.add(
            f"conv{k} interlayer pipe",
            _q("re", re=rf"^g_conv\[{k}\]\.g_ilp\.u_ilp$"),
            pb[layer_slr(k) + post],
        )
    plan.add(
        "escaped wide delays",
        _q("re_prim", re=r"^g_delay\.sr_reg\[[0-9]+\]\[[1-9][0-9]*\].*"),
        None,
        0,
    )
    plan.add("escaped conv state", _q("re_prim", re=r"^g_conv_r.*"), None, 0)
    plan.add("SLR01 boundary registers", _q("fdre", globs=["*g_slr01*"]), None, 3 * bank01)
    plan.add("SLR12 boundary registers", _q("fdre", globs=["*g_slr12*"]), None, 3 * bank12)

    rules = []
    for k in range(lo, hi):
        # The valid copies after a layer's SLR pipe (g_vtb) load the next layer's banks.
        nk = k + 1
        rules.append([rf"^g_conv\[{k}\]\.g_vtb\.", pb[front(nk)]])
    for k in range(lo, hi):
        if straddle(k):
            back = (SURFACE_SITE_BACK if site_straddle(k) else SURFACE_BACK).format(k=k)
            rules.append([back, pb[layer_slr(k)]])
            rules.append([rf"^g_conv\[{k}\]\.", pb[front(k)]])
        else:
            rules.append([rf"^g_conv\[{k}\]\.", pb[layer_slr(k)]])
    if has_head:
        rules.append([r"^g_head\.pool_(stream|pad)", pb[1] if head_cross else pb[head_slr]])
        rules.append([r"^g_head\.(g_slr12\.|u_head/|u_tail/)", pb[head_slr]])
    rules.append([r"^g_link_out\.", pb[trunk_last]])
    rules.append([r"^g_link_in\.", pb[0]])

    crossing = ["ctrl tx", "ctrl2 tx", "ctrl3 tx", "g_slr01 tx", "g_slr12 tx", "g_slr23 tx"]
    nets = bank01 + bank12 + bank23 + 4 * (trunk01 + trunk12 + trunk23)

    # DSP58 per SLR: the layers (a straddled layer's post-norms in its own SLR, the rest in the
    # front SLR) and the head.
    lut_mask = pkg("PARAM_DW_LUT_MASK", 0)
    lut_ch = min(pkg("PARAM_DW_LUT_CHANNELS", c), c)
    dsp = [0, 0, 0, 0]
    for k in range(lo, hi):
        dw = c - lut_ch if (lut_mask >> k) & 1 else c
        total = (c + 9 * dw) * p
        back = c * (p - site_straddle(k))
        dsp[front(k)] += total - back
        dsp[layer_slr(k)] += back
    if has_head:
        fold = next((f for f in range(8, 2, -1) if f < grid_w // p and c % f == 0), 2)
        dsp[head_slr] += _folded_layer_dsp58(8, c, fold)
    fp = [0, 0, 0, 0]
    if has_head:
        fp[head_slr] = _fp_tail_dspfp(pkg, True)
    n = last + 1

    # The structural checks of synthesis (`synth`) and of every stage (`always`), checks.tcl.
    nl = hi - lo
    px = 8 * c * p
    lanes = pkg("LB_VALID_LANES")
    flush_w = math.ceil(math.log(grid_w // p + 2) / math.log(2))
    tb_banks = (px + 63) // 64
    relaxed_mask = pkg("PARAM_RELAXED_RESID_MASK")
    relaxed_layers = [k for k in range(relaxed_mask.bit_length()) if (relaxed_mask >> k) & 1]
    relaxed = sum(lo <= k < hi for k in relaxed_layers)
    dw_dsp = sum(((c - lut_ch) if (lut_mask >> k) & 1 else c) * 9 * p for k in range(lo, hi))
    fdre = lambda g: _q("filter", f=f"REF_NAME == FDRE && NAME =~ {g}")
    line_window = fdre("*u_wa*u_lb*window_lane_q_reg*")
    monarch_pipe = _q(
        "filter",
        f="REF_NAME == FDRE && (NAME =~ *u_core_?/stage*_inp_reg* || NAME =~ *u_core_?/u_f?/stage*_inp_reg*)",
    )
    dw_cells = _q("filter", f="REF_NAME == DSP58 && NAME =~ *u_dw* && NAME !~ *u_rq*")
    always = [
        {
            "label": "DSPFP32",
            "kind": "count",
            "q": _q("filter", f="REF_NAME == DSPFP32"),
            "op": "==",
            "n": _fp_tail_dspfp(pkg, has_head),
        },
        {
            "label": "GRU DSPFP32",
            "kind": "count",
            "q": _q("filter", f="REF_NAME == DSPFP32 && NAME =~ *u_gru*"),
            "op": "==",
            "n": _gru_dspfp(pkg) if has_head else 0,
        },
        {
            "label": "DSP58",
            "kind": "count",
            "q": _q("filter", f="REF_NAME == DSP58"),
            "op": "==",
            "n": sum(dsp),
        },
        {
            "label": "depthwise DSP58 INT8",
            "kind": "dsp",
            "q": dw_cells,
            "n": dw_dsp,
            "mode": "INT8",
            "pipelined": False,
        },
        {"label": "line-window dynamic resets", "kind": "dynamic_reset", "q": line_window},
        {"label": "Monarch pipeline dynamic resets", "kind": "dynamic_reset", "q": monarch_pipe},
    ]
    ign = "*_tb_dist_reg*"
    for name, bank, live in (
        ("g_slr01", bank01, trunk01),
        ("g_slr12", bank12, bank12 > 0),
        ("g_slr23", bank23, trunk23),
    ):
        if live:
            always.append(
                {
                    "label": f"{name} TX to RX",
                    "kind": "chain",
                    "set": f"{name} tx",
                    "n": bank,
                    "sink": f"*{name}*u_pipe*g_st?1?.g_reg.*_q_reg*",
                    "ignore": "",
                }
            )
            always.append(
                {
                    "label": f"{name} RX to distribution",
                    "kind": "chain",
                    "set": f"{name} rx",
                    "n": bank,
                    "sink": f"*{name}*u_pipe*g_st?2?.g_reg.*_q_reg*",
                    "ignore": ign,
                }
            )
    for name, live in (("ctrl", trunk01), ("ctrl2", trunk12), ("ctrl3", trunk23)):
        if live:
            always.append(
                {
                    "label": f"{name} TX to RX",
                    "kind": "chain",
                    "set": f"{name} tx",
                    "n": 4,
                    "sink": f"*{name}_slr_rx_reg*",
                    "ignore": "",
                }
            )
            always.append(
                {
                    "label": f"{name} RX to distribution",
                    "kind": "chain",
                    "set": f"{name} rx",
                    "n": 4,
                    "sink": f"*{name}_slr_dist_reg*",
                    "ignore": ign,
                }
            )
    # The link chains only at synthesis: CASCADE_UNLOCK_EXTRA may let phys_opt_design replicate a
    # link register.
    link_chains = []
    if part == "a":
        link_chains.append(
            {
                "label": "link marker align to TX",
                "kind": "chain",
                "set": "link g_link_out.mk_aligned",
                "n": 4,
                "sink": "g_link_out.tx_mark_q_reg*",
                "ignore": "",
            }
        )
    if part == "b":
        link_chains.append(
            {
                "label": "link RX to distribution",
                "kind": "chain_q",
                "n": px + 1,
                "q": _q(
                    "fdre",
                    globs=[
                        "g_link_in.u_link_rx/g_st?0?.g_reg.d_q_reg*",
                        "g_link_in.u_link_rx/g_st?0?.g_reg.v_q_reg*",
                    ],
                ),
                "sink": "g_link_in.u_link_rx/g_st?1?.g_reg.*_q_reg*",
                "ignore": "",
            }
        )
    synth = [
        {
            "label": "depthwise DSP58 INT8 1/1/1/1",
            "kind": "dsp",
            "q": dw_cells,
            "n": dw_dsp,
            "mode": "INT8",
            "pipelined": True,
        },
        {
            "label": "GRU weight tables in block RAM",
            "kind": "count",
            "op": "==",
            "n": 0,
            "q": _q(
                "filter",
                f="REF_NAME =~ RAMB* && NAME =~ u_gru/* && NAME !~ *u_sig_* && NAME !~ *u_tanh*",
            ),
        },
        {
            "label": "temporal-buffer RAMS32",
            "kind": "count",
            "op": "==",
            "n": 0,
            "q": _q("filter", f="REF_NAME == RAMS32 && NAME =~ *u_tb*"),
        },
        {
            "label": "layer ingress data",
            "kind": "count",
            "op": "==",
            "n": px * nl,
            "q": fdre("*layer_pixel_q*"),
        },
        {
            "label": "layer ingress valid",
            "kind": "count",
            "op": "==",
            "n": (1 + tb_banks) * nl,
            "q": fdre("*layer_valid_*"),
        },
        {
            "label": "layer ingress site",
            "kind": "count",
            "op": "==",
            "n": nl,
            "q": fdre("*layer_site_type_q*"),
        },
        {
            "label": "layer ingress frame",
            "kind": "count",
            "op": "==",
            "n": 2 * nl,
            "q": fdre("*layer_frame_start*"),
        },
        {
            "label": "layer ingress stream",
            "kind": "count",
            "op": "==",
            "n": 2 * nl,
            "q": fdre("*layer_stream_start*"),
        },
        {
            "label": "temporal cut data",
            "kind": "count",
            "op": "==",
            "n": px * nl,
            "q": fdre("*temporal_live_q*"),
        },
        {
            "label": "temporal cut valid",
            "kind": "count",
            "op": "==",
            "n": 3 * lanes * nl,
            "q": fdre("*temporal_valid_q*"),
        },
        {
            "label": "temporal cut valid fanout",
            "kind": "fanout",
            "op": "<=",
            "n": 3 * c * p,
            "q": fdre("*temporal_valid_q*"),
        },
        {
            "label": "depthwise ingress data",
            "kind": "count",
            "op": "==",
            "n": 216 * c * p * nl,
            "q": _q(
                "filter", f="REF_NAME == FDRE && (NAME =~ *u_dw*dsp_a_q* || NAME =~ *u_dw*lut_a_q*)"
            ),
        },
        {
            "label": "depthwise ingress valid",
            "kind": "count",
            "op": ">=",
            "n": nl,
            "q": _q(
                "filter",
                f="REF_NAME == FDRE && (NAME =~ *dsp_valid_q* || NAME =~ *u_dw*lut_valid_q*)",
            ),
        },
        {
            "label": "residual endpoints protected",
            "kind": "count",
            "op": "==",
            "n": px * (nl - relaxed),
            "q": fdre("*g_resid_bank*g_preserved*resid_bank_q_reg*"),
        },
        *(
            {
                "label": f"residual endpoints relaxed in Conv{k}",
                "kind": "count",
                "op": "<=",
                "n": px,
                "q": fdre("*g_resid_bank*g_relaxed*resid_bank_q_reg*"),
                "re": rf"^g_conv\[{k}\]\.u_cv/",
            }
            for k in relaxed_layers
        ),
        {
            "label": "residual endpoints relaxed elsewhere",
            "kind": "count",
            "op": "==",
            "n": 0,
            "q": fdre("*g_resid_bank*g_relaxed*resid_bank_q_reg*"),
            "not_re": rf"^g_conv\[({'|'.join(map(str, relaxed_layers))})\]\.u_cv/",
        },
        {
            "label": "line-buffer history enables",
            "kind": "nets",
            "pins": "DIRECTION == IN && NAME =~ *u_wa/u_lb*history*/*CE",
            "min": 3 * lanes * nl,
            "fanout": 128,
        },
        {
            "label": "line-buffer border masks",
            "kind": "nets",
            "nets": "NAME =~ *u_wa/u_lb*g_history_lane*tap_valid*",
            "min": 24 * lanes * nl,
            "fanout": 2 * c,
        },
        {"label": "line-window registers", "kind": "count", "op": ">=", "n": 1, "q": line_window},
        {
            "label": "Monarch pipeline registers",
            "kind": "count",
            "op": ">=",
            "n": 1,
            "q": monarch_pipe,
        },
        {
            "label": "line valid",
            "kind": "count",
            "op": "==",
            "n": 3 * lanes * nl,
            "q": fdre("*u_wa*u_lb*valid_out_q_reg*"),
        },
        {
            "label": "line valid fanout",
            "kind": "fanout",
            "op": "<=",
            "n": 8,
            "q": fdre("*u_wa*u_lb*valid_out_q_reg*"),
        },
        {
            "label": "line flush counters",
            "kind": "count",
            "op": "==",
            "n": 3 * lanes * flush_w * nl,
            "q": fdre("*u_wa*u_lb*flush_remaining_lane_reg*"),
        },
        {
            "label": "temporal-mask valid",
            "kind": "count",
            "op": "==",
            "n": 2 * lanes * nl,
            "q": _q(
                "filter",
                f="REF_NAME == FDRE && (NAME =~ *u_tb*tm1_valid_q_reg* || NAME =~ *u_tb*tm2_valid_q_reg*)",
            ),
        },
        {
            "label": "temporal-mask valid fanout",
            "kind": "fanout",
            "op": "<=",
            "n": c * p + 8,
            "q": _q(
                "filter",
                f="REF_NAME == FDRE && (NAME =~ *u_tb*tm1_valid_q_reg* || NAME =~ *u_tb*tm2_valid_q_reg*)",
            ),
        },
        *link_chains,
    ]
    return {
        "schema": SCHEMA,
        "design": "surface",
        "part": part,
        "pblocks": _slr_pblocks("p_decoder_slr", n, reverse),
        "sets": plan.sets,
        "leftover": {"rules": rules, "default": pb[0]},
        "sll": crossing
        + ["ctrl rx", "ctrl2 rx", "ctrl3 rx", "g_slr01 rx", "g_slr12 rx", "g_slr23 rx"],
        "crossing": {"sets": crossing, "nets": nets},
        "unlock": SURFACE_UNLOCK,
        "checks": {
            "dsp": {
                "DSP58": {pb[s]: dsp[s] for s in range(4) if s < n or dsp[s]},
                "DSPFP32": {pb[s]: fp[s] for s in range(4) if s < n or fp[s]},
            },
            "always": always,
            "synth": synth,
        },
    }


# Color -----------------------------------------------------------------------------------------

COLOR_UNLOCK = [
    "*round_real_r_reg*", "*layer_pixel_q_reg*", "*g_preserved*sr_reg*", "*g_resid_bank*bank_q_reg*",
    "*u_layer/real_q_reg*", "*round_real_q_reg*", "*u_res/vsr_reg*", "g_layer*.fs_d_reg*",
    "g_layer*.ss_d_reg*", "g_layer*.pd_d_reg*",
]  # fmt: skip


def color(pkg: Package, part: str = "") -> dict:
    """The floorplan of a color chip (part "", "a" or "b")."""
    lo, hi, L, s01, s12, s23 = _part_layers(pkg, part)
    has_head = hi == L

    def layer_slr(k: int) -> int:
        return 0 if k < s01 else 1 if k < s12 else 2 if k < s23 else 3

    cross01 = lo < s01 < hi
    trunk12 = cross01 and s01 < s12 < hi
    trunk23 = trunk12 and s12 < s23 < hi
    if not has_head:
        head_slr = layer_slr(hi - 1)
    else:
        head_slr = pkg("PARAM_HEAD_SLR", 3 if trunk23 else 2)
    last = layer_slr(hi - 1)
    head_cross = has_head and head_slr > last
    pb = [f"p_decoder_slr{s}" for s in range(4)]

    def source(k: int) -> int:
        return 0 if k == lo else layer_slr(k - 1)

    plan = _Plan()
    region = lambda name: _q("region", root=f"^{name}$", leaves=f"^{name}/.*")
    if lo == 0:
        plan.add("control", region(r"g_ctrl\.u_ctrl"), pb[0])
        plan.add("embedding", region(r"g_ctrl\.u_emb"), pb[0])
    else:
        plan.add("link in", _q("re_hier_seq", re=r"^g_link_in\..*"), pb[0], nonempty=True)
    tx, rx = [], []
    for k in range(lo, hi):
        here = pb[layer_slr(k)]
        plan.add(f"layer{k}", _q("one", re=rf"^g_layer\[{k}\]\.u_layer$"), here)
        plan.add(f"layer{k} markers", _q("re_hier", re=rf"^g_layer\[{k}\]\.g_ctl\.u_mk/g_mk\[[0-9]+\]\.u_dly$"),
                 pb[source(k)], nonempty=k > lo)  # fmt: skip
        for stage, dest in (("tx", pb[source(k)]), ("rx", here), ("dist", here)):
            plan.add(f"layer{k} ctrl {stage}",
                     _q("re_hier_seq", re=rf"^g_layer\[{k}\]\.g_ctl\.u_mk/g_cross1\.ctrl_slr_{stage}_reg.*"), dest)  # fmt: skip
        tx.append(f"layer{k} ctrl tx")
        rx.append(f"layer{k} ctrl rx")
        plan.add(
            f"layer{k} marker sinks",
            _q("re_hier_seq", re=rf"^g_layer\[{k}\]\.(fs|ss|pd)_d_reg.*"),
            here,
            nonempty=True,
        )
        # A data crossing after layer k (it exists only where the SLR changes).
        nxt = pb[layer_slr(k + 1)]
        for st, dest in ((0, here), (1, nxt), (2, nxt)):
            plan.add(
                f"layer{k} data st{st}",
                _q("re_hier_seq", re=rf"^g_layer\[{k}\]\.g_slr\.u_pipe/g_st\[{st}\]\..*"),
                dest,
            )
        tx.append(f"layer{k} data st0")
        rx.append(f"layer{k} data st1")
    if has_head:
        plan.add(
            "head markers",
            _q("re", re=r"^g_head\.g_head_mk\[[0-9]+\]\.u_dly$"),
            pb[last],
            nonempty=True,
        )
        plan.add("head aligned markers", _q("re_hier_seq", re=r"^g_head\.head_mk_aligned_reg.*"),
                 pb[last] if head_cross else pb[head_slr])  # fmt: skip
        if head_cross:
            for st, dest in ((0, pb[last]), (1, pb[head_slr]), (2, pb[head_slr])):
                plan.add(
                    f"head data st{st}",
                    _q("re_hier_seq", re=rf"^g_head\.g_slr_head\.u_pipe/g_st\[{st}\]\..*"),
                    dest,
                )
            tx.append("head data st0")
            rx.append("head data st1")
        # The FP32 tail region holds the GRU input registers (fp32_tail IN_REG).
        for name in ("u_head", "u_tail"):
            plan.add(name, region(rf"g_head\.{name}"), pb[head_slr])
    else:
        plan.add(
            "link-out markers",
            _q("re", re=r"^g_link_out\.g_mk\[[0-9]+\]\.u_dly$"),
            pb[last],
            nonempty=True,
        )
        plan.add("link out", _q("re_hier_seq", re=r"^g_link_out\..*"), pb[last], nonempty=True)
    rules = [[rf"^g_layer\[{k}\]\.", pb[layer_slr(k)]] for k in range(lo, hi)]

    c = pkg("PARAM_CHANNELS")
    slice_ch = pkg("COLOR_SLICE_CH")
    dsp58 = (hi - lo) * (slice_ch * 7 + c)
    if has_head:
        dsp58 += _folded_layer_dsp58(6, c, pkg("COLOR_HEAD_FOLD"))
    layer_bram = 3 * 7 * ((slice_ch + 8) // 9)
    return {
        "schema": SCHEMA,
        "design": "color",
        "part": part,
        "pblocks": _slr_pblocks("p_decoder_slr", head_slr + 1, False),
        "sets": plan.sets,
        "leftover": {"rules": rules, "default": pb[0]},
        "sll": tx + rx,
        "crossing": None,
        "unlock": COLOR_UNLOCK,
        "checks": {
            "total": {"DSP58": dsp58, "DSPFP32": _fp_tail_dspfp(pkg, has_head)},
            "frame_ram": {
                "glob": "*u_mem*",
                "style": "lut" if pkg("COLOR_II") == 1 else "block",
                "min_block": (hi - lo) * layer_bram,
            },
        },
    }


# BB --------------------------------------------------------------------------------------------


def bb(
    steps: range, counts: list[int], down: bool, has_ctrl: bool, has_head: bool, sll_spread: int = 1
) -> dict:
    """The floorplan of a BB chip: half-steps `steps` over SLRs in stream order, `counts` per SLR.

    `down` fills the SLRs from the highest one in use down to SLR0. The controller sits with the first
    half-step; the pool and the tail with the last, unless the last count is 0: the tail then
    takes that SLR alone. A pipe that crosses an SLR boundary keeps stage 0 in the source SLR,
    stage 1 in the source SLR's edge row, stage 2 in the destination's edge row and stage 3 in the
    destination SLR; `sll_spread` splits the data bits of stages 1 and 2 over that many column
    groups of the edge rows.
    """
    if sum(counts) != len(steps) or any(n < 0 for n in counts[:-1]) or (0 in counts[:-1]):
        raise ValueError(
            f"--slr-split {counts} does not cover half-steps {steps.start} to {steps.stop - 1}"
        )
    if counts[-1] == 0 and not has_head:
        raise ValueError("a last count of 0 needs the tail on this chip")
    n = len(counts)
    slr_of = [(n - 1 - i) if down else i for i in range(n)]
    step_slr: dict[int, int] = {}
    s = steps.start
    for i, cnt in enumerate(counts):
        for _ in range(cnt):
            step_slr[s] = slr_of[i]
            s += 1
    last_step_slr = step_slr[steps.stop - 1]
    pblocks = [{"name": f"pb_bb_slr{slr}", "slr": slr} for slr in slr_of]
    plan = _Plan()
    for i, slr in enumerate(slr_of):
        for st in [k for k, v in step_slr.items() if v == slr]:
            plan.add(f"half-step {st}", _q("one", glob=f"g_step[{st}].u_hs"), f"pb_bb_slr{slr}")
    if has_ctrl:
        plan.add("controller", _q("one", glob="g_ctrl.u_ctrl"), f"pb_bb_slr{step_slr[steps.start]}")
    if has_head:
        plan.add("pool", _q("one", glob="g_head.u_pool"), f"pb_bb_slr{last_step_slr}")
        plan.add("tail", _q("one", glob="g_head.u_tail"), f"pb_bb_slr{slr_of[-1]}")

    # g_pipe[i] carries stream i - 1 into half-step i; a kept skip pipe (g_step[i].g_skip.u_skip,
    # every other step from step_lo + 1) carries stream i - 1 from half-step i - 2 (the
    # controller for i = 1) into half-step i.
    crossings = [
        (f"g_pipe[{i}].u_pipe", step_slr[i - 1], step_slr[i], None)
        for i in range(steps.start + 1, steps.stop)
    ]
    for i in range(steps.start + 1, steps.stop - 1, 2):
        pipe = f"g_step[{i}].g_skip.u_skip"
        src = step_slr[0] if i == 1 else step_slr.get(i - 2)
        if src is None:
            # Its source half-step is on the other chip: synthesis must not keep the pipe.
            plan.add(f"{pipe} absent", _q("cells", glob=pipe), None, 0)
            continue
        crossings.append((pipe, src, step_slr[i], pipe))
    sll = []
    names = {p["name"] for p in pblocks}

    def row_pblock(name: str, slr: int, toward: int, cols: list[int] | None = None) -> str:
        if name not in names:
            names.add(name)
            pblocks.append(
                {"name": name, "slr": slr, "row_toward": toward, **({"cols": cols} if cols else {})}
            )
        return name

    for pipe, src, dst, guard in crossings:
        if src == dst:
            continue
        g = {"guard": guard} if guard else {}

        def stage(k: int, regs: str = "both", pipe: str = pipe, g: dict = g) -> dict:
            d, v = f"{pipe}/g_st[{k}].g_reg.d_q_reg[*]", f"{pipe}/g_st[{k}].g_reg.v_q_reg"
            return _q("glob", globs=[d, v] if regs == "both" else [d] if regs == "d" else [v], **g)

        plan.add(f"{pipe} st0", stage(0), f"pb_bb_slr{src}")
        tx_row = row_pblock(f"pb_bb_x{src}{dst}_tx", src, dst)
        rx_row = row_pblock(f"pb_bb_x{src}{dst}_rx", dst, src)
        if sll_spread > 1:
            plan.add(f"{pipe} st1 valid", stage(1, "v"), tx_row)
            plan.add(f"{pipe} st2 valid", stage(2, "v"), rx_row)
            for k_st, slr, toward, side in ((1, src, dst, "tx"), (2, dst, src, "rx")):
                for grp in range(sll_spread):
                    name = row_pblock(
                        f"pb_bb_x{src}{dst}_{side}_s{grp}", slr, toward, [grp, sll_spread]
                    )
                    plan.add(f"{pipe} st{k_st} bits {grp}",
                             _q("bits", glob=f"{pipe}/g_st[{k_st}].g_reg.d_q_reg[*]", group=grp, of=sll_spread, **g), name)  # fmt: skip
        else:
            plan.add(f"{pipe} st1", stage(1), tx_row)
            plan.add(f"{pipe} st2", stage(2), rx_row)
        plan.add(f"{pipe} st3", stage(3), f"pb_bb_slr{dst}")
        for k_st in (1, 2):
            sll.append(plan.add(f"{pipe} sll st{k_st}", stage(k_st, "d"), None))
    return {
        "schema": SCHEMA,
        "design": "bb",
        "part": "",
        "pblocks": pblocks,
        "sets": plan.sets,
        "leftover": None,
        "sll": sll,
        "crossing": None,
        "unlock": [],
        # The placed cells per SLR of each top-level block and of each stream-pipe stage (slr_map.txt).
        "checks": {
            "slr_report": r"^((?:g_pipe\[\d+\]\.u_pipe)|(?:g_step\[\d+\]\.g_skip\.u_skip))/g_st\[(\d+)\]\.g_reg\.[dv]_q_reg"
        },
    }


# The generator side ----------------------------------------------------------------------------


def chips(design: str, pkg: Package, opts: dict) -> dict[str, dict]:
    """The floorplan of each chip of a generator tree: {file name: data}.

    `opts` holds the floorplan options of the generator run: slr_order, slr_order_b ("up" or
    "down"), and for BB slr_split, slr_split_b, sll_spread_b and split.
    """
    if design in ("surface", "color"):
        split = pkg("PARAM_SPLIT_LAYER", pkg("PARAM_NUM_LAYERS")) < pkg("PARAM_NUM_LAYERS")
        parts = ("a", "b") if split else ("",)
        out = {}
        for part in parts:
            down = opts.get("slr_order_b" if part == "b" else "slr_order") == "down"
            data = surface(pkg, part, down) if design == "surface" else color(pkg, part)
            out[f"floorplan_{part}.json" if part else "floorplan.json"] = data
        return out
    if design != "bb":
        raise ValueError(design)
    if not opts.get("slr_split"):
        return {}
    steps, split = pkg("PARAM_NUM_LAYERS"), opts.get("split")
    if split is None:
        return {
            "floorplan.json": bb(
                range(steps), list(opts["slr_split"]), opts.get("slr_order") == "down", True, True
            )
        }
    a = bb(range(split), list(opts["slr_split"]), opts.get("slr_order") == "down", True, False)
    b = bb(range(split, steps), list(opts["slr_split_b"]), opts.get("slr_order_b") == "down", False, True,
           opts.get("sll_spread_b") or 1)  # fmt: skip
    a["part"], b["part"] = "a", "b"
    return {"floorplan_a.json": a, "floorplan_b.json": b}


def write(staging: Path, design: str, opts: dict) -> None:
    """Write the floorplan files of a generator tree (`staging` holds decoder_params_pkg.sv)."""
    pkg = Package((staging / "decoder_params_pkg.sv").read_text())
    for name, data in chips(design, pkg, opts).items():
        (staging / name).write_text(json.dumps(data, indent=1) + "\n", encoding="ascii")
