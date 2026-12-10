"""Generate the surface decoder parameters, the RTL constant package, and the Monarch cores.

    python -m cascade.fpga.gen surface --export EXPORT.npz  # a surface integer export
    python -m cascade.fpga.gen surface --export EXPORT.npz --split K [--slr-split 4,4 --slr-split-b 3,3,0]

The output directory (default BUILD/gen/surface, cascade.fpga.BUILD) holds:

    params.npz              the parameters (the cosim reference reads them)
    decoder_params_pkg.sv   constants and core latencies for the RTL
    cores/                  the da4ml cores (a Monarch expand and contract
                            per layer: monarch_e{L}, monarch_c{L}; and of the
                            head: monarch_he, monarch_hc), shared helpers, and
                            select/monarch_select.v, which picks a layer's cores
    floorplan*.json         the floorplan data of each chip (cascade/fpga/gen/floorplan.py)
    manifest.json           the inputs and tool versions of this run

Two FPGAs. With --split K, the decoder runs on two FPGAs, split by depth
(decoder_top LAYER_LO, LAYER_HI): part a holds the controller,
the embedding and trunk layers 0 to K - 1; part b holds layers K to L - 1,
the head and the tail. A link carries the input of layer K from part a to
part b. --slr-split gives part a's layers per SLR (1 to 4 counts summing to
K), --slr-split-b part b's (1 to 4 counts summing to L - K). The head and
the tail sit in the SLR of part b's last layer, or alone in SLR2 when the
third and last count of --slr-split-b is 0 (for example 3,3,0). Without
--split the decoder runs on one FPGA. --slr-order-b down puts part b's first SLR
Pblock in the top SLR that part b uses and its last in SLR0 (floorplan only).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from cascade.fpga import generated_dir
from cascade.model.quant.hardware import requant_adds, requant_shifts

from . import cores, package
from .framework import Design, generate
from .params import (
    ACC_BITS,
    DW_TAPS,
    HEAD_DW_TAPS,
    MONARCH_REQUANT_LAT,
    NUM_EMBEDDINGS,
    SITE_TYPES,
    DecoderParameters,
)
from .split import slr_boundaries, split_boundaries
from .tail import tail_folded_round_cycles, tail_round_cycles, tail_unfolded_round_cycles


def _blocks(text: str) -> tuple[int, ...]:
    return tuple(sorted({int(n) for n in text.split(",") if n}))


# Each build option of the surface generator: its default and its argparse keywords (None for an
# option of framework.COMMON). The table drives the parser, --rerun, the manifest record (in table
# order, every value that differs from its default), and the package (`render_package`).
OPTIONS: dict[str, tuple[object, dict | None]] = {
    "slr_split": (None, None),
    "round_cycles": (None, None),
    "fold_gru": (False, {
        "action": "store_true",
        "help": "fold the GRU gates onto two FP32 engines (fewer DSPFP32s; needs longer rounds, "
        "gen/tail.py tail_folded_round_cycles)",
    }),
    "tail_lanes": (0, {
        "type": int, "choices": (0, 1, 2, 4, 8), "metavar": "K",
        "help": "run the GRU recurrence on K W_hh lanes per issue, W_ih off the recurrence "
        "(gru_cell H_LANES; default 0: W_ih on the recurrence)",
    }),
    "tail_fast_loop": (False, {
        "action": "store_true",
        "help": "fused elementwise multiply-adds and fabric table indices in the GRU "
        "(gru_cell ELEM_FUSE, LUT_FAST; bit-identical, a shorter recurrence)",
    }),
    "tail_ih_fold": (False, {
        "action": "store_true",
        "help": "run the 3G W_ih rows on one FP32 engine (gru_cell IH_FOLD; needs --tail-lanes, "
        "rounds of 3G + 2 cycles; bit-identical, 2G cycles more latency)",
    }),
    "tail_deq_lanes": (0, {
        "type": int, "metavar": "N",
        "help": "DSPFP32s of the dequant, which take the channels in turn (int_to_fp32 LANES; "
        "default 0: one per channel)",
    }),
    "tail_ro_lanes": (0, {
        "type": int, "metavar": "N",
        "help": "DSPFP32s of the readout, which run its tree in turn (linear_readout LANES; "
        "default 0: the full tree)",
    }),
    "three_input_sums": (False, {
        "action": "store_true",
        "help": "re-pipeline the da4ml cores with one 3-input sum per stage (fewer LUTs and "
        "registers)",
    }),
    "split_shuffle": (None, {
        "type": int, "metavar": "N",
        "help": "write each Monarch core as two cores, one per factor, with N registers on the "
        "shuffle between",
    }),
    "f2_input_reg": (None, {
        "type": int, "metavar": "F",
        "help": "add a second input register with MAX_FANOUT F to each Monarch factor-2 core "
        "(needs --three-input-sums and --split-shuffle; 1 cycle more per Monarch core)",
    }),
    "f1_input_reg": (None, {
        "type": int, "metavar": "F",
        "help": "add a second input register with MAX_FANOUT F to each Monarch factor-1 core "
        "(needs --three-input-sums and --split-shuffle; 1 cycle more per Monarch core)",
    }),
    "core_input_fanout": (None, {
        "type": int, "metavar": "F",
        "help": "MAX_FANOUT F on the input register and the delay registers of each Monarch "
        "factor core (needs --three-input-sums and --split-shuffle; default: 16 on the input "
        "register only; same latency)",
    }),
    "interlayer_pipe": (0, {
        "type": int, "metavar": "K",
        "help": "add K register stages between each conv layer's output and the next stage "
        "(decoder_top INTERLAYER_PIPE; K cycles more per layer)",
    }),
    "ilp_after_crossing": (False, {
        "action": "store_true",
        "help": "put the --interlayer-pipe stages of a layer before an SLR boundary pipe after "
        "that pipe, in the next layer's SLR (decoder_top ILP_AFTER_CROSSING; same latency; not "
        "with --extra-copies)",
    }),
    "dw_lut_blocks": ((), {
        "type": _blocks, "metavar": "B[,B...]",
        "help": "trunk blocks whose depthwise runs in fabric LUTs instead of DSP58s "
        "(depthwise_channel_lut; bit-identical, same latency; default: none)",
    }),
    "dw_lut_channels": (None, {
        "type": int, "metavar": "N",
        "help": "channels per site of each --dw-lut-blocks block that run in fabric LUTs "
        "(channels 0 to N - 1; the others keep DSP58s; default: all)",
    }),
    "straddle_layers": ((), {
        "type": _blocks, "metavar": "K[,K...]",
        "help": "trunk layers that straddle an SLR boundary: each is the first layer of an SLR "
        "(not of its FPGA) and the next layer sits in the same SLR; its input masks, window, "
        "depthwise and skip FIFO move to the SLR before, and the data crosses after the "
        "depthwise (conv_layer STRADDLE; INTERLAYER_PIPE + 3 cycles more per layer; default: "
        "none)",
    }),
    "site_straddle_layers": ((), {
        "type": _blocks, "metavar": "K[,K...]",
        "help": "straddled layers (--straddle-layers) whose site-0 Monarch and post-norm stay in "
        "the SLR before with the front; only the other site's back moves, and the crossing "
        "carries that site's depthwise and skip words and site 0's output (conv_layer "
        "SITE_SPLIT; needs --sites-per-clock 2; same latency as the straddle; default: none)",
    }),
    "sites_per_clock": (1, {
        "type": int, "choices": (1, 2), "metavar": "P",
        "help": "trunk sites per clock (default %(default)s); 2 streams two sites of a row per "
        "cycle",
    }),
    "split": (None, None),
    "slr_split_b": (None, None),
    "extra_copies": (False, {
        "action": "store_true",
        "help": "with --split, extra control copies and one more link-in stage on part b, for a "
        "crowded part b (decoder_top EXTRA_COPIES; 1 cycle more latency)",
    }),
    "slr_order_b": ("up", None),
    "relaxed_resid_layers": ((0, 6), {
        "type": _blocks, "metavar": "K[,K...]",
        "help": "trunk layers whose residual endpoint registers drop DONT_TOUCH, so synthesis may "
        "absorb them into the post-norm DSP58s (conv_layer PRESERVE_RESID_ENDPOINT 0; default: "
        "0,6)",
    }),
}  # fmt: skip


class SurfaceDesign(Design):
    """The surface decoder: a raster stencil trunk of L layers, a head on one logical column, the FP32 tail."""

    generator = "cascade.fpga.gen.surface"
    default_out = generated_dir("surface")
    options = (
        "export",
        "gen_dir",
        "jobs",
        *(k for k, (_, kw) in OPTIONS.items() if kw is None),
        "rerun",
    )

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        for name, (default, kwargs) in OPTIONS.items():
            if kwargs is not None:
                parser.add_argument("--" + name.replace("_", "-"), default=default, **kwargs)

    def rerun(self, manifest: dict) -> None:
        self.args.export = Path(manifest["params"])
        for name, (default, _) in OPTIONS.items():
            value = manifest.get(name, default)
            setattr(self.args, name, tuple(value) if isinstance(value, list) else value)

    def load(self) -> None:
        args, error = self.args, self.parser.error
        if args.tail_lanes and args.fold_gru:
            error("--tail-lanes needs the unfolded GRU (no --fold-gru)")
        if args.tail_ih_fold and not args.tail_lanes:
            error("--tail-ih-fold needs --tail-lanes")
        if args.slr_split_b and args.split is None:
            error("--slr-split-b needs --split")
        if args.extra_copies and args.split is None:
            error("--extra-copies needs --split")
        if args.slr_order_b != "up" and args.split is None:
            error("--slr-order-b needs --split")
        if args.f2_input_reg is not None and (
            not args.three_input_sums or args.split_shuffle is None
        ):
            error("--f2-input-reg needs --three-input-sums and --split-shuffle")
        if args.f1_input_reg is not None and (
            not args.three_input_sums or args.split_shuffle is None
        ):
            error("--f1-input-reg needs --three-input-sums and --split-shuffle")
        if args.core_input_fanout is not None and (
            not args.three_input_sums or args.split_shuffle is None
        ):
            error("--core-input-fanout needs --three-input-sums and --split-shuffle")
        if args.ilp_after_crossing and (args.interlayer_pipe < 1 or args.extra_copies):
            error("--ilp-after-crossing needs --interlayer-pipe and no --extra-copies")
        if args.interlayer_pipe < 0:
            error("--interlayer-pipe takes K >= 0")
        if args.export is None:
            error("--export EXPORT.npz is required, or --rerun of a run that had it")
        self.params = DecoderParameters.load(args.export)

    def layout(self) -> None:
        args, params, error = self.args, self.params, self.parser.error
        if args.split is not None:
            try:
                split_boundaries(params.depth, args.split, args.slr_split, args.slr_split_b)
            except ValueError as exc:
                error(str(exc))
        if any(not 0 <= block < min(params.depth, 31) for block in args.dw_lut_blocks):
            error(f"--dw-lut-blocks takes trunk blocks 0 to {min(params.depth, 31) - 1}")
        if args.straddle_layers:
            try:
                _check_straddle(
                    params.depth, args.straddle_layers, args.slr_split, args.split, args.slr_split_b
                )
            except ValueError as exc:
                error(str(exc))
        if args.site_straddle_layers and (
            not set(args.site_straddle_layers) <= set(args.straddle_layers)
            or args.sites_per_clock != 2
        ):
            error(
                "--site-straddle-layers takes layers of --straddle-layers and needs --sites-per-clock 2"
            )
        if args.dw_lut_channels is not None and (
            not args.dw_lut_blocks or not 1 <= args.dw_lut_channels <= params.channels
        ):
            error("--dw-lut-channels needs --dw-lut-blocks and takes 1 to C")
        # The round minimum of the tail form.
        rounds = args.round_cycles or (params.code_distance + 1) ** 2 // args.sites_per_clock
        if args.tail_lanes:
            need = (
                tail_round_cycles(
                    params.channels,
                    params.gru_hidden,
                    1,
                    args.tail_lanes,
                    fast_loop=args.tail_fast_loop,
                )
                + 1
            )  # gru_cell HH_REG (CTRL_COPIES): one more W_hh cycle
            if args.tail_ih_fold:
                need = max(need, 3 * params.gru_hidden + 2)  # gru_cell IH_FOLD: 3G W_ih issues
        elif args.fold_gru:
            need = tail_folded_round_cycles(params.channels, params.gru_hidden)
        else:
            need = tail_unfolded_round_cycles(params.channels, params.gru_hidden)
        if rounds < need:
            form = (
                f"the tail with K = {args.tail_lanes} lanes"
                if args.tail_lanes
                else "the folded tail (--fold-gru)"
                if args.fold_gru
                else "the unfolded tail"
            )
            error(f"{form} needs rounds of {need} cycles, not {rounds}: pass --round-cycles {need}")
        if args.tail_deq_lanes < 0 or (
            args.tail_deq_lanes and params.channels % args.tail_deq_lanes
        ):
            error(f"--tail-deq-lanes must divide the {params.channels} channels")
        if args.tail_ro_lanes < 0:
            error("--tail-ro-lanes must not be negative")

    def write_data(self, staging: Path) -> None:
        self.params.save(staging / "params.npz")

    def core_specs(self) -> list[cores.CoreSpec]:
        args, params = self.args, self.params
        # The head is step `depth` of the stacked arrays; its cores have their own names.
        steps = [(f"monarch_e{layer}", f"monarch_c{layer}", layer) for layer in range(params.depth)]
        steps.append(("monarch_he", "monarch_hc", params.depth))
        options = {
            "three_input_sums": args.three_input_sums,
            "split_shuffle": args.split_shuffle,
            "f1_input_reg": args.f1_input_reg,
            "f2_input_reg": args.f2_input_reg,
            "input_fanout": args.core_input_fanout,
        }
        c, e = params.channels, params.expanded
        specs = []
        for expand, contract, step in steps:
            specs.append(
                cores.CoreSpec(
                    expand,
                    params.expand_w1[step],
                    params.expand_w2[step],
                    c,
                    e,
                    **options,
                )
            )
            specs.append(cores.CoreSpec(contract, params.contract_w1[step], params.contract_w2[step], e, c, **options))  # fmt: skip
        return specs

    def select_shape(self) -> tuple[int, int, int, int]:
        return self.params.depth, self.params.channels, 2 * self.params.channels, 8

    def package_section(self, latencies: dict[str, int]) -> str:
        return render_package(self.params, latencies, self.args)

    def floorplan_options(self) -> dict:
        return {"design": "surface", "slr_order_b": self.args.slr_order_b}

    def record(self) -> dict:
        """`slr_split`, and every other option that differs from its default."""
        record = {}
        for name, (default, _) in OPTIONS.items():
            value = getattr(self.args, name)
            if name == "slr_split" or value != default:
                record[name] = list(value) if isinstance(value, tuple) else value
        return record


def _check_straddle(
    depth: int,
    layers: tuple[int, ...],
    slr_split: tuple[int, ...] | None,
    split: int | None,
    slr_split_b: tuple[int, ...] | None,
) -> None:
    """Raise ValueError unless each straddled layer opens an SLR of its FPGA.

    Each FPGA (part) holds layers lo to hi - 1 with SLR boundaries b01, b12,
    b23 (a boundary at hi means no layer there). A straddled layer k must be
    one of these boundaries, below hi, and above lo; layer k + 1 must lie
    below hi and below the next boundary.
    """
    if split is None:
        parts = [(0, depth, slr_boundaries(depth, slr_split))]
    else:
        a, b, _ = split_boundaries(depth, split, slr_split, slr_split_b)
        parts = [(0, split, a), (split, depth, b)]
    for k in layers:
        lo, hi, bounds = next((p for p in parts if p[0] <= k < p[1]), (0, 0, ()))
        starts = [x for x in bounds if x < hi]
        if k not in starts or k == lo:
            raise ValueError(
                f"--straddle-layers: layer {k} is not the first layer of an SLR {starts} of its FPGA"
            )
        later = [x for x in starts if x > k]
        if k + 1 >= hi or (later and later[0] == k + 1):
            raise ValueError(f"--straddle-layers: layer {k} needs a next layer in its SLR")


def render_package(params: DecoderParameters, latencies: dict[str, int], o) -> str:
    """The text of decoder_params_pkg.sv for a surface export.

    `latencies` maps each generated core's name to its register latency. `o` holds the build
    options of `OPTIONS` as attributes (the parsed arguments):

    - `slr_split` gives the trunk layers per SLR, for example (5, 4, 4) or (4, 3, 3, 3). The
      default puts the larger half in SLR0 and the rest in SLR1.
    - `round_cycles` sets the clock cycles per round. The default is one cycle per site,
      (d + 1)^2 / P.
    - `fold_gru` folds the GRU gates onto two engines (gru_cell FOLD_GATES). A round must then
      take at least `tail.tail_folded_round_cycles` cycles.
    - `sites_per_clock` P streams P sites of a grid row per cycle through the trunk.
    - `tail_lanes` K > 0 runs the GRU recurrence on K W_hh lanes per issue, with W_ih off the
      recurrence (gru_cell H_LANES). `tail_fast_loop` fuses two elementwise multiply-add pairs
      and finds the table indices in fabric (gru_cell ELEM_FUSE, LUT_FAST). `tail_ih_fold` runs
      the W_ih rows on one engine (gru_cell IH_FOLD).
    - The surface tail has one phase P engine and no W_ih rows or operand registers on it
      (PARAM_TAIL_P_ENGINES 1, PARAM_TAIL_IH_ON_P and PARAM_TAIL_OPND_REG 0).
    - `tail_deq_lanes` and `tail_ro_lanes` set the DSPFP32 lanes of the dequant and the readout
      (int_to_fp32, linear_readout LANES). 0 gives 8 and 4 lanes with `fold_gru`, else one lane
      per channel or product.
    - `split` K runs the decoder on two FPGAs (decoder_top LAYER_LO, LAYER_HI). Part a holds
      layers 0 to K - 1, part b the rest, the head and the tail. `slr_split` then gives part a's
      layers per SLR, and `slr_split_b` part b's (`split.split_boundaries`). Without a split,
      PARAM_SPLIT_LAYER and PARAM_B_SLR*_LAYER are the depth, and PARAM_HEAD_SLR is the head SLR
      of the whole decoder (decoder_top reads them only for part b).
    - `interlayer_pipe` adds register stages after each conv layer's output.
      `ilp_after_crossing` puts the stages of a layer before an SLR boundary pipe after that
      pipe (decoder_top ILP_AFTER_CROSSING).
    - `dw_lut_blocks` lists the trunk blocks whose depthwise runs in fabric LUTs
      (PARAM_DW_LUT_MASK, bit b for block b). `dw_lut_channels` sets PARAM_DW_LUT_CHANNELS, the
      fabric channels per site of those blocks (default: all).
    - `straddle_layers` lists the trunk layers that straddle an SLR boundary
      (PARAM_STRADDLE_MASK). `site_straddle_layers` lists the straddled layers whose site-0 back
      stays in the front SLR (PARAM_SITE_STRADDLE_MASK).
    - `extra_copies` adds control copies and one link-in stage on part b (decoder_top
      EXTRA_COPIES).

    Every package writes every PARAM_* value that surface_pkg reads.
    """
    sites_per_clock, round_cycles, split = o.sites_per_clock, o.round_cycles, o.split
    params.validate()
    grid = params.code_distance + 1
    if sites_per_clock not in (1, 2) or grid % sites_per_clock:
        raise ValueError(f"sites_per_clock {sites_per_clock} must be 1 or 2 and divide {grid}")
    sites = grid**2 // sites_per_clock
    if round_cycles is not None and round_cycles < sites:
        raise ValueError(
            f"round_cycles {round_cycles} is below the {sites} cycles of a round's sites"
        )
    if split is None:
        slr_layers = slr_boundaries(params.depth, o.slr_split)
        whole_head_slr = 3 if slr_layers[2] < params.depth else 2
        split_layers = (params.depth, (params.depth,) * 3, whole_head_slr)
    else:
        a, b, head_slr = split_boundaries(params.depth, split, o.slr_split, o.slr_split_b)
        slr_layers, split_layers = a, (split, b, head_slr)
    # Row i < depth: trunk layer i. Row depth: the head.
    depth = params.depth
    dw_shifts = requant_shifts(params.depthwise_rq).astype(np.uint8)
    expand_adds = requant_adds(params.expand_bias, params.expand_rq).astype(np.int32)
    expand_shifts = requant_shifts(params.expand_rq).astype(np.uint8)
    # The head depthwise weights: [parity][channel][tap], tap = 4 * time + 2 * ky + kx,
    # time 0 = round t+1.
    constants = package.trunk_tables(
        vars(params), depth, dw_shifts, expand_adds, expand_shifts, params.residual_offset
    )
    # One case per kernel.
    kernel_cases = "\n".join(
        f"      {index}: return {DW_TAPS * 8}'h" + kernel[::-1].view(np.uint8).tobytes().hex() + ";"
        for index, kernel in enumerate(params.depthwise_weight.reshape(-1, DW_TAPS))
    )
    monarch_latencies = [
        latencies[f"monarch_e{layer}"] + latencies[f"monarch_c{layer}"] + MONARCH_REQUANT_LAT
        for layer in range(depth)
    ]
    # Only a 4-way split has trunk layers in SLR3; otherwise PARAM_SLR23_LAYER is
    # the end of the trunk layers (no layer in SLR3).
    slr23_line = (
        "  // First trunk layer of SLR3 (the end of the trunk layers: none).\n"
        f"  localparam int PARAM_SLR23_LAYER = {slr_layers[2]};\n"
    )
    if split_layers is not None:
        layer, b_layers, head_slr = split_layers
        slr23_line += (
            "  // Two FPGAs (decoder_top LAYER_LO, LAYER_HI): part a holds\n"
            "  // layers 0 to PARAM_SPLIT_LAYER - 1 and the SLR boundaries above; a\n"
            "  // boundary at PARAM_SPLIT_LAYER means no layer there. Part b holds the rest.\n"
            "  // PARAM_NUM_LAYERS: one FPGA.\n"
            f"  localparam int PARAM_SPLIT_LAYER = {layer};\n"
            "  // First trunk layer of SLR1, SLR2 and SLR3 of part b (PARAM_NUM_LAYERS: none).\n"
            f"  localparam int PARAM_B_SLR01_LAYER = {b_layers[0]};\n"
            f"  localparam int PARAM_B_SLR12_LAYER = {b_layers[1]};\n"
            f"  localparam int PARAM_B_SLR23_LAYER = {b_layers[2]};\n"
            "  // SLR of part b's head and FP32 tail.\n"
            f"  localparam int PARAM_HEAD_SLR = {head_slr};\n"
        )
    # Clock cycles per round: the round's sites, or more (--round-cycles).
    if round_cycles is None:
        round_cycles = (params.code_distance + 1) ** 2 // sites_per_clock
    # One W_ih engine (gru_cell IH_FOLD); dequant and readout lanes
    # (int_to_fp32, linear_readout LANES). The folded tail takes 8 and 4 by default.
    tail_deq_lanes, tail_ro_lanes = o.tail_deq_lanes, o.tail_ro_lanes
    if o.fold_gru:
        tail_deq_lanes = tail_deq_lanes or 8
        tail_ro_lanes = tail_ro_lanes or 4
    lut_channels = params.channels if o.dw_lut_channels is None else o.dw_lut_channels
    round_line = "".join(
        f"  localparam int {name} = {value};\n"
        for name, value in (
            ("PARAM_ROUND_CYCLES", round_cycles),
            ("PARAM_GRU_FOLD", int(o.fold_gru)),
            ("PARAM_SITES_PER_CLK", sites_per_clock),
            # FP32 tail schedule (gru_cell H_LANES and P_ENGINES); 0 and 1 are the defaults.
            ("PARAM_TAIL_H_LANES", o.tail_lanes),
            ("PARAM_TAIL_P_ENGINES", 1),
            ("PARAM_TAIL_FAST_LOOP", int(o.tail_fast_loop)),
            ("PARAM_TAIL_IH_FOLD", int(o.tail_ih_fold)),
            ("PARAM_TAIL_DEQ_LANES", tail_deq_lanes),
            ("PARAM_TAIL_RO_LANES", tail_ro_lanes),
            # W_ih rows on the phase P engines, operand registers before them (gru_cell IH_ON_P, OPND_REG).
            ("PARAM_TAIL_IH_ON_P", 0),
            ("PARAM_TAIL_OPND_REG", 0),
            # Register stages after each conv layer's output (decoder_top INTERLAYER_PIPE).
            ("PARAM_INTERLAYER_PIPE", o.interlayer_pipe),
            # The stages of a layer before an SLR boundary pipe sit after it (decoder_top ILP_AFTER_CROSSING).
            ("PARAM_ILP_AFTER_CROSSING", int(o.ilp_after_crossing)),
            # Control copies and one link-in stage on part b (decoder_top EXTRA_COPIES).
            ("PARAM_EXTRA_COPIES", int(o.extra_copies)),
            # Blocks whose depthwise runs in fabric LUTs (surface_pkg DW_LUT_MASK), and
            # the channels per site of such a block in fabric (default: all).
            ("PARAM_DW_LUT_MASK", sum(1 << block for block in set(o.dw_lut_blocks))),
            ("PARAM_DW_LUT_CHANNELS", lut_channels),
            # Layers that straddle an SLR boundary (surface_pkg STRADDLE_MASK).
            ("PARAM_STRADDLE_MASK", sum(1 << layer for layer in set(o.straddle_layers))),
            # Straddled layers that keep the site-0 back in the front SLR
            # (surface_pkg SITE_STRADDLE_MASK).
            ("PARAM_SITE_STRADDLE_MASK", sum(1 << layer for layer in set(o.site_straddle_layers))),
            # Layers whose residual endpoint registers are relaxed (conv_layer
            # PRESERVE_RESID_ENDPOINT 0).
            ("PARAM_RELAXED_RESID_MASK", sum(1 << layer for layer in set(o.relaxed_resid_layers))),
            # Control lanes of the line buffers: 16 when 16 divides H (each lane's
            # valid and enables then drive 4 channels), else 8 (conv_layer).
            ("LB_VALID_LANES", 16 if params.channels % 16 == 0 else 8),
        )
    )
    latency_cases = package.case_function(
        "monarch_core_lat", "int", "block", monarch_latencies, default="0"
    )
    return f"""{package.header("cascade.fpga.gen.surface")}  localparam int PARAM_NUM_EMBEDDINGS = {NUM_EMBEDDINGS};
  localparam int PARAM_NUM_LAYERS = {depth};
  // First trunk layer of SLR1 and of SLR2 (PARAM_NUM_LAYERS: none in SLR2).
  localparam int PARAM_SLR01_LAYER = {slr_layers[0]};
  localparam int PARAM_SLR12_LAYER = {slr_layers[1]};
{slr23_line}  localparam int PARAM_CHANNELS = {params.channels};
  localparam int PARAM_CODE_DISTANCE = {params.code_distance};
  // Channels and the width of one packed INT8 pixel.
  localparam int H = PARAM_CHANNELS;
  localparam int PIX_W = H * ACT_W;
  localparam int PARAM_GRU_HIDDEN = {params.gru_hidden};
{round_line}  localparam int PARAM_SITE_TYPES = {SITE_TYPES};
  localparam int PARAM_DW_TAPS = {DW_TAPS};

  // Latency of each layer's Monarch stage: the expand and contract cores and
  // the expand requant of MONARCH_REQUANT_LAT cycles. MONARCH_LAT is the
  // largest of them.
  localparam int MONARCH_REQUANT_LAT = {MONARCH_REQUANT_LAT};
  localparam int MONARCH_ACC_W = {ACC_BITS};
  localparam int MONARCH_LAT = {max(monarch_latencies)};
{latency_cases}
  // Head: one step without a residual onto the data qubits of the logical
  // column of the data grid. Data qubit r reads grid rows r and r+1, columns
  // LOGICAL_COLUMN and LOGICAL_COLUMN+1, of rounds t+1 and t. Its kernel
  // set is parity (r + LOGICAL_COLUMN) % 2.
  localparam int LOGICAL_COLUMN = {int(params.logical_column[0])};
  localparam int HEAD_DW_TAPS = {HEAD_DW_TAPS};

  // Expand activation of every step: ReLU for 0; otherwise leaky, where a
  // negative code shifts right by EXPAND_LEAK_SHIFT (floor).
  localparam int EXPAND_LEAK_SHIFT = {params.negative_slope_shift};
  // Latency of the head cores monarch_he (expand) and monarch_hc (contract).
  localparam int HEAD_EXPAND_LAT = {latencies["monarch_he"]};
  localparam int HEAD_CONTRACT_LAT = {latencies["monarch_hc"]};

{constants}
{package.dequant_scale(params.dequant_scale)}
{package.surface_color_luts()}
{package.EMBEDDING_FUNCTION}
  // Tap t of the kernel is bits [8t +: 8].
  function automatic logic [{DW_TAPS * 8 - 1}:0] decoder_dw_kernel(
      input int layer, input int channel, input int site_type);
    if (layer < 0 || layer >= PARAM_NUM_LAYERS ||
        channel < 0 || channel >= PARAM_CHANNELS ||
        site_type < 0 || site_type >= PARAM_SITE_TYPES)
      return '0;
    case ((layer*PARAM_CHANNELS + channel)*PARAM_SITE_TYPES + site_type)
{kernel_cases}
      default: return '0;
    endcase
  endfunction

{package.DW_SHIFT_FUNCTION}
  // Head depthwise kernel of one channel and data-qubit parity: tap
  // 4*time + 2*ky + kx is bits [8*tap +: 8]; time 0 is round t+1.
  function automatic logic [HEAD_DW_TAPS*8-1:0] decoder_head_dw_kernel(
      input int channel, input int parity);
    return HEAD_DEPTHWISE_W[(parity*PARAM_CHANNELS + channel)*HEAD_DW_TAPS*8 +: HEAD_DW_TAPS*8];
  endfunction

{package.shared_tail(params.expanded)}"""


def main(argv: list[str] | None = None, prog: str | None = None) -> None:
    generate(SurfaceDesign(), argv, prog)


if __name__ == "__main__":
    main()
