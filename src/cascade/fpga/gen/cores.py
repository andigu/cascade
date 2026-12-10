"""Compile the constant Monarch layers into pipelined Verilog cores with da4ml.

Each layer has two cores, one per Monarch factor pair:

- expand: C INT8 lanes in, E = 2C accumulators out.
- contract: E INT8 lanes in, C accumulators out.

A core can instead take narrower signed lanes (`lane_bits`): the color trunk at
II > 1 feeds digits of each INT8 lane on consecutive cycles (cascade/fpga/gen/color.py).

The accumulators leave the core as signed ACC_BITS-bit lanes. The RTL adds
the bias and rounding constant, shifts, and clamps (rtl/common/monarch.sv).
The cores are bit-exact: the weights are integers.
"""

from __future__ import annotations

import json
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from cascade.extras import require

from .params import ACC_BITS, monarch_apply

# The register spacing of the cores in ns.
LATENCY_CUTOFF = 0.8
# MAX_FANOUT on the pipeline registers. Vivado then replicates a register
# whose Q net drives more loads.
STAGE_MAX_FANOUT = 16

# extract_reset = "no" on the pipeline registers keeps datapath zeroing in the D
# logic, off dynamic reset nets.
_PIPELINE_REGISTER = re.compile(
    r"^(?P<indent>\s*)(?P<declaration>reg\s+(?:\[[^]]+\]\s+)?stage\d+_inp;)$",
    re.MULTILINE,
)


def _signed_input(width, lane_bits):
    require("da4ml", "fpga")
    from da4ml.trace import FixedVariableArrayInput
    from da4ml.trace.ops import quantize

    inp = FixedVariableArrayInput((width,))
    return inp, quantize(inp, 1, lane_bits - 1, 0)


def monarch_trace(w1, w2, lane_bits=8):
    """The da4ml trace of a Monarch factor pair (`monarch_apply`) on a signed input."""
    require("da4ml", "fpga")
    from da4ml.trace import comb_trace
    from da4ml.trace.ops import einsum

    inp, x = _signed_input(w1.shape[0] * w1.shape[2], lane_bits)
    y = monarch_apply(w1.astype(np.float64), w2.astype(np.float64), x, einsum)
    return comb_trace(inp, y)


def _restore_output_width(name: str, text: str, comb) -> str:
    """Give the core one signed ACC_BITS-bit lane per output.

    da4ml packs each output in as few bits as its range needs: a lane that is
    never negative loses its sign bit, a lane that is always even loses its
    low bit. The packed format of lane j is out_kifs[:, j] = (signed, integer
    bits, fractional bits), for the output value (da4ml negates a lane in its
    own RTL when out_negs says so). The core gets assigns that widen each
    lane back to ACC_BITS, so the RTL instantiates it without a wrapper level. The
    placement constraints and checks name that level.
    """
    kifs = np.asarray(comb.out_kifs).T
    widths = kifs.sum(axis=1)
    port = re.search(r"output reg \[(\d+):0\] model_out", text)
    if port is None or int(port.group(1)) + 1 != widths.sum():
        raise RuntimeError(f"{name}: model_out does not have the packed width {widths.sum()}")
    assigns, offset = [], 0
    for lane, (signed, integer, fraction) in enumerate(kifs):
        # An unsigned lane needs a zero sign bit.
        if signed + integer + (not signed) > ACC_BITS or fraction > 0:
            raise RuntimeError(
                f"{name}: output {lane} does not fit {ACC_BITS} signed integer bits: {kifs[lane]}"
            )
        width = signed + integer + fraction
        target = f"model_out[{ACC_BITS * lane + ACC_BITS - 1}:{ACC_BITS * lane}]"
        if width <= 0:
            assigns.append(f"    assign {target} = {ACC_BITS}'d0;")
            continue
        bits = f"packed_out[{offset + width - 1}:{offset}]"
        if fraction < 0:
            bits = f"{{{bits}, {-fraction}'d0}}"
        magnitude = signed + integer
        fill = (
            f"{{{ACC_BITS - magnitude}{{packed_out[{offset + width - 1}]}}}}"
            if signed
            else f"{ACC_BITS - magnitude}'d0"
        )
        value = f"{{{fill}, {bits}}}" if magnitude < ACC_BITS else bits
        assigns.append(f"    assign {target} = {value};")
        offset += width
    text = text.replace(port.group(0), f"output [{ACC_BITS * len(kifs) - 1}:0] model_out", 1)
    registered, count = re.subn(r"\bmodel_out <=", "packed_out <=", text)
    if count != 1:
        raise RuntimeError(f"{name}: expected one model_out register, found {count}")
    head, tail = registered.rsplit("endmodule", 1)
    return (
        head.replace(");", f");\n    reg [{widths.sum() - 1}:0] packed_out;", 1)
        + "\n".join(assigns)
        + "\nendmodule"
        + tail
    )


def _restore_input_width(name: str, text: str, comb, lane_bits: int = 8) -> str:
    """Give the core one full lane of `lane_bits` bits per input.

    da4ml drops input bits that no output depends on, for example a lane whose
    weights are all zero. The packed format of lane j is inp_kifs[:, j]. The
    core gets a full-width port and selects the bits it uses.
    """
    kifs = np.asarray(comb.inp_kifs).T
    widths = kifs.sum(axis=1)
    port = re.search(r"input \[(\d+):0\] model_inp", text)
    if port is None or int(port.group(1)) + 1 != widths.sum():
        raise RuntimeError(f"{name}: model_inp does not have the packed width {widths.sum()}")
    if np.all(kifs == (1, lane_bits - 1, 0)):
        return text
    parts = []
    for lane, (signed, integer, fraction) in enumerate(kifs):
        if signed + integer > lane_bits or fraction > 0:
            raise RuntimeError(f"{name}: input {lane} is not a {lane_bits}-bit value: {kifs[lane]}")
        if signed + integer + fraction > 0:
            base = lane_bits * lane
            parts.append(f"model_inp[{base + signed + integer - 1}:{base - fraction}]")
    head, body = text.split(port.group(0), 1)
    body = re.sub(r"(?<!\.)\bmodel_inp\b", "packed_inp", body)  # not port names
    body = body.replace(
        ");",
        f");\n    wire [{widths.sum() - 1}:0] packed_inp = {{{', '.join(reversed(parts))}}};",
        1,
    )
    return head + f"input [{lane_bits * len(kifs) - 1}:0] model_inp" + body


def write_core(
    name: str,
    comb,
    inputs: int,
    outputs: int,
    out_dir: Path,
    static_dir: Path,
    lane_bits: int = 8,
    three_input_sums: bool = False,
    input_reg_fanout: int | None = None,
    input_fanout: int | None = None,
) -> int:
    """Write core `name` into `out_dir/name/` and return its register latency.

    `inputs` counts input lanes of `lane_bits` bits and `outputs` counts ACC_BITS-bit lanes. The
    da4ml helper modules go into `static_dir`; they are the same for every
    core. With `three_input_sums`, da4ml writes the core in one stage, and
    sums.pipeline_sums re-pipelines it with one 3-input sum per stage. With
    `input_reg_fanout` (needs `three_input_sums`), a second input register with
    that MAX_FANOUT feeds the sums. With `input_fanout` (needs
    `three_input_sums`), the input register and the delay registers carry that
    MAX_FANOUT instead of STAGE_MAX_FANOUT and none.
    """
    require("da4ml", "fpga")
    from da4ml.codegen.rtl import VerilogModel

    from .sums import pipeline_sums

    with tempfile.TemporaryDirectory() as scratch:
        project = Path(scratch) / name
        cutoff = 1e6 if three_input_sums else LATENCY_CUTOFF
        VerilogModel(comb, name, str(project), latency_cutoff=cutoff).write()
        src = project / "src"
        top = src / f"{name}.v"
        text = top.read_text(encoding="ascii")
        text = _restore_input_width(name, text, comb, lane_bits)
        if not re.search(rf"input \[{lane_bits * inputs - 1}:0\] model_inp", text):
            raise RuntimeError(f"{name}: expected a {lane_bits * inputs}-bit input")
        text = _restore_output_width(name, text, comb)
        if not re.search(rf"output \[{ACC_BITS * outputs - 1}:0\] model_out", text):
            raise RuntimeError(f"{name}: expected a {ACC_BITS * outputs}-bit output")
        fanout = f", max_fanout = {STAGE_MAX_FANOUT if input_fanout is None else input_fanout}"
        text, registers = _PIPELINE_REGISTER.subn(
            rf'\g<indent>(* extract_reset = "no"{fanout} *) \g<declaration>', text
        )
        stages = int(json.loads((project / "metadata.json").read_text())["latency"])
        if registers != stages:
            raise RuntimeError(f"{name}: {stages} stages but {registers} pipeline registers")

        core_dir = out_dir / name
        core_dir.mkdir(parents=True)
        (core_dir / top.name).write_text(text, encoding="ascii")
        for stage in src.glob(f"{name}_stage*.v"):
            shutil.copy(stage, core_dir)
        static_dir.mkdir(parents=True, exist_ok=True)
        for helper in (src / "static").glob("*.v"):
            shutil.copy(helper, static_dir)
    if three_input_sums:
        levels = pipeline_sums(core_dir, name, input_fanout)
        if input_reg_fanout is not None:
            _add_input_register(core_dir / f"{name}.v", name, input_reg_fanout)
            levels += 1
        # The input register, one register per sum level, and the model_out register.
        return 1 + levels + 1
    if input_reg_fanout is not None:
        raise ValueError(f"{name}: a second input register needs three_input_sums")
    if input_fanout is not None:
        raise ValueError(f"{name}: an input fanout needs three_input_sums")
    # The model_out register adds one cycle to the pipeline stages.
    return stages + 1


def _add_input_register(top_file: Path, name: str, fanout: int) -> None:
    """Insert register stage0_inp_q between stage0_inp and the stage0 sums of core `name`."""
    top = top_file.read_text(encoding="ascii")
    declaration = re.search(r"^\s*\(\*[^*]*\*\) reg \[(\d+):0\] stage0_inp;$", top, re.MULTILINE)
    instance = f"{name}_stage0 stage0 (.clk(clk), .model_inp(stage0_inp)"
    if declaration is None or top.count(instance) != 1:
        raise RuntimeError(f"{name}: expected one stage0_inp register and one stage0 instance")
    msb = declaration[1]
    register = (
        f'    (* extract_reset = "no", shreg_extract = "no", max_fanout = {fanout} *) reg [{msb}:0] stage0_inp_q;\n'
        f"    always @(posedge clk) stage0_inp_q <= stage0_inp;\n"
    )
    # Keep the pair out of a shift register: an SRL would merge both registers into one cell.
    top = top.replace(
        declaration[0],
        declaration[0].replace(
            '(* extract_reset = "no"', '(* extract_reset = "no", shreg_extract = "no"'
        )
        + "\n"
        + register.rstrip("\n"),
        1,
    )
    top = top.replace(instance, f"{name}_stage0 stage0 (.clk(clk), .model_inp(stage0_inp_q)")
    top_file.write_text(top, encoding="ascii")


def write_split_core(
    name: str,
    w1,
    w2,
    out_dir: Path,
    static_dir: Path,
    lane_bits: int = 8,
    three_input_sums: bool = False,
    shuffle_registers: int = 1,
    f1_input_reg: int | None = None,
    f2_input_reg: int | None = None,
    input_fanout: int | None = None,
) -> int:
    """Write core `name` as two cores, one per Monarch factor, and return its latency.

    Core `name`_f1 applies w1 and core `name`_f2 applies w2. The wrapper `name`
    wires the shuffle between them through `shuffle_registers` registers, so
    every wire across the shuffle starts and ends at a register. The output
    register of _f1 and the input register of _f2 bound the shuffle on their own;
    each extra register splits the wire once more. da4ml shares no partial
    sums across the shuffle, beyond the lanes of one block.
    """
    require("da4ml", "fpga")
    from da4ml.trace import FixedVariableArrayInput, comb_trace
    from da4ml.trace.ops import einsum, quantize

    blocks, rows, width = w1.shape
    inp, x = _signed_input(blocks * width, lane_bits)
    y = einsum("bij,bj->bi", w1.astype(np.float64), x.reshape(blocks, width)).flatten()
    comb1 = comb_trace(inp, y)
    # Shuffle: lane o*blocks + b of the w2 input is output b*rows + o of w1.
    order = np.arange(blocks * rows).reshape(blocks, rows).T.flatten()
    kifs = np.asarray(comb1.out_kifs)[:, order]
    inp2 = FixedVariableArrayInput((blocks * rows,))
    z = quantize(inp2, kifs[0], kifs[1], kifs[2])
    out = einsum("bij,bj->bi", w2.astype(np.float64), z.reshape(w2.shape[0], w2.shape[2])).flatten()
    comb2 = comb_trace(inp2, out)

    latency1 = write_core(
        f"{name}_f1",
        comb1,
        blocks * width,
        blocks * rows,
        out_dir,
        static_dir,
        lane_bits,
        three_input_sums,
        f1_input_reg,
        input_fanout,
    )
    latency2 = write_core(
        f"{name}_f2",
        comb2,
        blocks * rows,
        len(out),
        out_dir,
        static_dir,
        ACC_BITS,
        three_input_sums,
        f2_input_reg,
        input_fanout,
    )

    mid = blocks * rows * ACC_BITS
    lanes = [f"y1[{ACC_BITS * src + ACC_BITS - 1}:{ACC_BITS * src}]" for src in reversed(order)]
    lines = [
        "`timescale 1 ns / 1 ps",
        "",
        f"module {name} (",
        "    input clk,",
        f"    input [{blocks * width * lane_bits - 1}:0] model_inp,",
        f"    output [{len(out) * ACC_BITS - 1}:0] model_out",
        ");",
        f"    wire [{mid - 1}:0] y1;",
        f"    {name}_f1 u_f1 (.clk(clk), .model_inp(model_inp), .model_out(y1));",
        f"    wire [{mid - 1}:0] z = {{{', '.join(lanes)}}};",
    ]
    previous = "z"
    for k in range(shuffle_registers):
        lines.append(
            f'    (* extract_reset = "no", shreg_extract = "no" *) reg [{mid - 1}:0] z_q{k};'
        )
        lines.append(f"    always @(posedge clk) z_q{k} <= {previous};")
        previous = f"z_q{k}"
    lines.append(f"    {name}_f2 u_f2 (.clk(clk), .model_inp({previous}), .model_out(model_out));")
    lines.append("endmodule")
    core_dir = out_dir / name
    core_dir.mkdir(parents=True)
    (core_dir / f"{name}.v").write_text("\n".join(lines) + "\n", encoding="ascii")
    return latency1 + shuffle_registers + latency2


@dataclass(frozen=True)
class CoreSpec:
    """One Monarch core: the factor pair of an expand or a contract, and how to write it.

    `inputs` counts input lanes of `lane_bits` bits and `outputs` counts
    ACC_BITS-bit lanes. With `split_shuffle` N the core is two cores, one per
    factor, with N shuffle registers (`write_split_core`).
    """

    name: str
    w1: np.ndarray
    w2: np.ndarray
    inputs: int
    outputs: int
    lane_bits: int = 8
    three_input_sums: bool = False
    split_shuffle: int | None = None
    f1_input_reg: int | None = None
    f2_input_reg: int | None = None
    input_fanout: int | None = None


def _compile(job: tuple[CoreSpec, Path]) -> tuple[str, int]:
    """Write one core (a process pool worker) and return its name and latency."""
    spec, core_dir = job
    if spec.split_shuffle is not None:
        latency = write_split_core(
            spec.name, spec.w1, spec.w2, core_dir, core_dir / "static", spec.lane_bits,
            spec.three_input_sums, spec.split_shuffle, spec.f1_input_reg, spec.f2_input_reg,
            spec.input_fanout,
        )  # fmt: skip
    else:
        trace = monarch_trace(spec.w1, spec.w2, spec.lane_bits)
        latency = write_core(
            spec.name, trace, spec.inputs, spec.outputs, core_dir, core_dir / "static",
            spec.lane_bits, spec.three_input_sums,
        )  # fmt: skip
    print(f"{spec.name}: latency {latency}", flush=True)
    return spec.name, latency


def compile_cores(specs: list[CoreSpec], core_dir: Path, jobs: int = 1) -> dict[str, int]:
    """Write every core into `core_dir`, `jobs` at a time; return the latency of each, in spec order."""
    work = [(spec, core_dir) for spec in specs]
    if jobs > 1:
        from multiprocessing import Pool

        with Pool(jobs) as pool:
            return dict(pool.map(_compile, work))
    return dict(_compile(job) for job in work)
