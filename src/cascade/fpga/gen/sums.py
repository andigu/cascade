"""Re-pipeline an unpipelined da4ml core with one 3-input sum per stage.

da4ml writes a core as 2-input adders that share partial sums between outputs.
This pass keeps that sharing. An adder whose output has one use merges into the
adder that uses it, which then sums three terms; Vivado maps a 3-input sum onto
one LUT6CY row and its carry chain. Every sum gets a register, so each stage
holds one sum. A term from an earlier level passes through delay registers.
"""

from __future__ import annotations

import re
from pathlib import Path

_ADDER = re.compile(
    r"^\s*wire \[(?P<w>\d+):0\] (?P<y>v\d+); shift_adder #\((?P<p>[^)]*)\) op_\d+ "
    r"\((?P<a>v\d+)\[\d+:0\], (?P<b>v\d+)\[\d+:0\], v\d+\[\d+:0\]\);"
)
_NEGATE = re.compile(
    r"^\s*wire \[(?P<w>\d+):0\] (?P<y>v\d+_neg); negative #\((?P<p>[^)]*)\) op_neg_\d+ \((?P<a>v\d+), v\d+_neg\);"
)
_ALIAS = re.compile(r"^\s*wire \[(\d+):0\] (v\d+); assign v\d+\[\d+:0\] = (v\d+)\[\d+:0\];")
_LEAF = re.compile(r"^\s*wire \[(\d+):0\] (v\d+); assign v\d+\[\d+:0\] = model_inp\[(\d+):(\d+)\];")
_OUT = re.compile(r"^\s*assign model_out\[(\d+):(\d+)\] = (v\d+(?:_neg)?)\[(\d+):0\];")


def _terms(params: str, a: str, b: str):
    """Return the output width and the two terms (signal, width, signed, shift, sign) of a shift_adder."""
    bw0, bw1, signed0, signed1, bw_out, shift, subtract = (int(x) for x in params.split(","))
    return bw_out, [
        (a, bw0, signed0, max(0, -shift), 1),
        (b, bw1, signed1, max(0, shift), -1 if subtract else 1),
    ]


def pipeline_sums(core_dir: Path, name: str, delay_fanout: int | None = None) -> int:
    """Rewrite core `name` in `core_dir` (one da4ml stage) in place; return its sum levels.

    With `delay_fanout`, each delay register carries that MAX_FANOUT. A delay
    register has no logic before it, so a copy can sit beside its sums.
    """
    stage_file = core_dir / f"{name}_stage0.v"
    text = stage_file.read_text(encoding="ascii")
    width, leaves, alias, adders, outputs, order = {}, {}, {}, {}, [], []
    for line in text.split("\n"):
        if m := _ADDER.match(line):
            adders[m["y"]] = _terms(m["p"], m["a"], m["b"])
            width[m["y"]] = adders[m["y"]][0]
            order.append(m["y"])
        elif m := _NEGATE.match(line):
            bw_in, bw_out, signed = (int(x) for x in m["p"].split(","))
            adders[m["y"]] = (bw_out, [(m["a"], bw_in, signed, 0, -1)])
            width[m["y"]] = bw_out
            order.append(m["y"])
        elif m := _LEAF.match(line):
            leaves[m[2]] = (int(m[3]), int(m[4]))
            width[m[2]] = int(m[1]) + 1
        elif m := _ALIAS.match(line):
            alias[m[2]] = m[3]
            width[m[2]] = int(m[1]) + 1
        elif m := _OUT.match(line):
            outputs.append((int(m[1]), int(m[2]), m[3], int(m[4]) + 1))
        elif "shift_adder" in line or "negative" in line or "assign" in line:
            raise RuntimeError(f"{name}: unexpected line: {line.strip()}")

    def root(signal):
        while signal in alias:
            signal = alias[signal]
        return signal

    uses = {}
    for y in order:
        bw_out, terms = adders[y]
        adders[y] = (bw_out, [(root(s), *rest) for s, *rest in terms])
        for s, *_ in adders[y][1]:
            uses[s] = uses.get(s, 0) + 1
    outputs = [(hi, lo, root(s), w) for hi, lo, s, w in outputs]
    for _, _, s, _ in outputs:
        uses[s] = uses.get(s, 0) + 1

    # An adder with one use, which has not absorbed an adder itself, merges
    # into its consumer when the sum keeps at most three terms. A negation
    # counts as a sum of one term.
    absorbed = set()
    for y in order:
        bw_out, terms = adders[y]
        for k, (s, _, _, shift, sign) in enumerate(terms):
            if (
                s in adders
                and uses[s] == 1
                and len(adders[s][1]) == 2
                and len(terms) + 1 <= 3
                and s not in absorbed
            ):
                inner = [(t, w, sg, sh + shift, g * sign) for t, w, sg, sh, g in adders[s][1]]
                adders[y] = (bw_out, inner + terms[:k] + terms[k + 1 :])
                absorbed.add(s)
                break
    sums = [y for y in order if y not in absorbed]

    level = {s: 0 for s in leaves}
    for y in sums:
        level[y] = 1 + max(level[s] for s, *_ in adders[y][1])
    levels = max(level[s] for _, _, s, _ in outputs)

    body, delayed = [], {}
    delay_attribute = f"(* max_fanout = {delay_fanout} *) " if delay_fanout is not None else ""

    def at(signal, lv):
        """Return the name of `signal` delayed to level `lv`."""
        if level[signal] == lv:
            return signal
        if (signal, lv) not in delayed:
            earlier = at(signal, lv - 1)
            delay = f"{signal}_d{lv}"
            body.append(
                f"    {delay_attribute}reg [{width[signal] - 1}:0] {delay}; "
                f"always @(posedge clk) {delay} <= {earlier};"
            )
            delayed[(signal, lv)] = delay
        return delayed[(signal, lv)]

    for s, (hi, lo) in leaves.items():
        body.append(f"    wire [{width[s] - 1}:0] {s} = model_inp[{hi}:{lo}];")
    for y in sums:
        bw_out, terms = adders[y]
        # The sum is exact modulo 2^bw_out: da4ml sizes each output for its range.
        wide = max(bw_out, max(w + sh + 1 for _, w, _, sh, _ in terms)) + 2
        parts = []
        for s, w, signed, shift, sign in terms:
            src = at(s, level[y] - 1)
            fill = f"{{{wide - w}{{{src}[{w - 1}]}}}}" if signed else f"{wide - w}'d0"
            value = f"{{{fill}, {src}[{w - 1}:0]}}"
            parts.append(
                ("- " if sign < 0 else "+ ") + (f"({value} << {shift})" if shift else value)
            )
        body.append(f"    wire [{wide - 1}:0] {y}_t = {' '.join(parts).removeprefix('+ ')};")
        body.append(
            f'    (* extract_reset = "no" *) reg [{bw_out - 1}:0] {y}; '
            f"always @(posedge clk) {y} <= {y}_t[{bw_out - 1}:0];"
        )
    for hi, lo, s, w in outputs:
        body.append(f"    assign model_out[{hi}:{lo}] = {at(s, levels)}[{w - 1}:0];")

    ports = re.search(r"module \w+ \((.*?)\);", text, re.DOTALL).group(1).strip()
    stage_file.write_text(
        f"`timescale 1 ns / 1 ps\n\nmodule {name}_stage0 (\n    input clk,\n    {ports}\n);\n"
        + "\n".join(body)
        + "\nendmodule\n",
        encoding="ascii",
    )
    top_file = core_dir / f"{name}.v"
    top = top_file.read_text(encoding="ascii")
    instance = f"{name}_stage0 stage0 (.model_inp"
    if top.count(instance) != 1:
        raise RuntimeError(f"{name}: expected one stage instance")
    top_file.write_text(
        top.replace(instance, f"{name}_stage0 stage0 (.clk(clk), .model_inp"), encoding="ascii"
    )
    return levels
