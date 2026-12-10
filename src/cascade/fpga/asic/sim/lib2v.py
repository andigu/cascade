"""Write zero-delay Verilog models of Liberty cells, for a gate-level simulation on Verilator.

    python lib2v.py --out cells.v lib1.lib[.gz] lib2.lib ...

Each cell becomes one module. An output with a `function` becomes an assign. A cell with an `ff`
group becomes an edge-triggered register on `clocked_on`; a `latch` group becomes a level latch on
`enable` (the clock-gating cells). Async `clear` and `preset` of an ff are modelled. A cell with no
signal pins (filler, tap, decap) becomes an empty module. Without --only the script skips the
cells it cannot model (clock gates, bus pins) and names them. Pins of a `pg_pin` group are left
out, as OpenROAD's write_verilog leaves them out. The script fails on an output it cannot model.
"""

from __future__ import annotations

import argparse
import gzip
import re
import sys
from pathlib import Path


def read(path: str) -> str:
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as f:
        text = f.read()
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    return text.replace("\\\n", " ")


def groups(text: str, kind: str):
    """Yield (name, body) of every top-level `kind (name) { ... }` group in text."""
    for m in re.finditer(rf"\b{kind}\s*\(\s*\"?([^)\"]*)\"?\s*\)\s*\{{", text):
        depth, i = 1, m.end()
        while depth:
            c = text[i]
            depth += (c == "{") - (c == "}")
            i += 1
        yield m.group(1).strip(), text[m.end() : i - 1], m.start(), i


def attr(body: str, name: str) -> str | None:
    m = re.search(rf"\b{name}\s*:\s*\"([^\"]*)\"\s*;", body) or re.search(
        rf"\b{name}\s*:\s*([^;\s]+)\s*;", body
    )
    return m.group(1).strip() if m else None


def top_level(body: str) -> str:
    """The body with every nested group removed."""
    out, depth = [], 0
    for c in body:
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
        elif depth == 0:
            out.append(c)
    return "".join(out)


TOKEN = re.compile(r"\s*([A-Za-z_][A-Za-z0-9_\[\]]*|[01]|[!'*+&|^()])")


def expr(f: str) -> str:
    """Liberty Boolean function to a Verilog expression."""
    toks, pos = [], 0
    f = f.strip()
    while pos < len(f):
        m = TOKEN.match(f, pos)
        if not m:
            raise ValueError(f"cannot parse function {f!r}")
        toks.append(m.group(1))
        pos = m.end()
        while pos < len(f) and f[pos] == " ":
            pos += 1
    out: list[str] = []
    prev_operand = False
    for t in toks:
        if t == "'":
            # postfix NOT on the previous operand or parenthesised group
            if out and out[-1] == ")":
                depth, j = 0, len(out) - 1
                while True:
                    depth += (out[j] == ")") - (out[j] == "(")
                    if depth == 0:
                        break
                    j -= 1
                out.insert(j, "~")
            else:
                out.insert(len(out) - 1, "~")
            continue
        operand = t not in ("!", "*", "+", "&", "|", "^", "(", ")")
        if (operand or t in ("(", "!")) and prev_operand:
            out.append("&")  # implicit AND
        out.append({"!": "~", "*": "&", "+": "|", "0": "1'b0", "1": "1'b1"}.get(t, t))
        prev_operand = operand or t == ")"
    return " ".join(out)


def bank_model(name: str, body: str) -> str:
    """A multi-bit flop: ff_bank (Q, QN, n) with bundles of pins D0.. and Q0.."""
    ((vars_, fbody, *_),) = list(groups(body, "ff_bank"))
    q, _qn, n = [v.strip() for v in vars_.split(",")]
    n = int(n)
    tl = top_level(fbody)
    if attr(tl, "clear") or attr(tl, "preset"):
        raise ValueError(f"{name}: ff_bank with clear/preset")
    clk, nxt = expr(attr(tl, "clocked_on")), attr(tl, "next_state")
    ins, outs = [], []
    for bname, bbody, *_ in groups(body, "bundle"):
        bits = [p for p, *_ in groups(bbody, "pin")]
        d = attr(top_level(bbody), "direction")
        (outs if d == "output" else ins).append((bname, bits, attr(top_level(bbody), "function")))
    ports = (
        ["input CLK"]
        + [f"input {b}" for _, bits, _ in ins for b in bits]
        + [f"output {b}" for _, bits, _ in outs for b in bits]
    )
    lines = [f"module {name} ({', '.join(ports)});", f"  reg [{n - 1}:0] {q} = '0;"]
    for i in range(n):
        e = nxt
        for bname, bits, _ in ins:
            e = re.sub(rf"\b{bname}\b", bits[i], e)
        lines.append(f"  always @(posedge {clk}) {q}[{i}] <= {expr(e)};")
    for bname, bits, f in outs:
        for i, b in enumerate(bits):
            if f not in (q, "!" + q):
                raise ValueError(f"{name}: bundle function {f!r}")
            neg = "~" if f.startswith("!") else ""
            lines.append(f"  assign {b} = {neg}{q}[{i}];")
    lines.append("endmodule")
    return "\n".join(lines)


def cell_model(name: str, body: str) -> str:
    if next(groups(body, "ff_bank"), None) is not None:
        return bank_model(name, body)
    pg = {n for n, *_ in groups(body, "pg_pin")}
    pins = []
    for pname, pbody, *_ in groups(body, "pin"):
        if pname in pg:
            continue
        pins.append(
            (pname, attr(top_level(pbody), "direction"), attr(top_level(pbody), "function"))
        )
    if next(groups(body, "bus"), None) is not None:
        raise ValueError(f"{name}: bus pins are not supported")
    ports = ", ".join(
        ("input " if d == "input" else "output ") + p
        for p, d, _ in pins
        if d in ("input", "output")
    )
    lines = [f"module {name} ({ports});"]
    for (vars_, sbody, *_), kind in [(g, "ff") for g in groups(body, "ff")] + [
        (g, "latch") for g in groups(body, "latch")
    ]:
        q, qn = [v.strip() for v in vars_.split(",")]
        tl = top_level(sbody)
        lines.append(f"  reg {q} = 1'b0;")
        lines.append(f"  wire {qn} = ~{q};")
        clear, preset = attr(tl, "clear"), attr(tl, "preset")
        if kind == "ff":
            clk, nxt = expr(attr(tl, "clocked_on")), expr(attr(tl, "next_state"))
            lines.append(f"  wire _clk = {clk};")
            if clear or preset:
                zero = "1'b0"
                lines.append(f"  wire _clr = {expr(clear) if clear else zero};")
                lines.append(f"  wire _pre = {expr(preset) if preset else zero};")
                lines.append("  always @(posedge _clk or posedge _clr or posedge _pre)")
                lines.append(
                    f"    if (_clr) {q} <= 1'b0; else if (_pre) {q} <= 1'b1; else {q} <= {nxt};"
                )
            else:
                lines.append(f"  always @(posedge _clk) {q} <= {nxt};")
        else:
            en, d = expr(attr(tl, "enable")), expr(attr(tl, "data_in"))
            if clear or preset:
                raise ValueError(f"{name}: latch with clear/preset")
            lines.append(f"  always @* if ({en}) {q} = {d};")
    for p, d, f in pins:
        if d == "output":
            if f is None:
                raise ValueError(f"{name}: output {p} has no function")
            lines.append(f"  assign {p} = {expr(f)};")
    lines.append("endmodule")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", help="file with one cell name per line: model only these")
    ap.add_argument("libs", nargs="+")
    a = ap.parse_args()
    only = set(Path(a.only).read_text().split()) if a.only else None
    seen, models = set(), []
    for lib in a.libs:
        for name, body, *_ in groups(read(lib), "cell"):
            if name in seen or (only is not None and name not in only):
                continue
            seen.add(name)
            try:
                models.append(cell_model(name, body))
            except ValueError as e:
                if only is not None:
                    raise
                print(f"skipped: {e}", file=sys.stderr)
    with open(a.out, "w") as f:
        f.write("// Generated by lib2v.py from: " + " ".join(a.libs) + "\n")
        f.write("/* verilator lint_off UNUSEDSIGNAL */\n")
        f.write("\n\n".join(models) + "\n")
    if only is not None and only - seen:
        sys.exit(f"cells not found in the libraries: {sorted(only - seen)}")
    print(f"{len(models)} cell models -> {a.out}")


if __name__ == "__main__":
    main()
