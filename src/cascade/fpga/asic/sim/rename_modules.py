"""Give every module of a netlist a unique name, so that several netlists can share one simulation.

    python rename_modules.py IN.v OUT.v --top TOP --name NEW

The module TOP becomes NEW. Every other module M defined in the file becomes NEW__M (escaped
names stay escaped). Instantiations of these modules change with them; cell instances do not.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("inp")
ap.add_argument("out")
ap.add_argument("--top", required=True)
ap.add_argument("--name", required=True)
a = ap.parse_args()
text = Path(a.inp).read_text()
defs = re.findall(r"^\s*module\s+(\\\S+|[A-Za-z_][\w$]*)", text, flags=re.MULTILINE)
if a.top not in defs:
    raise SystemExit(f"{a.inp}: no module {a.top}")
new = {}
for d in defs:
    if d == a.top:
        new[d] = a.name
    elif d.startswith("\\"):
        new[d] = "\\" + a.name + "__" + d[1:]
    else:
        new[d] = f"{a.name}__{d}"
# a module name appears at the start of a module statement or of an instantiation
pat = re.compile(r"(^\s*(?:module\s+)?)(\\\S+|[A-Za-z_][\w$]*)(?=[\s(])", flags=re.MULTILINE)
text = pat.sub(lambda m: m.group(1) + new.get(m.group(2), m.group(2)), text)
Path(a.out).write_text(text)
print(f"{a.inp}: {len(defs)} modules renamed under {a.name}")
