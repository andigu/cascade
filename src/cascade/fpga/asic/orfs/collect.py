"""Collect the ORFS metrics of finished runs into one CSV row per run.

    python collect.py RUN_DIR [RUN_DIR ...] > runs.csv

A run counts as met when detailed route finished with no DRC errors and the final setup and hold
worst slacks are at least 0. The areas come from the final report (6_report.json); the die and
core areas come from the floorplan (2_1_floorplan.json).
"""

from __future__ import annotations

import glob
import json
import os
import sys

KEYS = [
    ("period_ps", None),
    ("setup_ws_ps", "finish__timing__setup__ws"),
    ("hold_ws_ps", "finish__timing__hold__ws"),
    ("fmax_hz", "finish__timing__fmax"),
    ("drc_errors", "detailedroute__route__drc_errors"),
    ("instances", "finish__design__instance__count"),
    ("stdcell_area_um2", "finish__design__instance__area__stdcell"),
    ("macro_area_um2", "finish__design__instance__area__macros"),
    ("instance_area_um2", "finish__design__instance__area"),
    ("core_area_um2", "floorplan__design__core__area"),
    ("die_area_um2", "floorplan__design__die__area"),
    ("utilization", "finish__design__instance__utilization"),
    ("power_default_W", "finish__power__total"),
    ("wirelength_um", "detailedroute__route__wirelength"),
]


def metrics(run: str) -> dict:
    out: dict = {}
    for f in sorted(glob.glob(os.path.join(run, "logs", "asap7", "*", "base", "*.json"))):
        try:
            with open(f) as fh:
                out.update(json.load(fh))
        except (OSError, json.JSONDecodeError):
            pass
    return out


def main() -> None:
    cols = ["run"] + [k for k, _ in KEYS] + ["met"]
    print(",".join(cols))
    for run in sys.argv[1:]:
        m = metrics(run)
        name = os.path.basename(run.rstrip("/"))
        period = ""
        sdc = glob.glob(os.path.join(run, "results", "asap7", "*", "base", "6_final.sdc"))
        if sdc:
            with open(sdc[0]) as fh:
                for line in fh:
                    if "create_clock" in line and "-period" in line:
                        period = line.split("-period")[1].split()[0]
        row = [name]
        for k, key in KEYS:
            row.append(period if key is None else str(m.get(key, "")))
        done = "finish__timing__setup__ws" in m and "detailedroute__route__drc_errors" in m
        met = (
            done
            and float(m["finish__timing__setup__ws"]) >= 0
            and float(m.get("finish__timing__hold__ws", 0)) >= 0
            and int(m["detailedroute__route__drc_errors"]) == 0
        )
        row.append("yes" if met else ("no" if done else "unfinished"))
        print(",".join(row))


if __name__ == "__main__":
    main()
