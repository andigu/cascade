"""The sinter task of a memory experiment.

Every row of the neural decoder and of the baselines carries the metadata of `task`: the code,
rounds, noise, p, schedule and the number of observables. A shot fails when any observable is
wrong. A rows file OUT/rank_<rank>.csv holds the sinter rows of one process.
"""

import csv
from pathlib import Path

import sinter

from cascade.families import family_of
from cascade.simulate.circuits import memory
from cascade.simulate.codes import Code


def metadata(
    code: Code, rounds: int, noise: str, p: float, schedule: str | None, observables: int
) -> dict:
    """The metadata of every row of a memory experiment."""
    return {"code": code.name, "rounds": rounds, "noise": noise, "p": p, "schedule": schedule,
            "observables": observables}  # fmt: skip


def task(
    code: Code, rounds: int, noise: str, p: float, schedule: str | None, decoder: str
) -> sinter.Task:
    """Return the sinter task of a memory experiment, with its DEM and metadata.

    The errors of a family with `Family.decompose` (surface) split into graph-like parts, as
    matching needs. BB and color errors stay whole: stim cannot decompose all of them, and
    matching does not decode them.
    """
    mc = memory(code, rounds, noise, p, schedule=schedule)
    meta = metadata(code, rounds, noise, p, schedule, len(mc.observables))
    dem = mc.dem(decompose=family_of(code).decompose)
    return sinter.Task(circuit=mc.circuit, detector_error_model=dem, json_metadata=meta,
                       decoder=decoder)  # fmt: skip


def rows_file(out: Path, rank: int) -> Path:
    """Return OUT/rank_<rank>.csv, created with the sinter header if it is new."""
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"rank_{rank}.csv"
    if not path.exists():
        path.write_text(sinter.CSV_HEADER + "\n")
    return path


def saved_rows(path: Path, strong_id: str) -> list[dict]:
    """The rows of one point in a rows file, unmerged: shots, errors and seconds of each."""
    with path.open() as f:
        reader = csv.DictReader(f, skipinitialspace=True)
        reader.fieldnames = [k.strip() for k in reader.fieldnames or []]
        return [
            {"shots": int(r["shots"]), "errors": int(r["errors"]), "seconds": float(r["seconds"])}
            for r in reader
            if r["strong_id"].strip() == strong_id
        ]
