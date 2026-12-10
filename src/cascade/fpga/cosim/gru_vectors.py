"""Write the reference vectors of the `tb_gru_cell` unit testbench.

    python -m cascade.fpga.cosim.gru_vectors GEN_DIR [--rounds N] [--seed S]

GEN_DIR is a generated surface directory. The command writes GEN_DIR/gru_vectors/x.mem and
h.mem: the GRU input x0 and state h of the NumPy integer reference tail on seeded random pool
sums, one hex row per round.
"""

import argparse
from pathlib import Path

import numpy as np


def write_gru_vectors(generated: Path, rounds: int = 6, seed: int = 1) -> None:
    """Write x.mem and h.mem of the reference tail of `generated` to `generated`/gru_vectors."""
    from cascade.model.quant.reference import np_tail

    with np.load(generated / "params.npz") as archive:
        params = {k: archive[k] for k in archive.files}
    width = params["pre_gru_weight"].shape[1]
    sums = np.random.default_rng(seed).integers(-200, 200, size=(1, rounds, width))
    trace = {}
    np_tail(params, sums, trace)
    out = generated / "gru_vectors"
    out.mkdir(exist_ok=True)
    for name, key in (("x", "x0"), ("h", "h")):
        words = np.ascontiguousarray(trace[key][0], dtype=np.float32).view(np.uint32)
        lines = ("".join(f"{int(w):08x}" for w in reversed(row)) for row in words)
        (out / f"{name}.mem").write_text("".join(line + "\n" for line in lines))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m cascade.fpga.cosim.gru_vectors",
                                     description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    parser.add_argument("gen_dir", type=Path, help="the generated surface directory")
    parser.add_argument("--rounds", type=int, default=6, help="rounds (%(default)s)")
    parser.add_argument("--seed", type=int, default=1, help="seed of the pool sums (%(default)s)")
    args = parser.parse_args(argv)
    write_gru_vectors(args.gen_dir, args.rounds, args.seed)


if __name__ == "__main__":
    main()
