"""Finalize and export rapids checkpoints: BatchNorm recalibration and the integer constants.

`finalize` takes the EMA weights of a checkpoint, or of a run directory's
`checkpoints/last.ckpt`, and writes the finalized checkpoint to OUT.ckpt, by default
<run>/final.ckpt. It recalibrates the BatchNorm running statistics at one error rate, by
default the training target `noise.p`. Each pass runs the model in training mode over fresh
shots, and each running statistic becomes the mean of the batch statistics (the unbiased
variance). The quantized depthwise weights fold the running gain, so the statistics move between
passes; the last pass sets them. The command then saves the checkpoint, and with --export also writes the
integer constants (by default to <run>/export.npz).

`integer` writes the integer constants of a checkpoint (`IntegerConstants.to_arrays`,
docs/integer_spec.md) and the decoder's config to an .npz file, by default <run>/export.npz, and
prints its sha256. The constants come from the CPU, so one checkpoint gives the same constants on
every host. `random` writes the export of a seeded random calibrated decoder
(`cascade.builders.random_export`).

    python -m cascade.export finalize CKPT [OUT.ckpt] [--export [OUT.npz]] [--p P]
    python -m cascade.export integer CKPT [OUT.npz]
    python -m cascade.export random surface|color|bb OUT.npz [--d D] [--seed S]
"""

import argparse
import hashlib
import json
from collections.abc import Iterable
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from cascade.cli import add_ckpt, add_device, device_of
from cascade.fpga import DESIGNS

SHOTS, BATCH, PASSES, SEED = 200_000, 64, 2, 1
PROGRESS_EVERY = 500  # batches between two progress lines of a pass
# Calibration statistics that recalibration may change; everything else must stay equal.
STATS = ("running_mean", "running_var", "num_batches_tracked")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@torch.no_grad()
def recalibrate(model: torch.nn.Module, batches: Iterable[torch.Tensor]) -> None:
    """Set every BatchNorm's running statistics to the mean of its batch statistics.

    The model runs in training mode on each batch of syndrome codes. Before batch k (from 0)
    each BatchNorm takes momentum 1 / (k + 1), so its running statistic is the running mean of
    the batch statistics. On CUDA the passes run under bf16 autocast, as training does. Raises
    if anything but the calibration statistics changes.
    """
    norms = [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    if not norms:
        raise ValueError("the model has no BatchNorm to recalibrate")
    before = {k: v.clone() for k, v in model.state_dict().items()}
    momenta = [bn.momentum for bn in norms]
    model.train()
    try:
        for k, x in enumerate(batches):
            for bn in norms:
                bn.momentum = 1 / (k + 1)
            dev = x.device.type
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                model(x)
    finally:
        for bn, m in zip(norms, momenta):
            bn.momentum = m
        model.eval()
    after = model.state_dict()
    changed = [k for k in after if not torch.equal(after[k], before[k])]
    if not all(k.endswith(STATS) for k in changed):
        raise RuntimeError(f"recalibration changed learned tensors: {changed}")


def integer_export(model, code) -> dict[str, np.ndarray]:
    """The export of a calibrated rapids `Decoder`: the arrays of `IntegerConstants` and
    `config`, the JSON of the code name and the `DecoderConfig` fields
    (`cascade.fpga.gen.builds.check` reads it)."""
    from cascade.model.quant.integer import IntegerConstants

    config = json.dumps({"code": code.name, "decoder": asdict(model.config)}, sort_keys=True)
    arrays = IntegerConstants.from_qat(model, code).to_arrays()
    return arrays | {"config": np.array(config)}


def save_export(arrays: dict[str, np.ndarray], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, allow_pickle=False, **arrays)
    print(f"{out}: sha256 {sha256(out)}")


def finalize(args) -> None:
    from cascade.checkpoints import find_checkpoint, load_run, run_dir

    if args.shots <= 0 or args.batch_size <= 0 or args.passes <= 0 or args.shots % args.batch_size:
        raise SystemExit(
            "shots, batch size and passes must be positive, and the batch size must divide shots"
        )
    src = find_checkpoint(args.ckpt, final=False)
    print(f"source: {src}")
    run = load_run(src, device_of(args.device))
    model, device = run.model, run.device
    p = run.cfg.noise.p if args.p is None else args.p
    if not 0 <= p < 1:
        raise SystemExit("p must be in [0, 1)")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model.requires_grad_(False)
    # One seeded stream across passes, so each pass reads fresh shots.
    data = iter(run.dataset(batch_size=args.batch_size, p=p, seed=args.seed))
    n = args.shots // args.batch_size

    def batches(k: int):
        for i in range(n):
            if i and i % PROGRESS_EVERY == 0:
                print(f"pass {k}: {i * args.batch_size} of {args.shots} shots", flush=True)
            yield torch.from_numpy(next(data)[0]).to(device).long()

    for k in range(args.passes):
        recalibrate(model, batches(k))
        print(f"pass {k}: {args.shots} shots at p = {p}", flush=True)
    ckpt = torch.load(src, map_location="cpu", weights_only=True)
    state = {f"model.{k}": v.cpu() for k, v in model.state_dict().items()}
    if not state.keys() <= ckpt["state_dict"].keys():
        raise SystemExit("the checkpoint's state_dict does not hold the model's tensors")
    for key in ("state_dict", "current_model_state"):
        if key in ckpt:
            ckpt[key] = {k: state.get(k, v) for k, v in ckpt[key].items()}
    ckpt["finalization"] = {
        "source": src.name, "p": p, "shots": args.shots, "passes": args.passes,
        "batch_size": args.batch_size, "seed": args.seed,
    }  # fmt: skip
    out = args.out or run_dir(src) / "final.ckpt"
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, out)
    print(f"{out}: sha256 {sha256(out)}")
    if args.export:
        path = run_dir(src) / "export.npz" if args.export is True else args.export
        save_export(integer_export(model, run.code), path)


def integer(args) -> None:
    from cascade.checkpoints import load_run, run_dir

    run = load_run(args.ckpt)
    run.warn_unfinalized()
    save_export(integer_export(run.model, run.code), args.out or run_dir(run.path) / "export.npz")


def random(args) -> None:
    from cascade.builders import random_export

    save_export(random_export(args.design, args.seed, d=args.d), args.out)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m cascade.export",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("finalize", help="BatchNorm recalibration, optionally the export")
    add_ckpt(p)
    p.add_argument("out", type=Path, nargs="?",
                   help="the finalized checkpoint (default: <run>/final.ckpt)")  # fmt: skip
    p.add_argument("--export", type=Path, nargs="?", const=True, metavar="OUT.npz",
                   help="also write the integer constants (default: <run>/export.npz)")  # fmt: skip
    p.add_argument("--p", type=float, help="error rate (default: the config's noise.p)")
    add_device(p)
    p.add_argument("--shots", type=int, default=SHOTS, help="shots per pass (%(default)s)")
    p.add_argument("--batch-size", type=int, default=BATCH, help="shots per batch (%(default)s)")
    p.add_argument("--passes", type=int, default=PASSES, help="passes (%(default)s)")
    p.add_argument("--seed", type=int, default=SEED, help="sampler seed (%(default)s)")
    p.set_defaults(fn=finalize)
    p = sub.add_parser("integer", help="the integer constants of a checkpoint")
    add_ckpt(p)
    p.add_argument("out", type=Path, nargs="?",
                   help="the .npz of the integer constants (default: <run>/export.npz)")  # fmt: skip
    p.set_defaults(fn=integer)
    p = sub.add_parser("random", help="the export of a random calibrated model, for RTL tests")
    p.add_argument("design", choices=DESIGNS)
    p.add_argument("out", type=Path)
    p.add_argument("--d", type=int, default=5, help="code distance of surface and color")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=random)
    args = parser.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
