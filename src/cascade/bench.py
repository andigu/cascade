"""Time a decoder's inference and training step on the GPU.

    python -m cascade.bench infer (CKPT | --recipe NAME) [--form FORM] [--batch-size N]
    python -m cascade.bench step (CKPT | --recipe NAME) [--batch-size N]

A checkpoint from `python -m cascade.train` or a recipe in `cascade/conf/recipe` specifies the
decoder and code. Without a checkpoint, the decoder uses random weights (seed 0); they do not
affect run time. The input holds random syndrome codes on the check cells.

- infer: times the form `--form` of the decoder (`cascade.eval.forms`, the forms of `eval`):
  `deployed` (default; `int` for rapids, `bf16` for cascade), `train`, `bf16` or `int`. Each
  row names the form. The command reports latency at batch size 1 and throughput at
  `--batch-size`, else the recipe's `bench.batch_size`, else 4096, in
  microseconds per cycle. Each of the R rounds and the final data-qubit measurement count as one
  cycle. With `--recipe`, the integer form quantizes the random decoder after one
  `init_scales` pass on random syndrome codes.
- step: times one eager training step (forward, backward and Muon update under bf16 autocast) at
  `train.shots_per_step` (or `--batch-size`), all on one GPU. Training with `train.cuda_graph`
  replays the same step as CUDA graphs instead.

Each timing skips setup and 10 warmup calls, times each of 100 calls with CUDA events and
reports the median.
"""

import argparse

import torch
import torch.nn.functional as F

from cascade.cli import add_ckpt
from cascade.eval.forms import FORMS

WARMUP, CALLS = 10, 100
DEVICE = torch.device("cuda")


def load(recipe: str | None, ckpt: str | None):
    """(config, code, make) of a recipe or a checkpoint: make() builds the decoder on the GPU."""
    if ckpt is not None:
        from cascade.checkpoints import load_run

        run = load_run(ckpt)
        return run.cfg, run.code, lambda: load_run(ckpt, device="cuda").model
    from cascade.builders import build_code, build_model
    from cascade.config import compose

    cfg = compose(f"+recipe={recipe}")

    def make():
        torch.manual_seed(0)
        return build_model(cfg).cuda()

    return cfg, build_code(cfg.code), make


def syndromes(decoder, batch: int, frames: int, device: str = "cuda") -> torch.Tensor:
    """Random codes (batch, frames, *grid) on the decoder's input cells; other cells hold 0."""
    index = decoder.input_index
    rows = decoder.embedding.num_embeddings
    x = torch.zeros(batch, frames, *decoder.grid, dtype=torch.long, device=device)
    x.view(batch, frames, -1)[:, :, index] = torch.randint(
        1, rows, (batch, frames, len(index)), device=device
    )
    return x


def median_ms(fn) -> float:
    """Median time of one call of fn in milliseconds."""
    for _ in range(WARMUP):
        fn()
    times = []
    for _ in range(CALLS):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return sorted(times)[len(times) // 2]


def bench_infer(cfg, code, make, which: str, batch: int) -> None:
    from cascade.eval.forms import form

    frames = cfg.circuit.rounds + 1
    model = make().eval()
    if not bool(model.scales_initialized):
        model.init_scales(syndromes(model, 64, frames))
    decode = form(model, code, which)
    for b in (1, batch):
        x = syndromes(model, b, frames)

        def run(x=x):
            with torch.inference_mode():
                return decode(x)

        try:
            report(f"{decode.name} batch {b}", median_ms(run), b, frames)
        except torch.OutOfMemoryError:
            print(f"{decode.name} batch {b}: out of GPU memory")
        torch.cuda.empty_cache()


def report(name: str, ms: float, batch: int, frames: int) -> None:
    print(f"{name:24s} {ms * 1e3:10.1f} us/call {ms * 1e3 / (batch * frames):10.3f} us/cycle")


def bench_step(cfg, decoder, batch: int) -> None:
    from cascade.train.optim import Muon

    t = cfg.train
    frames = cfg.circuit.rounds + 1
    x = syndromes(decoder, batch, frames)
    decoder.train()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if not bool(decoder.scales_initialized):
            decoder.init_scales(x)
        k = decoder(x).shape[-1]
    y = torch.randint(0, 2, (batch, k), device="cuda").float()
    opt = Muon.from_config(decoder, t)

    def step():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = F.binary_cross_entropy_with_logits(decoder(x).float(), y)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=False)

    report(f"train step batch {batch}", median_ms(step), batch, frames)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m cascade.bench", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )  # fmt: skip
    sub = parser.add_subparsers(dest="mode", required=True)
    for mode in ("infer", "step"):
        p = sub.add_parser(
            mode, help="inference of a form" if mode == "infer" else "a training step"
        )
        group = p.add_mutually_exclusive_group(required=True)
        add_ckpt(group, nargs="?")
        group.add_argument("--recipe", help="recipe name, e.g. cascade_surface_d7")
        if mode == "infer":
            p.add_argument("--form", choices=FORMS, default="deployed",
                           help="the form to time (default %(default)s)")  # fmt: skip
        p.add_argument("--batch-size", type=int, help="batch size of the timing")
    args = parser.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("the benchmark needs a CUDA GPU")
    cfg, code, make = load(args.recipe, args.ckpt)
    print(f"{torch.cuda.get_device_name()}, torch {torch.__version__}")
    if args.mode == "infer":
        from cascade.eval.forms import batch_size_of

        torch.backends.cuda.matmul.allow_tf32 = False
        bench_infer(cfg, code, make, args.form, batch_size_of(cfg, args.batch_size))
    else:
        bench_step(cfg, make(), args.batch_size or cfg.train.shots_per_step)


if __name__ == "__main__":
    main()
