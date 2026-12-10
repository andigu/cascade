# Guide

## From training to deployment

Run every command from the repository root. Each run writes to `runs/<recipe>/`. [`scripts/slurm/`](../scripts/slurm/README.md) holds SLURM templates for training, evaluation and Vivado.

### rapids: train, export, evaluate, generate the FPGA RTL, co-simulate

The rapids path needs the `fpga` extra (`uv sync --extra fpga`) and Verilator 5 on `PATH` for co-simulation.

```bash
# 1. Train.
uv run python -m cascade.train +recipe=rapids_surface_d3

# 2. Recalibrate the BatchNorm statistics (final.ckpt) and export the integer constants
#    (export.npz).
uv run python -m cascade.export finalize runs/rapids_surface_d3 --export

# 3. Evaluate the integer decoder that the FPGA runs; rows go to runs/rapids_surface_d3/eval.
uv run python -m cascade.eval sweep runs/rapids_surface_d3

# 4. Generate the RTL of the FPGA build.
uv run python -m cascade.fpga.flow gen surface_compact_d3 \
    --export runs/rapids_surface_d3/export.npz

# 5. Co-simulate the RTL against the NumPy integer reference.
uv run python -m cascade.fpga.flow cosim surface_compact_d3
```

Step 4 checks that the export matches the build's training recipe and writes RTL to `build/fpga/gen/<build>` (`$CASCADE_BUILD/fpga/gen/<build>` when you set `CASCADE_BUILD`). [fpga.md](fpga.md) lists each recipe's builds and the Vivado steps.

### cascade: train, evaluate

The cascade preset runs on GPUs and has no export or FPGA steps. [scripts/slurm/README.md](../scripts/slurm/README.md) lists GPU counts for the large recipes.

```bash
# 1. Train.
uv run python -m cascade.train +recipe=cascade_surface_d7

# 2. Evaluate the deployed bf16 decoder; rows go to runs/cascade_surface_d7/eval.
uv run python -m cascade.eval sweep runs/cascade_surface_d7
```

### Run directories and forms

`eval`, `export` and `bench` accept a run directory (training's `output_dir`, `runs/<recipe>/` by default) or a checkpoint file. A run directory resolves to `final.ckpt` if present, otherwise `checkpoints/last.ckpt`. If you resume training after `finalize`, `checkpoints/last.ckpt` holds a later step than `final.ckpt`; the commands read `checkpoints/last.ckpt` and warn.

Use `--form` with `eval sweep`, `eval long sample` and `bench infer` to pick a decoder form:

| Form | Decoder |
|---|---|
| `deployed` (default) | `int` for rapids, `bf16` for cascade |
| `train` | PyTorch training module in fp32 |
| `bf16` | BatchNorm-folded module under bf16 autocast (dense float decoders) |
| `int` | bit-exact integer decoder (rapids) |

Each row's decoder name ends with the form, so rows from two forms of one checkpoint do not mix. `--batch-size` defaults to the recipe's `bench.batch_size`. `eval sweep --rounds` takes a comma-separated list; each pair of p and rounds forms one point.

`--out` always names a directory. `eval` and `baselines` append sinter rows to `OUT/rank_<rank>.csv`. For `eval`, `--out` defaults to `<run>/eval` (`sweep`) or `<run>/long` (`long sample`). If a point is already in that file, the command stops; pass `--resume` to add new shots. Commands that write a single file (`export`) take its path as an argument and overwrite it.

## Other commands

### Compose a config

A recipe fixes a preset, code, noise model and sizes. Without a recipe, use `preset=`, `code=` and `noise=` to choose each part and dotted keys to set single fields:

```bash
uv run python -m cascade.train preset=rapids code=color code.d=5 noise=si1000
```

Options live in `src/cascade/conf/`: presets `cascade` and `rapids`; codes `surface`, `color` and `bb` (`code.name=bb72`, `bb144` or `bb288`); noise models `depolarizing`, `si1000`, `na10` and `inhomogeneous`. By default, `circuit.rounds` is d on surface and BB codes and 3 d on the color code. `code.name` names the run and follows `code.d` on surface and color codes. Training rejects a noise model that has no rule for a gate in the circuit, such as `na10` (CZ circuits only) on the BB code. Every circuit is a Z-basis memory experiment.

### Resume a run

A run saves `checkpoints/last.ckpt` every 30 minutes and at exit. By default (`ckpt_path=last`), rerunning the same command resumes from that file if it exists. To start over, use another `output_dir` or delete `checkpoints/` and `final.ckpt` in the run directory. A run with `ckpt_path=null` refuses a directory that holds them.

A resumed run keeps its saved config except for run name and directory, hardware, logging, compilation, checkpoint, validation and bench settings, `train.max_steps` and `train.log_every_n_steps`. Changing any other key stops the run and lists the changed keys.

### Evaluate long experiments

```bash
uv run python -m cascade.eval long estimate --p 0.0015 --rounds 120,1000 --guess 1e-6
uv run python -m cascade.eval long sample runs/rapids_surface_d3 --p 0.0015 --rounds 120,1000
uv run python -m cascade.eval summarize runs/rapids_surface_d3/long
```

`long estimate` prints the shots each point needs at a guessed per-round rate. `long sample` decodes experiments longer than the training length in windows of `--chunk-rounds` rounds, using `--form`. For `int`, streamed logits match whole-shot logits bit for bit. For `train` and `bf16`, they match within dtype rounding. `summarize` prints per-shot and per-round rates for the rows in a directory.

### Run the baselines

```bash
uv run python -m cascade.baselines matching --d 3 --rounds 9 --noise si1000 --schedule xzzx \
    --out runs/baselines/matching_d3
uv run python -m cascade.baselines uf --d 3 --rounds 9 --schedule xzzx --out runs/baselines/uf_d3
uv run python -m cascade.baselines relay --code bb72 --rounds 6 --p 0.003 --out runs/baselines/relay_bb72
uv run python -m cascade.eval summarize runs/baselines/matching_d3
```

`matching` runs pymatching and correlated pymatching on the surface code. `uf` runs union-find and compiles its C++ library on first use. `relay` runs GPU Relay-BP on BB codes and needs the `baselines` extra and a CUDA GPU. All three write sinter rows to `OUT/rank_<rank>.csv` for `eval summarize`, following the `--rank` and `--resume` rules of `eval`.

### Time a decoder

```bash
uv run python -m cascade.bench infer runs/cascade_surface_d7
uv run python -m cascade.bench infer --recipe rapids_surface_d7 --form int
uv run python -m cascade.bench step --recipe rapids_surface_d3
```

`bench` needs a CUDA GPU. It also accepts `--recipe` to run with random weights, since run time does not depend on weights. `infer` times the form chosen by `--form` (with the same forms and default as `eval`) and names each row by form. It reports latency at batch size 1 and throughput at `--batch-size` (defaulting to the recipe's `bench.batch_size`, then 4096) in microseconds per cycle. `step` times one eager training step; training with `train.cuda_graph` replays steps as CUDA graphs.

### Load a trained decoder in Python

```python
import torch

from cascade.checkpoints import load_run
from cascade.eval.sample import Stop, evaluate

run = load_run("runs/rapids_surface_d3")  # evaluation mode, EMA weights; run.cfg, run.code
x, labels, _ = next(iter(run.dataset(batch_size=64, p=run.cfg.noise.p)))
logits = run.model(torch.from_numpy(x).long())  # (64, logicals); logit > 0 predicts a flip
deployed = run.form()  # the deployed form; run.form("train"), "bf16" or "int"
stats = evaluate(deployed, run, p=0.003, rounds=3, stop=Stop(max_shots=10_000))
print(stats.errors / stats.shots)
```

`evaluate` writes no rows unless you pass `out`. `cascade.eval.forms.form(model, code, which)` builds a form of any `Decoder`.

## Tests

`pyproject.toml` registers the tier markers. Plain `uv run pytest` runs unmarked tests and the `gpu` tier (which skips without CUDA); `cosim` runs only with `-m cosim`.

| Tier | Command | Needs | Checks |
|---|---|---|---|
| CPU | `uv run pytest` | any CPU | every test without a tier marker |
| `gpu` | `uv run pytest -m gpu` | a CUDA GPU | Triton and CUDA kernels against the PyTorch reference, Muon's fused kernel, graphed training |
| `cosim` | `uv run pytest -m cosim` | Verilator 5, Icarus Verilog | RTL against the NumPy integer reference, RTL unit testbenches, d = 3 chain from training to co-simulation |

Some tests also skip when a tool or GPU feature is missing:

| Skips without | Tests |
|---|---|
| the `fpga` extra (da4ml) | generator tests and the chain |
| the `baselines` extra and a CUDA GPU | Relay-BP baselines |
| Triton and an A100-class GPU or newer | kernel tests (`tests/kernels`) |

No tier runs full-size co-simulation of a build with its trained export; run `python -m cascade.fpga.flow signoff <build>`.
