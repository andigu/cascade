# <picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.svg"><img src="docs/assets/logo-light.svg" alt="" height="36" align="top"></picture> Cascade

Fast, accurate neural decoders for quantum error correction.

[Cascade paper](https://arxiv.org/abs/2604.08358) · [Rapids paper](https://arxiv.org/abs/2611.26447) · [FPGA builds (Zenodo)](https://doi.org/10.5281/zenodo.24360244)

This repository is a unified implementation of the decoders from both papers.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/decoder-dark.svg">
  <img src="docs/assets/decoder-light.svg" alt="The decoder passes detection events through L residual stencil blocks, pools them over each logical operator and feeds them to an RNN that outputs k logits after the last round, one per logical operator.">
</picture>

Residual convolutions over each site's spacetime neighbors build per-site features from detection events on the code lattice. The decoder sums these features over each logical operator's support and feeds the sums round by round to an RNN that outputs one logit per logical operator after the last round. The same model runs on surface, color and bivariate bicycle codes.

Two presets set the architecture:

- `cascade` trains in floating point and runs inference on GPUs.
- `rapids` trains with integer quantization and exports a bit-exact model for FPGAs.

## Install

```bash
git clone https://github.com/andigu/cascade && cd cascade
uv sync --extra fpga --extra baselines --extra wandb
```

A plain `uv sync` installs training, evaluation and export. Each `uv sync` removes omitted extras, so pass every extra you need in one command:

| Extra | Adds |
|---|---|
| `fpga` | FPGA RTL generators |
| `baselines` | Relay-BP baselines |
| `wandb` | Weights & Biases logging |

## Quickstart

Start with [docs/quickstart.md](docs/quickstart.md) to design, size, speed up and train a decoder for a new code.

This 3-step run checks your install on any CPU:

```bash
uv run python -m cascade.train +recipe=rapids_surface_d3 train.max_steps=3 train.shots_per_step=16 \
    train.precision=32-true hardware.num_workers=0 output_dir=runs/smoke
```

A recipe trains on a GPU and writes to `runs/<recipe>/`:

```bash
uv run python -m cascade.train +recipe=cascade_surface_d7
```

See [docs/guide.md](docs/guide.md) for the command reference: training, export, evaluation and each preset's FPGA steps.

## Hardware

GPU code runs on A100-class GPUs or newer. The PyTorch reference runs on CPU for tests, evaluation and short training runs. Full-budget recipe training requires a GPU. The `rapids` RTL requires Verilator 5 and Icarus Verilog for co-simulation and AMD Vivado for VP1802 synthesis.

## Layout

| Path | Contents |
|---|---|
| `src/cascade/simulate` | codes, noise models, memory circuits (Z basis only) |
| `src/cascade/data` | the training dataset and the noise curriculum |
| `src/cascade/model` | the decoder, its blocks, quantization and kernels |
| `src/cascade/config.py`, `builders.py`, `checkpoints.py` | Hydra composition; the code, decoder and dataset of a config; run directories and `load_run` |
| `src/cascade/train`, `eval` | training and evaluation entry points |
| `src/cascade/export.py`, `bench.py` | integer export of rapids decoders; GPU latency and throughput |
| `src/cascade/baselines` | matching, union-find and Relay-BP baselines |
| `src/cascade/fpga` | RTL generators, co-simulation, synthesis and ASIC flows |
| `src/cascade/conf` | Hydra configs: presets, codes, noise models and recipes |
| [`docs/`](docs/README.md) | guide, architecture, kernels, integer export, FPGA flow |

## Citation

Cascade: Andi Gu, J. Pablo Bonilla Ataides, Mikhail D. Lukin and Susanne F. Yelin.
Rapids: Chenyang Jin, Susanne F. Yelin and Andi Gu.

<details>
<summary>BibTeX</summary>

```bibtex
@misc{gu2026cascade,
  author        = {Andi Gu and J. Pablo Bonilla Ataides and Mikhail D. Lukin and Susanne F. Yelin},
  title         = {Scalable Neural Decoders for Practical Fault-Tolerant Quantum Computation},
  year          = {2026},
  eprint        = {2604.08358},
  archivePrefix = {arXiv},
  primaryClass  = {quant-ph},
}

@misc{jin2026rapids,
  author        = {Chenyang Jin and Susanne F. Yelin and Andi Gu},
  title         = {Scaling classical hardware for accurate real-time quantum error correction},
  year          = {2026},
  eprint        = {2611.26447},
  archivePrefix = {arXiv},
  primaryClass  = {quant-ph},
}
```

</details>
