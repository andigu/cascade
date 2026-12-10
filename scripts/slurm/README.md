# SLURM templates

Create `logs/` in the repository root and submit from there. Replace the `PARTITION` and `ACCOUNT` placeholders, or pass `-p` and `-A` to `sbatch` (flags override `#SBATCH` lines).

| Template | Runs |
|---|---|
| `train.sbatch` | `python -m cascade.train` with DDP (one task per GPU, single- or multi-node via `--nodes`) |
| `eval.sbatch` | `python -m cascade.eval sweep` or `long sample` (one `--rank` per array task) |
| `vivado.sbatch` | Vivado synthesis and place and route using a Tcl script or a task file from `python -m cascade.fpga.flow tasks` |

```sh
sbatch scripts/slurm/train.sbatch +recipe=rapids_surface_d3
sbatch --nodes=4 scripts/slurm/train.sbatch +recipe=rapids_surface_d11
sbatch scripts/slurm/eval.sbatch sweep runs/rapids_surface_d3
python -m cascade.fpga.flow tasks surface_compact_d3 --stage synth > synth.tasks
sbatch scripts/slurm/vivado.sbatch synth.tasks
```

`vivado.sbatch` reads the Vivado install, license server and work directory from environment variables in its header.

## GPU counts for large recipes

A recipe runs on any GPU count that divides `train.shots_per_step`. Each cascade recipe sets `hardware.devices` for a 40 GB A100, so set `--ntasks-per-node` to that count. Each rapids recipe uses every GPU on the node. Target counts:

| GPUs | Recipes |
|---|---|
| 4 nodes × 4 | `rapids_surface_d11`, `rapids_surface_d15`, `rapids_surface_d19`, `rapids_color_d7`, `rapids_color_d11`, `rapids_color_d15` |
| 8 | `rapids_surface_d7` |
| 4 | `rapids_bb144`, `rapids_color_d3`, `cascade_surface_d19`, `cascade_bb288` |
| 2 | `cascade_surface_d15`, `cascade_bb144` |
| 1 | `cascade_surface_d7`, `cascade_surface_d11`, `cascade_bb72` |
