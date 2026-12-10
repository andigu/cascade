#!/bin/bash
# train.sbatch: train one recipe with DDP on one or more nodes.
#
#   sbatch scripts/slurm/train.sbatch +recipe=rapids_surface_d3
#   sbatch --nodes=4 scripts/slurm/train.sbatch +recipe=rapids_surface_d11
#
# Arguments are Hydra overrides for `python -m cascade.train`. Slurm starts one
# task per GPU, and Lightning reads ranks from Slurm. Match --ntasks-per-node
# to the GPU count in --gres and to hardware.devices when the recipe sets it.
# Total GPUs across all nodes must divide train.shots_per_step. A run resumes
# from runs/<recipe>/checkpoints/last.ckpt. A second job with the same
# arguments continues it.
#
# Submit from the repository root; logs/ must exist there. Set the partition
# and account below or pass -p and -A. CASCADE_PYTHON sets the environment
# interpreter (default .venv/bin/python).
#SBATCH -J train
#SBATCH -p PARTITION
#SBATCH -A ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:4
#SBATCH -c 8
#SBATCH --mem=256G
#SBATCH -t 72:00:00
#SBATCH -o logs/%x-%j.out
#SBATCH --open-mode=append
set -euo pipefail
srun "${CASCADE_PYTHON:-.venv/bin/python}" -m cascade.train \
  hardware.num_nodes="$SLURM_NNODES" "$@"
