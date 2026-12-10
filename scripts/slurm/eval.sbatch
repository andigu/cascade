#!/bin/bash
# eval.sbatch: score a checkpoint with `python -m cascade.eval`, one rank per array task.
#
#   sbatch scripts/slurm/eval.sbatch sweep runs/rapids_surface_d3/final.ckpt \
#       --out runs/rapids_surface_d3/eval
#   sbatch --array=0-3 scripts/slurm/eval.sbatch long sample CKPT --p 0.0015 \
#       --rounds 120,1000 --out DIR
#
# The arguments are those of `python -m cascade.eval sweep` or `long sample`. The job
# adds --rank, the array task index (0 without an array), so the tasks sample
# different shots into OUT/rank_<rank>.csv. `python -m cascade.eval summarize OUT`
# reads the rows of every rank.
#
# Submit from the repository root; logs/ must exist there. Set the partition and
# account below, or pass -p and -A. CASCADE_PYTHON is the interpreter of the
# environment (default .venv/bin/python).
#SBATCH -J eval
#SBATCH -p PARTITION
#SBATCH -A ACCOUNT
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 12:00:00
#SBATCH -o logs/%x-%j.out
set -euo pipefail
"${CASCADE_PYTHON:-.venv/bin/python}" -m cascade.eval "$@" --rank "${SLURM_ARRAY_TASK_ID:-0}"
