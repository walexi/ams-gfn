#!/bin/bash
#SBATCH --job-name=ams-gfn-train
#SBATCH --partition=unkillable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --chdir=/home/mila/o/onabolao/projects/ams-gfn
#SBATCH --output=/home/mila/o/onabolao/projects/ams-gfn/slurm-%j.out
#SBATCH --error=/home/mila/o/onabolao/projects/ams-gfn/slurm-%j.err

set -euo pipefail

export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-/home/mila/o/onabolao/scratch/ams-gfn-venv}"

if [[ ! -x "$UV_PROJECT_ENVIRONMENT/bin/python" ]]; then
    printf 'Python environment not found at %s\n' "$UV_PROJECT_ENVIRONMENT" >&2
    exit 1
fi

uv run scripts/train_model.py "$@"
