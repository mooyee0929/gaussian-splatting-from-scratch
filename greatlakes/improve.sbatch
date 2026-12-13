#!/bin/bash
#SBATCH -J gs-improve
#SBATCH -A cse584f26_class
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH -t 08:00:00
#SBATCH -o results/logs/%x-%j.out
# Improvement sweeps: run every line of one or more run lists (see scripts/run_sweep.py).
# Usage: sbatch greatlakes/improve.sbatch results/improve/lists/<name>.txt [...]
set -e
cd "$SLURM_SUBMIT_DIR"
source greatlakes/env.sh
export GS_OUT=${GS_OUT:-/scratch/cse584f26_class_root/cse584f26_class/$USER/gs_improve}
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
hostname
for list in "$@"; do
  python scripts/run_sweep.py "$list" --keep "${KEEP:-}"
done
