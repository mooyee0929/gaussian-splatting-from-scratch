#!/bin/bash
#SBATCH -J gs-profile
#SBATCH -A cse584f26_class
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 00:40:00
#SBATCH -o results/logs/%x-%j.out
# Per-stage step timing on a trained model. Usage: sbatch greatlakes/profile.sbatch <ply> <scene> [tag]
set -e
cd "$SLURM_SUBMIT_DIR"
source greatlakes/env.sh
tag=${3:-dev}
python -m pytest -q tests || echo "TESTS FAILED"
python scripts/profile_step.py "$1" "$2" --backend cuda --out "results/profile_step_${tag}.json"
