#!/bin/bash
#SBATCH -J ucc-stage2
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 01:30:00
#SBATCH -o results/logs/%x-%j.out
set -e
cd "$SLURM_SUBMIT_DIR"
source greatlakes/env.sh
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
scene=$1
pytest -q tests/test_project_cuda.py tests/test_rasterize_cuda.py tests/test_ucc_unbiased.py
python scripts/ucc_stage2.py --scene "$scene" --inits random colmap --methods base ucc_alpha ucc_t6 --seeds 0 1 2 --iters 7000 --out "results/ucc/stage2_${scene}.json"
