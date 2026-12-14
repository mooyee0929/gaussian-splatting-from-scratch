#!/bin/bash
#SBATCH -J ucc-stage1
#SBATCH -A cse584f26_class
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 00:45:00
#SBATCH -o results/logs/%x-%j.out
set -e
cd "$SLURM_SUBMIT_DIR"
source greatlakes/env.sh
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
pytest -q tests/test_project_cuda.py tests/test_rasterize_cuda.py
python scripts/ucc_coverage.py --scenes bicycle bonsai --inits colmap random --iters 7000
