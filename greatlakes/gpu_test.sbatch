#!/bin/bash
#SBATCH -J gs-gputest
#SBATCH -A cse584f26_class
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 00:45:00
#SBATCH -o results/logs/%x-%j.out
# Build the CUDA extension (JIT) and run the whole test suite on a V100.
set -e
cd "$SLURM_SUBMIT_DIR"
source greatlakes/env.sh
nvidia-smi --query-gpu=name,memory.total --format=csv
python -c "from gs._backend import ext; ext(); print('extension ok')"
python -m pytest -q tests "$@"
