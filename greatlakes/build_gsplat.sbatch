#!/bin/bash
#SBATCH -J gs-gsplatbuild
#SBATCH -A cse584f26_class
#SBATCH -p standard
#SBATCH -c 8
#SBATCH --mem=24G
#SBATCH -t 01:00:00
#SBATCH -o results/logs/%x-%j.out
# JIT-compile gsplat's CUDA backend once (cached in ~/.cache/torch_extensions) so GPU jobs
# do not spend GPU time compiling.
set -e
cd "$SLURM_SUBMIT_DIR"
source greatlakes/env.sh
export MAX_JOBS=8
python -c "import gsplat; from gsplat.cuda._backend import _C; print('gsplat', gsplat.__version__, _C)"
