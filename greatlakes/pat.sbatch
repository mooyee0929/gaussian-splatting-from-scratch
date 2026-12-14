#!/bin/bash
#SBATCH -J pat-pilot
#SBATCH -A cse595f26_class
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 03:50:00
#SBATCH -o results/pat/logs/%x-%j.out
# PAT pilot. Usage: sbatch greatlakes/pat.sbatch smoke | <run list> [...]
set -e
cd "$SLURM_SUBMIT_DIR"
source greatlakes/env.sh
# Own JIT cache, so this worktree never rebuilds or races the main checkout's extension.
export TORCH_EXTENSIONS_DIR="$PWD/.torch_ext"
export GS_OUT="$PWD/outputs/pat"
export GS_COMMIT=$(git rev-parse --short HEAD)
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
hostname; echo "commit $GS_COMMIT"
python -c "from gs._backend import ext; ext()"
if [ "$1" = smoke ]; then
  python -m pytest -q tests/test_pat.py tests/test_rasterize_cuda.py
  python -m gs.train data/360_v2/garden --iters 1000 --out outputs/pat/smoke_base \
    --result-json results/pat/smoke/base_garden_1k.json 2>&1 | tail -1
  python -m gs.train data/360_v2/garden --iters 1000 --pat-lambda 1.0 --out outputs/pat/smoke_pat \
    --result-json results/pat/smoke/pat_garden_1k.json 2>&1 | grep -E '"iter": (500|600|1000),|psnr"' | cut -c1-400
  python scripts/pat_eval.py outputs/pat/smoke_pat/point_cloud.ply data/360_v2/garden \
    --out results/pat/smoke/pop_pat_garden_1k.json --frames 20 --save-frames results/pat/smoke/frames
  rm -f outputs/pat/smoke_*/point_cloud.ply
  echo "SMOKE DONE"; exit 0
fi
python -m pytest -q tests/test_pat.py
for list in "$@"; do
  python scripts/pat_sweep.py "$list"
done
echo "ALL DONE"
