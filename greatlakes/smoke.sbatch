#!/bin/bash
#SBATCH -J gs-smoke
#SBATCH -A cse584f26_class
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 01:30:00
#SBATCH -o results/logs/%x-%j.out
# M1/M2 checks: tests, single-image overfit with every rasterizer, short training runs.
set -e
cd "$SLURM_SUBMIT_DIR"
source greatlakes/env.sh
python -m pytest -q tests || echo "TESTS FAILED"
IMG=$(ls data/360_v2/garden/images_4 | head -1)
for b in cuda cuda_raster ref; do
  python scripts/overfit_image.py "data/360_v2/garden/images_4/$IMG" --backend $b --iters 2000 | tail -1
done
python -m gs.train data/360_v2/garden --images images_8 --iters 300 --backend ref --no-eval \
  --densify-stop 0 2>&1 | tail -2
python -m gs.train data/360_v2/garden --images images_8 --iters 7000 --backend cuda \
  --out outputs/smoke_garden8 --result-json results/smoke/garden_cuda_7000_images_8.json
