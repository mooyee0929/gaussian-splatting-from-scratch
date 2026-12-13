#!/bin/bash
#SBATCH -J gs-train
#SBATCH -A cse584f26_class
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 03:00:00
#SBATCH -o results/logs/%x-%j.out
# Train + evaluate a list of runs sequentially on one GPU.
# Usage: sbatch greatlakes/train.sbatch "<scene>:<backend>:<iters>[:<images>]" ...
# Each run writes results/bench/<scene>_<backend>_<iters>_<images>.json and outputs/<same>/.
set -e
cd "$SLURM_SUBMIT_DIR"
source greatlakes/env.sh
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
for spec in "$@"; do
  IFS=: read -r scene backend iters images <<< "$spec"
  images=${images:-images_4}
  tag="${scene}_${backend}_${iters}_${images}"
  if [ -f "results/bench/$tag.json" ] && [ -z "$FORCE" ]; then echo "skip $tag"; continue; fi
  echo "=== $tag $(date)"
  python -m gs.train "data/360_v2/$scene" --images "$images" --iters "$iters" --backend "$backend" \
    --out "outputs/$tag" --result-json "results/bench/$tag.json" || echo "FAILED $tag"
done
