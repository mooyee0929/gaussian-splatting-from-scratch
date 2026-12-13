#!/bin/bash
#SBATCH -J gs-readme
#SBATCH -A cse584f26_class
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 00:40:00
#SBATCH -o results/logs/%x-%j.out
# Orbit frames for the README animations, from the kept 30k models (ours, CUDA renderer).
# Usage: OUT=/path/to/frames sbatch greatlakes/readme_media.sbatch garden bonsai ...
set -e
cd "$SLURM_SUBMIT_DIR"
source greatlakes/env.sh
nvidia-smi --query-gpu=name --format=csv,noheader
for scene in "$@"; do
  python scripts/render_orbit.py "outputs/${scene}_cuda_30000_images_4/point_cloud.ply" \
    "data/360_v2/$scene" --images images_4 --frames 120 --scale 0.5 --out "$OUT/$scene"
done
