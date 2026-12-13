#!/bin/bash
#SBATCH -J gs-prune
#SBATCH -A cse584f26_class
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH -t 04:00:00
#SBATCH -o results/logs/%x-%j.out
# Memory / FPS Pareto: importance pruning + fine-tuning of the 30k baseline models.
# Usage: sbatch greatlakes/prune.sbatch [scene ...]   (default: garden bicycle bonsai counter)
set -e
cd "$SLURM_SUBMIT_DIR"
source greatlakes/env.sh
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c "from gs._backend import ext; ext()"
scenes=${*:-garden bicycle bonsai counter}
for sc in $scenes; do
  out=results/improve/prune_${sc}30k.json
  [ -f "$out" ] && { echo "skip $sc"; continue; }
  python scripts/prune_finetune.py "/home/$USER/gaussian-splatting-from-scratch/outputs/${sc}_cuda_30000_images_4/point_cloud.ply" \
    "data/360_v2/$sc" --out "$out"
done
echo "ALL DONE"
