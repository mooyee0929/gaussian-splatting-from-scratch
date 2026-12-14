#!/bin/bash
#SBATCH -J gs-visuals
#SBATCH -A cse584f26_class
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH -t 01:00:00
# README visuals for the pruning study: re-prune + fine-tune garden and bonsai at 0/66/80% saving
# the models and held-out renders, then render 0% vs 66% orbit frames of garden.
set -e
cd "$SLURM_SUBMIT_DIR"
source greatlakes/env.sh
if [ -n "${GS_SNAP_DIR:-}" ]; then
  trap 'cp "$GS_SNAP_DIR/logs/slurm-$SLURM_JOB_NAME-$SLURM_JOB_ID.out" results/logs/ 2>/dev/null || true' EXIT
fi
V=/scratch/cse584f26_class_root/cse584f26_class/$USER/gs_visuals
nvidia-smi --query-gpu=name --format=csv,noheader
python -c "from gs._backend import ext; ext()"
for sc in bonsai garden; do
  echo "=== prune $sc $(date +%T)"
  python scripts/prune_finetune.py "/home/$USER/gaussian-splatting-from-scratch/outputs/${sc}_cuda_30000_images_4/point_cloud.ply" \
    "data/360_v2/$sc" --ratios 0,0.66,0.8 --out "results/improve/prune_${sc}30k_visual.json" \
    --save-dir "$V/prune/$sc" --save-ratios 0,0.66,0.8
done
for r in 0 0.66; do
  echo "=== orbit garden r$r $(date +%T)"
  python scripts/render_orbit.py "$V/prune/garden/r$r/point_cloud.ply" data/360_v2/garden \
    --out "$V/orbit/garden_r$r" --frames 120 --scale 0.5
done
echo "ALL DONE"
