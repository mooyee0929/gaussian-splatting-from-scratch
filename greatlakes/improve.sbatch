#!/bin/bash
#SBATCH -J gs-improve
#SBATCH -A cse584f26_class
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH -t 08:00:00
#SBATCH -o results/logs/%x-%j.out
# Improvement sweeps: run every line of one or more run lists (see scripts/run_sweep.py).
# Usage: sbatch greatlakes/improve.sbatch results/improve/lists/<name>.txt [...]
set -e
cd "$SLURM_SUBMIT_DIR"
source greatlakes/env.sh
# Keep a copy of this job's log in the repo when the job ends (snapshot jobs log to scratch).
if [ -n "${GS_SNAP_DIR:-}" ]; then
  trap 'cp "$GS_SNAP_DIR/logs/slurm-$SLURM_JOB_NAME-$SLURM_JOB_ID.out" results/logs/ 2>/dev/null || true' EXIT
fi
test -r data/360_v2 || { echo "data/360_v2 not readable from $(hostname)"; exit 2; }
export GS_OUT=${GS_OUT:-/scratch/cse584f26_class_root/cse584f26_class/$USER/gs_improve}
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
hostname
# Build both CUDA extensions first, so no timed training run includes a JIT compile.
python -c "from gs._backend import ext; ext()"
python - <<'PY'
import torch
from gsplat import rasterization
d = "cuda"
rasterization(torch.zeros(1, 3, device=d), torch.tensor([[1.0, 0, 0, 0]], device=d),
              torch.ones(1, 3, device=d) * 0.1, torch.ones(1, device=d) * 0.5,
              torch.zeros(1, 1, 3, device=d), torch.eye(4, device=d)[None],
              torch.tensor([[[10.0, 0, 8], [0, 10.0, 8], [0, 0, 1]]], device=d), 16, 16,
              sh_degree=0)
print("gsplat ready")
PY
# Optional pruning Pareto (runs before the lists): PRUNE_SCENES="garden bicycle ..." (30k baseline models).
for sc in ${PRUNE_SCENES:-}; do
  out=results/improve/prune_${sc}30k.json
  [ -f "$out" ] && { echo "skip prune $sc"; continue; }
  echo "=== prune $sc $(date +%T)"
  python scripts/prune_finetune.py "/home/$USER/gaussian-splatting-from-scratch/outputs/${sc}_cuda_30000_images_4/point_cloud.ply" \
    "data/360_v2/$sc" --out "$out" || echo "FAILED prune $sc"
done
for list in "$@"; do
  python scripts/run_sweep.py "$list" --keep "${KEEP:-}"
done
echo "ALL DONE"
