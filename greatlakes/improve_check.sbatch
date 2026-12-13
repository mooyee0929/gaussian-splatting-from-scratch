#!/bin/bash
#SBATCH -J gs-check
#SBATCH -A cse584f26_class
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 01:30:00
#SBATCH -o results/logs/%x-%j.out
# Build the extension, run the full test suite, then profile the speed configurations.
# Usage: sbatch greatlakes/improve_check.sbatch [profile]   (submit through snap_submit.sh)
set -e
cd "$SLURM_SUBMIT_DIR"
source greatlakes/env.sh
nvidia-smi --query-gpu=name --format=csv,noheader; hostname
python -c "from gs._backend import ext; ext(); print('extension built')"
python -m pytest -q -x tests 2>&1 | tail -25
[ "$1" = profile ] || exit 0
OUT=/home/$USER/gaussian-splatting-from-scratch/outputs
for sc in bonsai garden; do
  python scripts/profile_improve.py "$OUT/${sc}_cuda_30000_images_4/point_cloud.ply" "data/360_v2/$sc" \
    --out "results/improve/profile_${sc}30k.json"
done
# Kernel-level breakdown of the baseline and the combined configuration (garden).
module load cuda/12.6.3 >/dev/null 2>&1
for c in baseline all; do
  nsys profile -t cuda,nvtx -o "$TMPDIR/nsys_$c" --force-overwrite true \
    python scripts/profile_improve.py "$OUT/garden_cuda_30000_images_4/point_cloud.ply" data/360_v2/garden \
    --configs "$c" --batches 2 --reps 10 --out "$TMPDIR/nsys_$c.json" >/dev/null
  nsys stats -r cuda_gpu_kern_sum -f csv -o "results/improve/nsys_garden30k_$c" "$TMPDIR/nsys_$c.nsys-rep" >/dev/null
done
ls results/improve/nsys_*
