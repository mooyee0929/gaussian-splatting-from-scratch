#!/bin/bash
#SBATCH -J gs-phone
#SBATCH -A cse584f26_class
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 01:30:00
#SBATCH -o results/logs/%x-%j.out
# Phone-captured scene: 30k iterations with the exact speed flags and the gsplat footprint,
# every 8th image held out, then orbit frames (full circle and a sweep over the captured arc).
# SCENE is a COLMAP scene folder (sparse/0 + images_2), e.g. from sfm-from-scratch-cpp's
# scripts/phone_demo.py undistort.
#   SCENE=/path/to/gs_scene OUT=/path/to/out sbatch greatlakes/phone.sbatch
set -e
cd "$SLURM_SUBMIT_DIR"
source greatlakes/env.sh
: "${SCENE:?set SCENE}" "${OUT:?set OUT}"
IMAGES=${IMAGES:-images_2}
nvidia-smi --query-gpu=name --format=csv,noheader
python -c "from gs._backend import ext; ext()"
mkdir -p results/phone
python -m gs.train "$SCENE" --images "$IMAGES" --iters 30000 \
  --sh-split --adam fused --ssim fused --bbox gsplat \
  --out "$OUT/model" --result-json results/phone/scene1_30k.json 2>&1 | grep -v '"iter"'
for p in orbit sweep; do
  python scripts/render_orbit.py "$OUT/model/point_cloud.ply" "$SCENE" --images "$IMAGES" \
    --frames 120 --scale 1.0 --path "$p" --out "$OUT/frames_$p/phone"
done
echo "ALL DONE"
