#!/bin/bash
#SBATCH -J gs-bench
#SBATCH -A cse584f26_class
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH -t 06:00:00
#SBATCH -o results/logs/%x-%j.out
# M4 benchmark: gradient parity, then ours vs gsplat on every scene (skips finished runs),
# then per-iteration profiling on the first scene. Usage:
#   sbatch greatlakes/bench.sbatch <iters> <images> <scene> [<scene> ...]
set -e
cd "$SLURM_SUBMIT_DIR"
source greatlakes/env.sh
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
iters=$1; images=$2; shift 2
KEEP_PLY=${KEEP_PLY:-"$1 bonsai bicycle"}   # first scene is profiled
[ -f results/grad_parity.json ] || python scripts/grad_parity.py
for scene in "$@"; do
  for backend in cuda gsplat; do
    tag="${scene}_${backend}_${iters}_${images}"
    if [ -f "results/bench/$tag.json" ]; then echo "skip $tag"; continue; fi
    echo "=== $tag $(date)"
    python -m gs.train "data/360_v2/$scene" --images "$images" --iters "$iters" --backend "$backend" \
      --out "outputs/$tag" --result-json "results/bench/$tag.json" 2>&1 | grep -v '"iter"' || echo "FAILED $tag"
    # Keep .ply files only where the viewer/profiler needs them (each is 0.3-1 GB).
    case " $KEEP_PLY " in *" $scene "*) [ "$backend" = cuda ] || rm -f "outputs/$tag/point_cloud.ply" ;;
      *) rm -f "outputs/$tag/point_cloud.ply" ;; esac
  done
done
first=$1
prof="results/profile_${first}_${iters}_${images}.json"
[ -f "$prof" ] || python scripts/profile_render.py "outputs/${first}_cuda_${iters}_${images}/point_cloud.ply" \
  "data/360_v2/$first" --images "$images" --out "$prof"
python scripts/make_table.py
