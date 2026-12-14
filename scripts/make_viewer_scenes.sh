#!/bin/bash
# Export trained runs for the static viewer: viewer/scenes/<scene>.splat + .cameras.json + index.json.
# Usage: scripts/make_viewer_scenes.sh <outputs/run1> [<outputs/run2> ...]   (run on a compute node)
set -e
names=()
for run in "$@"; do
  scene=$(basename "$run" | cut -d_ -f1)
  # All Gaussians (min opacity 0.02): about 130 MB for garden/bicycle, 30 MB for bonsai. Add
  # --max-count N for a smaller file; it keeps the N most opaque Gaussians.
  python -m gs.cli export "$run/point_cloud.ply" "viewer/scenes/$scene.splat" \
    --scene "data/360_v2/$scene"
  names+=("\"$scene\"")
done
(IFS=,; echo "[${names[*]}]") > viewer/scenes/index.json
cat viewer/scenes/index.json
