#!/bin/bash
# Export trained runs for the static viewer: viewer/scenes/<scene>.splat + .cameras.json + index.json.
# Usage: scripts/make_viewer_scenes.sh <outputs/run1> [<outputs/run2> ...]   (run on a compute node)
set -e
names=()
for run in "$@"; do
  scene=$(basename "$run" | cut -d_ -f1)
  python -m gs.cli export "$run/point_cloud.ply" "viewer/scenes/$scene.splat" \
    --max-count 600000 --scene "data/360_v2/$scene"
  names+=("\"$scene\"")
done
(IFS=,; echo "[${names[*]}]") > viewer/scenes/index.json
cat viewer/scenes/index.json
