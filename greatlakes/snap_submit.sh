#!/bin/bash
# Submit a Slurm job from a frozen copy of the code, so later edits cannot change a running sweep.
# Usage: greatlakes/snap_submit.sh [--ref <commit>] <sbatch args...>
#   --ref: snapshot that commit (plus the sweep runner from the working tree) instead of the
#          working tree. Results and logs still land in this repo's results/ (symlinked).
set -e
ROOT=$(cd "$(dirname "$0")/.." && pwd)
SNAPS=/scratch/cse584f26_class_root/cse584f26_class/$USER/gs_snaps
ref=""
if [ "$1" = "--ref" ]; then ref=$2; shift 2; fi
id=$(date +%Y%m%d-%H%M%S)-$(git -C "$ROOT" rev-parse --short "${ref:-HEAD}")${ref:+-ref}
dst=$SNAPS/$id
mkdir -p "$dst/results"
if [ -n "$ref" ]; then
  git -C "$ROOT" archive "$ref" gs scripts greatlakes tests viewer pyproject.toml setup.py | tar -x -C "$dst"
  cp "$ROOT/scripts/run_sweep.py" "$dst/scripts/"
  cp "$ROOT/greatlakes/improve.sbatch" "$dst/greatlakes/"
else
  rsync -a --exclude __pycache__ "$ROOT"/{gs,scripts,greatlakes,tests,viewer,pyproject.toml,setup.py} "$dst"/
  git -C "$ROOT" diff HEAD > "$dst/uncommitted.diff"
fi
ln -s "$ROOT/data" "$dst/data"
ln -s "$ROOT/results/improve" "$dst/results/improve"
ln -s "$ROOT/results/logs" "$dst/results/logs"
# The Slurm log goes to a real directory on scratch: job 960058 died at start (exit 0:53, no log)
# when Slurm could not open its output through the results/logs symlink into /home. The job
# script copies its log into results/logs when it ends. Pass --wait to block until the job ends
# (sbatch then exits non-zero if the job failed).
mkdir -p "$dst/logs"
cd "$dst"
echo "snapshot $dst  logs $dst/logs/"
exec sbatch --output="$dst/logs/slurm-%x-%j.out" \
  --export=ALL,GS_SNAPSHOT=$id,GS_SNAP_DIR=$dst,TORCH_EXTENSIONS_DIR=$dst/.torch_ext "$@"
