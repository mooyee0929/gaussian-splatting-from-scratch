#!/bin/bash
# Block until a Slurm job ends, without polling squeue: a tiny dependent job with --wait.
# Usage: scripts/wait_job.sh <jobid>
exec sbatch --wait -A "${SLURM_ACCOUNT:-cse584f26_class}" -p standard -c 1 --mem 100M -t 00:01:00 \
  -J wait -o /dev/null --dependency=afterany:"$1" --wrap true
