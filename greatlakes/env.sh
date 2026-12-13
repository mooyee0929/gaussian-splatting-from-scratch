# Source from a Slurm job: modules + venv for building and running.
module load gcc/13.2.0 cuda/12.6.3 >/dev/null 2>&1
source "$HOME/venvs/cv/bin/activate"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-7.0;8.6}"
export MAX_JOBS="${SLURM_CPUS_PER_TASK:-4}"
# The venv's base interpreter has no development headers; use the python/3.12.1 module's.
export CPATH="/sw/pkgs/arc/python/3.12.1/include/python3.12${CPATH:+:$CPATH}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
module load node.js/22.14.0 >/dev/null 2>&1 || true   # for tests/test_viewer.py
