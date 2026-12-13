# Slurm account for every job; override with `make bench SLURM_ACCOUNT=...`.
SLURM_ACCOUNT ?= cse584f26_class
SCENES ?= garden bicycle stump room counter kitchen bonsai
ITERS ?= 7000
IMAGES ?= images_4
SBATCH = sbatch -A $(SLURM_ACCOUNT)
SRUN_CPU = srun -A $(SLURM_ACCOUNT) -p standard -c 4 --mem 16G -t 00:30:00

.PHONY: test test-gpu data bench table

test:            ## CPU tests on a compute node
	$(SRUN_CPU) bash -c 'source greatlakes/env.sh && python -m pytest -q tests -m "not cuda"'

test-gpu:        ## all tests, including CUDA parity, on a V100
	$(SBATCH) --wait greatlakes/gpu_test.sbatch

data:            ## Mip-NeRF 360 subset (images_4, images_8, sparse), about 2 GB
	python scripts/download_mipnerf360.py --out data/360_v2

bench:           ## train + evaluate ours and gsplat on $(SCENES), then render the table
	$(SBATCH) --wait greatlakes/train.sbatch $(foreach s,$(SCENES),$(s):cuda:$(ITERS):$(IMAGES) $(s):gsplat:$(ITERS):$(IMAGES))
	python scripts/make_table.py

table:           ## re-render results/benchmark.md from results/bench/*.json
	python scripts/make_table.py
