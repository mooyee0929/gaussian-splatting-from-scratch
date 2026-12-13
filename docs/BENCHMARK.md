# Benchmark protocol

Numbers live in `results/benchmark.md`, generated from `results/bench/*.json` by
`scripts/make_table.py`. Reproduce with `make data && make bench` (Slurm; set
`SLURM_ACCOUNT`), or for one run:

```
python -m gs.train data/360_v2/garden --images images_4 --iters 30000 --backend cuda \
    --out outputs/garden --result-json results/bench/garden_cuda_30000_images_4.json
```

## What is compared

`ours (CUDA)` and `gsplat 1.5.3` run inside the same training loop (`gs/train.py`) with the
same initialisation, densification (`gs/densify.py`), optimiser, learning rates, loss,
camera order and seed. Only `render()` differs, so the comparison isolates the renderer:
projection, SH evaluation, binning, rasterization and their backward passes. gsplat is
called with `near_plane=0.2`, `packed=False`, dense SH coefficients.

This is not a comparison against gsplat's own trainer (`simple_trainer.py`, which has
other defaults), nor a reproduction of the paper's numbers.

## Data and split

- Mip-NeRF 360, the 7 public scenes: bicycle, garden, stump (outdoor); room, counter,
  kitchen, bonsai (indoor). Downloaded by `scripts/download_mipnerf360.py`, which pulls only
  `images_4`, `images_8`, `sparse/` and `poses_bounds.npy` (about 2.6 GB) from the 12.5 GB zip.
- Every 8th image (sorted by name) is a test view; the rest train.
- All scenes use `images_4` (about 1240-1300 x 820-840 outdoor, 780 x 520 indoor). The paper uses
  `images_4` outdoor but `images_2` indoor, so indoor numbers here are at half the paper's
  resolution.

## Schedules

- **30k**: the paper's schedule: densify every 100 iterations from 500 to 15k, opacity reset
  every 3k, SH degree +1 every 1k, position learning rate decayed exponentially over 30k.
- **7k**: a compressed schedule for quick comparisons: densification stops at 3.5k and the
  position learning rate decays over 7k. This is not the paper's "7k" column, which
  evaluates the 30k schedule at iteration 7k.

## Metrics

PSNR, SSIM (11x11 Gaussian window, as in 3DGS) and LPIPS (VGG, inputs scaled to [-1, 1]) on
test views at training resolution, black background, renders clamped to [0, 1]. Train time
is wall time of the loop on one V100-PCIE-16GB, excluding data loading and evaluation. FPS is
the forward render rate over the test views including Python overhead; it varies by about
+-20% between nodes of the same type.

## Known differences from the original 3DGS implementation

- No exposure compensation, no random background, no anti-aliasing.
- Densification uses the screen-space gradient scaled to NDC, the paper's threshold 2e-4.
- The CUDA backward ignores gradient through the 0.99 alpha clamp (zero), matching autograd.
