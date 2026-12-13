# gaussian-splatting-from-scratch

<p align="center">
  <img src="assets/orbit_garden.webp" alt="Orbit around the garden scene, rendered by this repo's CUDA renderer" width="480">
  <br>
  <sub><i>garden</i> (Mip-NeRF 360), 30k-iteration model, rendered by this repo's CUDA renderer along an orbit around the capture.
  Data: Mip-NeRF 360, Barron et al., CVPR 2022.</sub>
</p>

3D Gaussian Splatting written from scratch, without an existing rasterizer:
- a readable PyTorch reference renderer, whose autograd gradients are the ground truth;
- a CUDA projection + tile rasterizer with handwritten backward passes, checked against that reference;
- the full training pipeline (SfM initialisation, clone/split/prune densification, opacity reset, L1 + SSIM).

It is benchmarked against [gsplat](https://github.com/nerfstudio-project/gsplat) 1.5.3 inside the *same* training loop, so any difference comes from the renderer alone.

## Results at a glance

All 7 public Mip-NeRF 360 scenes at `images_4`, every 8th image held out, one V100-PCIE-16GB.
Means over the 7 scenes, from [`results/benchmark.md`](results/benchmark.md):

| schedule | renderer | PSNR ↑ | SSIM ↑ | LPIPS ↓ | train min | FPS |
|---|---|---|---|---|---|---|
| 30k | **ours (CUDA)** | **27.65** | 0.839 | 0.237 | 19.5 | 126 |
| 30k | gsplat 1.5.3 | 27.52 | 0.840 | 0.235 | 19.3 | 125 |
| 7k | ours (CUDA) | 26.63 | 0.796 | 0.300 | 2.3 | 239 |
| 7k | gsplat 1.5.3 | 26.75 | 0.799 | 0.296 | 2.3 | 231 |

- **Quality.** The two renderers are level at 30k. At 7k gsplat is slightly ahead on 6 of 7 scenes.
- **Speed.** On garden at 30k (5.36M Gaussians, 1297×840), forward rendering takes 17.2 ms for both. Forward + backward takes 36.4 ms for ours and 34.1 ms for gsplat.
- **Correctness.** The CUDA gradients match PyTorch autograd to at most 3.8e-6 of the reference gradient's magnitude (20k Gaussians, SH degree 3).

## Orbits

Every frame below comes from this repo's CUDA renderer, using a trained 30k model. The path is a smoothed orbit at the height and distance of the capture cameras ([`scripts/render_orbit.py`](scripts/render_orbit.py)).

| garden | bicycle |
|---|---|
| <img src="assets/orbit_garden.webp" width="400" alt="garden orbit"> | <img src="assets/orbit_bicycle.webp" width="400" alt="bicycle orbit"> |
| **bonsai** | **counter** |
| <img src="assets/orbit_bonsai.webp" width="400" alt="bonsai orbit"> | <img src="assets/orbit_counter.webp" width="400" alt="counter orbit"> |

<sub>Data: Mip-NeRF 360, Barron et al., CVPR 2022.</sub>

## Held-out views: ground truth vs ours vs gsplat

The first held-out test view of four scenes, cropped at training resolution with no resampling.
The images were never seen in training.

<img src="assets/compare_crops.jpg" alt="Ground truth, ours and gsplat on held-out views, native-resolution crops" width="100%">

<details>
<summary>All 7 scenes, full frames (downscaled)</summary>

<img src="assets/compare_all_scenes.jpg" alt="Ground truth, ours and gsplat on the first held-out view of every scene" width="100%">
</details>

<sub>Data: Mip-NeRF 360, Barron et al., CVPR 2022. The PSNR quoted beside each scene is the test-set mean from <code>results/bench/</code>, not that of the single frame shown.</sub>

## Quality per scene

Each dot is the PSNR difference, ours − gsplat, for one scene and schedule. Dots right of the dashed line mean ours is higher.
Each configuration ran with one seed. Run-to-run variance was not measured, so differences of a few tenths of a dB are not evidence either way.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/psnr_vs_gsplat_dark.png">
  <img src="assets/psnr_vs_gsplat_light.png" alt="Per-scene PSNR difference between ours and gsplat at 7k and 30k" width="720">
</picture>

| scene (30k) | PSNR ours / gsplat | SSIM ours / gsplat | LPIPS ours / gsplat | Gaussians ours / gsplat |
|---|---|---|---|---|
| bicycle | 24.00 / 24.20 | 0.692 / 0.703 | 0.329 / 0.315 | 5.65M / 5.83M |
| garden | 26.84 / 26.78 | 0.845 / 0.846 | 0.175 / 0.171 | 5.36M / 5.48M |
| stump | 24.28 / 24.33 | 0.673 / 0.676 | 0.364 / 0.360 | 4.99M / 4.95M |
| room | 29.22 / 29.02 | 0.906 / 0.904 | 0.258 / 0.256 | 1.00M / 1.05M |
| counter | 27.39 / 27.32 | 0.882 / 0.882 | 0.227 / 0.225 | 0.91M / 0.93M |
| kitchen | 30.60 / 30.63 | 0.934 / 0.933 | 0.123 / 0.123 | 1.69M / 1.74M |
| bonsai | 31.20 / 30.36 | 0.940 / 0.936 | 0.186 / 0.195 | 1.29M / 1.29M |

The 7k rows, train times, FPS and peak memory are in [`results/benchmark.md`](results/benchmark.md). The protocol is in [`docs/BENCHMARK.md`](docs/BENCHMARK.md).

## Training

Both renderers trace almost the same curves on garden: training-view PSNR on the left, number of Gaussians as densification runs on the right.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/training_garden_dark.png">
  <img src="assets/training_garden_light.png" alt="Training-view PSNR and Gaussian count over 30k iterations on garden, ours vs gsplat" width="720">
</picture>

## Speed

**Rendering.** The cost is in the projection stage: running projection in PyTorch with our CUDA rasterizer is 5.8× slower in forward than the all-CUDA path. Its backward is 18× slower (642.5 vs 36.4 ms).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/render_time_dark.png">
  <img src="assets/render_time_light.png" alt="Per-view render time: ours, gsplat, and PyTorch projection with CUDA raster" width="720">
</picture>

**Training step.** The first profile showed the renderer wasn't the bottleneck: the SSIM loss took 214 ms of a 240 ms step. Rewriting SSIM as a separable blur cut the step to 38 ms; the loss value is unchanged. gsplat in the same loop takes 34 ms.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/train_step_dark.png">
  <img src="assets/train_step_light.png" alt="Training step time before and after the separable SSIM rewrite" width="720">
</picture>

## Correctness

**Gradient parity.** The CUDA path (projection + rasterizer, every backward handwritten) is compared against PyTorch autograd through the reference renderer, in float32. The table shows `max |cuda − ref| / max |ref|` per parameter:

| Gaussians | image | forward max abs err | means | scales | quats | opacities | SH dc | SH rest |
|---|---|---|---|---|---|---|---|---|
| 200 | 64×48 | 6.9e-07 | 4.0e-07 | 2.0e-07 | 5.8e-07 | 3.5e-07 | 4.8e-07 | 4.3e-07 |
| 2,000 | 160×120 | 1.1e-06 | 4.0e-07 | 3.7e-07 | 7.0e-07 | 3.7e-07 | 7.9e-07 | 5.9e-07 |
| 20,000 | 320×240 | 6.1e-06 | 3.8e-06 | 2.1e-06 | 9.4e-07 | 1.7e-06 | 6.6e-07 | 6.4e-07 |

The reference renderer is itself checked against a literal per-pixel compositing loop and a float64 `gradcheck`. The test list is in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md#tests).

**Single-image overfit (M1).** 20k random Gaussians are fit to one photo through a fixed camera (ground truth left, fit right). After 2,000 iterations the fit reaches 44.5 dB PSNR, at 4.1 ms per iteration with the CUDA renderer and 34.1 ms with the PyTorch reference.

<img src="results/overfit_cuda.png" alt="Single-image overfit: ground truth left, CUDA fit right" width="720">

## How it works

```
GaussianModel (means, log-scales, quats, opacity logits, SH)
  → projection + SH colour   gs/projection.py, gs/sh.py      (PyTorch reference)
                             gs/csrc/projection.cu           (CUDA, handwritten backward)
  → tile rasterizer          gs/rasterize_ref.py             (PyTorch reference)
                             gs/csrc/rasterizer.cu           (CUDA, handwritten backward)
  → loss 0.8·L1 + 0.2·(1 − SSIM)                gs/losses.py
  → Adam; clone / split / prune / opacity reset  gs/densify.py
```

- **Rasterizer.** 16×16 tiles. One 64-bit key per (tile, Gaussian) holds the tile id and the depth; one CUB radix sort orders them; front-to-back compositing runs in shared memory.
- **Backward pass.** It walks each tile back to front, recovering transmittance by division. Gradients are reduced with warp shuffles, so each tile issues one `atomicAdd` per Gaussian, not one per pixel.
- **Backends.** `--backend` selects `ref` (all PyTorch), `cuda_raster` (PyTorch projection, CUDA raster), `cuda` (all CUDA) or `gsplat` (comparison only). The training loop and densification are shared by all four.

Design decisions and conventions: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Build and use

Needs an NVIDIA GPU, the CUDA toolkit and PyTorch.

```bash
pip install --no-build-isolation ".[eval,dev]"       # builds the CUDA extension gs._C
python scripts/download_mipnerf360.py --out data/360_v2   # images_4, images_8, sparse/ (about 2.6 GB)

gs train data/360_v2/garden --images images_4 --iters 30000 --out outputs/garden
gs render outputs/garden/point_cloud.ply data/360_v2/garden --out renders/garden
gs export outputs/garden/point_cloud.ply garden.splat --scene data/360_v2/garden

python -m pytest -q tests                  # CUDA tests need a GPU; -m "not cuda" for CPU only
python scripts/render_orbit.py outputs/garden/point_cloud.ply data/360_v2/garden --out frames/garden
python scripts/make_readme_figures.py --frames frames   # rebuilds everything in assets/
```

The benchmark used Slurm on Great Lakes: `make bench ITERS=30000` and `make table`, with the scripts in `greatlakes/`.

## Limitations

- **7k schedule.** gsplat is slightly ahead on 6 of 7 scenes, 26.75 vs 26.63 dB on average. The candidate causes (gsplat's alpha clamp, tighter bounds and Jacobian clamp) have not been tested.
- **One seed per configuration.** Run-to-run variance was not measured, so per-scene differences of a few tenths of a dB may be noise.
- **Indoor resolution.** Indoor scenes run at `images_4` (780×520), half the resolution the original paper uses for them, so indoor numbers are not directly comparable to the paper.
- **Not a reproduction.** This is not a reproduction of the paper's numbers or of gsplat's own trainer. There is no exposure compensation, random background or anti-aliasing.
- **Viewer.** The static WebGL2 viewer in `viewer/` has never been opened in a browser. Only its decode and sort code is tested, through Node. It is not deployed to GitHub Pages yet.
- **Docker.** The `Dockerfile` has not been built. Great Lakes has no Docker.

## Credits

- **Data.** Mip-NeRF 360: J. T. Barron, B. Mildenhall, D. Verbin, P. P. Srinivasan, P. Hedman, *Mip-NeRF 360: Unbounded Anti-Aliased Neural Radiance Fields*, CVPR 2022. Every image and render in this README is from or derived from that dataset, used here for research benchmarking.
- **Method.** B. Kerbl, G. Kopanas, T. Leimkühler, G. Drettakis, *3D Gaussian Splatting for Real-Time Radiance Field Rendering*, SIGGRAPH 2023.
- **Comparison.** [gsplat](https://github.com/nerfstudio-project/gsplat) 1.5.3 (Apache-2.0), used only as the comparison renderer.

The original project plan and milestones, in Traditional Chinese, are in [`docs/PLAN.zh-TW.md`](docs/PLAN.zh-TW.md).
