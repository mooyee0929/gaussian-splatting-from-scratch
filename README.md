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

**After the [improvements](#improvements)** (opt-in flags, measured over 7 scenes × 3 seeds):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/improve_summary_dark.png">
  <img src="assets/improve_summary_light.png" alt="Before/after: 7k training time 137.9 to 75.8 s, +0.059 dB from the gsplat footprint, garden 1328 to 452 MB and 2.1 to 2.4 times faster rendering at 66% pruned" width="900">
</picture>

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

## Phone-captured scene

<p align="center">
  <img src="assets/orbit_phone.webp" alt="Orbit around a phone-captured indoor scene: a laundry basket, a suitcase and bags on a wooden floor, rendered by this repo's CUDA renderer" width="480">
  <br>
  <sub>A phone-captured indoor scene, 30k iterations, rendered by our CUDA renderer along an orbit at the height and distance of the capture cameras.</sub>
</p>

This scene is not from a benchmark. It is 38 photos taken with an iPhone 15 Plus main camera in two loops around a few objects on a floor. The camera poses come from [sfm-from-scratch-cpp](https://github.com/mooyee0929/sfm-from-scratch-cpp) and not from COLMAP. The full chain:
- **Poses and points.** Our incremental SfM ran on the photos at 1600×1200, with no calibration (EXIF focal prior, focal and k1 refined in BA). It used the fast configuration with shared intrinsics and registered 38/38 photos, with 34,600 points and 0.49 px reprojection error. Its poses are within a median 0.08° of COLMAP's.
- **Scene folder.** COLMAP's undistorter turned that model into a PINHOLE scene at 1585×1189 (`sparse/0`, `images/`). Training uses `images_2` at 792×594.
- **Training.** 30k iterations with the exact speed flags and the gsplat footprint, `--sh-split --adam fused --ssim fused --bbox gsplat` ([`greatlakes/phone.sbatch`](greatlakes/phone.sbatch)). Every 8th photo is held out, which leaves 33 training views and 5 test views.

| test views | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Gaussians | train time | FPS |
|---|---|---|---|---|---|---|
| 5 held-out photos | 21.53 | 0.722 | 0.340 | 490k | 4.7 min | 462 |

It ran on one V100-PCIE-16GB, with 1.1 GB peak memory. FPS is forward rendering at 792×594. Raw numbers: [`results/phone/scene1_30k.json`](results/phone/scene1_30k.json).

<img src="assets/phone_compare.jpg" alt="Three held-out photos of the phone scene next to our renders from the same cameras, labelled with per-view PSNR of 21.3, 24.0 and 21.8 dB" width="100%">

**Reading these numbers.** The PSNR is 6–10 dB below the Mip-NeRF 360 indoor scenes above (27.4–31.2 dB), and the two are not comparable:
- **Fewer views.** This capture has 33 training views, while those scenes have 125–311 images.
- **Uncontrolled capture.** The photos are hand-held, with the phone's automatic exposure.
- **A test view at the start of the loop.** The first test view, IMG_1236, is also the first photo of the loop. Its render has floaters in the near foreground and on the clutter at the left edge.

The flag combination is also untested for accuracy. `--bbox gsplat` was measured on its own, and so were the exact speed flags, but the Improvements section never ran them together. One seed.

Reproducing: `python scripts/phone_demo.py undistort ...` in sfm-from-scratch-cpp, then `SCENE=... OUT=... sbatch greatlakes/phone.sbatch` and `python scripts/make_phone_figures.py --scene ... --model ... --frames ...`.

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

## Improvements

Every change is an opt-in `gs.train` flag; with no flags, training is the baseline above. Every number below is paired against that baseline on the same scene and seed. All 7 scenes were run with 3 seeds each at the 7k schedule on a V100. Intervals are 95% hierarchical bootstrap CIs over scenes and seeds. The seed noise floor, the pooled per-scene standard deviation of the baseline over seeds, is 0.061 dB PSNR, 0.0011 SSIM and 0.0010 LPIPS. Raw runs are in [`results/improve/runs/`](results/improve/runs); [`results/improve/accuracy_7k.md`](results/improve/accuracy_7k.md) has the summary table.

**Before → after**

| dimension | before (baseline) | after | change | flag |
|---|---|---|---|---|
| training time, 7k iters (mean of 7 scenes) | 137.9 s | 75.8 s | **1.82× faster** (−62.1 s [−81.4, −44.7]); PSNR +0.006 dB [−0.040, +0.046] | `--sh-split --adam fused --ssim fused` |
| training step, garden 30k (5.36M Gaussians) | 85.3 ms | 47.4 ms | **1.80× faster**; peak memory 7.58 → 6.06 GB | same |
| accuracy, 7k | 26.653 dB | 26.712 dB | **+0.059 dB [+0.005, +0.113]**, 6/7 scenes; SSIM +0.0016, LPIPS −0.0024 | `--bbox gsplat` |
| model size / render FPS, 30k | 100% of Gaussians | 34% | **2.9× smaller, 2.1–2.4× faster rendering**, PSNR −0.05 to 0.00 dB on 4 scenes | `scripts/prune_finetune.py` (66%) |

### Accuracy: why gsplat leads at 7k

With 3 seeds, gsplat's lead is real. Its renderer is ahead by +0.107 dB [+0.072, +0.145] and better on 7/7 scenes. The original one-seed comparison had it ahead on 6/7. Each suspect was tested on its own:

| flag | ΔPSNR (dB) [95% CI] | scenes better | ΔSSIM | ΔLPIPS | Δ#Gaussians |
|---|---|---|---|---|---|
| gsplat renderer (reference) | +0.107 [+0.072, +0.145] | 7/7 | +0.0026 | −0.0033 | +4% |
| `--alpha-max 0.999` (gsplat's clamp) | −0.016 [−0.075, +0.027] | 4/7 | −0.0002 | +0.0001 | 0% |
| `--bbox gsplat` (opacity-aware per-axis footprint) | **+0.059 [+0.005, +0.113]** | 6/7 | +0.0016 [+0.0008, +0.0026] | −0.0024 [−0.0033, −0.0015] | +3% |
| both | +0.050 [−0.001, +0.104] | 5/7 | +0.0008 | −0.0014 | +3% |
| `--absgrad --grad-threshold 0.0008` (AbsGS) | +0.212 [−0.072, +0.538] | 4/7 | **+0.0202** [+0.0001, +0.0437] | **−0.0223** [−0.0477, −0.0000] | **−28%** |
| `--filter3d` (Mip-Splatting 3D filter) | −0.170 [−0.240, −0.108] | 0/7 | −0.0072 | +0.0082 | −6% |
| `--exposure` (3 outdoor scenes only) | −1.136 [−1.424, −0.817] | 0/3 | −0.0130 | −0.0023 | −1% |

- **The alpha clamp has no effect.** Raising it from 0.99 to 0.999 is within noise.
- **The Jacobian clamp has no effect here.** It can't matter on this data: gsplat's asymmetric limits use `cx`, and every scene has `cx = w/2` exactly (COLMAP PINHOLE, scaled with the image). So it is identical to ours, and it was not run.
- **The tile footprint explains about half the gap.** gsplat's footprint is opacity-aware and per-axis. Our paper-style square `3σ` footprint cuts off the tails of large, opaque splats; the test `test_gsplat_bbox_is_lossless_and_paper_bbox_truncates` shows this. The other ~0.05 dB is not explained by anything tested here.
- **AbsGS** densifies on per-pixel absolute gradients. It ends with 28% fewer Gaussians, trains about 19 s faster, and improves SSIM and LPIPS by about 18–22× the noise floor. Its PSNR effect depends on the scene: +1.00 on stump, +0.49 on bicycle and +0.42 on garden, but −0.26 on room and −0.13 on bonsai. Its threshold is gsplat's default and was not tuned per scene.

<img src="assets/improve_absgs_crops.jpg" alt="Held-out crops: ground truth, baseline and AbsGS on stump, where AbsGS is sharper, and room, where it is worse" width="820">

The effect depends on the scene. On stump, AbsGS recovers foliage that the baseline blurs. On room, it is worse than the baseline around the speaker and cabinet edges. Each crop is the 420×280 window where the two models differ most in that direction; the caption gives the metrics over all test views.

- **The tile footprint can be seen in a render.** Its average effect is small, but on the view where it is largest, the baseline's square 3σ footprint cuts off the tail of a large, opaque splat along the cabinet edge, and the edge smears. The opacity-aware footprint renders it straight. This is the view with the largest gain, not a typical one: across all views of all scenes the mean is +0.06 dB.

<img src="assets/improve_bbox_crop.jpg" alt="Counter crop: ground truth, baseline, bbox gsplat and an error-difference map showing the cabinet edge fixed" width="900">

- **The Mip-Splatting 3D filter** costs 0.17 dB on every scene. That is expected when test views have the same scale as training: the filter only pays off when zooming out or rendering at another resolution, which this benchmark does not test.
- **Exposure compensation** learns a per-training-image affine colour correction. It hurts, because test views are rendered without any correction, and some of the scene's colour ends up in the per-image transforms. Making it work needs test-time fitting of the exposure on part of each test image; that was not done.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/improve_accuracy_dark.png">
  <img src="assets/improve_accuracy_light.png" alt="Paired differences in PSNR, SSIM and LPIPS against the baseline for every flag, with 95% CIs" width="820">
</picture>

### Training speed

I profiled the full training step (render, loss, backward, densification statistics, Adam) on the 30k garden and bonsai models; [`scripts/profile_improve.py`](scripts/profile_improve.py) does this, with medians over 140 steps. I also took an nsys kernel summary.

The rasterizer was not the main cost:
- A `torch.cat` of the SH coefficients took 14% of GPU time.
- Adam took 27 ms of the 85 ms step on garden.
- The SSIM loss forward took 5 ms.

The four changes:
- **`--sh-split`:** projection reads `sh0` and `shN` in place, so there is no concatenation. The values are identical.
- **`--adam fused`:** uses torch's fused Adam, with the same update.
- **`--ssim fused`:** a CUDA SSIM kernel (separable 11-tap window in shared memory, analytic backward). It matches the PyTorch loss to float precision; see `test_fused_ssim_value_and_gradient`.
- **`--adam selective`:** a sparse Adam, in the style of Taming 3DGS, that updates only Gaussians visible in the view.

| config | garden 30k step (ms) | bonsai 30k step (ms) | 7k accuracy ΔPSNR |
|---|---|---|---|
| baseline | 85.3 | 24.6 | ref |
| `--sh-split` | 71.8 | 21.4 | (exact) |
| `--adam fused` | 70.1 | 20.9 | (exact) |
| `--ssim fused` | 76.1 | 21.1 | (exact) |
| **exact: all three** | **47.4** (1.80×) | **14.3** (1.72×) | +0.006 [−0.040, +0.046] |
| fast: split + `--adam selective` + fused SSIM | 41.0 (2.08×) | 12.5 (1.97×) | **−0.371 [−0.599, −0.229]**, 0/7 scenes |
| gsplat renderer, same loop | 82.8 | 23.6 | +0.107 |

End to end at 7k, the exact set trains in 75.8 s against 137.9 s, with accuracy unchanged. Sparse Adam is a further 13% faster but **costs 0.37 dB**, because the moments of hidden Gaussians stop decaying, so it is not recommended at this schedule.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/improve_speed_dark.png">
  <img src="assets/improve_speed_light.png" alt="Training step time per configuration on garden and bonsai 30k models" width="720">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/improve_pareto_time_dark.png">
  <img src="assets/improve_pareto_time_light.png" alt="Pareto of test PSNR against 7k training time for every flag" width="720">
</picture>

**What did not change.** The rasterizer backward kernel is now the largest single kernel: 12 ms of the 47 ms garden step. It was left alone. It already sums each Gaussian's gradient across the warp with shuffles, accumulates in shared memory, and issues one global atomic per Gaussian per tile batch, so warp-level reduction would add nothing. A per-Gaussian backward pass would be the next step. The depth/tile sort already sorts only the bits in use (32 + ⌈log2 tiles⌉), and it takes 3% of GPU time. All existing tests and the new ones pass: forward and gradient parity against the reference for every changed kernel, and the analytic AbsGS gradient against per-pixel autograd.

### Memory and FPS: pruning

[`scripts/prune_finetune.py`](scripts/prune_finetune.py) scores each Gaussian by its total blending weight `Σ α·T` over all training views, Mini-Splatting style. It reads the score off the rasterizer's colour gradient in one pass per view. It then removes the lowest fraction and fine-tunes for 3k iterations. The control (ratio 0) gets the same 3k iterations.

| scene (30k) | Gaussians | PSNR, 0% | PSNR, 50% | PSNR, 66% | PSNR, 80% | PSNR, 90% | FPS 0% → 66% |
|---|---|---|---|---|---|---|---|
| garden | 5.36M | 26.86 | 26.88 | 26.86 | 26.48 | 25.41 | 47 → 114 |
| bicycle | 5.65M | 24.08 | 24.08 | 24.08 | 24.07 | 23.87 | 46 → 109 |
| bonsai | 1.29M | 31.34 | 31.34 | 31.29 | 30.79 | 29.23 | 165 → 363 |
| counter | 0.91M | 27.47 | 27.47 | 27.44 | 27.21 | 26.54 | 196 → 409 |

Up to two thirds of the Gaussians can go at a cost of at most 0.05 dB. The model gets 2.9× smaller (garden 1.33 GB → 452 MB) and renders 2.1–2.4× faster. Past 80%, quality falls off quickly, except on bicycle.

<img src="assets/improve_prune_crops.jpg" alt="Held-out crops of garden and bonsai at 0, 66 and 80 percent pruned, labelled with PSNR, size and FPS" width="900">

At 66% the crops look the same as the unpruned model. At 80%, garden loses the roof edge and fine foliage, and bonsai loses detail on the keyboard behind it. Each crop is the 420×280 window where 80% pruning loses the most. Below, the garden orbit unpruned (left) and with 66% of the Gaussians removed (right):

<img src="assets/improve_prune_orbit.webp" alt="Garden orbit, unpruned on the left and 66 percent pruned on the right" width="804">

These pruned models were re-made from the 30k checkpoints with the same pruning and 3k-iteration fine-tune; [`greatlakes/visuals.sbatch`](greatlakes/visuals.sbatch) saves them. They reproduce the table's PSNR to 0.01 dB and its FPS to within 1 ([`prune_*30k_visual.json`](results/improve)). [`scripts/make_improve_visuals.py`](scripts/make_improve_visuals.py) builds every image in this section from saved renders.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/improve_prune_dark.png">
  <img src="assets/improve_prune_light.png" alt="Pareto of PSNR against model size and render FPS for 0 to 90 percent pruning on four scenes" width="820">
</picture>

### Limitations of these measurements

- **Flags were tested one at a time.** The combination of `--bbox gsplat`, AbsGS and the exact speed set was not run, so its effect is not claimed.
- **Timing differences between jobs.** Runs came from several Slurm jobs and nodes, all V100-PCIE-16GB. `--alpha-max 0.999` cannot change speed, yet it shows −5.5 s, so time differences under about 6 s are not meaningful. The speed claims rest on the in-process profile, which interleaves all configurations on one GPU, and on the ~60 s end-to-end difference.
- **The speed gains also apply to gsplat.** Most of the speed-up is in our training loop (SH concat, Adam, SSIM), not in the rasterizer kernels. The gsplat comparison runs through the same loop, so gsplat would gain from the Adam and SSIM changes too. "2× faster than gsplat" would not be a fair renderer-to-renderer claim, and it is not made.
- **Pruning was run with one seed per ratio.** It was applied to the 30k models, whose seed noise was not measured; the 7k noise floor is 0.06 dB.
- **Exposure compensation and the 3D filter** were evaluated only the way this benchmark measures quality: same-scale test views, with no test-time exposure fit. They target cases this benchmark does not cover.
- **Two early runs had compile time in their timings.** In `base_bicycle_s1` and `gsplat_bicycle_s1`, train time included a one-off CUDA extension build. Their accuracy is used; their times are excluded.
- **Reproducing.** `greatlakes/snap_submit.sh greatlakes/improve.sbatch results/improve/lists/<list>.txt` runs a list from a frozen copy of the code. Then `python scripts/summarize_improve.py` and `python scripts/make_improve_figures.py` rebuild the tables and charts.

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

### Web viewer

`viewer/` is a static WebGL2 page. It reads the 32-byte `.splat` files that `gs export` writes and draws
the Gaussians as depth-sorted instanced quads.

```bash
scripts/make_viewer_scenes.sh outputs/garden outputs/bicycle outputs/bonsai   # viewer/scenes/*.splat
cd viewer && python3 -m http.server 8765                                     # open http://localhost:8765
```

Controls: drag to orbit, right-drag or shift-drag to pan, wheel to zoom the lens, shift-wheel to move the
camera, keys 1–9 for training cameras, `h` to hide splats wider than the screen.

Opening it in a browser showed three bugs, each now fixed:

| symptom | cause | fix |
|---|---|---|
| The whole scene looked hazy, even from training cameras | The vertex shader skipped the renderer's Jacobian clamp (\|x/z\| ≤ 1.3 tan(fov/2)). Gaussians just outside the view and close to the camera became screen-wide translucent sheets: 165–938 of them per training view, against 0–16 with the clamp | Same clamp as `gs/projection.py` |
| Thin objects, such as the bicycle and the bench, were missing | Export kept the 600k *largest* Gaussians (opacity × volume), which drops the small detailed ones | Export everything by default (min opacity 0.02); `--max-count` now keeps the most opaque |
| Zooming in hit a wall of floaters | The wheel moved the camera into the near-camera floaters that 3DGS fits for each training view | The wheel changes focal length; shift-wheel still moves the camera |

<table align="center"><tr>
  <td><img src="assets/viewer_before_garden.jpg" width="400" alt="Viewer before the fixes: garden looks hazy"></td>
  <td><img src="assets/viewer_after_bicycle.jpg" width="400" alt="Viewer after the fixes: bicycle at a training camera, 4.16M Gaussians, sharp"></td>
</tr><tr>
  <td align="center"><sub>Before: garden, hazy, from the missing Jacobian clamp and the 600k-largest export</sub></td>
  <td align="center"><sub>After: bicycle at training camera 1, all 4.16M Gaussians. The blurred grass at the bottom is a near-camera floater in the trained model; our CUDA renderer shows it too</sub></td>
</tr></table>

<p align="center">
  <img src="assets/viewer_sh_degree.jpg" width="100%" alt="Bonsai test view: ground truth, our renderer with SH degree 3, and with SH degree 0">
</p>
<p align="center"><sub>Bonsai test view, rendered by our CUDA renderer. Left to right: ground truth, SH degree 3 (31.2 dB mean over the test views), SH degree 0, which is what the viewer draws (23.5 dB). Degree 0 changes colour and leaves blotches on the wall, but stays sharp.</sub></p>

The viewer draws view-independent colour only (SH degree 0). On test views, our renderer at degree 0 scores 2–8 dB
lower than at degree 3. Most of the loss is colour, not sharpness: the bonsai view drops from 31.2 to 23.5 dB and
still looks sharp. Thin foreground grass in bicycle shows needle-like artifacts off the training views; our own
renderer shows the same, so it is a property of the model.

## Limitations

- **7k schedule.** gsplat is ahead by 0.11 dB on average over 3 seeds. The tile footprint explains about half of that, and the rest is not explained; see [Improvements](#accuracy-why-gsplat-leads-at-7k).
- **Seeds.** The per-scene tables above use one seed. Across seeds, PSNR varies by 0.06 dB (standard deviation) at 7k; the [Improvements](#improvements) section uses 3 seeds.
- **Indoor resolution.** Indoor scenes run at `images_4` (780×520), half the resolution the original paper uses for them, so indoor numbers are not directly comparable to the paper.
- **Not a reproduction.** This is not a reproduction of the paper's numbers or of gsplat's own trainer. Exposure compensation and anti-aliasing exist only as opt-in flags, and neither helps on this benchmark (see [Improvements](#improvements)). There is no random background.
- **Viewer.** It has been checked by eye in one desktop browser on the Mip-NeRF 360 scenes; only its decode, sort and export code is tested automatically. It draws SH degree 0 only, sorts on the CPU (a 4M-Gaussian scene re-sorts with a short pause while orbiting), and is not deployed to GitHub Pages because the repository is private.
- **Docker.** The image is only build-tested. GitHub Actions (`.github/workflows/docker.yml`) builds it, which compiles the CUDA extension, and runs the CPU tests inside it. The runners have no GPU, so CUDA has not been run in the image, and Great Lakes has no Docker.

## Credits

- **Data.** Mip-NeRF 360: J. T. Barron, B. Mildenhall, D. Verbin, P. P. Srinivasan, P. Hedman, *Mip-NeRF 360: Unbounded Anti-Aliased Neural Radiance Fields*, CVPR 2022. Every image and render in this README, except those of the phone-captured scene, is from or derived from that dataset, used here for research benchmarking.
- **Phone-captured scene.** Photographed for this repository; its poses come from sfm-from-scratch-cpp.
- **Method.** B. Kerbl, G. Kopanas, T. Leimkühler, G. Drettakis, *3D Gaussian Splatting for Real-Time Radiance Field Rendering*, SIGGRAPH 2023.
- **Comparison.** [gsplat](https://github.com/nerfstudio-project/gsplat) 1.5.3 (Apache-2.0), used only as the comparison renderer.

The original project plan and milestones, in Traditional Chinese, are in [`docs/PLAN.zh-TW.md`](docs/PLAN.zh-TW.md).
