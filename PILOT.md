# UCC Pilot — Gradient Coverage & Cutoff Bias in 3DGS Tile Rasterization

Branch `pilot/ucc` (worktree of `gaussian-splatting-from-scratch` `main` at `4cf60ab`).
This pilot tests Candidate #4 (**Unbiased Cutoff Continuation, UCC**) from `cv-portfolio-roadmap/reports/3D 備案研究題目與方法.md`.

## Problem Statement

Tile-based 3DGS rasterization applies three hard forward/backward cutoffs (`gs/csrc/projection.cu`, `gs/csrc/rasterizer.cu`):
1. **Screen-space bound cutoff (`bbox`):** `3σ` square (`paper`) or `min(3.33, sqrt(2 log(o / alpha_min)))` (`gsplat`). Gaussians outside a tile's bounding rectangle are not binned to that tile and receive strictly zero gradient there.
2. **Minimum alpha cutoff (`ALPHA_MIN = 1/255`):** Pixel fragments with `α = o · exp(power) < 1/255` are skipped in both forward and backward passes (zero gradient, "dead" Gaussians).
3. **Early ray termination cutoff (`T_MIN = 1e-4`):** Once pixel transmittance drops below `1e-4`, all remaining Gaussians in that pixel (`contributor >= last`) receive strictly zero gradient.

## Pre-registered Two-Stage Decision Protocol

### Stage 1 — Cutoff Gradient Coverage Measurement
Run on two Mip-NeRF 360 scenes (`bicycle` outdoor, `bonsai` indoor; `images_4`) under **both initializations**:
- `colmap`: standard COLMAP SfM sparse point cloud
- `random`: uniform random point cloud within COLMAP scene bounding box (matching baseline point count; literature reports larger cutoff impact under random init)

At checkpoints `iter ∈ {0, 500, 1500, 3000, 7000}` across training cameras (without altering the optimization trajectory), compare standard 3-cutoff gradients `(bbox=3σ, α>=1/255, T>=1e-4)` against an untruncated double-transmittance reference `(bbox=6σ, α>1e-9, T>1e-30)` and three single-cutoff-relaxed ablations:
- `relax_bound`: `(6σ, α>=1/255, T>=1e-4)`
- `relax_alpha`: `(3σ, α>1e-9, T>=1e-4)`
- `relax_T`: `(3σ, α>=1/255, T>1e-30)`
- `untruncated`: `(6σ, α>1e-9, T>1e-30)`

Recorded metrics (averaged over cameras & scenes):
1. **Zero-gradient starvation rate (visible Gaussians):** fraction of projected visible Gaussians (`depth > 0.2`) that get `||∇||_2 == 0` under `std` but `||∇||_2 > 1e-12` under `untruncated`, broken down by `(bound, alpha, T_min)`.
2. **Zero-gradient starvation rate (total Gaussians)** and **relative L2 gradient bias** `||∇_untrunc - ∇_std||_2 / ||∇_untrunc||_2` on `(means2d, conics, opacities, colors)` and 3D `(means, scales, quats, opacities)`.
3. Fraction of active pixel-Gaussian intersections dropped by `α < 1/255` vs `T < 1e-4`.

**Stage-1 KILL rule:**
- If across both `colmap` and `random` initializations at early-to-mid training (`iter ≤ 3000`), visible Gaussian starvation rate is `< 5%` **and** relative L2 gradient bias `||∇_untrunc - ∇_std|| / ||∇_untrunc||` is `< 2%` -> **KILL** (cutoffs cause negligible gradient loss; no room for UCC).

### Stage 2 — Unbiased Russian-Roulette Continuation Estimator (only if Stage 1 passes)
Implement unbiased Russian-roulette / continuation backward across all cutoffs with `1/p` inverse probability weights (variance-reduced via control variate / stratified sampling), and verify:
1. **Hard gate (Unbiasedness):** On synthetic test scenes against exact untruncated double-precision reference, empirical mean over M draws has cosine similarity `> 0.99` and relative bias `< 2%`.
2. **Effectiveness (`GO`):** Over 3 seeds × 2 scenes (`bicycle`, `bonsai`) at 7k iterations, on at least one of `{random, colmap}` initialization:
   - mean paired test `ΔPSNR ≥ +0.15 dB` with 95% CI > 0,
   - mean paired `ΔLPIPS ≤ 0` (no perceptual regression),
   - wall-clock step time `< 1.5×` standard CUDA baseline.
- **KILL:** Otherwise (high MC variance harms convergence, `ΔPSNR < +0.05 dB`, LPIPS regresses, or runtime `≥ 2×` slower).


---

## Stage 1 Results (Job `998145`, 2026-12-14) — **PASS (advances to Stage 2)**

| scene | init | iter | N | per-view starve (std) | multi-view starve (std) | starve by bound | starve by alpha | starve by T_min | rel L2 bias (std) | bias bound | bias alpha | bias T_min |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| bicycle | colmap | 0 | 54275 | 8.43% | 0.30% | 0.00% | 3.57% | 0.00% | 9.17% | 9.17% | 0.88% | 9.17% |
| bicycle | colmap | 500 | 58604 | 7.91% | 0.33% | 0.01% | 3.57% | 0.28% | 5.13% | 5.11% | 0.72% | 5.12% |
| bicycle | colmap | 1500 | 366416 | 6.07% | 0.61% | 0.02% | 4.48% | 3.36% | 5.12% | 5.11% | 0.45% | 5.14% |
| bicycle | colmap | 3000 | 1280479 | 2.64% | 0.35% | 0.00% | 2.03% | 0.00% | 68.64% | 68.64% | 0.56% | 68.64% |
| bicycle | colmap | 7000 | 1052086 | 7.78% | 5.49% | 0.01% | 6.92% | 1.62% | 6.52% | 6.49% | 0.90% | 6.66% |
| bicycle | random | 0 | 54275 | 47.39% | 35.29% | 0.00% | 5.88% | 19.49% | 8.68% | 8.68% | 1.17% | 8.68% |
| bicycle | random | 500 | 43815 | 44.93% | 23.93% | 0.05% | 15.79% | 11.58% | 52.69% | 52.87% | 10.76% | 52.69% |
| bicycle | random | 1500 | 81586 | 31.76% | 14.17% | 0.09% | 11.85% | 9.92% | 36.87% | 36.75% | 3.22% | 37.10% |
| bicycle | random | 3000 | 516842 | 7.51% | 1.38% | 0.00% | 4.20% | 0.00% | 68.63% | 68.63% | 2.49% | 68.63% |
| bicycle | random | 7000 | 434745 | 10.37% | 7.52% | 0.04% | 8.42% | 0.81% | 10.19% | 9.96% | 1.91% | 10.15% |
| bonsai | colmap | 0 | 206613 | 1.76% | 0.02% | 0.00% | 1.02% | 0.59% | 8.32% | 8.32% | 0.83% | 8.31% |
| bonsai | colmap | 500 | 218447 | 6.94% | 0.08% | 0.00% | 4.39% | 5.81% | 17.88% | 17.93% | 0.93% | 17.87% |
| bonsai | colmap | 1500 | 581872 | 9.66% | 0.68% | 0.01% | 5.66% | 8.44% | 21.07% | 21.00% | 1.65% | 21.04% |
| bonsai | colmap | 3000 | 923150 | 1.88% | 0.66% | 0.00% | 1.39% | 0.00% | 45.43% | 45.43% | 0.68% | 45.43% |
| bonsai | colmap | 7000 | 761397 | 13.53% | 4.33% | 0.01% | 8.67% | 10.55% | 27.21% | 27.16% | 3.58% | 27.17% |
| bonsai | random | 0 | 206613 | 62.75% | 66.17% | 0.00% | 3.53% | 40.81% | 9.51% | 9.51% | 1.24% | 9.51% |
| bonsai | random | 500 | 200011 | 57.67% | 55.02% | 0.04% | 16.20% | 32.12% | 7.03% | 7.03% | 0.70% | 7.02% |
| bonsai | random | 1500 | 264793 | 31.30% | 29.39% | 0.06% | 10.26% | 16.58% | 25.24% | 25.17% | 2.56% | 25.22% |
| bonsai | random | 3000 | 675897 | 8.99% | 3.57% | 0.00% | 4.86% | 0.00% | 63.94% | 63.94% | 1.91% | 63.94% |
| bonsai | random | 7000 | 427322 | 13.42% | 9.58% | 0.02% | 10.76% | 4.25% | 22.35% | 22.20% | 2.96% | 22.41% |

### Key Stage-1 Findings
1. **Bound (`3σ`) cutoff contributes < 0.1% starvation and < 0.2% L2 bias** across all scenes/initializations.
2. **`ALPHA_MIN = 1/255` causes 80–98% of the total relative L2 gradient bias** (e.g., `27.21% -> 3.58%` on `bonsai/colmap @ 7000` and `68.64% -> 0.56%` at `iter=3000` opacity reset).
3. **`T_MIN = 1e-4` causes 10–41% zero-gradient starvation** on `random` init (`0–1500` iters) and `10.55%` per-view starvation on `bonsai/colmap @ 7000`.
4. Stage-1 clearly passes the pre-registered cutoff gate (`>5%` starvation and `>2%` rel L2 bias). Stage 2 tests unbiased `rr_alpha` (`ucc_alpha`) and `rr_alpha + t_min=1e-6` (`ucc_t6`) vs `base` on Slurm jobs `998510` (`bicycle`) and `998511` (`bonsai`).

---

## Stage 2 Results (Jobs `998510`, `998511`, 2026-12-14) — **Verdict: KILL**

Test-set verification (`tests/test_ucc_unbiased.py`): **16 passed** (`6.00s` / `8.23s`), confirming `ucc_alpha` unbiasedness across all parameters (`cos > 0.995`, `rel_err < 0.04`) and discovering that randomized `rr_T` early termination biases non-color `dL/dalpha` via `T_final * background` coupling (while `d_colors` remains unbiased).

7k iterations, 3 seeds (`0, 1, 2`), paired comparisons vs `base` (`ucc_mode=0`):

| scene | init | method | PSNR (Δ vs base) | SSIM (Δ) | LPIPS (Δ) | N | train time |
|---|---|---|---:|---:|---:|---:|---:|
| bicycle | random | base | 20.494 | 0.4189 | 0.6274 | 437,106 | 116.7s |
| bicycle | random | ucc_alpha | 20.150 (-0.344; [-0.230, -0.484, -0.319]) | 0.4059 (-0.0130) | 0.6388 (+0.0114) | 530,331 | 131.1s |
| bicycle | random | ucc_t6 | 20.104 (-0.390; [-0.282, -0.243, -0.645]) | 0.4084 (-0.0106) | 0.6377 (+0.0103) | 537,728 | 136.0s |
| bicycle | colmap | base | 22.380 | 0.5615 | 0.4946 | 1,054,780 | 153.0s |
| bicycle | colmap | ucc_alpha | 22.371 (-0.010; [+0.120, -0.072, -0.077]) | 0.5657 (+0.0042) | 0.4894 (-0.0052) | 1,141,721 | 171.1s |
| bicycle | colmap | ucc_t6 | 22.387 (+0.006; [+0.058, -0.019, -0.021]) | 0.5650 (+0.0035) | 0.4897 (-0.0049) | 1,164,302 | 173.1s |
| bonsai | random | base | 25.337 | 0.7951 | 0.3631 | 422,020 | 76.3s |
| bonsai | random | ucc_alpha | 25.582 (+0.245; [+0.294, -0.938, +1.378]) | 0.7993 (+0.0042) | 0.3583 (-0.0048) | 485,459 | 86.1s |
| bonsai | random | ucc_t6 | 26.187 (+0.849; [+0.137, -0.137, +2.549]) | 0.8020 (+0.0069) | 0.3496 (-0.0134) | 489,342 | 91.8s |
| bonsai | colmap | base | 30.159 | 0.9334 | 0.1954 | 764,782 | 112.2s |
| bonsai | colmap | ucc_alpha | 30.239 (+0.080; [+0.056, +0.090, +0.094]) | 0.9357 (+0.0023) | 0.1901 (-0.0053) | 878,448 | 131.6s |
| bonsai | colmap | ucc_t6 | 30.226 (+0.066; [+0.064, +0.049, +0.087]) | 0.9355 (+0.0021) | 0.1904 (-0.0050) | 877,844 | 135.5s |

### Verdict: **KILL**
1. On `random` init, `ucc_alpha` and `ucc_t6` hurt `bicycle` across every seed (`-0.344` / `-0.390 dB`, LPIPS worse) and exhibit high variance on `bonsai` (`[-0.938, +1.378]` / `[-0.137, +2.549]`), failing consistency.
2. On `colmap` init, mean paired `ΔPSNR` across `{bicycle, bonsai}` is only `+0.035 dB` (`ucc_alpha`) / `+0.036 dB` (`ucc_t6`) — well below `+0.15 dB` and `< +0.05 dB` (with `bicycle` losing on 2/3 seeds), while densifying `+9%–15%` more Gaussians (explaining the small `-0.005` LPIPS shift).
3. Neither initialization meets the pre-registered **GO** bar. Closing `UCC` as **KILL**.
