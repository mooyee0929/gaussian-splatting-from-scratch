# Pilot: PAT (pop-aware training) for 3D Gaussian Splatting

Branch `pilot/pat` (worktree of `dev/improve` at 46571a9). This pilot exists to make a go/kill decision, not to produce a paper.
The source is the 「第 1 名：PAT」 section of `cv-portfolio-roadmap/reports/3D 備案研究題目與方法.md`, together with the PAT part of `research_notes/.../gaussian_splatting_methods.md`.

## 1. Pre-registration (written and committed before any GPU job ran)

### Hypothesis

The renderer is a standard global-sort rasterizer: one sort by Gaussian centre depth per 16×16 tile. Swapping two *adjacent* composited fragments i, j with incoming transmittance T changes the pixel colour by exactly ΔC = T·α_i·α_j·(c_i − c_j).

H1 (the problem exists). On a smooth camera path, a global-sort render pops measurably more than a per-pixel-sorted render of the same model. The per-pixel sort orders fragments by their per-ray max-density depth, as StopThePop does, but with an exact sort instead of its hierarchical one.

H2 (PAT fixes part of it). We add the training loss L_pop = λ · mean over pixels of Σ over order-ambiguous adjacent pairs of ‖ΔC‖₁. This makes the *unchanged* global-sort renderer pop less, and the cost in test PSNR is at most 0.2 dB.

### What the report fixes, and what I had to make precise

The report gives these: 2 scenes, sort-swap energy measured along a trajectory, one regularizer run at 7k iterations, and a kill rule of "the gap is within noise, or the PSNR cost is over 0.2 dB".
It does not say which gap, which noise, how big a popping reduction counts as a GO, or how λ is chosen. Those are fixed below.

### Setup (fixed)

- Scenes: `garden` (outdoor) and `counter` (indoor), Mip-NeRF 360, `images_4`, with every 8th image held out (the repo protocol).
- Schedule: 7k iterations, the repo baseline config (`--iters 7000 --backend cuda`, all other switches at their defaults). Seeds 0, 1, 2. Runs are paired by (scene, seed).
- Configs:
  - `base`: λ = 0. The training path is identical to `dev/improve`.
  - `pat{λ}`: λ ∈ {0.1, 0.3, 1.0}. The loss starts at iteration 500. Each step it is evaluated on all 256 pixels of 32 tiles drawn uniformly at random, using the first K = 128 composited fragments of each pixel in global-sort order.
  - A pair (i, j) is flagged as ambiguous when t*_j < t*_i (an inversion with respect to the per-ray depth) or when |t*_j − t*_i| < ε·(σ_i + σ_j), with ε = 1.
    - t* = dᵀAμ / dᵀAd is the max-density depth along the pixel ray d, A = Σ_cam⁻¹, and σ = (dᵀAd)^(−1/2) is the Gaussian's std along the ray.
    - The flag is computed without gradient. Gradients flow through α (opacity and conic) and through the colour; the 2D mean is detached so that the densification statistics only see the photometric loss.
- Inference and test metrics always use the unchanged global-sort CUDA rasterizer.

### Metrics (fixed)

All popping metrics are measured on a 300-frame smooth orbit at the capture cameras' height and distance (`scripts/render_orbit.py` path, half resolution). Each model is rendered twice per frame:
- G: the unchanged global-sort rasterizer.
- P: a per-pixel exact sort by t*, with the same 2D splat alpha, clamp and termination rules (the StopThePop-style reference).

Metrics:
- **SP (sort-pop, primary).** E(t) = I_G(t) − I_P(t). SP is the mean over t of mean |E(t+1) − E(t)|, over pixels and channels. It is the part of the frame-to-frame change that comes from the global sort. Both renders share the geometry, so camera motion cancels and no optical flow is needed.
- **TPE_k (StopThePop-style temporal error).** The mean |I(t+k) − warp(I(t))| for k = 1 and k = 7.
  - Flow comes from reprojecting the model's expected depth, and the same flow is used for G and P.
  - A pixel is masked out unless its alpha > 0.9, it reprojects inside the frame, and it passes a 5% depth-consistency test.
  - This is a *proxy*: StopThePop uses RAFT flow and FLIP, and FLIP is not installed here, so L1 is used instead.
  - The **gap** is TPE1_G − TPE1_P.
- **SE.** The mean |E(t)|, the static sort error.
- Quality: test-view PSNR, SSIM and LPIPS (VGG), from the repo's evaluation.
- Diagnostics, which do not gate the decision. They use 8 evenly spaced frames, all pixels.
  - (b) Concentration: the share of Σ|E(t+1) − E(t)| held by the top 1% of pixels.
  - (c) Adjacency: the fraction of the sort error that is removed by fixing only inverted pairs that are *adjacent* in the global order, R_adj = 1 − mean|I_A − I_P| / mean|I_G − I_P|. I_A is the G order with every adjacent inversion swapped once, greedily from front to back.
  - R_adj < 0.5 is recorded as a risk flag: the ΔC formula would then miss most of the error.

### Statistics (fixed)

- Every comparison is paired by (scene, seed).
- The 95% CI is a t-interval over the 6 paired values (df = 5). Per-scene t-intervals (df = 2) are also reported.
- The seed noise of a metric is the within-scene std over the 3 base seeds.

### Decision rule (fixed)

1. **Stage 1, the problem exists.** On *both* scenes, the base gap (TPE1_G − TPE1_P, mean over seeds) must be > 0 and larger than 2× the seed std of TPE1_G. If not: **KILL**, because the popping a global sort causes is inside the noise.
2. **λ selection, by quality only.** λ* is the largest λ in {0.1, 0.3, 1.0} whose mean paired ΔPSNR over the 6 pairs is ≥ −0.2 dB. If there is none: **KILL**, because the PSNR cost is over 0.2 dB. Popping numbers are not used to pick λ, so there is only one popping test.
3. **Stage 2, at λ\*.** r is the paired relative SP reduction, 1 − SP_PAT / SP_base, per (scene, seed).
   - **GO** if all of the following hold:
     - mean r ≥ 0.25;
     - the lower 95% CI bound of r is > 0;
     - r > 0 on the seed mean of both scenes;
     - the mean paired change of the gap is < 0.
   - **KILL** if mean r < 0.10.
   - **INCONCLUSIVE** otherwise. That covers 0.10 ≤ mean r < 0.25, or a CI that includes 0, or disagreement between the scenes or between SP and the gap.

The budget is ≤ 6 V100-hours. Accounts: `cse595f26_class`, or `cse584f26_class` when its slot is free. At most 1 running job at a time.

## 2. Results (job 984138, cse584; smoke job 979834)

Full tables: `results/pat/summary.md` (made by `scripts/pat_summary.py`). Per-run metrics: `results/pat/pop/` and `results/pat/runs/`.

### Stage 1: FAIL, so the verdict is **KILL**

The base gap is TPE1_G − TPE1_P, the mean over seeds 0–2, in units of ×1e-3:

| scene | gap1 | seed std of TPE1_G | gap / std |
|---|---|---|---|
| garden | −3.256 | 0.196 | −16.6 |
| counter | −1.614 | 0.083 | −19.5 |

The gap is far outside seed noise, but its sign is **the opposite of H1**. On both scenes, the per-pixel exact-sort render (max-density depth, as in StopThePop) pops *more* along the trajectory than the global-sort render it is meant to fix. gap7 has the same sign: −2.95 and −1.19.

This sign has a plausible cause, though we did not test it. These models were trained with the global-sort renderer, so their appearance is fitted to global-sort compositing. Re-ordering fragments at test time makes them deviate from what was fitted, and that adds flicker instead of removing it. Whatever the cause, the premise behind PAT fails: on a model trained the standard way, global-sort popping is not a measurable problem. That premise is that there is popping to remove and that per-pixel order is the clean reference.

### For the record: the λ = 1.0 run that was already in the job list

These numbers did not influence the verdict.

- Paired over 6 (scene, seed) pairs, ΔPSNR is −0.600 dB [−0.687, −0.513]. That is already past the −0.2 dB quality limit, so step 2 would also have found no admissible λ at 1.0.
- SP, the swap energy, drops by r = 0.550 [0.517, 0.582]. However, TPE1_G *rises* by +1.44e-3 [+1.01, +1.86], so the loss lowers the proxy without lowering measured popping.
- Job B (λ ∈ {0.1, 0.3}, `results/pat/lists/b_lam01_03.txt`) was **not** run, because Stage 1 failed.

### GPU cost

Smoke 979834 took 8 min and the pilot 984138 took 45 min, about **0.9 V100-h** in total, against a budget of 6.
