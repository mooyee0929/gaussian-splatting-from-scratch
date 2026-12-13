# Archived results

`bench_before_ssim_fix/`: garden at images_4, 7k iterations, measured before the SSIM loss
was made separable. Quality numbers are valid (the loss value is unchanged), but training
time was dominated by the slow grouped-convolution SSIM backward (214 ms of a 240 ms step,
`results/profile_step_garden_v1.json`), for both renderers, so the train times there do not
measure the renderers. Superseded by `results/bench/`.

`gsplat_native_radii_7000/`: gsplat runs at 7k where the densifier received gsplat's own
per-axis radii (tighter than the paper's `ceil(3 sqrt(lambda_max))`). Radii drive the
densifier's visibility count and screen-size pruning, so these runs differ from ours in
densification as well as rendering. Superseded by runs that recompute paper-style radii from
gsplat's conics (`gs/gsplat_backend.py: paper_radii`).
