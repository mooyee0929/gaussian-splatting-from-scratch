# Archived results

`bench_before_ssim_fix/`: garden at images_4, 7k iterations, measured before the SSIM loss
was made separable. Quality numbers are valid (the loss value is unchanged), but training
time was dominated by the slow grouped-convolution SSIM backward (214 ms of a 240 ms step,
`results/profile_step_garden_v1.json`), for both renderers, so the train times there do not
measure the renderers. Superseded by `results/bench/`.
