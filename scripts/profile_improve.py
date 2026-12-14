"""Time one training step under each speed configuration, on a trained model and real views.

Usage: python scripts/profile_improve.py <point_cloud.ply> <scene> --out results/improve/<name>.json
       [--images images_4] [--reps 50]

For every configuration it reports the median and IQR (over repeated timed batches) of the
full step (render + loss + backward + densification statistics + optimiser), plus a per-stage
breakdown from CUDA events. The model is reloaded for each configuration, so every
configuration starts from the same parameters and optimiser state.
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import torch

from gs.data import load_colmap_scene
from gs.densify import Densifier, DensifyConfig
from gs.export import load_ply
from gs.losses import gs_loss, gs_loss_fused
from gs.train import TrainConfig, make_optimizer, render_options, render_view

CONFIGS = {
    "baseline": {},
    "sh_split": {"sh_split": True},
    "fused_adam": {"adam": "fused"},
    "selective_adam": {"adam": "selective"},
    "fused_ssim": {"ssim_impl": "fused"},
    "all_exact": {"sh_split": True, "adam": "fused", "ssim_impl": "fused"},
    "all": {"sh_split": True, "adam": "selective", "ssim_impl": "fused"},
    "gsplat": {"backend": "gsplat"},
}


def run_config(ply: str, scene, cfg: TrainConfig, reps: int, batches: int) -> dict:
    model = load_ply(ply)
    model.requires_grad_(True)
    opt = make_optimizer(model, cfg, scene.extent)
    for g in opt.param_groups:   # tiny step sizes: the model barely moves while timing
        g["lr"] = 1e-8
    dens = Densifier(DensifyConfig(), scene.extent, model.num, torch.device("cuda"))
    bg = torch.zeros(3, device="cuda")
    loss_fn = gs_loss_fused if cfg.ssim_impl == "fused" else gs_loss
    cams = [c.to("cuda") for c in scene.train_cams[:reps]]
    gts = [im.cuda().float() / 255 for im in scene.train_images[:reps]]
    opts = render_options(cfg)
    stages = {k: [] for k in ("render_fwd", "loss_fwd", "backward", "densify_stats", "optim")}

    def step(i, ev=None):
        cam, gt = cams[i % len(cams)], gts[i % len(gts)]
        if ev: ev[0].record()
        out = render_view(model, cam, 3, bg, cfg.backend, opts)
        if ev: ev[1].record()
        loss = loss_fn(out.image, gt, cfg.lambda_ssim)
        if ev: ev[2].record()
        loss.backward()
        if ev: ev[3].record()
        dens.accumulate(out.means2d, out.radii, cam.width, cam.height, absgrad=out.absgrad)
        if ev: ev[4].record()
        if cfg.adam == "selective":
            opt.step(out.radii > 0)
        else:
            opt.step()
        opt.zero_grad(set_to_none=True)
        if ev: ev[5].record()

    for i in range(5):
        step(i)
    torch.cuda.synchronize()
    totals = []
    for b in range(batches):
        a, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for i in range(reps):
            step(i)
        e.record()
        torch.cuda.synchronize()
        totals.append(a.elapsed_time(e) / reps)
    for i in range(reps):  # per-stage breakdown (events add a little overhead)
        ev = [torch.cuda.Event(enable_timing=True) for _ in range(6)]
        step(i, ev)
        torch.cuda.synchronize()
        for k, name in enumerate(stages):
            stages[name].append(ev[k].elapsed_time(ev[k + 1]))
    q = statistics.quantiles(totals, n=4)
    return {"step_ms_median": statistics.median(totals), "step_ms_q1": q[0], "step_ms_q3": q[2],
            "step_ms_batches": totals,
            "stages_ms_median": {k: statistics.median(v) for k, v in stages.items()},
            "num_gaussians": model.num, "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ply")
    ap.add_argument("scene")
    ap.add_argument("--images", default="images_4")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--batches", type=int, default=7)
    ap.add_argument("--configs", default=",".join(CONFIGS))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    scene = load_colmap_scene(a.scene, images=a.images)
    res = {"ply": a.ply, "scene": Path(a.scene).name, "gpu": torch.cuda.get_device_name(),
           "resolution": [scene.train_cams[0].width, scene.train_cams[0].height], "configs": {}}
    # Interleave configurations over two rounds so slow drift on the node affects all equally.
    names = a.configs.split(",")
    for rnd in range(2):
        for name in names:
            cfg = TrainConfig(**CONFIGS[name])
            torch.cuda.reset_peak_memory_stats()
            r = run_config(a.ply, scene, cfg, a.reps, a.batches)
            prev = res["configs"].get(name)
            if prev is not None:   # merge rounds
                r["step_ms_batches"] = prev["step_ms_batches"] + r["step_ms_batches"]
                r["step_ms_median"] = statistics.median(r["step_ms_batches"])
                q = statistics.quantiles(r["step_ms_batches"], n=4)
                r["step_ms_q1"], r["step_ms_q3"] = q[0], q[2]
            res["configs"][name] = r
            print(name, f"{r['step_ms_median']:.2f} ms", {k: round(v, 2) for k, v in r["stages_ms_median"].items()},
                  flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
