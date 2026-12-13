"""Break one training step into stages with CUDA events (trained model, real views).

Usage: python scripts/profile_step.py <point_cloud.ply> <scene> [--images images_4] [--backend cuda]
Stages: projection fwd, rasterize fwd, loss fwd, backward (all), Adam step.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch

from gs.data import load_colmap_scene
from gs.export import load_ply
from gs.losses import gs_loss
from gs.model import get_rasterizer
from gs.projection import project_gaussians
from gs.sh import sh_colors


def _time(fn, reps: int = 20) -> float:
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(reps):
        fn()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / reps


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ply")
    ap.add_argument("scene")
    ap.add_argument("--images", default="images_4")
    ap.add_argument("--backend", default="cuda", choices=["cuda", "cuda_raster"])
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    model = load_ply(a.ply)
    scene = load_colmap_scene(a.scene, images=a.images)
    opt = torch.optim.Adam(model.parameters(), lr=1e-6, eps=1e-15)
    raster = get_rasterizer(a.backend)
    times = defaultdict(list)
    extra = {}
    for step in range(a.steps + 5):
        i = step % len(scene.train_cams)
        cam = scene.train_cams[i].to("cuda")
        gt = scene.train_images[i].cuda().float() / 255
        ev = [torch.cuda.Event(enable_timing=True) for _ in range(6)]
        ev[0].record()
        p = model.activated()
        if a.backend == "cuda":
            from gs.project_cuda import project_cuda
            proj, colors = project_cuda(p["means"], p["scales"], p["quats"], p["sh"], cam, 3)
        else:
            proj = project_gaussians(p["means"], p["scales"], p["quats"], cam)
            colors = sh_colors(3, p["sh"], p["means"], cam.center)
        ev[1].record()
        img, _ = raster(proj.means2d, proj.conics, colors, p["opacities"], proj.depths, proj.radii,
                        cam.width, cam.height, torch.zeros(3, device="cuda"))
        ev[2].record()
        loss = gs_loss(img, gt)
        ev[3].record()
        loss.backward()
        ev[4].record()
        opt.step()
        opt.zero_grad(set_to_none=True)
        ev[5].record()
        torch.cuda.synchronize()
        if step >= 5:
            for k, name in enumerate(["project_fwd", "raster_fwd", "loss_fwd", "backward", "adam"]):
                times[name].append(ev[k].elapsed_time(ev[k + 1]))
        if step == 5:
            from gs.rasterize_ref import bin_gaussians
            tid, _ = bin_gaussians(proj.means2d.detach(), proj.radii, proj.depths, cam.width, cam.height)
            extra = {"visible": int((proj.radii > 0).sum()), "tile_pairs": int(tid.numel())}
    res = {k: sum(v) / len(v) for k, v in times.items()}
    res["total"] = sum(v for v in res.values())

    # Loss alone (L1 + SSIM), forward + backward, on the same image size.
    x = torch.rand_like(gt, requires_grad=True)

    def loss_step():
        gs_loss(x, gt).backward()

    res["loss_fwd_bwd_only"] = _time(loss_step)

    # Render alone (projection + rasterization), forward + backward of a trivial loss.
    cam0 = scene.train_cams[0].to("cuda")
    w_img = torch.rand(cam0.height, cam0.width, 3, device="cuda")

    def render_step():
        from gs.model import render
        (render(model, cam0, 3, backend=a.backend).image * w_img).sum().backward()
        model.zero_grad(set_to_none=True)

    res["render_fwd_bwd_only"] = _time(render_step)

    # Full training step (render, loss, backward, densification stats, Adam) per renderer.
    from gs.densify import Densifier, DensifyConfig
    from gs.train import render_view
    dens = Densifier(DensifyConfig(), 1.0, model.num, torch.device("cuda"))
    bg = torch.zeros(3, device="cuda")
    full = {}
    for b in ("cuda", "gsplat"):
        k = {"i": 0}

        def step_fn():
            cam = scene.train_cams[k["i"] % len(scene.train_cams)].to("cuda")
            gt_i = scene.train_images[k["i"] % len(scene.train_cams)].cuda().float() / 255
            out = render_view(model, cam, 3, bg, b)
            gs_loss(out.image, gt_i).backward()
            dens.accumulate(out.means2d, out.radii, cam.width, cam.height)
            opt.step()
            opt.zero_grad(set_to_none=True)
            k["i"] += 1

        try:
            full[b] = _time(step_fn)
        except Exception as e:  # gsplat missing etc.
            full[b] = f"error: {e}"
    res["full_step"] = full
    out = {"backend": a.backend, "num_gaussians": model.num, "gpu": torch.cuda.get_device_name(),
           "resolution": [scene.train_cams[0].width, scene.train_cams[0].height], "ms": res, **extra}
    print(json.dumps(out, indent=2))
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
