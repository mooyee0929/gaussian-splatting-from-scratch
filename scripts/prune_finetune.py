"""Memory / FPS vs quality: prune a trained model by importance, fine-tune, evaluate.

Importance of a Gaussian = sum over training views and pixels of its blending weight
alpha * T (how much it contributes to rendered pixels), the score used by Mini-Splatting-style
pruning; LightGaussian's global significance is a close variant (hit count x opacity x volume^b).
It is read off the rasterizer's colour gradient: with all colours = 1 and L = sum of channel 0,
dL/dcolour_i = sum_p alpha_i(p) T_i(p).

For each ratio r the lowest-importance fraction r is removed, then the model is fine-tuned for
``--finetune`` iterations (no densification, final position learning rate) and evaluated. Ratio
0 gets the same fine-tuning, so every row has had the same extra training.

Usage: python scripts/prune_finetune.py <point_cloud.ply> <scene> --out results/improve/prune_<s>.json
       [--ratios 0,0.3,0.5,0.66,0.8,0.9] [--finetune 3000]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from gs.data import load_colmap_scene
from gs.export import load_ply, save_ply
from gs.losses import gs_loss
from gs.model import GaussianModel
from gs.project_cuda import project_cuda
from gs.rasterize_cuda import rasterize_cuda
from gs.train import TrainConfig, evaluate, make_optimizer, render_view

FLOATS_PER_GAUSSIAN = 62   # .ply layout: xyz, normals, 48 SH, opacity, 3 scales, 4 rotation


@torch.no_grad()
def _subset(model: GaussianModel, keep: torch.Tensor) -> GaussianModel:
    return GaussianModel(model.means[keep].clone(), model.scales[keep].clone(),
                         model.quats[keep].clone(), model.opacities[keep].clone(),
                         model.sh0[keep].clone(), model.shN[keep].clone(), model.max_sh_degree)


def importance(model: GaussianModel, cams) -> torch.Tensor:
    score = torch.zeros(model.num, device="cuda")
    with torch.no_grad():
        p = model.activated()
    for cam in cams:
        cam = cam.to("cuda")
        with torch.no_grad():
            proj, colors = project_cuda(p["means"], p["scales"], p["quats"], p["sh"], cam, 0)
        ones = torch.ones_like(colors, requires_grad=True)
        img, _ = rasterize_cuda(proj.means2d.detach(), proj.conics.detach(), ones,
                                p["opacities"].detach(), proj.depths, proj.radii, cam.width,
                                cam.height)
        img[..., 0].sum().backward()
        score += ones.grad[:, 0]
    return score


def finetune(model: GaussianModel, scene, iters: int, seed: int = 0) -> float:
    cfg = TrainConfig(iters=iters, seed=seed)
    opt = make_optimizer(model, cfg, scene.extent)
    for g in opt.param_groups:
        if g["name"] == "means":
            g["lr"] = cfg.lr_means_final * scene.extent
    gen = torch.Generator().manual_seed(seed)
    bg = torch.zeros(3, device="cuda")
    order: list[int] = []
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(iters):
        if not order:
            order = torch.randperm(len(scene.train_cams), generator=gen).tolist()
        i = order.pop()
        out = render_view(model, scene.train_cams[i].to("cuda"), 3, bg, "cuda")
        gs_loss(out.image, scene.train_images[i].cuda().float() / 255.0).backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    return time.time() - t0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ply")
    ap.add_argument("scene")
    ap.add_argument("--images", default="images_4")
    ap.add_argument("--ratios", default="0,0.3,0.5,0.66,0.8,0.9")
    ap.add_argument("--finetune", type=int, default=3000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--save-dir", default=None,
                    help="write <dir>/r<ratio>/point_cloud.ply and test renders for --save-ratios")
    ap.add_argument("--save-ratios", default="")
    a = ap.parse_args()
    scene = load_colmap_scene(a.scene, images=a.images)
    base = load_ply(a.ply)
    t0 = time.time()
    score = importance(base, scene.train_cams)
    t_imp = time.time() - t0
    order = torch.argsort(score, descending=True)
    cfg = TrainConfig()
    rows = []
    for r in [float(x) for x in a.ratios.split(",")]:
        n_keep = int(round(base.num * (1 - r)))
        keep = torch.zeros(base.num, dtype=torch.bool, device="cuda")
        keep[order[:n_keep]] = True
        model = _subset(base, keep)
        ft_s = finetune(model, scene, a.finetune) if a.finetune > 0 else 0.0
        torch.cuda.reset_peak_memory_stats()
        sd = None
        if a.save_dir and r in [float(x) for x in a.save_ratios.split(",") if x]:
            sd = Path(a.save_dir) / f"r{r:g}"
            sd.mkdir(parents=True, exist_ok=True)
            save_ply(model, sd / "point_cloud.ply")
        ev = evaluate(model, scene, cfg, save_dir=sd / "renders" if sd else None)
        row = {"prune_ratio": r, "num_gaussians": model.num,
               "size_mb": model.num * FLOATS_PER_GAUSSIAN * 4 / 1e6,
               "finetune_iters": a.finetune, "finetune_s": ft_s,
               "eval_peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9, **ev}
        rows.append(row)
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}),
              flush=True)
        del model
        torch.cuda.empty_cache()
    res = {"ply": a.ply, "scene": Path(a.scene).name, "gpu": torch.cuda.get_device_name(),
           "importance": "sum of blending weights alpha*T over training views",
           "importance_s": t_imp, "base_num_gaussians": base.num, "rows": rows}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
