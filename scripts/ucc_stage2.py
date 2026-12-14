"""Stage 2 evaluation for UCC: paired 7k runs (base vs ucc_alpha vs ucc_both) across inits & seeds."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gs.data import Scene, load_colmap_scene
from gs.densify import Densifier
from gs.losses import gs_loss
from gs.model import GaussianModel, RenderOptions, render
from gs.train import TrainConfig, evaluate, make_optimizer, means_lr


METHODS = {
    "base": (0, 1e-4),
    "ucc_alpha": (1, 1e-4),
    "ucc_t6": (1, 1e-6),
}


def make_random_init(scene: Scene, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed + 101)
    n = scene.points.shape[0]
    lo = scene.points.min(dim=0).values
    hi = scene.points.max(dim=0).values
    pts = lo + (hi - lo) * torch.rand(n, 3, generator=g)
    cols = torch.rand(n, 3, generator=g)
    return pts, cols


def train_one(scene_name: str, scene: Scene, init_mode: str, method: str,
              iters: int, seed: int, device: str = "cuda") -> dict:
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = True
    if init_mode == "colmap":
        pts, cols = scene.points, scene.colors
    elif init_mode == "random":
        pts, cols = make_random_init(scene, seed=seed)
    else:
        raise ValueError(init_mode)

    cfg = TrainConfig(iters=iters, seed=seed)
    cfg.densify.stop = min(cfg.densify.stop, iters // 2)
    model = GaussianModel.from_points(pts.to(device), cols.to(device), cfg.sh_degree)
    opt = make_optimizer(model, cfg, scene.extent)
    dens = Densifier(cfg.densify, scene.extent, model.num, torch.device(device))
    bg = torch.tensor(cfg.background, device=device)
    gen = torch.Generator().manual_seed(seed)
    order: list[int] = []
    ucc_mode, t_min = METHODS[method]

    torch.cuda.synchronize()
    t0 = time.time()
    for it in range(1, iters + 1):
        if not order:
            order = torch.randperm(len(scene.train_cams), generator=gen).tolist()
        ci = order.pop()
        cam = scene.train_cams[ci].to(device)
        gt = scene.train_images[ci].to(device, non_blocking=True).float() / 255.0
        for g in opt.param_groups:
            if g["name"] == "means":
                g["lr"] = means_lr(it, cfg, scene.extent)
        degree = min(cfg.sh_degree, (it - 1) // cfg.sh_every)
        opts = RenderOptions(t_min=t_min, ucc_mode=ucc_mode,
                             ucc_seed=it * 1000003 + seed * 97 + ci)
        out = render(model, cam, degree, bg, backend="cuda", opts=opts)
        loss = gs_loss(out.image, gt, cfg.lambda_ssim)
        loss.backward()
        if it < cfg.densify.stop:
            dens.accumulate(out.means2d, out.radii, cam.width, cam.height)
        opt.step()
        opt.zero_grad(set_to_none=True)
        dens.step(it, model, opt)
    torch.cuda.synchronize()
    train_time = time.time() - t0

    # Deterministic test-time evaluation (ucc_mode=0 default in TrainConfig/evaluate)
    ev = evaluate(model, scene, cfg, device=device)
    rec = {
        "scene": scene_name,
        "init": init_mode,
        "method": method,
        "seed": seed,
        "iters": iters,
        "num_gaussians": int(model.num),
        "train_time_s": float(train_time),
        **ev,
    }
    print(f"[{scene_name}/{init_mode}/{method}/s{seed}] PSNR={ev['psnr']:.3f} SSIM={ev['ssim']:.4f} LPIPS={ev['lpips']:.4f} N={model.num} t={train_time:.1f}s", flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--inits", nargs="+", default=["random", "colmap"])
    ap.add_argument("--methods", nargs="+", default=["base", "ucc_alpha", "ucc_t6"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--iters", type=int, default=7000)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    scene = load_colmap_scene(ROOT / "data" / "360_v2" / args.scene, images="images_4")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    existing = json.loads(args.out.read_text()) if args.out.exists() else []
    done = {(r["scene"], r["init"], r["method"], r["seed"]) for r in existing}
    rows = list(existing)

    for im in args.inits:
        for sd in args.seeds:
            for m in args.methods:
                key = (args.scene, im, m, sd)
                if key in done:
                    print(f"skip {key}")
                    continue
                rows.append(train_one(args.scene, scene, im, m, args.iters, sd))
                args.out.write_text(json.dumps(rows, indent=2))
    print(f"STAGE2_{args.scene}_DONE")


if __name__ == "__main__":
    main()
