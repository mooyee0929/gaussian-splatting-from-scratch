"""Time forward and forward+backward of each renderer on a trained model.

Usage: python scripts/profile_render.py outputs/<run>/point_cloud.ply data/360_v2/<scene>
       [--images images_4] [--out results/profile_<scene>.json]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from gs.data import load_colmap_scene
from gs.export import load_ply
from gs.train import render_view


def timed(fn, reps: int) -> float:
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return 1000 * (time.time() - t0) / reps


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ply")
    ap.add_argument("scene")
    ap.add_argument("--images", default="images_4")
    ap.add_argument("--backends", nargs="*", default=["cuda", "cuda_raster", "gsplat"])
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    model = load_ply(a.ply)
    scene = load_colmap_scene(a.scene, images=a.images)
    cams = [c.to("cuda") for c in scene.test_cams]
    bg = torch.zeros(3, device="cuda")
    res = {"ply": a.ply, "num_gaussians": model.num, "resolution": [cams[0].width, cams[0].height],
           "gpu": torch.cuda.get_device_name(), "backends": {}}
    for b in a.backends:
        k = {"i": 0}

        def fwd():
            with torch.no_grad():
                render_view(model, cams[k["i"] % len(cams)], 3, bg, b)
            k["i"] += 1

        def fwd_bwd():
            out = render_view(model, cams[k["i"] % len(cams)], 3, bg, b)
            out.image.sum().backward()
            model.zero_grad(set_to_none=True)
            k["i"] += 1

        res["backends"][b] = {"forward_ms": timed(fwd, a.reps), "forward_backward_ms": timed(fwd_bwd, a.reps)}
        print(b, res["backends"][b], flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
