"""PAT pilot: popping metrics of a trained model along a smooth orbit (see PILOT.md).

Every frame is rendered by the unchanged global-sort rasterizer (G) and by the per-pixel
exact-sort reference (P, sorted by the max-density depth along the ray).
  SP     mean_t mean |E(t+1) - E(t)|, E = G - P            (sort-induced popping, primary)
  SE     mean_t mean |E(t)|                                 (static sort error)
  TPE_k  mean |I(t+k) - warp(I(t))| over valid pixels, k = 1, 7, flow from P's depth
  R_adj  1 - sum|A - P| / sum|G - P|: share of the sort error removed by adjacent swaps only
  top1   share of sum |E(t+1) - E(t)| in the top 1% of pixels
Usage: python scripts/pat_eval.py model.ply data/360_v2/garden --out pop.json [--frames 300]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import deque
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_orbit import orbit_cameras  # noqa: E402

from gs.data import load_colmap_scene  # noqa: E402
from gs.export import load_ply  # noqa: E402
from gs.pat import render_reference  # noqa: E402


def warp_errors(q: dict, s: dict) -> tuple[float, float, float]:
    """Errors of frame q against frame s warped into q, for G and P; and the valid fraction."""
    cq, cs = q["cam"], s["cam"]
    H, W = q["depth"].shape
    dev = q["depth"].device
    y, x = torch.meshgrid(torch.arange(H, device=dev), torch.arange(W, device=dev), indexing="ij")
    D = q["depth"]
    Xc = torch.stack([(x + 0.5 - cq.cx) / cq.fx * D, (y + 0.5 - cq.cy) / cq.fy * D, D], -1)
    Xw = (Xc - cq.t) @ cq.R          # R^T (Xc - t)
    Xs = Xw @ cs.R.T + cs.t
    zs = Xs[..., 2]
    zsafe = zs.clamp_min(1e-3)
    us = cs.fx * Xs[..., 0] / zsafe + cs.cx
    vs = cs.fy * Xs[..., 1] / zsafe + cs.cy
    grid = torch.stack([2 * us / W - 1, 2 * vs / H - 1], -1)[None]
    def samp(img, mode):
        return F.grid_sample(img.permute(2, 0, 1)[None], grid, mode=mode, align_corners=False,
                             padding_mode="border")[0].permute(1, 2, 0)
    Gs, Ps = samp(s["G"], "bilinear"), samp(s["P"], "bilinear")
    Ds = samp(s["depth"][..., None], "nearest")[..., 0]
    As = samp(s["alpha"][..., None], "nearest")[..., 0]
    inb = (us >= 0) & (us <= W) & (vs >= 0) & (vs <= H)
    mask = (q["alpha"] > 0.9) & (As > 0.9) & inb & (zs > 0.2) & ((Ds - zs).abs() < 0.05 * zs)
    if mask.sum() == 0:
        return float("nan"), float("nan"), 0.0
    eG = (q["G"] - Gs).abs().mean(-1)[mask].mean().item()
    eP = (q["P"] - Ps).abs().mean(-1)[mask].mean().item()
    return eG, eP, mask.float().mean().item()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("ply")
    ap.add_argument("scene")
    ap.add_argument("--images", default="images_4")
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--save-frames", default=None, help="folder for a few G/P/|E| images")
    a = ap.parse_args()

    scene = load_colmap_scene(a.scene, images=a.images)
    cams = sorted(scene.train_cams + scene.test_cams, key=lambda c: c.name)
    path = orbit_cameras(cams, a.frames, a.scale)
    del scene
    model = load_ply(a.ply)
    bg = torch.zeros(3, device="cuda")
    t0 = time.time()
    ring: deque = deque(maxlen=8)
    acc = {"SP": [], "SE": [], "TPE1_G": [], "TPE1_P": [], "TPE7_G": [], "TPE7_P": [],
           "valid1": [], "valid7": [], "adj_num": 0.0, "adj_den": 0.0, "top1": [],
           "frags_per_px": [], "gpp_err": 0.0}
    save = Path(a.save_frames) if a.save_frames else None
    with torch.no_grad():
        for t, cam in enumerate(path):
            cam = cam.to("cuda")
            r = render_reference(model, cam, model.max_sh_degree, bg)
            acc["gpp_err"] = max(acc["gpp_err"], (r["Gpp"] - r["G"]).abs().max().item())
            fr = {"cam": cam, "G": r["G"].clamp(0, 1), "P": r["P"].clamp(0, 1),
                  "depth": r["depth"], "alpha": r["alpha"]}
            A = r["A"].clamp(0, 1)
            E = fr["G"] - fr["P"]
            fr["E"] = E
            acc["SE"].append(E.abs().mean().item())
            acc["adj_num"] += (A - fr["P"]).abs().sum().item()
            acc["adj_den"] += E.abs().sum().item()
            acc["frags_per_px"].append(r["frags_per_px"])
            if ring:
                dE = (E - ring[-1]["E"]).abs()
                acc["SP"].append(dE.mean().item())
                s = dE.sum(-1).flatten()
                k = max(1, s.numel() // 100)
                tot = s.sum().item()
                if tot > 0:
                    acc["top1"].append(s.topk(k).values.sum().item() / tot)
                eG, eP, v = warp_errors(fr, ring[-1])
                acc["TPE1_G"].append(eG); acc["TPE1_P"].append(eP); acc["valid1"].append(v)
            if len(ring) == 8:   # ring[0] is frame t - 7
                eG, eP, v = warp_errors(fr, ring[0])
                acc["TPE7_G"].append(eG); acc["TPE7_P"].append(eP); acc["valid7"].append(v)
            if save is not None and t in (0, a.frames // 3):
                import imageio.v3 as iio
                save.mkdir(parents=True, exist_ok=True)
                strip = torch.cat([fr["G"], fr["P"], (E.abs() * 5).clamp(0, 1)], 1)
                iio.imwrite(save / f"frame{t:03d}_G_P_absEx5.png", (strip * 255).byte().cpu().numpy())
            ring.append(fr)
    import math
    def mean(v):
        v = [x for x in v if not math.isnan(x)]
        return sum(v) / len(v) if v else float("nan")
    res = {k: mean(v) for k, v in acc.items() if isinstance(v, list)}
    res["R_adj"] = 1.0 - acc["adj_num"] / max(acc["adj_den"], 1e-12)
    res["gap1"] = res["TPE1_G"] - res["TPE1_P"]
    res["gap7"] = res["TPE7_G"] - res["TPE7_P"]
    res["gpp_max_abs_err"] = acc["gpp_err"]
    res.update(frames=a.frames, scale=a.scale, width=path[0].width, height=path[0].height,
               num_gaussians=model.num, eval_time_s=time.time() - t0)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res))


if __name__ == "__main__":
    main()
