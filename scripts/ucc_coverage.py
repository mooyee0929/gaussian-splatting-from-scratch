"""Stage 1 diagnostic for UCC: quantify gradient starvation & bias across 3 rasterizer cutoffs."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gs.data import Scene, load_colmap_scene
from gs.densify import Densifier
from gs.losses import gs_loss
from gs.model import GaussianModel, RenderOptions, render
from gs.train import TrainConfig, make_optimizer, means_lr


VARIANTS = {
    "std": RenderOptions(bound_sigma=3.0, alpha_min=1.0 / 255.0, t_min=1e-4),
    "relax_bound": RenderOptions(bound_sigma=6.0, alpha_min=1.0 / 255.0, t_min=1e-4),
    "relax_alpha": RenderOptions(bound_sigma=3.0, alpha_min=1e-9, t_min=1e-4),
    "relax_T": RenderOptions(bound_sigma=3.0, alpha_min=1.0 / 255.0, t_min=1e-20),
    "untrunc": RenderOptions(bound_sigma=6.0, alpha_min=1e-9, t_min=1e-20),
}


def make_random_init(scene: Scene, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed + 101)
    n = scene.points.shape[0]
    lo = scene.points.min(dim=0).values
    hi = scene.points.max(dim=0).values
    pts = lo + (hi - lo) * torch.rand(n, 3, generator=g)
    cols = torch.rand(n, 3, generator=g)
    return pts, cols


def probe_checkpoint(model: GaussianModel, scene: Scene, degree: int, bg: torch.Tensor,
                     device: str, n_probe_views: int = 16) -> dict:
    """Measure per-view and multi-view gradient coverage vs untruncated reference."""
    cams = scene.train_cams
    step = max(1, len(cams) // n_probe_views)
    idx = list(range(0, len(cams), step))[:n_probe_views]
    params = [model.means, model.scales, model.quats, model.opacities, model.sh0, model.shN]

    # Collect per-Gaussian squared gradient norms summed across views, plus per-view masks.
    grad_vecs: dict[str, torch.Tensor] = {}
    per_view_sq_norm: dict[str, list[torch.Tensor]] = {k: [] for k in VARIANTS}
    total_d = sum(p.numel() // model.num for p in params)

    for name, opts in VARIANTS.items():
        flat = torch.zeros(model.num, total_d, device=device)
        for ci in idx:
            cam = cams[ci].to(device)
            gt = scene.train_images[ci].to(device).float() / 255.0
            model.zero_grad(set_to_none=True)
            out = render(model, cam, degree, bg, backend="cuda", opts=opts)
            loss = gs_loss(out.image, gt, 0.2)
            loss.backward()
            off = 0
            single_sq = torch.zeros(model.num, device=device)
            for p in params:
                d = p.numel() // model.num
                if p.grad is not None:
                    g = p.grad.detach().reshape(model.num, d)
                    flat[:, off:off + d] += g
                    single_sq += g.pow(2).sum(-1)
                off += d
            per_view_sq_norm[name].append(single_sq)
        grad_vecs[name] = flat

    model.zero_grad(set_to_none=True)

    g_ref = grad_vecs["untrunc"]
    ref_norm_per_g = g_ref.norm(dim=1)
    active_multi = ref_norm_per_g > 1e-12
    ref_total_norm = float(g_ref.norm().item()) + 1e-30

    # Per-view starvation rates (averaged over probed views with >0 active Gaussians)
    out_summary = {"n_gaussians": int(model.num), "n_probe_views": len(idx),
                   "active_multi": int(active_multi.sum().item())}
    for name in VARIANTS:
        g_cur = grad_vecs[name]
        cur_norm_per_g = g_cur.norm(dim=1)
        zero_multi = active_multi & (cur_norm_per_g <= 1e-18)
        starve_multi = float(zero_multi.sum().item()) / max(int(active_multi.sum().item()), 1)
        rel_l2_diff = float((g_ref - g_cur).norm().item()) / ref_total_norm
        # Per-Gaussian cosine similarity on active_multi
        cos = torch.nn.functional.cosine_similarity(g_ref[active_multi], g_cur[active_multi], dim=1)
        # Per-view starvation average
        pv_rates = []
        pv_active = []
        for vi in range(len(idx)):
            ref_v = per_view_sq_norm["untrunc"][vi] > 1e-24
            cur_v = per_view_sq_norm[name][vi] > 1e-36
            n_act = int(ref_v.sum().item())
            if n_act > 0:
                pv_rates.append(float((ref_v & ~cur_v).sum().item()) / n_act)
                pv_active.append(n_act)
        out_summary[name] = {
            "starve_per_view": sum(pv_rates) / max(len(pv_rates), 1),
            "starve_multi_view": starve_multi,
            "rel_l2_bias": rel_l2_diff,
            "mean_cos_sim": float(cos.mean().item()) if cos.numel() else 1.0,
            "mean_active_per_view": sum(pv_active) / max(len(pv_active), 1),
        }
    return out_summary


def run_probe(scene_name: str, init_mode: str, iters: int = 7000, seed: int = 0,
              device: str = "cuda") -> dict:
    scene_dir = ROOT / "data" / "360_v2" / scene_name
    scene = load_colmap_scene(scene_dir, images="images_4")
    torch.manual_seed(seed)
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
    probe_iters = {0, 500, 1500, 3000, iters}
    checkpoints = []

    t0 = time.time()
    # Iter 0 probe
    checkpoints.append({"iter": 0, **probe_checkpoint(model, scene, 0, bg, device)})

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
        out = render(model, cam, degree, bg, backend="cuda")
        loss = gs_loss(out.image, gt, cfg.lambda_ssim)
        loss.backward()
        if it < cfg.densify.stop:
            dens.accumulate(out.means2d, out.radii, cam.width, cam.height)
        opt.step()
        opt.zero_grad(set_to_none=True)
        dens.step(it, model, opt)
        if it in probe_iters:
            checkpoints.append({"iter": it, **probe_checkpoint(model, scene, degree, bg, device)})
            print(f"[{scene_name}/{init_mode}] iter={it} N={model.num} std_starve_pv={checkpoints[-1]['std']['starve_per_view']:.3f} bias={checkpoints[-1]['std']['rel_l2_bias']:.3f}", flush=True)

    return {"scene": scene_name, "init": init_mode, "elapsed_s": time.time() - t0, "checkpoints": checkpoints}


def format_md(runs: list[dict]) -> str:
    lines = ["# UCC Stage 1 — Cutoff Gradient Coverage Report\n"]
    lines.append("| scene | init | iter | N | per-view starve (std) | multi-view starve (std) | starve by bound | starve by alpha | starve by T_min | rel L2 bias (std) | bias bound | bias alpha | bias T_min |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in runs:
        for c in r["checkpoints"]:
            s = c["std"]
            rb, ra, rt = c["relax_bound"], c["relax_alpha"], c["relax_T"]
            # Marginal recovery when relaxing ONE cutoff (starve drops from std to relaxed)
            sb = max(0.0, s["starve_per_view"] - rb["starve_per_view"])
            sa = max(0.0, s["starve_per_view"] - ra["starve_per_view"])
            st = max(0.0, s["starve_per_view"] - rt["starve_per_view"])
            # Rel L2 error still missing when only that cutoff is NOT relaxed vs untruncated? Better: marginal bias reduction (s - r) or standalone bias of untruncated vs each cutoff!
            # Actually let's compute bias reduced by relaxing each cutoff: s_bias vs r_bias shows remaining bias; even clearer: untruncated minus std, and each single relaxation's rel_l2_bias vs untruncated!
            lines.append(
                f"| {r['scene']} | {r['init']} | {c['iter']} | {c['n_gaussians']} | "
                f"{s['starve_per_view']*100:.2f}% | {s['starve_multi_view']*100:.2f}% | "
                f"{sb*100:.2f}% | {sa*100:.2f}% | {st*100:.2f}% | "
                f"{s['rel_l2_bias']*100:.2f}% | {rb['rel_l2_bias']*100:.2f}% | {ra['rel_l2_bias']*100:.2f}% | {rt['rel_l2_bias']*100:.2f}% |"
            )
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", nargs="+", default=["bicycle", "bonsai"])
    ap.add_argument("--inits", nargs="+", default=["colmap", "random"])
    ap.add_argument("--iters", type=int, default=7000)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results" / "ucc")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    runs = []
    for sc in args.scenes:
        for im in args.inits:
            runs.append(run_probe(sc, im, iters=args.iters))
    (args.out_dir / "stage1_coverage.json").write_text(json.dumps(runs, indent=2))
    (args.out_dir / "stage1_coverage.md").write_text(format_md(runs))
    print("STAGE1_UCC_DONE")


if __name__ == "__main__":
    main()
