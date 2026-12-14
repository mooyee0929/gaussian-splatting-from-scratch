"""Training loop: 3DGS optimisation on a COLMAP scene, with a swappable rasterizer backend."""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch

from .data import Scene, load_colmap_scene
from .densify import Densifier, DensifyConfig
from .losses import gs_loss, gs_loss_fused, psnr, ssim
from .model import GaussianModel, RenderOptions, compute_filter3d, render


@dataclass
class TrainConfig:
    iters: int = 30_000
    sh_degree: int = 3
    sh_every: int = 1000             # raise the active SH degree every this many iterations
    lr_means: float = 1.6e-4         # * extent, decayed exponentially to lr_means_final
    lr_means_final: float = 1.6e-6
    lr_scales: float = 5e-3
    lr_quats: float = 1e-3
    lr_opacities: float = 5e-2
    lr_sh0: float = 2.5e-3
    lr_shN: float = 2.5e-3 / 20
    lambda_ssim: float = 0.2
    background: tuple[float, float, float] = (0.0, 0.0, 0.0)
    backend: str = "cuda"            # "cuda", "ref" or "gsplat"
    seed: int = 0
    log_every: int = 100
    densify: DensifyConfig = field(default_factory=DensifyConfig)
    # Improvement switches; every default is the baseline (see README "Improvements").
    alpha_max: float = 0.99          # per-splat alpha clamp (gsplat: 0.999)
    bbox: str = "paper"              # tile footprint: "paper" or "gsplat" (opacity-aware, per axis)
    absgrad: bool = False            # AbsGS: densify on sum |dL/dmean2d| (use grad_threshold 8e-4)
    filter3d: bool = False           # Mip-Splatting 3D smoothing filter
    adam: str = "torch"              # "torch", "fused" (torch fused=True) or "selective"
    ssim_impl: str = "torch"         # "torch" or "fused" (CUDA kernel, same values)
    sh_split: bool = False           # skip concatenating sh0/shN each step (same values)
    exposure: bool = False           # per-training-image affine colour correction (train only)
    lr_exposure: float = 1e-3
    # PAT pilot (gs/pat.py): order-sensitivity loss on adjacent fragment pairs; 0 = off (baseline).
    pat_lambda: float = 0.0
    pat_start: int = 500
    pat_tiles: int = 32              # random 16x16 tiles per step that the loss is evaluated on
    pat_k: int = 128                 # composited fragments per pixel considered
    pat_eps: float = 1.0             # ambiguous if |dt*| < eps (sigma_i + sigma_j), or inverted


def make_optimizer(model: GaussianModel, cfg: TrainConfig, extent: float) -> torch.optim.Adam:
    groups = [
        {"params": [model.means], "lr": cfg.lr_means * extent, "name": "means"},
        {"params": [model.scales], "lr": cfg.lr_scales, "name": "scales"},
        {"params": [model.quats], "lr": cfg.lr_quats, "name": "quats"},
        {"params": [model.opacities], "lr": cfg.lr_opacities, "name": "opacities"},
        {"params": [model.sh0], "lr": cfg.lr_sh0, "name": "sh0"},
        {"params": [model.shN], "lr": cfg.lr_shN, "name": "shN"},
    ]
    if cfg.adam == "selective":
        from .optim import SelectiveAdam
        return SelectiveAdam(groups, lr=0.0, eps=1e-15)
    return torch.optim.Adam(groups, lr=0.0, eps=1e-15, fused=cfg.adam == "fused")


def means_lr(it: int, cfg: TrainConfig, extent: float) -> float:
    t = min(it / max(cfg.iters, 1), 1.0)
    return extent * math.exp((1 - t) * math.log(cfg.lr_means) + t * math.log(cfg.lr_means_final))


def render_view(model, cam, sh_degree, bg, backend, opts: RenderOptions | None = None):
    if backend == "gsplat":
        from .gsplat_backend import render_gsplat
        return render_gsplat(model, cam, sh_degree, bg)
    return render(model, cam, sh_degree, bg, backend=backend, opts=opts)


def render_options(cfg: TrainConfig, filter3d=None, keep_aux: bool = False) -> RenderOptions:
    return RenderOptions(alpha_max=cfg.alpha_max, bbox=cfg.bbox, sh_split=cfg.sh_split,
                         absgrad=cfg.absgrad, filter3d=filter3d, keep_aux=keep_aux)


def train(scene: Scene, cfg: TrainConfig, out_dir: Path | None = None, device: str = "cuda",
          log=print) -> tuple[GaussianModel, dict]:
    torch.manual_seed(cfg.seed)
    torch.backends.cudnn.benchmark = True
    model = GaussianModel.from_points(scene.points.to(device), scene.colors.to(device), cfg.sh_degree)
    opt = make_optimizer(model, cfg, scene.extent)
    dens = Densifier(cfg.densify, scene.extent, model.num, torch.device(device))
    bg = torch.tensor(cfg.background, device=device)
    gen = torch.Generator().manual_seed(cfg.seed)
    order: list[int] = []
    history = []
    loss_fn = gs_loss_fused if cfg.ssim_impl == "fused" else gs_loss
    train_cams_dev = [c.to(device) for c in scene.train_cams] if cfg.filter3d else None
    filt = compute_filter3d(model.means.detach(), train_cams_dev) if cfg.filter3d else None
    # Exposure compensation: image_i' = (I + A_i) image + b_i, A_i and b_i learned per training
    # image and initialised to zero; test views are rendered without it (no test-time fitting).
    expo = expo_opt = None
    if cfg.exposure:
        expo = torch.zeros(len(scene.train_cams), 12, device=device, requires_grad=True)
        expo_opt = torch.optim.Adam([expo], lr=cfg.lr_exposure)
        eye = torch.eye(3, device=device)
    pat_on = cfg.pat_lambda > 0
    if pat_on:
        if cfg.backend != "cuda":
            raise ValueError("PAT needs the cuda backend")
        from .pat import pop_loss, sample_tiles
        pat_gen = torch.Generator(device=device).manual_seed(cfg.seed + 7919)  # own RNG stream
    pst: dict = {}
    torch.cuda.synchronize()
    t0 = time.time()
    for it in range(1, cfg.iters + 1):
        if not order:
            order = torch.randperm(len(scene.train_cams), generator=gen).tolist()
        i = order.pop()
        cam = scene.train_cams[i].to(device)
        gt = scene.train_images[i].to(device, non_blocking=True).float() / 255.0
        for g in opt.param_groups:
            if g["name"] == "means":
                g["lr"] = means_lr(it, cfg, scene.extent)
        degree = min(cfg.sh_degree, (it - 1) // cfg.sh_every)
        out = render_view(model, cam, degree, bg, cfg.backend, render_options(cfg, filt, pat_on))
        img = out.image
        if expo is not None:
            img = (img @ (eye + expo[i, :9].view(3, 3)).T + expo[i, 9:]).contiguous()
        loss = loss_fn(img, gt, cfg.lambda_ssim)
        if pat_on and it >= cfg.pat_start:
            tiles = sample_tiles(cam.width, cam.height, cfg.pat_tiles, pat_gen, device)
            logit = it % cfg.log_every == 0
            lp, st = pop_loss(model, cam, out, cfg.alpha_max, tiles, cfg.pat_k, cfg.pat_eps,
                              want_stats=logit)
            if logit:
                pst = st
            loss = loss + cfg.pat_lambda * lp
        loss.backward()
        if expo_opt is not None:
            expo_opt.step()
            expo_opt.zero_grad(set_to_none=True)
        if it < cfg.densify.stop:
            dens.accumulate(out.means2d, out.radii, cam.width, cam.height, absgrad=out.absgrad)
        if cfg.adam == "selective":
            opt.step(out.radii > 0)
        else:
            opt.step()
        opt.zero_grad(set_to_none=True)
        info = dens.step(it, model, opt)
        if cfg.filter3d and (info or it % 100 == 0):   # any densify step reorders Gaussians
            filt = compute_filter3d(model.means.detach(), train_cams_dev)
        if it % cfg.log_every == 0 or it == 1:
            with torch.no_grad():
                p = psnr(out.image.clamp(0, 1), gt).item()
            rec = {"iter": it, "loss": loss.item(), "psnr_train_view": p, "num": model.num,
                   "elapsed_s": time.time() - t0, **info, **pst}
            history.append(rec)
            log(json.dumps(rec))
    torch.cuda.synchronize()
    train_time = time.time() - t0
    return model, {"train_time_s": train_time, "history": history, "filter3d": filt}


@torch.no_grad()
def evaluate(model: GaussianModel, scene: Scene, cfg: TrainConfig, device: str = "cuda",
             lpips_net: str = "vgg", save_dir: Path | None = None, filter3d=None) -> dict:
    """PSNR / SSIM / LPIPS on the test views, plus forward render FPS."""
    import lpips as lpips_lib  # optional dependency

    lp = lpips_lib.LPIPS(net=lpips_net, verbose=False).to(device)
    bg = torch.tensor(cfg.background, device=device)
    opts = render_options(cfg, filter3d)
    opts.absgrad = False
    ps, ss, ls = [], [], []
    for k, (cam, img) in enumerate(zip(scene.test_cams, scene.test_images)):
        cam = cam.to(device)
        gt = img.to(device).float() / 255.0
        pred = render_view(model, cam, cfg.sh_degree, bg, cfg.backend, opts).image.clamp(0, 1)
        ps.append(psnr(pred, gt).item())
        ss.append(ssim(pred, gt).item())
        ls.append(lp(pred.permute(2, 0, 1)[None] * 2 - 1, gt.permute(2, 0, 1)[None] * 2 - 1).item())
        if save_dir is not None and k < 3:
            import imageio.v3 as iio
            save_dir.mkdir(parents=True, exist_ok=True)
            both = torch.cat([gt, pred], dim=1)
            iio.imwrite(save_dir / f"test_{k:02d}.png", (both * 255).byte().cpu().numpy())
    # Render speed: forward only, all test views, a few passes after warm-up.
    cams = [c.to(device) for c in scene.test_cams]
    for c in cams[:2]:
        render_view(model, c, cfg.sh_degree, bg, cfg.backend, opts)
    torch.cuda.synchronize()
    t0 = time.time()
    n = 0
    while time.time() - t0 < 5.0 or n < len(cams):
        render_view(model, cams[n % len(cams)], cfg.sh_degree, bg, cfg.backend, opts)
        n += 1
    torch.cuda.synchronize()
    fps = n / (time.time() - t0)
    return {"psnr": sum(ps) / len(ps), "ssim": sum(ss) / len(ss), "lpips": sum(ls) / len(ls),
            "render_fps": fps, "num_test_views": len(ps), "lpips_net": lpips_net}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Train 3D Gaussian Splatting on a COLMAP scene")
    ap.add_argument("scene", help="scene folder with sparse/0 and an image folder")
    ap.add_argument("--images", default="images_4")
    ap.add_argument("--iters", type=int, default=30_000)
    ap.add_argument("--backend", default="cuda", choices=["cuda", "cuda_raster", "ref", "gsplat"])
    ap.add_argument("--out", default=None, help="output folder (model .ply, metrics json, renders)")
    ap.add_argument("--result-json", default=None, help="append-free results file to write")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--densify-stop", type=int, default=None)
    ap.add_argument("--no-eval", action="store_true")
    g = ap.add_argument_group("improvements (defaults = baseline)")
    g.add_argument("--alpha-max", type=float, default=0.99)
    g.add_argument("--bbox", default="paper", choices=["paper", "gsplat"])
    g.add_argument("--absgrad", action="store_true")
    g.add_argument("--grad-threshold", type=float, default=None)
    g.add_argument("--filter3d", action="store_true")
    g.add_argument("--adam", default="torch", choices=["torch", "fused", "selective"])
    g.add_argument("--ssim", default="torch", choices=["torch", "fused"])
    g.add_argument("--sh-split", action="store_true")
    g.add_argument("--exposure", action="store_true")
    g.add_argument("--pat-lambda", type=float, default=0.0)
    g.add_argument("--pat-start", type=int, default=500)
    g.add_argument("--pat-tiles", type=int, default=32)
    g.add_argument("--pat-k", type=int, default=128)
    g.add_argument("--pat-eps", type=float, default=1.0)
    args = ap.parse_args(argv)

    cfg = TrainConfig(iters=args.iters, backend=args.backend, seed=args.seed,
                      alpha_max=args.alpha_max, bbox=args.bbox, absgrad=args.absgrad,
                      filter3d=args.filter3d, adam=args.adam, ssim_impl=args.ssim,
                      sh_split=args.sh_split, exposure=args.exposure,
                      pat_lambda=args.pat_lambda, pat_start=args.pat_start,
                      pat_tiles=args.pat_tiles, pat_k=args.pat_k, pat_eps=args.pat_eps)
    if args.grad_threshold is not None:
        cfg.densify.grad_threshold = args.grad_threshold
    if args.densify_stop is not None:
        cfg.densify.stop = args.densify_stop
    elif args.iters < 30_000:
        # Shorter schedules keep the paper's ratio: densify for the first half.
        cfg.densify.stop = min(cfg.densify.stop, args.iters // 2)
    scene = load_colmap_scene(args.scene, images=args.images)
    out_dir = Path(args.out) if args.out else None
    model, tr = train(scene, cfg, out_dir)
    result = {
        "scene": Path(args.scene).name, "images": args.images, "backend": args.backend,
        "iters": args.iters, "resolution": [scene.train_cams[0].width, scene.train_cams[0].height],
        "num_train_views": len(scene.train_cams), "num_gaussians": model.num,
        "train_time_s": tr["train_time_s"], "gpu": torch.cuda.get_device_name(),
        "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9,
        "config": {k: v for k, v in asdict(cfg).items() if k != "densify"} | {"densify": asdict(cfg.densify)},
    }
    if not args.no_eval:
        result.update(evaluate(model, scene, cfg, save_dir=out_dir / "renders" if out_dir else None,
                               filter3d=tr["filter3d"]))
    print(json.dumps({k: v for k, v in result.items() if k != "config"}))
    if out_dir is not None:
        from .export import save_ply
        out_dir.mkdir(parents=True, exist_ok=True)
        if tr["filter3d"] is not None:   # bake the 3D filter so viewers render what was evaluated
            from .model import apply_filter3d
            with torch.no_grad():
                sc, op = apply_filter3d(torch.exp(model.scales), torch.sigmoid(model.opacities),
                                        tr["filter3d"])
                model.scales.data = torch.log(sc)
                model.opacities.data = torch.logit(op.clamp(1e-6, 1 - 1e-6))
        save_ply(model, out_dir / "point_cloud.ply")
        (out_dir / "history.json").write_text(json.dumps(tr["history"]))
    if args.result_json:
        Path(args.result_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.result_json).write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
