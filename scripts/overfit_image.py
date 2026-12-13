"""M1 demo: fit Gaussians to a single photograph through a fixed camera.

Random Gaussians are placed in a slab in front of the camera and optimised with L1 + SSIM;
there is no densification. Reports PSNR over iterations and the time per iteration of the
chosen rasterizer backend, and writes results/overfit_<backend>.json plus a side-by-side PNG.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import torch
from PIL import Image

from gs.camera import Camera
from gs.losses import gs_loss, psnr, ssim
from gs.model import GaussianModel, render


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--num", type=int, default=20_000)
    ap.add_argument("--iters", type=int, default=2000)
    ap.add_argument("--backend", default="ref", choices=["ref", "cuda_raster", "cuda"])
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    dev = "cuda"
    pil = Image.open(args.image).convert("RGB")
    h = int(round(pil.height * args.width / pil.width))
    gt = torch.from_numpy(np.asarray(pil.resize((args.width, h), Image.LANCZOS)).copy()).to(dev).float() / 255
    f = float(args.width)
    cam = Camera(torch.eye(3, device=dev), torch.zeros(3, device=dev), f, f, args.width / 2, h / 2,
                 args.width, h)

    torch.manual_seed(0)
    n = args.num
    z = 2.0 + torch.rand(n, device=dev)
    uv = torch.rand(n, 2, device=dev) * torch.tensor([args.width, h], device=dev)
    means = torch.stack([(uv[:, 0] - cam.cx) * z / f, (uv[:, 1] - cam.cy) * z / f, z], dim=-1)
    model = GaussianModel.from_points(means, torch.rand(n, 3, device=dev), sh_degree=0,
                                      init_opacity=0.5)
    with torch.no_grad():
        model.scales.fill_(float(np.log(2.5 * 2.5 / f)))  # ~2.5 px footprint at z = 2.5
    opt = torch.optim.Adam([
        {"params": [model.means], "lr": 1e-3}, {"params": [model.scales], "lr": 5e-3},
        {"params": [model.quats], "lr": 1e-3}, {"params": [model.opacities], "lr": 5e-2},
        {"params": [model.sh0], "lr": 1e-2},
    ], eps=1e-15)

    curve = []
    torch.cuda.synchronize()
    t0 = time.time()
    for it in range(1, args.iters + 1):
        out = render(model, cam, 0, backend=args.backend)
        loss = gs_loss(out.image, gt)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        if it % 100 == 0 or it == 1:
            curve.append({"iter": it, "psnr": psnr(out.image.detach().clamp(0, 1), gt).item(),
                          "elapsed_s": time.time() - t0})
            print(json.dumps(curve[-1]), flush=True)
    torch.cuda.synchronize()
    elapsed = time.time() - t0
    with torch.no_grad():
        final = render(model, cam, 0, backend=args.backend).image.clamp(0, 1)
    res = {
        "image": Path(args.image).name, "backend": args.backend, "resolution": [args.width, h],
        "num_gaussians": n, "iters": args.iters, "psnr": psnr(final, gt).item(),
        "ssim": ssim(final, gt).item(), "time_s": elapsed, "ms_per_iter": 1000 * elapsed / args.iters,
        "gpu": torch.cuda.get_device_name(), "curve": curve,
    }
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"overfit_{args.backend}.json").write_text(json.dumps(res, indent=2))
    iio.imwrite(out_dir / f"overfit_{args.backend}.png",
                (torch.cat([gt, final], 1) * 255).byte().cpu().numpy())
    print(json.dumps({k: v for k, v in res.items() if k != "curve"}))


if __name__ == "__main__":
    main()
