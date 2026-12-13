"""Measure forward and gradient error of the CUDA backend against the PyTorch reference.

Full render (projection + SH degree 3 + rasterization), random scenes of several sizes,
loss = sum(image * random weights). Reports max |cuda - ref| / max |ref| per parameter and
the forward max abs error. Writes results/grad_parity.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))
from helpers import make_camera, random_scene  # noqa: E402

from gs.model import GaussianModel, render  # noqa: E402

NAMES = ("means", "scales", "quats", "opacities", "sh0", "shN")


def run(n: int, w: int, h: int, seed: int) -> dict:
    cam = make_camera(w, h, device="cuda")
    s = random_scene(n, device="cuda", seed=seed, sh_degree=3)
    weights = torch.randn(h, w, 3, device="cuda", generator=torch.Generator("cuda").manual_seed(seed))
    out = {}
    for backend in ("ref", "cuda"):
        model = GaussianModel(s["means"].clone(), torch.log(s["scales"]), s["quats"].clone(),
                              torch.logit(s["opacities"]), s["sh"][:, :1].clone(), s["sh"][:, 1:].clone(), 3)
        img = render(model, cam, 3, backend=backend).image
        (img * weights).sum().backward()
        out[backend] = (img.detach(), {k: getattr(model, k).grad for k in NAMES})
    (img_r, g_r), (img_c, g_c) = out["ref"], out["cuda"]
    rel = {k: ((g_c[k] - g_r[k]).abs().max() / g_r[k].abs().max()).item() for k in NAMES}
    return {"num_gaussians": n, "resolution": [w, h], "seed": seed,
            "forward_max_abs_err": (img_c - img_r).abs().max().item(), "grad_rel_max_err": rel}


def main() -> None:
    cases = [(200, 64, 48, 0), (2000, 160, 120, 1), (20000, 320, 240, 2)]
    res = {"gpu": torch.cuda.get_device_name(), "dtype": "float32", "cases": [run(*c) for c in cases]}
    res["worst_grad_rel_err"] = max(max(c["grad_rel_max_err"].values()) for c in res["cases"])
    res["worst_forward_abs_err"] = max(c["forward_max_abs_err"] for c in res["cases"])
    Path("results/grad_parity.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
