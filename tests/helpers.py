"""Shared test fixtures: random scenes and a naive per-pixel rasterizer."""
from __future__ import annotations

import math

import torch

from gs.camera import Camera, look_at
from gs.projection import tile_rect
from gs.rasterize_ref import ALPHA_MAX, ALPHA_MIN, T_MIN


def make_camera(width: int = 48, height: int = 40, device: str = "cpu",
                dtype: torch.dtype = torch.float32) -> Camera:
    R, t = look_at(torch.tensor([0.3, -0.2, -4.0], dtype=dtype), torch.zeros(3, dtype=dtype),
                   torch.tensor([0.0, -1.0, 0.0], dtype=dtype))
    f = 0.9 * width
    return Camera(R.to(device), t.to(device), f, f * 1.05, width / 2 + 0.7, height / 2 - 0.4,
                  width, height)


def random_scene(n: int, device: str = "cpu", dtype: torch.dtype = torch.float32, seed: int = 0,
                 sh_degree: int = 0) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    k = (sh_degree + 1) ** 2
    return {
        "means": (torch.rand(n, 3, generator=g, dtype=dtype) * 2 - 1).to(device) * 1.2,
        "scales": (torch.rand(n, 3, generator=g, dtype=dtype) * 0.15 + 0.03).to(device),
        "quats": torch.randn(n, 4, generator=g, dtype=dtype).to(device),
        "opacities": (torch.rand(n, generator=g, dtype=dtype) * 0.9 + 0.05).to(device),
        "sh": (torch.randn(n, k, 3, generator=g, dtype=dtype) * 0.5).to(device),
    }


def naive_rasterize(means2d, conics, colors, opacities, depths, radii, width, height,
                    background=None, tile=16):
    """Loop over pixels and depth-sorted Gaussians exactly as the CUDA kernel does."""
    C = colors.shape[1]
    bg = torch.zeros(C, dtype=colors.dtype) if background is None else background
    x0, x1, y0, y1 = tile_rect(means2d, radii, width, height, tile)
    order = torch.argsort(depths, stable=True).tolist()
    img = torch.zeros(height, width, C, dtype=colors.dtype)
    acc = torch.zeros(height, width, dtype=colors.dtype)
    for v in range(height):
        for u in range(width):
            tx, ty = u // tile, v // tile
            T, col = 1.0, torch.zeros(C, dtype=colors.dtype)
            for i in order:
                if radii[i] <= 0 or not (x0[i] <= tx < x1[i] and y0[i] <= ty < y1[i]):
                    continue
                dx = float(means2d[i, 0]) - (u + 0.5)
                dy = float(means2d[i, 1]) - (v + 0.5)
                a, b, c = conics[i].tolist()
                power = -0.5 * (a * dx * dx + c * dy * dy) - b * dx * dy
                if power > 0:
                    continue
                alpha = min(ALPHA_MAX, float(opacities[i]) * math.exp(power))
                if alpha < ALPHA_MIN:
                    continue
                if T * (1 - alpha) < T_MIN:
                    break
                col = col + colors[i] * alpha * T
                T *= 1 - alpha
            img[v, u] = col + T * bg
            acc[v, u] = 1 - T
    return img, acc
