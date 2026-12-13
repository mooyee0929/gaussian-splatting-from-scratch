"""Render with gsplat (used only as the reference implementation in comparisons)."""
from __future__ import annotations

import torch

from .camera import Camera
from .model import GaussianModel, RenderOutput
from .projection import NEAR_PLANE


def render_gsplat(model: GaussianModel, cam: Camera, sh_degree: int,
                  background: torch.Tensor | None = None) -> RenderOutput:
    from gsplat import rasterization

    p = model.activated()
    dev = p["means"].device
    view = torch.eye(4, device=dev)
    view[:3, :3] = cam.R.to(dev)
    view[:3, 3] = cam.t.to(dev)
    K = torch.tensor([[cam.fx, 0, cam.cx], [0, cam.fy, cam.cy], [0, 0, 1]], device=dev)
    img, alpha, meta = rasterization(
        p["means"], p["quats"], p["scales"], p["opacities"], p["sh"], view[None], K[None],
        cam.width, cam.height, sh_degree=sh_degree, near_plane=NEAR_PLANE, packed=False,
        backgrounds=None if background is None else background[None])
    means2d = meta["means2d"]
    if means2d.requires_grad:
        means2d.retain_grad()
    radii = meta["radii"][0]
    if radii.dim() == 2:  # gsplat >= 1.5 returns per-axis radii
        radii = radii.max(dim=-1).values
    return RenderOutput(img[0], alpha[0, ..., 0], _Squeezed(means2d), radii.int(), None)


class _Squeezed:
    """View of gsplat's (1, N, 2) means2d whose ``.grad`` is (N, 2), for the densifier."""

    def __init__(self, t: torch.Tensor):
        self._t = t

    @property
    def grad(self):
        return None if self._t.grad is None else self._t.grad[0]
