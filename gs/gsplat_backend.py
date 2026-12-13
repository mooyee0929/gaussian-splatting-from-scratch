"""Render with gsplat (used only as the reference implementation in comparisons)."""
from __future__ import annotations

import torch

from .camera import Camera
from .model import GaussianModel, RenderOutput
from .projection import NEAR_PLANE, tile_rect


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
    radii = paper_radii(meta["radii"][0], meta["conics"][0], means2d[0].detach(), cam)
    return RenderOutput(img[0], alpha[0, ..., 0], _Squeezed(means2d), radii, None)


@torch.no_grad()
def paper_radii(g_radii: torch.Tensor, conics: torch.Tensor, means2d: torch.Tensor,
                cam: Camera) -> torch.Tensor:
    """Radii as the paper (and gs/projection.py) defines them, from gsplat's own conics.

    gsplat >= 1.5 returns tighter per-axis radii. The densifier uses radii for its visibility
    count and its screen-size pruning, so feeding it gsplat's radii would change densification,
    not rendering. Recomputing ``ceil(3 sqrt(lambda_max))`` keeps the comparison on the renderer.
    """
    vis = (g_radii > 0).all(dim=-1) if g_radii.dim() == 2 else g_radii > 0
    a, b, c = conics.unbind(-1)
    det = a * c - b * b
    ok = vis & (det > 0)
    det = torch.where(ok, det, torch.ones_like(det))
    ca, cb, cc = c / det, -b / det, a / det          # 2D covariance
    mid = 0.5 * (ca + cc)
    lam = mid + torch.sqrt(torch.clamp_min(mid * mid - (ca * cc - cb * cb), 0.1))
    r = torch.where(ok, torch.ceil(3.0 * torch.sqrt(lam)), torch.zeros_like(lam)).int()
    x0, x1, y0, y1 = tile_rect(means2d, r, cam.width, cam.height)
    return torch.where((x1 > x0) & (y1 > y0), r, torch.zeros_like(r))


class _Squeezed:
    """View of gsplat's (1, N, 2) means2d whose ``.grad`` is (N, 2), for the densifier."""

    def __init__(self, t: torch.Tensor):
        self._t = t

    @property
    def grad(self):
        return None if self._t.grad is None else self._t.grad[0]
