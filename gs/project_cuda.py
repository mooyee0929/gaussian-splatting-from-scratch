"""Autograd wrapper around the fused CUDA projection + SH kernel."""
from __future__ import annotations

import torch
from torch import Tensor

from ._backend import ext
from .camera import Camera
from .projection import Projected

BBOX_MODES = {"paper": 0, "gsplat": 1}


class _Project(torch.autograd.Function):
    @staticmethod
    def forward(ctx, means, scales, quats, sh0, shN, viewmat, fx, fy, cx, cy, width, height, degree,
                opacities, bbox_mode, bound_sigma):
        means, scales, quats, sh0, shN = (x.contiguous().float() for x in (means, scales, quats, sh0, shN))
        op = opacities.detach().contiguous().float() if opacities is not None else means.new_empty(0)
        means2d, conics, depths, radii, colors, extent = ext().project_forward(
            means, scales, quats, sh0, shN, viewmat, fx, fy, cx, cy, width, height, degree, op,
            bbox_mode, bound_sigma)
        ctx.save_for_backward(means, scales, quats, sh0, shN, viewmat, radii, colors)
        ctx.cam = (fx, fy, cx, cy, width, height, degree)
        ctx.mark_non_differentiable(depths, radii, extent)
        return means2d, conics, depths, radii, colors, extent

    @staticmethod
    def backward(ctx, g_means2d, g_conics, _g_depths, _g_radii, g_colors, _g_extent):
        means, scales, quats, sh0, shN, viewmat, radii, colors = ctx.saved_tensors
        z2 = lambda g, like: torch.zeros_like(like) if g is None else g.contiguous().float()
        d_means, d_scales, d_quats, d_sh0, d_shN = ext().project_backward(
            means, scales, quats, sh0, shN, viewmat, *ctx.cam, radii, colors,
            z2(g_means2d, means[:, :2]), z2(g_conics, means), z2(g_colors, means))
        return (d_means, d_scales, d_quats, d_sh0, d_shN if shN.numel() else None,
                None, None, None, None, None, None, None, None, None, None, None)


def project_cuda(means: Tensor, scales: Tensor, quats: Tensor, sh: Tensor, cam: Camera,
                 degree: int, shN: Tensor | None = None, opacities: Tensor | None = None,
                 bbox: str = "paper", bound_sigma: float = 3.0) -> tuple[Projected, Tensor]:
    """Fused equivalent of ``project_gaussians`` + ``sh_colors``; returns (projected, colors).

    ``sh`` is either all coefficients (N, K, 3), or with ``shN`` given, just the DC term
    (N, 1, 3) while ``shN`` holds the rest (N, K-1, 3): that skips concatenating them each step.
    ``bbox="gsplat"`` uses gsplat's opacity-aware per-axis tile footprint (needs ``opacities``);
    ``projected.extent`` then holds the per-axis half-extents the rasterizer should bin with.
    """
    viewmat = torch.cat([cam.R.detach().double().cpu(), cam.t.detach().double().cpu()[:, None]], dim=1)
    empty = sh.new_empty(0)
    means2d, conics, depths, radii, colors, extent = _Project.apply(
        means, scales, quats, sh, empty if shN is None else shN, viewmat, float(cam.fx),
        float(cam.fy), float(cam.cx), float(cam.cy), int(cam.width), int(cam.height), int(degree),
        opacities, BBOX_MODES[bbox], float(bound_sigma))
    return Projected(means2d, conics, depths, radii, cov2d=None, extent=extent), colors
