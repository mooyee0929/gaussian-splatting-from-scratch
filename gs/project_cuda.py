"""Autograd wrapper around the fused CUDA projection + SH kernel."""
from __future__ import annotations

import torch
from torch import Tensor

from ._backend import ext
from .camera import Camera
from .projection import Projected


class _Project(torch.autograd.Function):
    @staticmethod
    def forward(ctx, means, scales, quats, sh, viewmat, fx, fy, cx, cy, width, height, degree):
        means, scales, quats, sh = (x.contiguous().float() for x in (means, scales, quats, sh))
        means2d, conics, depths, radii, colors = ext().project_forward(
            means, scales, quats, sh, viewmat, fx, fy, cx, cy, width, height, degree)
        ctx.save_for_backward(means, scales, quats, sh, viewmat, radii, colors)
        ctx.cam = (fx, fy, cx, cy, width, height, degree)
        ctx.mark_non_differentiable(depths, radii)
        return means2d, conics, depths, radii, colors

    @staticmethod
    def backward(ctx, g_means2d, g_conics, _g_depths, _g_radii, g_colors):
        means, scales, quats, sh, viewmat, radii, colors = ctx.saved_tensors
        z2 = lambda g, like: torch.zeros_like(like) if g is None else g.contiguous().float()
        d_means, d_scales, d_quats, d_sh = ext().project_backward(
            means, scales, quats, sh, viewmat, *ctx.cam, radii, colors,
            z2(g_means2d, means[:, :2]), z2(g_conics, means), z2(g_colors, means))
        return d_means, d_scales, d_quats, d_sh, None, None, None, None, None, None, None, None


def project_cuda(means: Tensor, scales: Tensor, quats: Tensor, sh: Tensor, cam: Camera,
                 degree: int) -> tuple[Projected, Tensor]:
    """Fused equivalent of ``project_gaussians`` + ``sh_colors``; returns (projected, colors)."""
    viewmat = torch.cat([cam.R.detach().double().cpu(), cam.t.detach().double().cpu()[:, None]], dim=1)
    means2d, conics, depths, radii, colors = _Project.apply(
        means, scales, quats, sh, viewmat, float(cam.fx), float(cam.fy), float(cam.cx),
        float(cam.cy), int(cam.width), int(cam.height), int(degree))
    return Projected(means2d, conics, depths, radii, cov2d=None), colors
