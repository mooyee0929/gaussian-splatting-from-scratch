"""Autograd wrapper around the CUDA rasterizer (float32 only)."""
from __future__ import annotations

import torch
from torch import Tensor

from ._backend import ext


class _Rasterize(torch.autograd.Function):
    @staticmethod
    def forward(ctx, means2d, conics, colors, opacities, depths, radii, width, height, background):
        means2d = means2d.contiguous().float()
        conics = conics.contiguous().float()
        colors = colors.contiguous().float()
        opacities = opacities.contiguous().float()
        background = background.contiguous().float()
        img, final_T, n_contrib, ranges, point_list = ext().rasterize_forward(
            means2d, conics, colors, opacities, depths.contiguous().float(),
            radii.contiguous().int(), background, width, height)
        ctx.save_for_backward(means2d, conics, colors, opacities, background, ranges, point_list,
                              final_T, n_contrib)
        ctx.mark_non_differentiable(final_T)
        return img, 1.0 - final_T

    @staticmethod
    def backward(ctx, grad_img, grad_alpha):
        (means2d, conics, colors, opacities, background, ranges, point_list,
         final_T, n_contrib) = ctx.saved_tensors
        if grad_alpha is None:
            grad_alpha = torch.zeros_like(final_T)
        d_m, d_con, d_op, d_col = ext().rasterize_backward(
            means2d, conics, colors, opacities, background, ranges, point_list, final_T, n_contrib,
            grad_img.contiguous().float(), grad_alpha.contiguous().float())
        return d_m, d_con, d_col, d_op, None, None, None, None, None


def rasterize_cuda(means2d: Tensor, conics: Tensor, colors: Tensor, opacities: Tensor,
                   depths: Tensor, radii: Tensor, width: int, height: int,
                   background: Tensor | None = None) -> tuple[Tensor, Tensor]:
    """Same signature and semantics as :func:`gs.rasterize_ref.rasterize_ref`."""
    if background is None:
        background = torch.zeros(colors.shape[1], device=colors.device)
    return _Rasterize.apply(means2d, conics, colors, opacities, depths, radii, width, height,
                            background)


def rasterize_forward_raw(means2d, conics, colors, opacities, depths, radii, width, height,
                          background):
    """Direct forward call returning every intermediate (for tests and profiling)."""
    return ext().rasterize_forward(means2d.contiguous().float(), conics.contiguous().float(),
                                   colors.contiguous().float(), opacities.contiguous().float(),
                                   depths.contiguous().float(), radii.contiguous().int(),
                                   background.contiguous().float(), width, height)
