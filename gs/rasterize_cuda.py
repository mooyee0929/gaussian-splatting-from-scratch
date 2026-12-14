"""Autograd wrapper around the CUDA rasterizer (float32 only)."""
from __future__ import annotations

import torch
from torch import Tensor

from ._backend import ext

ALPHA_MAX = 0.99   # the original 3DGS clamp; gsplat uses 0.999


def _extent(radii: Tensor, extent: Tensor | None) -> Tensor:
    if extent is None:
        r = radii.contiguous().int()
        return torch.stack([r, r], dim=-1).contiguous()
    return extent.contiguous().int()


class _Rasterize(torch.autograd.Function):
    @staticmethod
    def forward(ctx, means2d, conics, colors, opacities, depths, radii, width, height, background,
                alpha_max, extent, absgrad, alpha_min, t_min, ucc_mode, ucc_seed):
        means2d = means2d.contiguous().float()
        conics = conics.contiguous().float()
        colors = colors.contiguous().float()
        opacities = opacities.contiguous().float()
        background = background.contiguous().float()
        img, final_T, n_contrib, ranges, point_list = ext().rasterize_forward(
            means2d, conics, colors, opacities, depths.contiguous().float(),
            radii.contiguous().int(), _extent(radii, extent), background, width, height, alpha_max,
            alpha_min, t_min, ucc_mode, ucc_seed)
        ctx.save_for_backward(means2d, conics, colors, opacities, background, ranges, point_list,
                              final_T, n_contrib)
        ctx.alpha_max = alpha_max
        ctx.alpha_min = alpha_min
        ctx.t_min = t_min
        ctx.ucc_mode = ucc_mode
        ctx.ucc_seed = ucc_seed
        ctx.absgrad = absgrad   # (N, 2) buffer the backward adds sum |dL/dmean2d| into, or None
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
            grad_img.contiguous().float(), grad_alpha.contiguous().float(), ctx.alpha_max,
            ctx.alpha_min, ctx.t_min, ctx.ucc_mode, ctx.ucc_seed,
            ctx.absgrad if ctx.absgrad is not None else means2d.new_empty(0))
        return (d_m, d_con, d_col, d_op, None, None, None, None, None, None, None, None, None,
                None, None, None)


def rasterize_cuda(means2d: Tensor, conics: Tensor, colors: Tensor, opacities: Tensor,
                   depths: Tensor, radii: Tensor, width: int, height: int,
                   background: Tensor | None = None, alpha_max: float = ALPHA_MAX,
                   extent: Tensor | None = None, absgrad: Tensor | None = None,
                   alpha_min: float = 1.0 / 255.0, t_min: float = 1e-4,
                   ucc_mode: int = 0, ucc_seed: int = 0
                   ) -> tuple[Tensor, Tensor]:
    """Same signature and semantics as :func:`gs.rasterize_ref.rasterize_ref`.

    ``extent`` (N, 2) optionally gives per-axis tile half-extents; by default both are ``radii``.
    ``absgrad`` (N, 2) float32 zeros, if given, receives sum over pixels of |dL/dmean2d| in the
    backward pass (AbsGS); it must be contiguous and is written in place.
    """
    if background is None:
        background = torch.zeros(colors.shape[1], device=colors.device)
    return _Rasterize.apply(means2d, conics, colors, opacities, depths, radii, width, height,
                            background, float(alpha_max), extent, absgrad, float(alpha_min),
                            float(t_min), int(ucc_mode), int(ucc_seed))


def rasterize_forward_raw(means2d, conics, colors, opacities, depths, radii, width, height,
                          background, alpha_max: float = ALPHA_MAX, extent=None,
                          alpha_min: float = 1.0 / 255.0, t_min: float = 1e-4,
                          ucc_mode: int = 0, ucc_seed: int = 0):
    """Direct forward call returning every intermediate (for tests and profiling)."""
    return ext().rasterize_forward(means2d.contiguous().float(), conics.contiguous().float(),
                                   colors.contiguous().float(), opacities.contiguous().float(),
                                   depths.contiguous().float(), radii.contiguous().int(),
                                   _extent(radii, extent), background.contiguous().float(), width,
                                   height, float(alpha_max), float(alpha_min), float(t_min),
                                   int(ucc_mode), int(ucc_seed))
