"""Image losses and metrics: L1, SSIM (11x11 Gaussian window, sigma 1.5), PSNR."""
from __future__ import annotations

import functools

import torch
import torch.nn.functional as F
from torch import Tensor


@functools.lru_cache(maxsize=8)
def _gauss1d(size: int, sigma: float, device: str, dtype: torch.dtype) -> Tensor:
    x = torch.arange(size, dtype=torch.float64) - (size - 1) / 2
    g = torch.exp(-(x * x) / (2 * sigma * sigma))
    return (g / g.sum()).to(device=device, dtype=dtype)


def _blur(x: Tensor, size: int, sigma: float) -> Tensor:
    """Separable Gaussian blur of (N, 1, H, W) with zero ('same') padding."""
    g = _gauss1d(size, sigma, str(x.device), x.dtype)
    pad = size // 2
    x = F.conv2d(x, g.view(1, 1, size, 1), padding=(pad, 0))
    return F.conv2d(x, g.view(1, 1, 1, size), padding=(0, pad))


def ssim(img: Tensor, ref: Tensor, size: int = 11, sigma: float = 1.5) -> Tensor:
    """Mean SSIM of two (H, W, C) or (B, C, H, W) images in [0, 1] ('same' padding, as in 3DGS).

    The 11x11 Gaussian window is applied as two 1D passes over one stacked batch of the five
    moment images; a grouped 2D convolution gives the same values but its backward is two
    orders of magnitude slower on a V100.
    """
    if img.dim() == 3:
        img = img.permute(2, 0, 1)[None]
        ref = ref.permute(2, 0, 1)[None]
    B, C, H, W = img.shape
    stack = torch.cat([img, ref, img * img, ref * ref, img * ref], dim=0)   # (5B, C, H, W)
    m = _blur(stack.reshape(5 * B * C, 1, H, W), size, sigma).reshape(5, B, C, H, W)
    mu1, mu2 = m[0], m[1]
    s11 = m[2] - mu1 * mu1
    s22 = m[3] - mu2 * mu2
    s12 = m[4] - mu1 * mu2
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    num = (2 * mu1 * mu2 + c1) * (2 * s12 + c2)
    den = (mu1 * mu1 + mu2 * mu2 + c1) * (s11 + s22 + c2)
    return (num / den).mean()


def psnr(img: Tensor, ref: Tensor) -> Tensor:
    mse = torch.mean((img - ref) ** 2)
    return -10.0 * torch.log10(mse)


def gs_loss(img: Tensor, ref: Tensor, lambda_ssim: float = 0.2) -> Tensor:
    """(1 - lambda) * L1 + lambda * (1 - SSIM), the 3DGS training loss."""
    return (1 - lambda_ssim) * (img - ref).abs().mean() + lambda_ssim * (1 - ssim(img, ref))


class _FusedSSIM(torch.autograd.Function):
    """Mean SSIM of (H, W, C) images with the fused CUDA kernel; gradient for ``img`` only."""

    @staticmethod
    def forward(ctx, img: Tensor, ref: Tensor) -> Tensor:
        from ._backend import ext
        img = img.contiguous().float()
        ref = ref.contiguous().float()
        need = img.requires_grad
        smap, P, Q, R = ext().ssim_forward(img, ref, need)
        ctx.save_for_backward(img, ref, P, Q, R)
        return smap.mean()

    @staticmethod
    def backward(ctx, grad):
        from ._backend import ext
        img, ref, P, Q, R = ctx.saved_tensors
        return ext().ssim_backward(img, ref, P, Q, R, grad.reshape(1).contiguous().float()), None


def ssim_fused(img: Tensor, ref: Tensor) -> Tensor:
    """Same value as :func:`ssim` for (H, W, C) CUDA images (11x11 window, zero padding)."""
    return _FusedSSIM.apply(img, ref)


def gs_loss_fused(img: Tensor, ref: Tensor, lambda_ssim: float = 0.2) -> Tensor:
    """:func:`gs_loss` with the fused SSIM kernel."""
    return (1 - lambda_ssim) * (img - ref).abs().mean() + lambda_ssim * (1 - ssim_fused(img, ref))
