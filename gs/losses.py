"""Image losses and metrics: L1, SSIM (11x11 Gaussian window, sigma 1.5), PSNR."""
from __future__ import annotations

import functools

import torch
import torch.nn.functional as F
from torch import Tensor


@functools.lru_cache(maxsize=8)
def _window(size: int, sigma: float, channels: int, device: str, dtype: torch.dtype) -> Tensor:
    x = torch.arange(size, dtype=torch.float64) - (size - 1) / 2
    g = torch.exp(-(x * x) / (2 * sigma * sigma))
    g = g / g.sum()
    w = (g[:, None] * g[None, :]).to(device=device, dtype=dtype)
    return w.expand(channels, 1, size, size).contiguous()


def ssim(img: Tensor, ref: Tensor, size: int = 11, sigma: float = 1.5) -> Tensor:
    """Mean SSIM of two (H, W, C) or (B, C, H, W) images in [0, 1] ('same' padding, as in 3DGS)."""
    if img.dim() == 3:
        img = img.permute(2, 0, 1)[None]
        ref = ref.permute(2, 0, 1)[None]
    C = img.shape[1]
    w = _window(size, sigma, C, str(img.device), img.dtype)
    pad = size // 2
    mu1 = F.conv2d(img, w, padding=pad, groups=C)
    mu2 = F.conv2d(ref, w, padding=pad, groups=C)
    s11 = F.conv2d(img * img, w, padding=pad, groups=C) - mu1 * mu1
    s22 = F.conv2d(ref * ref, w, padding=pad, groups=C) - mu2 * mu2
    s12 = F.conv2d(img * ref, w, padding=pad, groups=C) - mu1 * mu2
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
