import torch
import torch.nn.functional as F

from gs.losses import psnr, ssim


def _ssim_2d(img, ref, size=11, sigma=1.5):
    """Direct 2D-window SSIM (the formulation of the original 3DGS code)."""
    img = img.permute(2, 0, 1)[None]
    ref = ref.permute(2, 0, 1)[None]
    C = img.shape[1]
    x = torch.arange(size, dtype=torch.float64) - (size - 1) / 2
    g = torch.exp(-x * x / (2 * sigma * sigma))
    g = g / g.sum()
    w = (g[:, None] * g[None]).to(img.dtype).expand(C, 1, size, size)
    conv = lambda t: F.conv2d(t, w, padding=size // 2, groups=C)
    mu1, mu2 = conv(img), conv(ref)
    s11 = conv(img * img) - mu1 ** 2
    s22 = conv(ref * ref) - mu2 ** 2
    s12 = conv(img * ref) - mu1 * mu2
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return (((2 * mu1 * mu2 + c1) * (2 * s12 + c2)) / ((mu1 ** 2 + mu2 ** 2 + c1) * (s11 + s22 + c2))).mean()


def test_separable_ssim_matches_2d_window():
    g = torch.Generator().manual_seed(0)
    a = torch.rand(37, 53, 3, generator=g, dtype=torch.float64, requires_grad=True)
    b = torch.rand(37, 53, 3, generator=g, dtype=torch.float64)
    s1 = ssim(a, b)
    s2 = _ssim_2d(a, b)
    assert torch.allclose(s1, s2, atol=1e-12)
    g1, = torch.autograd.grad(s1, a)
    g2, = torch.autograd.grad(s2, a)
    assert torch.allclose(g1, g2, atol=1e-12)


def test_ssim_identity_and_psnr():
    a = torch.rand(20, 30, 3)
    assert abs(ssim(a, a).item() - 1.0) < 1e-6
    assert abs(psnr(a, a + 0.1).item() - 20.0) < 1e-4
