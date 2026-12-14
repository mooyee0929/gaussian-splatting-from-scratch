"""Verify Monte Carlo unbiasedness of UCC CUDA backward against untruncated reference."""
from __future__ import annotations

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("CUDA required for UCC kernel test", allow_module_level=True)

from gs.rasterize_cuda import rasterize_cuda


def _setup_scene(mode: str, device="cuda"):
    torch.manual_seed(42)
    W, H = 64, 64
    if mode == "low_alpha":
        # Low opacities (~0.008) & outer tails so alpha < 1/255 dominates.
        n = 120
        means2d = torch.empty(n, 2, device=device).uniform_(16.0, 48.0)
        opac = torch.empty(n, device=device).uniform_(0.004, 0.025)
    elif mode == "deep_tail":
        # Wide front occluders drop T uniformly into [3e-5, 6e-5] over central [20, 44]^2;
        # compact back Gaussians sit strictly inside that region so T < 1e-4 starves 100% of them.
        n_front, n_back = 15, 40
        n = n_front + n_back
        means2d = torch.empty(n, 2, device=device)
        means2d[:n_front] = 32.0
        means2d[n_front:] = torch.empty(n_back, 2, device=device).uniform_(28.0, 36.0)
        opac = torch.empty(n, device=device)
        opac[:n_front] = 0.50  # (1-0.50)^15 = 3.05e-5 (< 1e-4, >> 1e-7 floor)
        opac[n_front:] = 0.40
        conics = torch.zeros(n, 3, device=device)
        conics[:n_front, 0] = 0.0005
        conics[:n_front, 2] = 0.0005
        conics[n_front:, 0] = 1.0
        conics[n_front:, 2] = 1.0
        radii = torch.empty(n, dtype=torch.int32, device=device)
        radii[:n_front] = 30
        radii[n_front:] = 5
    else:
        raise ValueError(mode)

    if mode == "low_alpha":
        conics = torch.zeros(n, 3, device=device)
        conics[:, 0] = 0.08
        conics[:, 2] = 0.08
        radii = torch.full((n,), 20, dtype=torch.int32, device=device)
    colors = torch.empty(n, 3, device=device).uniform_(0.1, 0.9)
    depths = torch.linspace(1.0, 5.0, n, device=device)
    bg = torch.tensor([0.1, 0.2, 0.3], device=device)
    grad_img = torch.randn(H, W, 3, device=device)
    return means2d, conics, colors, opac, depths, radii, W, H, bg, grad_img


def _grad(args, alpha_min, t_min, ucc_mode, ucc_seed, colors_only: bool = False):
    m, c, col, op, dep, rad, W, H, bg, gi = args
    m_p = m.detach().clone().requires_grad_(True)
    c_p = c.detach().clone().requires_grad_(True)
    col_p = col.detach().clone().requires_grad_(True)
    op_p = op.detach().clone().requires_grad_(True)
    img, _ = rasterize_cuda(m_p, c_p, col_p, op_p, dep, rad, W, H, bg,
                            alpha_min=alpha_min, t_min=t_min,
                            ucc_mode=ucc_mode, ucc_seed=ucc_seed)
    loss = (img * gi).sum()
    loss.backward()
    if colors_only:
        return col_p.grad.reshape(-1).detach()
    return torch.cat([
        m_p.grad.reshape(-1),
        c_p.grad.reshape(-1),
        col_p.grad.reshape(-1),
        op_p.grad.reshape(-1),
    ]).detach()


@pytest.mark.parametrize("test_kind,ucc_mode,ref_amin,ref_tmin", [
    ("low_alpha", 1, 1e-9, 1e-4),
    ("deep_tail", 2, 1.0 / 255.0, 1e-7),
    ("low_alpha", 3, 1e-9, 1e-7),
    ("deep_tail", 3, 1e-9, 1e-7),
])
def test_ucc_unbiased_mean(test_kind, ucc_mode, ref_amin, ref_tmin):
    args = _setup_scene(test_kind)
    # In deep_tail, T_final*bg couples into non-color alpha derivatives; test color grads for tail.
    col_only = (test_kind == "deep_tail")
    g_std = _grad(args, 1.0 / 255.0, 1e-4, 0, 0, colors_only=col_only)
    g_ref = _grad(args, ref_amin, ref_tmin, 0, 0, colors_only=col_only)
    if test_kind == "low_alpha":
        # Confirm baseline actually suffers nontrivial L2 bias in low_alpha regime.
        std_bias = (g_ref - g_std).norm() / (g_ref.norm() + 1e-12)
        assert std_bias > 0.05, f"expected nontrivial baseline bias, got {std_bias:.4f}"
    else:
        # In deep_tail, T < 1e-4 starves back Gaussians cleanly to 0 grad.
        starved = (g_std.abs() == 0) & (g_ref.abs() > 1e-13)
        assert starved.float().mean() > 0.25, f"expected starved tail params, got {starved.float().mean():.4f}"

    n_draws = 512 if not col_only else 1024
    acc = torch.zeros_like(g_ref)
    for s in range(n_draws):
        acc += _grad(args, 1.0 / 255.0, 1e-4, ucc_mode, s + 1, colors_only=col_only)
    g_ucc = acc / n_draws

    cos = torch.nn.functional.cosine_similarity(g_ucc[None], g_ref[None]).item()
    rel_err = float(((g_ref - g_ucc).norm() / (g_ref.norm() + 1e-12)).item())
    assert cos > 0.995, f"cos={cos:.5f}, rel_err={rel_err:.5f}"
    assert rel_err < 0.04, f"rel_err={rel_err:.5f}, cos={cos:.5f}"

    if test_kind == "deep_tail":
        starved = (g_std.abs() == 0) & (g_ref.abs() > 1e-13)
        t_cos = torch.nn.functional.cosine_similarity(g_ucc[starved][None], g_ref[starved][None]).item()
        t_rel = float(((g_ref[starved] - g_ucc[starved]).norm() / (g_ref[starved].norm() + 1e-12)).item())
        assert t_cos > 0.99, f"tail cos={t_cos:.5f}, tail rel={t_rel:.5f}"
        assert t_rel < 0.12, f"tail rel={t_rel:.5f}, tail cos={t_cos:.5f}"
