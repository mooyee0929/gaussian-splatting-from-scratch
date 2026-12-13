import math

import torch

from gs.sh import C0, eval_sh, rgb_to_sh0


def test_sh_bases_are_orthonormal():
    # Monte Carlo over the sphere: integral of Y_i * Y_j = delta_ij.
    g = torch.Generator().manual_seed(0)
    d = torch.randn(400_000, 3, generator=g, dtype=torch.float64)
    d = d / d.norm(dim=-1, keepdim=True)
    basis = []
    for i in range(16):
        sh = torch.zeros(d.shape[0], 16, 1, dtype=torch.float64)
        sh[:, i] = 1.0
        basis.append(eval_sh(3, sh, d)[:, 0])
    B = torch.stack(basis, 1)
    gram = 4 * math.pi * (B.T @ B) / d.shape[0]
    assert torch.allclose(gram, torch.eye(16, dtype=torch.float64), atol=2e-2)


def test_degree_zero_roundtrip():
    rgb = torch.rand(10, 3)
    sh = rgb_to_sh0(rgb)[:, None]
    out = eval_sh(0, sh, torch.randn(10, 3)) + 0.5
    assert torch.allclose(out, rgb, atol=1e-6)
    assert abs(C0 - 0.5 / math.sqrt(math.pi)) < 1e-12


def test_lower_degree_ignores_higher_coefficients():
    sh = torch.randn(5, 16, 3)
    d = torch.nn.functional.normalize(torch.randn(5, 3), dim=-1)
    truncated = sh.clone()
    truncated[:, 4:] = 0
    assert torch.allclose(eval_sh(1, sh, d), eval_sh(3, truncated, d), atol=1e-6)
