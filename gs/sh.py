"""Real spherical harmonics up to degree 3, with the constants of the original 3DGS code."""
from __future__ import annotations

import torch
from torch import Tensor

C0 = 0.28209479177387814
C1 = 0.4886025119029199
C2 = (1.0925484305920792, -1.0925484305920792, 0.31539156525252005,
      -1.0925484305920792, 0.5462742152960396)
C3 = (-0.5900435899266435, 2.890611442640554, -0.4570457994644658, 0.3731763325901154,
      -0.4570457994644658, 1.445305721320277, -0.5900435899266435)


def num_sh_bases(degree: int) -> int:
    return (degree + 1) ** 2


def eval_sh(degree: int, sh: Tensor, dirs: Tensor) -> Tensor:
    """Evaluate SH colour.

    Args:
        degree: active SH degree, 0..3. Only the first ``(degree+1)^2`` coefficients are used.
        sh: (N, K, C) coefficients with K >= (degree+1)^2.
        dirs: (N, 3) unit viewing directions (from camera to Gaussian).
    Returns:
        (N, C) raw SH value (the renderer adds 0.5 and clamps at 0).
    """
    if not 0 <= degree <= 3:
        raise ValueError("degree must be in 0..3")
    result = C0 * sh[:, 0]
    if degree == 0:
        return result
    x, y, z = dirs[:, 0:1], dirs[:, 1:2], dirs[:, 2:3]
    result = result - C1 * y * sh[:, 1] + C1 * z * sh[:, 2] - C1 * x * sh[:, 3]
    if degree == 1:
        return result
    xx, yy, zz = x * x, y * y, z * z
    xy, yz, xz = x * y, y * z, x * z
    result = (result
              + C2[0] * xy * sh[:, 4]
              + C2[1] * yz * sh[:, 5]
              + C2[2] * (2.0 * zz - xx - yy) * sh[:, 6]
              + C2[3] * xz * sh[:, 7]
              + C2[4] * (xx - yy) * sh[:, 8])
    if degree == 2:
        return result
    result = (result
              + C3[0] * y * (3.0 * xx - yy) * sh[:, 9]
              + C3[1] * xy * z * sh[:, 10]
              + C3[2] * y * (4.0 * zz - xx - yy) * sh[:, 11]
              + C3[3] * z * (2.0 * zz - 3.0 * xx - 3.0 * yy) * sh[:, 12]
              + C3[4] * x * (4.0 * zz - xx - yy) * sh[:, 13]
              + C3[5] * z * (xx - yy) * sh[:, 14]
              + C3[6] * x * (xx - 3.0 * yy) * sh[:, 15])
    return result


def rgb_to_sh0(rgb: Tensor) -> Tensor:
    """DC coefficient that reproduces ``rgb`` (inverse of ``C0 * sh0 + 0.5``)."""
    return (rgb - 0.5) / C0


def sh_colors(degree: int, sh: Tensor, means: Tensor, cam_center: Tensor) -> Tensor:
    """View-dependent colour of each Gaussian: ``max(SH(dir) + 0.5, 0)``."""
    dirs = means - cam_center[None]
    dirs = dirs / dirs.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return torch.clamp_min(eval_sh(degree, sh, dirs) + 0.5, 0.0)
