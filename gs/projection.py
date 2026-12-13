"""Project 3D Gaussians to 2D screen-space Gaussians (EWA splatting), in PyTorch.

This step is shared by every rasterizer backend: autograd differentiates it, so only the
rasterizer needs a handwritten backward.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from .camera import Camera

NEAR_PLANE = 0.2       # Gaussians closer than this (camera z) are culled, as in the original code
LOW_PASS = 0.3         # added to the 2D covariance diagonal: a one-pixel low-pass filter
TILE = 16              # tile size in pixels, shared with the rasterizers


@dataclass
class Projected:
    means2d: Tensor   # (N, 2) pixel coordinates
    conics: Tensor    # (N, 3) inverse 2D covariance (a, b, c): [[a, b], [b, c]]
    depths: Tensor    # (N,)   camera-space z
    radii: Tensor     # (N,)   int32 screen radius in pixels, 0 = culled
    cov2d: Tensor | None  # (N, 3) 2D covariance (xx, xy, yy), before inversion
    extent: Tensor | None = None  # (N, 2) int32 per-axis tile half-extents, if not (radii, radii)


def quat_to_rotmat(quats: Tensor) -> Tensor:
    """(N, 4) quaternions (w, x, y, z), any norm, to (N, 3, 3) rotation matrices."""
    q = quats / quats.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ], dim=-1).reshape(-1, 3, 3)


def covariance_3d(scales: Tensor, quats: Tensor) -> Tensor:
    """Sigma = R S S^T R^T for (N, 3) positive scales and (N, 4) quaternions."""
    M = quat_to_rotmat(quats) * scales[:, None, :]
    return M @ M.transpose(1, 2)


def tile_rect(means2d: Tensor, radii: Tensor, width: int, height: int,
              tile: int = TILE) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Tile-space bounding rectangle [x0, x1) x [y0, y1) touched by each Gaussian."""
    tw = (width + tile - 1) // tile
    th = (height + tile - 1) // tile
    r = radii.to(means2d.dtype)
    x0 = torch.floor((means2d[:, 0] - r) / tile).clamp(0, tw).long()
    x1 = torch.floor((means2d[:, 0] + r + (tile - 1)) / tile).clamp(0, tw).long()
    y0 = torch.floor((means2d[:, 1] - r) / tile).clamp(0, th).long()
    y1 = torch.floor((means2d[:, 1] + r + (tile - 1)) / tile).clamp(0, th).long()
    return x0, x1, y0, y1


def project_gaussians(means: Tensor, scales: Tensor, quats: Tensor, cam: Camera) -> Projected:
    """Project Gaussians with the local affine (Jacobian) approximation of the perspective map.

    ``scales`` are the activated (positive) scales.
    """
    R, t = cam.R.to(means), cam.t.to(means)
    p = means @ R.T + t
    x, y, z = p.unbind(-1)
    z_safe = torch.where(z > NEAR_PLANE, z, torch.ones_like(z))

    # Clamp the off-axis position used in the Jacobian, as the original code does, so that
    # Gaussians far outside the frustum do not get huge 2D footprints.
    lim_x = 1.3 * (0.5 * cam.width / cam.fx)
    lim_y = 1.3 * (0.5 * cam.height / cam.fy)
    tx = z_safe * torch.clamp(x / z_safe, -lim_x, lim_x)
    ty = z_safe * torch.clamp(y / z_safe, -lim_y, lim_y)

    zeros = torch.zeros_like(z_safe)
    J = torch.stack([
        cam.fx / z_safe, zeros, -cam.fx * tx / (z_safe * z_safe),
        zeros, cam.fy / z_safe, -cam.fy * ty / (z_safe * z_safe),
    ], dim=-1).reshape(-1, 2, 3)
    T = J @ R[None]
    cov3 = covariance_3d(scales, quats)
    cov2 = T @ cov3 @ T.transpose(1, 2)
    a = cov2[:, 0, 0] + LOW_PASS
    b = cov2[:, 0, 1]
    c = cov2[:, 1, 1] + LOW_PASS

    det = a * c - b * b
    det_safe = torch.where(det > 0, det, torch.ones_like(det))
    conics = torch.stack([c / det_safe, -b / det_safe, a / det_safe], dim=-1)

    mid = 0.5 * (a + c)
    lam = mid + torch.sqrt(torch.clamp_min(mid * mid - det, 0.1))
    radius = torch.ceil(3.0 * torch.sqrt(lam.detach()))

    means2d = torch.stack([cam.fx * x / z_safe + cam.cx, cam.fy * y / z_safe + cam.cy], dim=-1)

    valid = (z > NEAR_PLANE) & (det > 0)
    radii = torch.where(valid, radius, torch.zeros_like(radius)).to(torch.int32)
    x0, x1, y0, y1 = tile_rect(means2d.detach(), radii, cam.width, cam.height)
    radii = torch.where((x1 > x0) & (y1 > y0), radii, torch.zeros_like(radii))
    return Projected(means2d, conics, z, radii, torch.stack([a, b, c], dim=-1))
