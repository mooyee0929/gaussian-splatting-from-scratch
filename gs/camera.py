"""Pinhole camera in the OpenCV/COLMAP convention (x right, y down, z forward)."""
from __future__ import annotations

from dataclasses import dataclass, replace

import torch
from torch import Tensor


@dataclass
class Camera:
    """A pinhole camera.

    ``R`` and ``t`` map world points to camera points: ``p_cam = R @ p_world + t``.
    Pixel centres sit at ``(u + 0.5, v + 0.5)``, the COLMAP convention, so a camera-space
    point projects to ``(fx * x / z + cx, fy * y / z + cy)``.
    """

    R: Tensor  # (3, 3) world-to-camera rotation
    t: Tensor  # (3,)   world-to-camera translation
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    name: str = ""

    @property
    def center(self) -> Tensor:
        """Camera centre in world coordinates, ``-R^T t``."""
        return -self.R.T @ self.t

    def to(self, device: torch.device | str) -> "Camera":
        return replace(self, R=self.R.to(device), t=self.t.to(device))

    def scaled(self, factor: float) -> "Camera":
        """Camera for an image resized by ``factor`` (e.g. 0.5 halves the resolution)."""
        return replace(
            self,
            fx=self.fx * factor,
            fy=self.fy * factor,
            cx=self.cx * factor,
            cy=self.cy * factor,
            width=int(round(self.width * factor)),
            height=int(round(self.height * factor)),
        )


def look_at(eye: Tensor, target: Tensor, up: Tensor) -> tuple[Tensor, Tensor]:
    """World-to-camera (R, t) for a camera at ``eye`` looking at ``target``; ``up`` is world up."""
    z = target - eye
    z = z / z.norm()
    x = torch.linalg.cross(z, up)
    if x.norm() < 1e-8:
        raise ValueError("up is parallel to the viewing direction")
    x = x / x.norm()
    y = torch.linalg.cross(z, x)  # camera y points down when up is world up
    R = torch.stack([x, y, z], dim=0)
    t = -R @ eye
    return R, t
