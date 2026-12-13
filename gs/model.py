"""Gaussian scene parameters and a renderer that dispatches to a rasterizer backend."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .camera import Camera
from .projection import Projected, project_gaussians
from .rasterize_ref import rasterize_ref
from .sh import num_sh_bases, rgb_to_sh0, sh_colors


class GaussianModel(nn.Module):
    """Unconstrained parameters; activations: exp(scales), sigmoid(opacity), normalised quats."""

    def __init__(self, means: Tensor, log_scales: Tensor, quats: Tensor, opacity_logits: Tensor,
                 sh0: Tensor, shN: Tensor, sh_degree: int = 3):
        super().__init__()
        self.means = nn.Parameter(means)
        self.scales = nn.Parameter(log_scales)
        self.quats = nn.Parameter(quats)
        self.opacities = nn.Parameter(opacity_logits)
        self.sh0 = nn.Parameter(sh0)        # (N, 1, 3)
        self.shN = nn.Parameter(shN)        # (N, K-1, 3)
        self.max_sh_degree = sh_degree

    @property
    def num(self) -> int:
        return self.means.shape[0]

    @classmethod
    def from_points(cls, points: Tensor, rgb: Tensor, sh_degree: int = 3,
                    init_opacity: float = 0.1, init_scale: float = 1.0) -> "GaussianModel":
        """Initialise from a point cloud: isotropic scale = mean distance to the 3 nearest points."""
        n = points.shape[0]
        d = knn_mean_dist(points, k=3)
        log_scales = torch.log(d.clamp_min(1e-7) * init_scale)[:, None].repeat(1, 3)
        quats = torch.zeros(n, 4, device=points.device)
        quats[:, 0] = 1.0
        opac = torch.full((n,), math.log(init_opacity / (1 - init_opacity)), device=points.device)
        sh0 = rgb_to_sh0(rgb)[:, None, :]
        shN = torch.zeros(n, num_sh_bases(sh_degree) - 1, 3, device=points.device)
        return cls(points.clone(), log_scales, quats, opac, sh0, shN, sh_degree)

    def activated(self) -> dict[str, Tensor]:
        return {
            "means": self.means,
            "scales": torch.exp(self.scales),
            "quats": self.quats,
            "opacities": torch.sigmoid(self.opacities),
            "sh": torch.cat([self.sh0, self.shN], dim=1),
        }


def knn_mean_dist(points: Tensor, k: int = 3, chunk: int = 4096) -> Tensor:
    """Mean distance from each point to its k nearest neighbours (brute force, chunked)."""
    out = torch.empty(points.shape[0], device=points.device)
    for i in range(0, points.shape[0], chunk):
        d = torch.cdist(points[i:i + chunk], points)
        vals = d.topk(k + 1, largest=False).values[:, 1:]
        out[i:i + chunk] = vals.mean(-1)
    return out


@dataclass
class RenderOutput:
    image: Tensor      # (H, W, 3)
    alpha: Tensor      # (H, W)
    means2d: Tensor    # (N, 2), retains grad for densification
    radii: Tensor      # (N,)
    proj: Projected


def get_rasterizer(backend: str):
    if backend == "ref":
        return rasterize_ref
    if backend in ("cuda", "cuda_raster"):
        from .rasterize_cuda import rasterize_cuda
        return rasterize_cuda
    raise ValueError(f"unknown backend {backend!r}")


def render(model: GaussianModel | dict[str, Tensor], cam: Camera, sh_degree: int,
           background: Tensor | None = None, backend: str = "cuda") -> RenderOutput:
    """Render one view: project, evaluate SH colours, rasterize.

    Backends: ``ref`` (all PyTorch), ``cuda_raster`` (PyTorch projection + CUDA rasterizer),
    ``cuda`` (CUDA projection/SH + CUDA rasterizer, every backward handwritten).
    """
    p = model.activated() if isinstance(model, GaussianModel) else model
    if backend == "cuda":
        from .project_cuda import project_cuda
        proj, colors = project_cuda(p["means"], p["scales"], p["quats"], p["sh"], cam, sh_degree)
    else:  # "ref" and "cuda_raster" project in PyTorch
        proj = project_gaussians(p["means"], p["scales"], p["quats"], cam)
        colors = sh_colors(sh_degree, p["sh"], p["means"], cam.center.to(p["means"]))
    means2d = proj.means2d
    if means2d.requires_grad:
        means2d.retain_grad()
    image, alpha = get_rasterizer(backend)(
        means2d, proj.conics, colors, p["opacities"], proj.depths, proj.radii,
        cam.width, cam.height, background)
    return RenderOutput(image, alpha, means2d, proj.radii, proj)
