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

    def activated(self, with_sh: bool = True) -> dict[str, Tensor]:
        p = {
            "means": self.means,
            "scales": torch.exp(self.scales),
            "quats": self.quats,
            "opacities": torch.sigmoid(self.opacities),
        }
        if with_sh:
            p["sh"] = torch.cat([self.sh0, self.shN], dim=1)
        return p


def knn_mean_dist(points: Tensor, k: int = 3, chunk: int = 4096) -> Tensor:
    """Mean distance from each point to its k nearest neighbours (brute force, chunked)."""
    out = torch.empty(points.shape[0], device=points.device)
    for i in range(0, points.shape[0], chunk):
        d = torch.cdist(points[i:i + chunk], points)
        vals = d.topk(k + 1, largest=False).values[:, 1:]
        out[i:i + chunk] = vals.mean(-1)
    return out


@dataclass
class RenderOptions:
    """Renderer switches, each default being the baseline (the original 3DGS behaviour)."""
    alpha_max: float = 0.99        # per-splat alpha clamp; gsplat uses 0.999
    bbox: str = "paper"            # tile footprint: "paper" (3 sigma square) or "gsplat"
    sh_split: bool = False         # pass sh0 / shN separately (skips a concat per step; same values)
    absgrad: bool = False          # also accumulate sum_pixels |dL/dmean2d| (AbsGS densification)
    filter3d: Tensor | None = None  # (N,) Mip-Splatting 3D smoothing-filter std per Gaussian
    bound_sigma: float = 3.0       # Gaussian extent in std devs for bbox="paper"
    alpha_min: float = 1.0 / 255.0 # fragment alpha cutoff
    t_min: float = 1e-4            # ray transmittance early-termination cutoff
    ucc_mode: int = 0              # 0=off, 1=rr_alpha, 2=rr_T, 3=both
    ucc_seed: int = 0              # deterministic per-step RNG seed when ucc_mode > 0


@dataclass
class RenderOutput:
    image: Tensor      # (H, W, 3)
    alpha: Tensor      # (H, W)
    means2d: Tensor    # (N, 2), retains grad for densification
    radii: Tensor      # (N,)
    proj: Projected
    absgrad: Tensor | None = None   # (N, 2) sum over pixels of |dL/dmean2d|, after backward


def get_rasterizer(backend: str):
    if backend == "ref":
        return rasterize_ref
    if backend in ("cuda", "cuda_raster"):
        from .rasterize_cuda import rasterize_cuda
        return rasterize_cuda
    raise ValueError(f"unknown backend {backend!r}")


def apply_filter3d(scales: Tensor, opacities: Tensor, std: Tensor) -> tuple[Tensor, Tensor]:
    """Mip-Splatting's 3D smoothing filter: Sigma + s^2 I, with opacity scaled to keep the mass.

    Adding an isotropic s^2 I to R S^2 R^T keeps R, so it is just scales' = sqrt(scales^2 + s^2);
    opacity is multiplied by sqrt(det Sigma / det Sigma').
    """
    s2 = scales * scales
    s2f = s2 + (std * std)[:, None]
    coef = torch.sqrt(s2.prod(-1) / s2f.prod(-1))
    return torch.sqrt(s2f), opacities * coef


def render(model: GaussianModel | dict[str, Tensor], cam: Camera, sh_degree: int,
           background: Tensor | None = None, backend: str = "cuda",
           opts: RenderOptions | None = None) -> RenderOutput:
    """Render one view: project, evaluate SH colours, rasterize.

    Backends: ``ref`` (all PyTorch), ``cuda_raster`` (PyTorch projection + CUDA rasterizer),
    ``cuda`` (CUDA projection/SH + CUDA rasterizer, every backward handwritten).
    """
    opts = opts or RenderOptions()
    if isinstance(model, GaussianModel):
        p = model.activated(with_sh=not opts.sh_split)
    else:
        p = model
    if opts.filter3d is not None:
        p = dict(p)
        p["scales"], p["opacities"] = apply_filter3d(p["scales"], p["opacities"], opts.filter3d)
    absbuf = None
    if backend == "cuda":
        from .project_cuda import project_cuda
        if opts.sh_split and isinstance(model, GaussianModel):
            sh, shN = model.sh0, model.shN
        else:
            sh, shN = p["sh"], None
        proj, colors = project_cuda(p["means"], p["scales"], p["quats"], sh, cam, sh_degree,
                                    shN=shN, opacities=p["opacities"], bbox=opts.bbox,
                                    bound_sigma=opts.bound_sigma)
    else:  # "ref" and "cuda_raster" project in PyTorch
        if opts.bbox != "paper" or opts.alpha_max != 0.99 or opts.absgrad:
            raise ValueError("bbox / alpha_max / absgrad options need the cuda backend")
        proj = project_gaussians(p["means"], p["scales"], p["quats"], cam)
        colors = sh_colors(sh_degree, p["sh"], p["means"], cam.center.to(p["means"]))
    means2d = proj.means2d
    if means2d.requires_grad:
        means2d.retain_grad()
    if backend == "cuda":
        from .rasterize_cuda import rasterize_cuda
        if opts.absgrad:
            absbuf = torch.zeros_like(means2d.detach())
        image, alpha = rasterize_cuda(means2d, proj.conics, colors, p["opacities"], proj.depths,
                                      proj.radii, cam.width, cam.height, background,
                                      alpha_max=opts.alpha_max, extent=proj.extent, absgrad=absbuf,
                                      alpha_min=opts.alpha_min, t_min=opts.t_min,
                                      ucc_mode=opts.ucc_mode, ucc_seed=opts.ucc_seed)
    else:
        image, alpha = get_rasterizer(backend)(
            means2d, proj.conics, colors, p["opacities"], proj.depths, proj.radii,
            cam.width, cam.height, background)
    return RenderOutput(image, alpha, means2d, proj.radii, proj, absbuf)


@torch.no_grad()
def compute_filter3d(means: Tensor, cams: list[Camera], near: float = 0.2,
                     variance: float = 0.2, chunk: int = 8) -> Tensor:
    """Mip-Splatting's per-Gaussian 3D filter std: sqrt(variance) * min depth / max focal.

    The minimum is over the training cameras that see the Gaussian (in front of the near plane
    and inside the image with a 15% margin); Gaussians no camera sees get the largest value.
    """
    n = means.shape[0]
    dist = torch.full((n,), float("inf"), device=means.device)
    seen = torch.zeros(n, dtype=torch.bool, device=means.device)
    focal = max(max(float(c.fx), float(c.fy)) for c in cams)
    for i in range(0, len(cams), chunk):
        part = cams[i:i + chunk]
        R = torch.stack([c.R for c in part]).to(means)               # (B, 3, 3)
        t = torch.stack([c.t for c in part]).to(means)               # (B, 3)
        p = torch.einsum("bij,nj->bni", R, means) + t[:, None]       # (B, N, 3)
        z = p[..., 2]
        zc = z.clamp_min(1e-3)
        fx = torch.tensor([float(c.fx) for c in part], device=means.device)[:, None]
        fy = torch.tensor([float(c.fy) for c in part], device=means.device)[:, None]
        W = torch.tensor([float(c.width) for c in part], device=means.device)[:, None]
        H = torch.tensor([float(c.height) for c in part], device=means.device)[:, None]
        cx = torch.tensor([float(c.cx) for c in part], device=means.device)[:, None]
        cy = torch.tensor([float(c.cy) for c in part], device=means.device)[:, None]
        u = p[..., 0] / zc * fx + cx
        v = p[..., 1] / zc * fy + cy
        ok = (z > near) & (u >= -0.15 * W) & (u <= 1.15 * W) & (v >= -0.15 * H) & (v <= 1.15 * H)
        zmin = torch.where(ok, z, torch.full_like(z, float("inf"))).min(0).values
        dist = torch.minimum(dist, zmin)
        seen |= ok.any(0)
    if seen.any():
        dist[~seen] = dist[seen].max()
    else:
        dist[:] = 1.0
    return dist / focal * variance ** 0.5
