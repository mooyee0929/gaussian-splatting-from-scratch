"""Reference rasterizer in plain PyTorch.

It follows the CUDA algorithm step by step so that the two agree to float precision:

1. Bin every visible Gaussian into the 16x16 tiles its 3-sigma rectangle touches.
2. Sort each tile's list front to back by depth.
3. For every pixel, alpha-composite its tile's list front to back, skipping Gaussians with
   ``alpha < 1/255`` and stopping once transmittance would drop below ``1e-4``.

Steps 1-2 run on index tensors; step 3 runs on padded (tiles, 256, list length) tensors in
chunks of tiles, and autograd provides the gradients that the CUDA backward must match.
"""
from __future__ import annotations

import torch
from torch import Tensor

from .projection import TILE, tile_rect

ALPHA_MIN = 1.0 / 255.0
ALPHA_MAX = 0.99
T_MIN = 1e-4


def bin_gaussians(means2d: Tensor, radii: Tensor, depths: Tensor, width: int, height: int,
                  tile: int = TILE) -> tuple[Tensor, Tensor]:
    """Return (tile_ids, gaussian_ids) of every (tile, Gaussian) overlap, sorted by tile, then depth."""
    device = means2d.device
    tw = (width + tile - 1) // tile
    x0, x1, y0, y1 = tile_rect(means2d.detach(), radii, width, height, tile)
    visible = radii > 0
    w = torch.where(visible, x1 - x0, torch.zeros_like(x0))
    h = torch.where(visible, y1 - y0, torch.zeros_like(y0))
    counts = w * h
    total = int(counts.sum())
    gid = torch.repeat_interleave(torch.arange(len(counts), device=device), counts)
    starts = torch.cumsum(counts, 0) - counts
    local = torch.arange(total, device=device) - starts[gid]
    tx = x0[gid] + local % w[gid]
    ty = y0[gid] + torch.div(local, w[gid], rounding_mode="floor")
    tid = ty * tw + tx
    # Sort by (tile, depth); depth rank is unique per Gaussian, so ties cannot occur.
    rank = torch.empty_like(counts)
    rank[torch.argsort(depths.detach(), stable=True)] = torch.arange(len(counts), device=device)
    order = torch.argsort(tid * len(counts) + rank[gid])
    return tid[order], gid[order]


def rasterize_ref(means2d: Tensor, conics: Tensor, colors: Tensor, opacities: Tensor,
                  depths: Tensor, radii: Tensor, width: int, height: int,
                  background: Tensor | None = None, tile: int = TILE,
                  max_elems: int = 1 << 23, alpha_max: float = ALPHA_MAX) -> tuple[Tensor, Tensor]:
    """Rasterize projected Gaussians.

    Args:
        means2d: (N, 2) pixel coordinates. conics: (N, 3) inverse covariance (a, b, c).
        colors: (N, C). opacities: (N,) in [0, 1]. depths: (N,). radii: (N,) int, 0 = culled.
        background: (C,) colour behind everything (default black).
        max_elems: bound on tiles * 256 * list length per chunk, to bound memory.
    Returns:
        image (H, W, C) and accumulated opacity (H, W).
    """
    device, dtype = means2d.device, means2d.dtype
    C = colors.shape[1]
    if background is None:
        background = torch.zeros(C, device=device, dtype=dtype)
    tw = (width + tile - 1) // tile
    th = (height + tile - 1) // tile
    n_tiles = tw * th

    tid, gid = bin_gaussians(means2d, radii, depths, width, height, tile)
    counts = torch.bincount(tid, minlength=n_tiles)
    tile_start = torch.cumsum(counts, 0) - counts

    # Pixel centres of every tile: (n_tiles, tile*tile, 2).
    ly, lx = torch.meshgrid(torch.arange(tile, device=device), torch.arange(tile, device=device),
                            indexing="ij")
    local = torch.stack([lx.reshape(-1), ly.reshape(-1)], dim=-1).to(dtype)
    t_ids = torch.arange(n_tiles, device=device)
    origin = torch.stack([(t_ids % tw) * tile, torch.div(t_ids, tw, rounding_mode="floor") * tile],
                         dim=-1).to(dtype)
    pix_all = origin[:, None, :] + local[None] + 0.5

    P = tile * tile
    chunks = []
    lmax_all = int(counts.max()) if n_tiles > 0 and len(tid) > 0 else 0
    if lmax_all == 0:
        img = background.expand(height, width, C).clone()
        return img, torch.zeros(height, width, device=device, dtype=dtype)

    # Group tiles into chunks whose padded size stays under max_elems.
    order = torch.argsort(counts, descending=True)
    counts_sorted = counts[order].tolist()
    i = 0
    while i < n_tiles:
        L = max(counts_sorted[i], 1)
        n = max(1, min(n_tiles - i, max_elems // (P * L)))
        chunks.append((order[i:i + n], L))
        i += n

    colors_out, T_out = [], []
    for tiles, L in chunks:
        k = torch.arange(L, device=device)
        cnt = counts[tiles]
        valid = k[None] < cnt[:, None]                                   # (Tc, L)
        idx = torch.where(valid, tile_start[tiles][:, None] + k[None], torch.zeros_like(k[None]))
        g = gid[idx] if len(gid) > 0 else idx
        g = torch.where(valid, g, torch.zeros_like(g))

        mu = means2d[g]                                                  # (Tc, L, 2)
        con = conics[g]                                                  # (Tc, L, 3)
        op = opacities[g]                                                # (Tc, L)
        col = colors[g]                                                  # (Tc, L, C)
        pix = pix_all[tiles]                                             # (Tc, P, 2)

        dx = mu[:, None, :, 0] - pix[:, :, None, 0]                      # (Tc, P, L)
        dy = mu[:, None, :, 1] - pix[:, :, None, 1]
        a, b, c = con[:, None, :, 0], con[:, None, :, 1], con[:, None, :, 2]
        power = -0.5 * (a * dx * dx + c * dy * dy) - b * dx * dy
        # power <= 0 for a positive-definite conic; clamping only guards exp() against overflow.
        alpha = torch.clamp_max(op[:, None, :] * torch.exp(torch.clamp_max(power, 0.0)), alpha_max)
        keep = valid[:, None, :] & (power <= 0) & (alpha >= ALPHA_MIN)
        alpha = torch.where(keep, alpha, torch.zeros_like(alpha))

        # Early termination: Gaussian i is composited iff transmittance after it stays >= T_MIN.
        T_incl = torch.cumprod(1.0 - alpha, dim=-1)
        alpha = torch.where(T_incl.detach() >= T_MIN, alpha, torch.zeros_like(alpha))
        T_incl = torch.cumprod(1.0 - alpha, dim=-1)
        T_excl = torch.cat([torch.ones_like(T_incl[..., :1]), T_incl[..., :-1]], dim=-1)
        w = alpha * T_excl                                               # (Tc, P, L)
        colors_out.append((tiles, torch.einsum("tpl,tlc->tpc", w, col)))
        T_out.append((tiles, T_incl[..., -1]))

    out_color = torch.zeros(n_tiles, P, C, device=device, dtype=dtype)
    out_T = torch.ones(n_tiles, P, device=device, dtype=dtype)
    for (tiles, cc), (_, tt) in zip(colors_out, T_out):
        out_color = out_color.index_copy(0, tiles, cc)
        out_T = out_T.index_copy(0, tiles, tt)

    out_color = out_color + out_T[..., None] * background
    # (n_tiles, P, C) -> (th*tile, tw*tile, C), then crop.
    img = out_color.reshape(th, tw, tile, tile, C).permute(0, 2, 1, 3, 4).reshape(th * tile, tw * tile, C)
    acc = (1.0 - out_T).reshape(th, tw, tile, tile).permute(0, 2, 1, 3).reshape(th * tile, tw * tile)
    return img[:height, :width], acc[:height, :width]
