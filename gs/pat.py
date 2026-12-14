"""Pop-aware training (PAT) pilot: the order-sensitivity loss and a per-pixel-sorted reference.

For two adjacent composited fragments i, j (global-sort order) with incoming transmittance T,
swapping them changes the pixel by exactly dC = T a_i a_j (c_i - c_j). The loss sums ||dC||_1 over
order-ambiguous adjacent pairs; ambiguity uses the max-density depth along the pixel ray,
t* = d.A.mu / d.A.d with A = Sigma_cam^-1, and the along-ray std sigma = (d.A.d)^-1/2.
"""
from __future__ import annotations

import torch
from torch import Tensor

from ._backend import ext
from .camera import Camera
from .projection import TILE, quat_to_rotmat


class _Gather(torch.autograd.Function):
    """src[idx] whose backward is an atomic index_add_ (advanced-index backward sorts the
    heavily repeated indices and costs ~0.1 s per step)."""

    @staticmethod
    def forward(ctx, src, idx):
        ctx.save_for_backward(idx)
        ctx.n = src.shape[0]
        return src.index_select(0, idx)

    @staticmethod
    def backward(ctx, g):
        (idx,) = ctx.saved_tensors
        out = g.new_zeros((ctx.n,) + tuple(g.shape[1:]))
        out.index_add_(0, idx, g)
        return out, None


def _gather(src: Tensor, g: Tensor) -> Tensor:
    flat = g.reshape(-1)
    return _Gather.apply(src, flat).reshape(*g.shape, *src.shape[1:])


def ray_quadrics(means: Tensor, scales: Tensor, quats: Tensor, cam: Camera,
                 ids: Tensor | None = None) -> tuple[Tensor, Tensor]:
    """A = Sigma_cam^-1 as (N, 6) [a00 a01 a02 a11 a12 a22] and b = A mu_cam (N, 3), no grad.

    ``scales`` are activated (positive). With ``ids``, only those Gaussians are computed.
    """
    with torch.no_grad():
        if ids is not None:
            means, scales, quats = means[ids], scales[ids], quats[ids]
        R = cam.R.to(means)
        M = (R @ quat_to_rotmat(quats)) / scales[:, None, :]   # R_cam R_q S^-1
        A = M @ M.transpose(1, 2)
        mu = means @ R.T + cam.t.to(means)
        b = (A @ mu[:, :, None])[:, :, 0]
        A6 = torch.stack([A[:, 0, 0], A[:, 0, 1], A[:, 0, 2], A[:, 1, 1], A[:, 1, 2], A[:, 2, 2]], -1)
        return A6.contiguous().float(), b.contiguous().float()


def _ray_depth(A6: Tensor, b: Tensor, rx: Tensor, ry: Tensor) -> tuple[Tensor, Tensor]:
    dAd = (A6[..., 0] * rx * rx + 2 * A6[..., 1] * rx * ry + 2 * A6[..., 2] * rx
           + A6[..., 3] * ry * ry + 2 * A6[..., 4] * ry + A6[..., 5])
    db = b[..., 0] * rx + b[..., 1] * ry + b[..., 2]
    dAd = dAd.clamp_min(1e-30)
    return db / dAd, dAd.rsqrt()


def sample_tiles(width: int, height: int, n: int, gen: torch.Generator, device) -> Tensor:
    tw, th = (width + TILE - 1) // TILE, (height + TILE - 1) // TILE
    n = min(n, tw * th)
    return torch.randperm(tw * th, generator=gen, device=device)[:n].int()


def pop_loss(model, cam: Camera, out, alpha_max: float, tile_sel: Tensor, K: int = 128,
             eps: float = 1.0, want_stats: bool = True) -> tuple[Tensor, dict]:
    """Mean over the sampled pixels of sum over ambiguous adjacent pairs of ||dC||_1.

    ``out`` is a RenderOutput rendered with ``keep_aux``. Gradients reach opacity, the conic and
    the colour; the 2D mean and the ambiguity flag are detached.
    """
    aux = out.aux
    means2d = out.means2d.detach().contiguous().float()
    conics = out.proj.conics
    opac = aux["opacities"]
    colors = aux["colors"]
    ids, pix = ext().pat_gather(aux["ranges"], aux["point_list"], means2d,
                                conics.detach().contiguous().float(),
                                opac.detach().contiguous().float(), tile_sel, cam.width,
                                cam.height, float(alpha_max), int(K))
    inside = pix[:, 0] >= 0
    ids, pix = ids[inside], pix[inside]
    valid = ids >= 0
    P = ids.shape[0]
    if P == 0:
        z = colors.sum() * 0.0
        return z, {"pop_pairs": 0.0, "pop_flagged": 0.0, "pop_raw": 0.0}
    # Trim to the longest list, so padding does not cost memory.
    kmax = int(valid.sum(1).max().item())
    kmax = max(kmax, 1)
    ids, valid = ids[:, :kmax], valid[:, :kmax]
    g = ids.clamp_min(0).long()
    pc = pix.float() + 0.5
    m2 = means2d[g]
    dx = m2[..., 0] - pc[:, None, 0]
    dy = m2[..., 1] - pc[:, None, 1]
    con = _gather(conics, g)
    power = -0.5 * (con[..., 0] * dx * dx + con[..., 2] * dy * dy) - con[..., 1] * dx * dy
    alpha = torch.clamp(_gather(opac, g) * torch.exp(power.clamp_max(0.0)), max=alpha_max)
    alpha = torch.where(valid, alpha, torch.zeros_like(alpha))
    # Exclusive transmittance; exp(cumsum(log)) avoids cumprod_backward's host sync (alpha <= 0.99).
    la = torch.log1p(-alpha)
    T = torch.exp(torch.cumsum(la, 1) - la)
    col = _gather(colors, g)
    pair = valid[:, :-1] & valid[:, 1:]
    dC = (T[:, :-1, None] * alpha[:, :-1, None] * alpha[:, 1:, None]
          * (col[:, :-1] - col[:, 1:])).abs().sum(-1)
    with torch.no_grad():
        p = model.activated(with_sh=False)
        uniq, inv = torch.unique(g, return_inverse=True)
        A6, b = ray_quadrics(p["means"], p["scales"], p["quats"], cam, uniq)
        rx = ((pc[:, 0] - cam.cx) / cam.fx)[:, None]
        ry = ((pc[:, 1] - cam.cy) / cam.fy)[:, None]
        t, sig = _ray_depth(A6[inv], b[inv], rx, ry)
        dt = t[:, 1:] - t[:, :-1]
        flag = pair & ((dt < 0) | (dt.abs() < eps * (sig[:, 1:] + sig[:, :-1])))
    loss = (dC * flag).sum() / P
    if not want_stats:
        return loss, {}
    stats = {"pop_pairs": float(pair.sum()) / P, "pop_flagged": float(flag.sum()) / P,
             "pop_raw": float(loss.detach()), "pop_inv": float((flag & (dt < 0)).sum()) / P}
    return loss, stats


@torch.no_grad()
def render_reference(model, cam: Camera, sh_degree: int, background: Tensor,
                     alpha_max: float = 0.99, max_frags: int = 120_000_000) -> dict:
    """Global-sort render (unchanged rasterizer) and the per-pixel exact-sort reference.

    Returns G (standard renderer), Gpp (global order recomposited from the fragment buffer, a
    sanity check that must equal G), P (per-pixel order by t*), A (global order with adjacent
    inversions swapped once), depth (P's expected t*, normalised) and alpha (P's alpha).
    """
    from .model import render, RenderOptions
    out = render(model, cam, sh_degree, background, backend="cuda",
                 opts=RenderOptions(alpha_max=alpha_max, keep_aux=True))
    aux = out.aux
    W, H = cam.width, cam.height
    m2 = out.means2d.contiguous().float()
    con = out.proj.conics.contiguous().float()
    op = aux["opacities"].contiguous().float()
    col = aux["colors"].contiguous().float()
    p = model.activated(with_sh=False)
    A6, b = ray_quadrics(p["means"], p["scales"], p["quats"], cam)
    counts = ext().pp_count(aux["ranges"], aux["point_list"], m2, con, op, W, H, float(alpha_max))
    th = (H + TILE - 1) // TILE
    row_frags = counts.view(H, W).sum(1).long()
    tile_rows = torch.zeros(th, dtype=torch.long, device=counts.device)
    tile_rows.index_add_(0, torch.arange(H, device=counts.device) // TILE, row_frags)
    tile_rows = tile_rows.tolist()
    parts = {k: [] for k in ("G", "P", "A", "depth", "alpha")}
    ty0, total = 0, 0
    while ty0 < th:
        ty1, acc = ty0, 0
        while ty1 < th and (ty1 == ty0 or acc + tile_rows[ty1] <= max_frags):
            acc += tile_rows[ty1]
            ty1 += 1
        y0, y1 = ty0 * TILE, min(H, ty1 * TILE)
        oG, oP, oA, dP, aP, m = ext().pp_render_band(
            aux["ranges"], aux["point_list"], m2, con, op, col, A6, b,
            counts[y0:y1].contiguous(), background.contiguous().float(), ty0, ty1, W, H,
            float(cam.fx), float(cam.fy), float(cam.cx), float(cam.cy), float(alpha_max))
        for k, v in zip(parts, (oG, oP, oA, dP, aP)):
            parts[k].append(v)
        total += int(m)
        ty0 = ty1
    res = {k: torch.cat(v, 0) for k, v in parts.items()}
    res["depth"] = res["depth"] / res["alpha"].clamp_min(1e-6)
    res["Gpp"] = res.pop("G")
    res["G"] = out.image
    res["frags_per_px"] = total / (W * H)
    return res
