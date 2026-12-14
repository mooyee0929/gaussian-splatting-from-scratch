"""Adaptive density control (clone / split / prune) and opacity reset, as in the 3DGS paper.

Parameters and their Adam moments are edited together so optimisation continues smoothly.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from .model import GaussianModel
from .projection import quat_to_rotmat

PARAM_NAMES = ("means", "scales", "quats", "opacities", "sh0", "shN")


@dataclass
class DensifyConfig:
    start: int = 500
    stop: int = 15_000
    every: int = 100
    grad_threshold: float = 0.0002     # on the NDC-scaled screen-space gradient
    dense_percent: float = 0.01        # clone if max scale <= this * extent, else split
    min_opacity: float = 0.005
    reset_every: int = 3000
    max_screen_size: float = 20.0      # pixels; used after the first opacity reset
    max_world_size: float = 0.1        # * extent
    split_n: int = 2


def _edit_optimizer(optimizer: torch.optim.Optimizer, model: GaussianModel, fn_param, fn_state) -> None:
    """Replace every per-Gaussian parameter by fn_param(p) and every Adam moment by fn_state(m)."""
    for group in optimizer.param_groups:
        old = group["params"][0]
        name = group["name"]
        new = torch.nn.Parameter(fn_param(old.detach(), name))
        state = optimizer.state.pop(old, None)
        if state is not None:
            for k in ("exp_avg", "exp_avg_sq"):
                state[k] = fn_state(state[k])
            optimizer.state[new] = state
        group["params"][0] = new
        setattr(model, name, new)


class Densifier:
    def __init__(self, cfg: DensifyConfig, extent: float, n: int, device: torch.device):
        self.cfg = cfg
        self.extent = extent
        self._reset_stats(n, device)

    def _reset_stats(self, n: int, device) -> None:
        self.grad_accum = torch.zeros(n, device=device)
        self.count = torch.zeros(n, device=device)
        self.max_radii = torch.zeros(n, device=device)

    @torch.no_grad()
    def accumulate(self, means2d: Tensor, radii: Tensor, width: int, height: int,
                   absgrad: Tensor | None = None) -> None:
        """Record the screen-space positional gradient after ``loss.backward()``.

        With ``absgrad`` (AbsGS), the per-axis sum over pixels of |dL/dmean2d| is used instead
        of |sum over pixels|, so gradients of opposite sign no longer cancel.
        """
        src = absgrad if absgrad is not None else means2d.grad
        if src is None:
            return
        vis = radii > 0
        g = src[vis].clone()
        g[:, 0] *= 0.5 * width     # pixel -> NDC gradient, matching the paper's threshold
        g[:, 1] *= 0.5 * height
        self.grad_accum[vis] += g.norm(dim=-1)
        self.count[vis] += 1
        self.max_radii[vis] = torch.maximum(self.max_radii[vis], radii[vis].float())

    @torch.no_grad()
    def step(self, it: int, model: GaussianModel, optimizer: torch.optim.Optimizer) -> dict[str, int]:
        """Run densification / pruning / opacity reset if scheduled at iteration ``it``."""
        cfg, info = self.cfg, {}
        if cfg.start <= it < cfg.stop and it % cfg.every == 0:
            info = self.densify_and_prune(model, optimizer, prune_big=it > cfg.reset_every)
        if it < cfg.stop and it > 0 and it % cfg.reset_every == 0:
            self.reset_opacity(model, optimizer)
            info["opacity_reset"] = 1
        return info

    @torch.no_grad()
    def densify_and_prune(self, model: GaussianModel, optimizer, prune_big: bool) -> dict[str, int]:
        cfg = self.cfg
        grads = self.grad_accum / self.count.clamp_min(1)
        high = grads >= cfg.grad_threshold
        max_scale = torch.exp(model.scales).max(dim=-1).values
        small = max_scale <= cfg.dense_percent * self.extent
        clone = high & small
        split = high & ~small
        n0 = model.num

        # Clone: duplicate in place (the gradient step then moves the copies apart).
        idx_c = clone.nonzero().squeeze(-1)
        # Split: sample split_n new centres from the Gaussian, shrink scales by 1.6.
        idx_s = split.nonzero().squeeze(-1)
        k = cfg.split_n
        scales_s = torch.exp(model.scales[idx_s]).repeat(k, 1)
        rot = quat_to_rotmat(model.quats[idx_s]).repeat(k, 1, 1)
        samples = torch.randn_like(scales_s) * scales_s
        new_means_s = (rot @ samples[..., None])[..., 0] + model.means[idx_s].repeat(k, 1)
        new_scales_s = torch.log(scales_s / (0.8 * k))

        def fn_param(p: Tensor, name: str) -> Tensor:
            parts = [p, p[idx_c]]
            if name == "means":
                parts.append(new_means_s)
            elif name == "scales":
                parts.append(new_scales_s)
            else:
                parts.append(p[idx_s].repeat(k, *[1] * (p.dim() - 1)))
            return torch.cat(parts)

        def fn_state(m: Tensor) -> Tensor:
            extra = len(idx_c) + k * len(idx_s)
            return torch.cat([m, torch.zeros((extra, *m.shape[1:]), device=m.device, dtype=m.dtype)])

        _edit_optimizer(optimizer, model, fn_param, fn_state)
        n1 = model.num
        max_radii = torch.cat([self.max_radii, self.max_radii[idx_c],
                               torch.zeros(n1 - n0 - len(idx_c), device=self.max_radii.device)])

        # Prune: the split originals, transparent Gaussians, and (later) oversized ones.
        remove = torch.zeros(n1, dtype=torch.bool, device=split.device)
        remove[idx_s] = True
        remove |= torch.sigmoid(model.opacities) < cfg.min_opacity
        if prune_big:
            remove |= max_radii > cfg.max_screen_size
            remove |= torch.exp(model.scales).max(dim=-1).values > cfg.max_world_size * self.extent
        self.prune(model, optimizer, remove)
        self._reset_stats(model.num, model.means.device)
        return {"cloned": len(idx_c), "split": len(idx_s), "pruned": int(remove.sum()) - len(idx_s),
                "num": model.num}

    @torch.no_grad()
    def prune(self, model: GaussianModel, optimizer, remove: Tensor) -> None:
        keep = ~remove
        _edit_optimizer(optimizer, model, lambda p, _: p[keep], lambda m: m[keep])

    @torch.no_grad()
    def reset_opacity(self, model: GaussianModel, optimizer, value: float = 0.01) -> None:
        cap = torch.logit(torch.tensor(value)).item()

        def fn_param(p: Tensor, name: str) -> Tensor:
            return torch.clamp_max(p, cap) if name == "opacities" else p

        def fn_state(m: Tensor) -> Tensor:
            return m

        # Opacity moments are zeroed, as in the original implementation.
        for group in optimizer.param_groups:
            if group["name"] == "opacities":
                st = optimizer.state.get(group["params"][0])
                if st is not None:
                    st["exp_avg"].zero_()
                    st["exp_avg_sq"].zero_()
        _edit_optimizer(optimizer, model, fn_param, fn_state)
