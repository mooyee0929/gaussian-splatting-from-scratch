"""Selective Adam: Adam that updates only the Gaussians visible in the current view.

It keeps the same ``state`` layout as ``torch.optim.Adam`` (``step``, ``exp_avg``,
``exp_avg_sq``) and the same ``param_groups`` (with ``name``), so densification can edit it
exactly as it edits a torch Adam. Call ``step(visible)`` with a (N,) bool mask.
"""
from __future__ import annotations

import torch

from ._backend import ext


class SelectiveAdam(torch.optim.Optimizer):
    def __init__(self, params, lr: float = 1e-3, betas=(0.9, 0.999), eps: float = 1e-15):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps))

    @torch.no_grad()
    def step(self, visible: torch.Tensor, closure=None):  # type: ignore[override]
        for group in self.param_groups:
            b1, b2 = group["betas"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if not st:
                    st["step"] = torch.tensor(0.0)
                    st["exp_avg"] = torch.zeros_like(p)
                    st["exp_avg_sq"] = torch.zeros_like(p)
                st["step"] += 1
                ext().selective_adam_step(p.data, p.grad.contiguous(), st["exp_avg"],
                                          st["exp_avg_sq"], visible, group["lr"], b1, b2,
                                          group["eps"], int(st["step"].item()))
