"""The 32-byte-per-Gaussian ``.splat`` format read by common WebGL viewers.

Layout per Gaussian: position float32 x3, scale float32 x3 (activated), colour RGBA uint8
(DC colour and opacity), rotation uint8 x4 (normalised quaternion w, x, y, z mapped to 0..255).
Gaussians are sorted by decreasing ``opacity * volume`` so viewers can stream the largest first.
``max_count`` keeps the most opaque Gaussians. Keeping the largest instead (the old rule) drops the
small, detailed ones and leaves big translucent blobs: thin objects vanish and the scene looks hazy.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .model import GaussianModel
from .sh import C0


@torch.no_grad()
def save_splat(model: GaussianModel, path: str | Path, min_opacity: float = 0.0,
               max_count: int | None = None) -> int:
    opac = torch.sigmoid(model.opacities)
    keep = opac >= min_opacity
    means = model.means[keep].float().cpu().numpy()
    scales = torch.exp(model.scales[keep]).float().cpu().numpy()
    rgb = (C0 * model.sh0[keep, 0] + 0.5).clamp(0, 1).cpu().numpy()
    a = opac[keep].cpu().numpy()
    q = torch.nn.functional.normalize(model.quats[keep], dim=-1).cpu().numpy()
    idx = np.arange(len(a))
    if max_count is not None and max_count < len(a):
        idx = np.sort(np.argsort(-a, kind="stable")[:max_count])
    order = idx[np.argsort(-(a[idx] * scales[idx].prod(axis=1)), kind="stable")]
    buf = np.zeros(len(order), dtype=[("pos", "<f4", 3), ("scale", "<f4", 3), ("rgba", "u1", 4),
                                     ("rot", "u1", 4)])
    buf["pos"] = means[order]
    buf["scale"] = scales[order]
    buf["rgba"][:, :3] = np.round(rgb[order] * 255)
    buf["rgba"][:, 3] = np.round(a[order] * 255)
    buf["rot"] = np.clip(np.round(q[order] * 128 + 128), 0, 255)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    buf.tofile(str(path))
    return len(order)


def save_cameras_json(cams, means: torch.Tensor, path: str | Path, limit: int = 9) -> None:
    """Training cameras for the viewer (keys 1-9), plus world up and the scene centre."""
    import json

    sel = cams[:: max(1, len(cams) // limit)][:limit]
    ys = torch.stack([c.R[1].cpu() for c in cams])
    up = -ys.mean(0)
    up = up / up.norm()
    out = {
        "cameras": [{"R": c.R.cpu().tolist(), "t": c.t.cpu().tolist(), "fx": c.fx, "width": c.width}
                    for c in sel],
        "up": up.tolist(),
        "center": means.median(dim=0).values.tolist(),
    }
    Path(path).write_text(json.dumps(out))
