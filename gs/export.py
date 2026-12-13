"""Save / load Gaussians in the .ply layout of the original 3DGS code (readable by web viewers)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from plyfile import PlyData, PlyElement

from .model import GaussianModel


def _attribute_names(n_rest: int) -> list[str]:
    names = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"]
    names += [f"f_rest_{i}" for i in range(3 * n_rest)]
    names += ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    return names


@torch.no_grad()
def save_ply(model: GaussianModel, path: str | Path) -> None:
    """Values are stored unactivated (log scale, opacity logit), as the original code does."""
    n = model.num
    means = model.means.detach().cpu().numpy()
    f_dc = model.sh0.detach().transpose(1, 2).reshape(n, -1).cpu().numpy()
    f_rest = model.shN.detach().transpose(1, 2).reshape(n, -1).cpu().numpy()  # channel-major
    data = np.concatenate([
        means, np.zeros_like(means), f_dc, f_rest,
        model.opacities.detach().reshape(n, 1).cpu().numpy(),
        model.scales.detach().cpu().numpy(), model.quats.detach().cpu().numpy(),
    ], axis=1).astype(np.float32)
    names = _attribute_names(model.shN.shape[1])
    arr = np.empty(n, dtype=[(k, "f4") for k in names])
    for i, k in enumerate(names):
        arr[k] = data[:, i]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    PlyData([PlyElement.describe(arr, "vertex")]).write(str(path))


def load_ply(path: str | Path, device: str = "cuda") -> GaussianModel:
    v = PlyData.read(str(path))["vertex"]
    names = v.data.dtype.names
    n_rest = len([k for k in names if k.startswith("f_rest_")]) // 3
    degree = int(round((n_rest + 1) ** 0.5)) - 1

    def cols(keys):
        return torch.tensor(np.stack([np.asarray(v[k]) for k in keys], axis=1), dtype=torch.float32,
                            device=device)

    n = len(v.data)
    means = cols(["x", "y", "z"])
    sh0 = cols(["f_dc_0", "f_dc_1", "f_dc_2"]).reshape(n, 3, 1).transpose(1, 2)
    if n_rest:
        shN = cols([f"f_rest_{i}" for i in range(3 * n_rest)]).reshape(n, 3, n_rest).transpose(1, 2)
    else:
        shN = torch.zeros(n, 0, 3, device=device)
    return GaussianModel(means, cols(["scale_0", "scale_1", "scale_2"]),
                         cols(["rot_0", "rot_1", "rot_2", "rot_3"]), cols(["opacity"])[:, 0],
                         sh0.contiguous(), shN.contiguous(), degree)
