"""`.splat` export: --max-count keeps the most opaque Gaussians, not the largest."""
import numpy as np
import torch

from gs.model import GaussianModel
from gs.splat_format import save_splat

DTYPE = [("pos", "<f4", 3), ("scale", "<f4", 3), ("rgba", "u1", 4), ("rot", "u1", 4)]


def _model(opacity, log_scale):
    n = len(opacity)
    logit = torch.logit(torch.tensor(opacity, dtype=torch.float32))
    return GaussianModel(torch.arange(3 * n, dtype=torch.float32).reshape(n, 3),
                         torch.tensor(log_scale, dtype=torch.float32)[:, None].repeat(1, 3),
                         torch.tensor([[1.0, 0, 0, 0]]).repeat(n, 1), logit,
                         torch.zeros(n, 1, 3), torch.zeros(n, 0, 3), 0)


def test_max_count_keeps_most_opaque(tmp_path):
    # Two big faint blobs and two small opaque ones: the old rule (opacity x volume) kept the blobs.
    model = _model([0.10, 0.12, 0.90, 0.95], [1.0, 1.2, -4.0, -4.2])
    path = tmp_path / "s.splat"
    assert save_splat(model, path, max_count=2) == 2
    rec = np.fromfile(path, dtype=DTYPE)
    assert sorted(rec["pos"][:, 0].tolist()) == [6.0, 9.0]   # Gaussians 2 and 3


def test_no_max_count_keeps_all_largest_first(tmp_path):
    model = _model([0.10, 0.12, 0.90, 0.95], [1.0, 1.2, -4.0, -4.2])
    path = tmp_path / "s.splat"
    assert save_splat(model, path) == 4
    rec = np.fromfile(path, dtype=DTYPE)
    assert rec["pos"][:, 0].tolist() == [3.0, 0.0, 6.0, 9.0]   # opacity x volume, descending
