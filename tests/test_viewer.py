"""The viewer's JavaScript decoding and sorting agree with the Python exporter."""
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from gs.model import GaussianModel
from gs.projection import covariance_3d
from gs.splat_format import save_splat

NODE = os.environ.get("NODE") or shutil.which("node")
HERE = Path(__file__).parent


@pytest.mark.skipif(NODE is None, reason="node.js not found (set NODE=...)")
def test_viewer_decodes_what_we_export(tmp_path):
    n = 64
    g = torch.Generator().manual_seed(0)
    model = GaussianModel(torch.randn(n, 3, generator=g), torch.randn(n, 3, generator=g) - 2,
                          torch.randn(n, 4, generator=g), torch.full((n,), 2.0),
                          torch.randn(n, 1, 3, generator=g), torch.zeros(n, 15, 3), 3)
    path = tmp_path / "s.splat"
    assert save_splat(model, path) == n
    out = json.loads(subprocess.check_output([NODE, str(HERE / "viewer_check.js"), str(path)]))
    assert out["N"] == n
    data = np.array(out["data"]).reshape(n, 9)

    rec = np.fromfile(path, dtype=np.uint8).reshape(n, 32)
    pos = rec[:, :12].copy().view(np.float32).reshape(n, 3)
    scale = rec[:, 12:24].copy().view(np.float32).reshape(n, 3)
    q = (rec[:, 28:32].astype(np.float64) - 128) / 128
    cov = covariance_3d(torch.tensor(scale, dtype=torch.float64), torch.tensor(q)).numpy()
    expect = np.stack([cov[:, 0, 0], cov[:, 0, 1], cov[:, 0, 2], cov[:, 1, 1], cov[:, 1, 2], cov[:, 2, 2]], 1)
    assert np.allclose(data[:, :3], pos, atol=1e-6)
    assert np.allclose(data[:, 3:], expect, rtol=1e-4, atol=1e-7)
    # back to front along +z
    z = pos[out["order"], 2]
    assert np.all(np.diff(z) <= 1e-3 * (z.max() - z.min()))
