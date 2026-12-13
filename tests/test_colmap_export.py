import numpy as np
import torch

from gs.colmap import ColmapCamera, ColmapImage, ColmapModel, read_model, write_model_text
from gs.data import camera_extent
from gs.export import load_ply, save_ply
from gs.model import GaussianModel


def test_colmap_text_roundtrip(tmp_path):
    cams = {1: ColmapCamera(1, "PINHOLE", 640, 480, np.array([500.0, 510.0, 320.0, 240.0]))}
    q = np.array([0.9, 0.1, -0.2, 0.3])
    q = q / np.linalg.norm(q)
    imgs = {3: ColmapImage(3, q, np.array([0.1, 0.2, 0.3]), 1, "a b.jpg")}
    pts = np.random.default_rng(0).normal(size=(5, 3))
    model = ColmapModel(cams, imgs, pts, np.full((5, 3), 7, np.uint8))
    write_model_text(model, tmp_path)
    back = read_model(tmp_path)
    assert back.cameras[1].intrinsics() == (500.0, 510.0, 320.0, 240.0)
    assert back.images[3].name == "a b.jpg"
    assert np.allclose(back.images[3].qvec, q)
    assert np.allclose(back.points, pts)
    R = back.images[3].rotation()
    assert np.allclose(R @ R.T, np.eye(3))


def test_camera_extent():
    centers = np.array([[1.0, 0, 0], [-1.0, 0, 0], [0, 1.0, 0], [0, -1.0, 0]])
    assert abs(camera_extent(centers) - 1.1) < 1e-12


def test_ply_roundtrip(tmp_path):
    n = 7
    model = GaussianModel(torch.randn(n, 3), torch.randn(n, 3), torch.randn(n, 4), torch.randn(n),
                          torch.randn(n, 1, 3), torch.randn(n, 15, 3), 3)
    save_ply(model, tmp_path / "x.ply")
    back = load_ply(tmp_path / "x.ply", device="cpu")
    for name in ("means", "scales", "quats", "opacities", "sh0", "shN"):
        assert torch.allclose(getattr(model, name), getattr(back, name)), name
    assert back.max_sh_degree == 3


def test_splat_export(tmp_path):
    from gs.splat_format import save_splat
    n = 50
    model = GaussianModel(torch.randn(n, 3), torch.randn(n, 3) - 2, torch.randn(n, 4),
                          torch.randn(n) * 3, torch.randn(n, 1, 3), torch.zeros(n, 15, 3), 3)
    kept = save_splat(model, tmp_path / "x.splat", min_opacity=0.1)
    assert kept == int((torch.sigmoid(model.opacities) >= 0.1).sum())
    raw = np.fromfile(tmp_path / "x.splat", dtype=np.uint8)
    assert raw.size == 32 * kept
    rec = raw.reshape(kept, 32)
    pos = rec[:, :12].copy().view(np.float32).reshape(kept, 3)
    # every exported position is one of the model's means
    diff = (torch.from_numpy(pos)[:, None] - model.means.detach()[None]).abs().amax(-1)
    assert torch.all(diff.min(dim=1).values == 0)
