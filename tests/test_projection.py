import torch

from gs.camera import Camera
from gs.projection import LOW_PASS, covariance_3d, project_gaussians, quat_to_rotmat


def _identity_cam(w=64, h=48, f=50.0):
    return Camera(torch.eye(3, dtype=torch.float64), torch.zeros(3, dtype=torch.float64),
                  f, f, w / 2, h / 2, w, h)


def test_rotmat_is_rotation():
    R = quat_to_rotmat(torch.randn(100, 4, dtype=torch.float64))
    eye = torch.eye(3, dtype=torch.float64).expand(100, 3, 3)
    assert torch.allclose(R @ R.transpose(1, 2), eye, atol=1e-12)
    assert torch.allclose(torch.linalg.det(R), torch.ones(100, dtype=torch.float64))


def test_isotropic_on_axis():
    cam = _identity_cam()
    s, z = 0.1, 2.0
    means = torch.tensor([[0.0, 0.0, z]], dtype=torch.float64)
    out = project_gaussians(means, torch.full((1, 3), s, dtype=torch.float64),
                            torch.tensor([[1.0, 0, 0, 0]], dtype=torch.float64), cam)
    assert torch.allclose(out.means2d, torch.tensor([[32.0, 24.0]], dtype=torch.float64))
    var = (cam.fx * s / z) ** 2 + LOW_PASS
    assert torch.allclose(out.cov2d, torch.tensor([[var, 0.0, var]], dtype=torch.float64))
    assert torch.allclose(out.conics, torch.tensor([[1 / var, 0.0, 1 / var]], dtype=torch.float64))
    assert out.radii.item() == int(torch.ceil(3 * torch.sqrt(torch.tensor(var))).item())


def test_covariance_matches_monte_carlo_projection():
    # For a small Gaussian the Jacobian approximation is accurate: compare with the empirical
    # covariance of exactly projected samples.
    cam = _identity_cam(w=200, h=160, f=120.0)
    g = torch.Generator().manual_seed(1)
    mean = torch.tensor([0.3, -0.2, 3.0], dtype=torch.float64)
    scales = torch.tensor([0.02, 0.05, 0.01], dtype=torch.float64)
    quat = torch.randn(1, 4, generator=g, dtype=torch.float64)
    cov3 = covariance_3d(scales[None], quat)[0]
    L = torch.linalg.cholesky(cov3)
    pts = mean + torch.randn(400_000, 3, generator=g, dtype=torch.float64) @ L.T
    uv = torch.stack([cam.fx * pts[:, 0] / pts[:, 2] + cam.cx,
                      cam.fy * pts[:, 1] / pts[:, 2] + cam.cy], -1)
    emp = torch.cov(uv.T)
    out = project_gaussians(mean[None], scales[None], quat, cam)
    a, b, c = out.cov2d[0]
    pred = torch.tensor([[a - LOW_PASS, b], [b, c - LOW_PASS]], dtype=torch.float64)
    assert torch.allclose(pred, emp, rtol=3e-2, atol=2e-2)
    assert torch.allclose(out.means2d[0], uv.mean(0), atol=2e-2)


def test_culling():
    cam = _identity_cam()
    means = torch.tensor([[0.0, 0.0, 0.1], [0.0, 0.0, -1.0], [100.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
                         dtype=torch.float64)
    out = project_gaussians(means, torch.full((4, 3), 0.01, dtype=torch.float64),
                            torch.tensor([[1.0, 0, 0, 0]] * 4, dtype=torch.float64), cam)
    assert out.radii.tolist()[:3] == [0, 0, 0]
    assert out.radii[3] > 0
