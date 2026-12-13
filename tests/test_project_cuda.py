"""Fused CUDA projection + SH against the PyTorch projection and SH (autograd)."""
import pytest
import torch

from gs.model import GaussianModel, render
from gs.projection import project_gaussians
from gs.sh import sh_colors
from helpers import make_camera, random_scene

pytestmark = [pytest.mark.cuda,
              pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")]


def _rel(a, b):
    return ((a - b).abs().max() / b.abs().max().clamp_min(1e-6)).item()


@pytest.mark.parametrize("degree", [0, 1, 2, 3])
def test_projection_forward_and_backward_parity(degree):
    from gs.project_cuda import project_cuda
    cam = make_camera(80, 60, device="cuda")
    scene = random_scene(2000, device="cuda", seed=degree, sh_degree=3)
    scene["means"] = scene["means"] * 3.0      # many off-axis (Jacobian clamp) and culled ones
    leaves = {k: scene[k].clone().requires_grad_(True) for k in ("means", "scales", "quats", "sh")}
    g = torch.Generator(device="cuda").manual_seed(degree)

    proj = project_gaussians(leaves["means"], leaves["scales"], leaves["quats"], cam)
    cols = sh_colors(degree, leaves["sh"], leaves["means"], cam.center)
    vis = proj.radii > 0
    assert 100 < int(vis.sum()) < 2000
    w_m = torch.randn(2000, 2, device="cuda", generator=g)
    w_c = torch.randn(2000, 3, device="cuda", generator=g)
    w_k = torch.randn(2000, 3, device="cuda", generator=g)
    m = vis[:, None].float()   # only visible Gaussians receive gradient from the rasterizer
    loss = (proj.means2d * w_m * m).sum() + (proj.conics * w_c * m).sum() + (cols * w_k * m).sum()
    ref_grads = torch.autograd.grad(loss, list(leaves.values()))

    leaves2 = {k: scene[k].clone().requires_grad_(True) for k in leaves}
    proj2, cols2 = project_cuda(leaves2["means"], leaves2["scales"], leaves2["quats"], leaves2["sh"],
                                cam, degree)
    assert torch.equal(proj2.radii, proj.radii)
    assert _rel(proj2.means2d[vis], proj.means2d[vis]) < 1e-5
    assert _rel(proj2.conics[vis], proj.conics[vis]) < 1e-4
    assert _rel(proj2.depths, proj.depths) < 1e-5
    assert _rel(cols2, cols) < 1e-5
    loss2 = (proj2.means2d * w_m * m).sum() + (proj2.conics * w_c * m).sum() + (cols2 * w_k * m).sum()
    cuda_grads = torch.autograd.grad(loss2, list(leaves2.values()))
    for name, gr, gc in zip(leaves, ref_grads, cuda_grads):
        assert _rel(gc, gr) < 1e-3, f"{name}: {_rel(gc, gr):.2e}"


def test_full_render_gradient_parity():
    """ref (all PyTorch) vs cuda (all handwritten) on a full render with SH degree 3."""
    cam = make_camera(96, 72, device="cuda")
    s = random_scene(1500, device="cuda", seed=11, sh_degree=3)
    grads = []
    for backend in ("ref", "cuda"):
        model = GaussianModel(s["means"].clone(), torch.log(s["scales"]), s["quats"].clone(),
                              torch.logit(s["opacities"]), s["sh"][:, :1].clone(),
                              s["sh"][:, 1:].clone(), 3)
        img = render(model, cam, 3, backend=backend).image
        target = torch.linspace(0, 1, img.numel(), device="cuda").reshape(img.shape)
        ((img - target) ** 2).sum().backward()
        grads.append({k: getattr(model, k).grad for k in ("means", "scales", "quats", "opacities", "sh0", "shN")})
    for k in grads[0]:
        assert _rel(grads[1][k], grads[0][k]) < 2e-3, f"{k}: {_rel(grads[1][k], grads[0][k]):.2e}"


def test_gsplat_paper_radii_match_ours():
    """With paper-style radii recomputed from gsplat's conics, visibility matches ours."""
    pytest.importorskip("gsplat")
    from gs.gsplat_backend import render_gsplat
    cam = make_camera(96, 72, device="cuda")
    s = random_scene(1500, device="cuda", seed=12, sh_degree=3)
    model = GaussianModel(s["means"].clone(), torch.log(s["scales"]), s["quats"].clone(),
                          torch.logit(s["opacities"]), s["sh"][:, :1].clone(), s["sh"][:, 1:].clone(), 3)
    ours = render(model, cam, 3, backend="cuda")
    theirs = render_gsplat(model, cam, 3)
    agree = (ours.radii == theirs.radii).float().mean().item()
    assert agree > 0.99, agree
    assert torch.allclose(ours.image, theirs.image, atol=2e-2)
