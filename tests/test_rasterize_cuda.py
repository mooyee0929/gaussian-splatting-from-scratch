"""Forward and gradient parity of the CUDA rasterizer against the PyTorch reference."""
import pytest
import torch

from gs.projection import project_gaussians
from gs.rasterize_ref import bin_gaussians, rasterize_ref
from gs.sh import sh_colors
from helpers import make_camera, random_scene

pytestmark = [pytest.mark.cuda,
              pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")]


def _inputs(n, w, h, seed, degree=0, dense=False):
    cam = make_camera(w, h, device="cuda")
    scene = random_scene(n, device="cuda", seed=seed, sh_degree=degree)
    if dense:  # heavy overlap: exercises early termination and multi-round tiles
        scene["means"] = scene["means"] * 0.3
        scene["opacities"] = scene["opacities"].clamp_min(0.6)
    proj = project_gaussians(scene["means"], scene["scales"], scene["quats"], cam)
    colors = sh_colors(degree, scene["sh"], scene["means"], cam.center)
    return cam, proj, colors, scene["opacities"]


def _leaf(*ts):
    return [t.detach().clone().requires_grad_(True) for t in ts]


@pytest.mark.parametrize("n,w,h,seed,dense", [
    (50, 37, 29, 0, False), (400, 64, 48, 1, False), (3000, 130, 90, 2, True), (20, 16, 16, 3, False),
])
def test_forward_and_gradient_parity(n, w, h, seed, dense):
    from gs.rasterize_cuda import rasterize_cuda
    cam, proj, colors, opac = _inputs(n, w, h, seed, dense=dense)
    bg = torch.tensor([0.1, 0.3, 0.7], device="cuda")
    g = torch.Generator(device="cuda").manual_seed(seed)
    w_img = torch.randn(h, w, 3, device="cuda", generator=g)
    w_acc = torch.randn(h, w, device="cuda", generator=g)

    outs, grads = [], []
    for fn in (rasterize_ref, rasterize_cuda):
        m, con, col, op = _leaf(proj.means2d, proj.conics, colors, opac)
        img, acc = fn(m, con, col, op, proj.depths, proj.radii, w, h, bg)
        loss = (img * w_img).sum() + (acc * w_acc).sum()
        loss.backward()
        outs.append((img.detach(), acc.detach()))
        grads.append([m.grad, con.grad, col.grad, op.grad])

    assert torch.allclose(outs[0][0], outs[1][0], atol=1e-5)
    assert torch.allclose(outs[0][1], outs[1][1], atol=1e-5)
    for name, gr, gc in zip(["means2d", "conics", "colors", "opacities"], *grads):
        scale = gr.abs().max().clamp_min(1e-6)
        err = ((gr - gc).abs().max() / scale).item()
        assert err < 1e-3, f"{name}: relative max error {err:.2e}"


def test_binning_matches_reference():
    from gs.rasterize_cuda import rasterize_forward_raw
    cam, proj, colors, opac = _inputs(500, 100, 70, 4)
    _, _, _, ranges, point_list = rasterize_forward_raw(
        proj.means2d, proj.conics, colors, opac, proj.depths, proj.radii, cam.width, cam.height,
        torch.zeros(3, device="cuda"))
    tid, gid = bin_gaussians(proj.means2d, proj.radii, proj.depths, cam.width, cam.height)
    assert torch.equal(point_list.long(), gid)
    counts = torch.bincount(tid, minlength=ranges.shape[0])
    assert torch.equal((ranges[:, 1] - ranges[:, 0]).long(), counts)


def test_empty_scene():
    from gs.rasterize_cuda import rasterize_cuda
    z = torch.zeros(0, device="cuda")
    img, acc = rasterize_cuda(torch.zeros(0, 2, device="cuda"), torch.zeros(0, 3, device="cuda"),
                              torch.zeros(0, 3, device="cuda"), z, z,
                              torch.zeros(0, dtype=torch.int32, device="cuda"), 20, 10,
                              torch.ones(3, device="cuda"))
    assert torch.all(img == 1) and torch.all(acc == 0)
