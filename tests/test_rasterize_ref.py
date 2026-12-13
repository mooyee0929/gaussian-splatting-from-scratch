import math

import torch

from gs.projection import project_gaussians
from gs.rasterize_ref import bin_gaussians, rasterize_ref
from gs.sh import sh_colors
from helpers import make_camera, naive_rasterize, random_scene


def _project(scene, cam, degree=0):
    proj = project_gaussians(scene["means"], scene["scales"], scene["quats"], cam)
    colors = sh_colors(degree, scene["sh"], scene["means"], cam.center)
    return proj, colors


def test_matches_naive_loop():
    cam = make_camera(37, 29, dtype=torch.float64)    # not a multiple of the tile size
    scene = random_scene(60, dtype=torch.float64, seed=3)
    proj, colors = _project(scene, cam)
    bg = torch.tensor([0.2, 0.5, 0.9], dtype=torch.float64)
    args = (proj.means2d, proj.conics, colors, scene["opacities"], proj.depths, proj.radii,
            cam.width, cam.height, bg)
    img, acc = rasterize_ref(*args)
    img_n, acc_n = naive_rasterize(*args)
    assert torch.allclose(img, img_n, atol=1e-10)
    assert torch.allclose(acc, acc_n, atol=1e-10)


def test_early_termination_matches_naive():
    # Many opaque Gaussians stacked on the same pixels trigger the T < 1e-4 stop.
    cam = make_camera(32, 32, dtype=torch.float64)
    scene = random_scene(80, dtype=torch.float64, seed=5)
    scene["means"] = scene["means"] * 0.1
    scene["scales"] = scene["scales"] * 3
    scene["opacities"] = torch.full_like(scene["opacities"], 0.98)
    proj, colors = _project(scene, cam)
    args = (proj.means2d, proj.conics, colors, scene["opacities"], proj.depths, proj.radii,
            cam.width, cam.height)
    img, acc = rasterize_ref(*args)
    img_n, acc_n = naive_rasterize(*args)
    assert torch.allclose(img, img_n, atol=1e-10)
    assert acc.max() > 1 - 1e-3


def test_chunking_does_not_change_result():
    cam = make_camera(50, 40)
    scene = random_scene(100, seed=2)
    proj, colors = _project(scene, cam)
    args = (proj.means2d, proj.conics, colors, scene["opacities"], proj.depths, proj.radii,
            cam.width, cam.height)
    a, _ = rasterize_ref(*args)
    b, _ = rasterize_ref(*args, max_elems=256 * 4)
    assert torch.allclose(a, b, atol=1e-6)


def test_single_gaussian_profile():
    cam = make_camera(32, 32, dtype=torch.float64)
    means2d = torch.tensor([[15.5, 16.5]], dtype=torch.float64)
    conics = torch.tensor([[0.05, 0.01, 0.08]], dtype=torch.float64)
    out, _ = rasterize_ref(means2d, conics, torch.tensor([[1.0, 0.5, 0.25]], dtype=torch.float64),
                           torch.tensor([0.7], dtype=torch.float64), torch.tensor([1.0], dtype=torch.float64),
                           torch.tensor([20], dtype=torch.int32), 32, 32)
    v, u = 10, 20
    dx, dy = 15.5 - (u + 0.5), 16.5 - (v + 0.5)
    expect = 0.7 * math.exp(-0.5 * (0.05 * dx * dx + 0.08 * dy * dy) - 0.01 * dx * dy)
    assert abs(out[v, u, 0].item() - expect) < 1e-12
    assert abs(out[v, u, 2].item() - 0.25 * expect) < 1e-12


def test_binning_sorted_by_tile_then_depth():
    cam = make_camera(64, 48)
    scene = random_scene(40, seed=4)
    proj, _ = _project(scene, cam)
    tid, gid = bin_gaussians(proj.means2d, proj.radii, proj.depths, cam.width, cam.height)
    assert torch.all(tid[1:] >= tid[:-1])
    same = tid[1:] == tid[:-1]
    d = proj.depths[gid]
    assert torch.all(d[1:][same] >= d[:-1][same])


def test_gradcheck_through_projection_and_rasterization():
    cam = make_camera(20, 18, dtype=torch.float64)
    scene = random_scene(6, dtype=torch.float64, seed=7, sh_degree=1)
    scene["means"] = scene["means"] * 0.5
    params = [scene[k].clone().requires_grad_(True) for k in ("means", "scales", "quats", "opacities", "sh")]

    def f(means, scales, quats, opac, sh):
        proj = project_gaussians(means, scales, quats, cam)
        colors = sh_colors(1, sh, means, cam.center)
        img, acc = rasterize_ref(proj.means2d, proj.conics, colors, opac, proj.depths, proj.radii,
                                 cam.width, cam.height)
        return img, acc

    assert torch.autograd.gradcheck(f, params, eps=1e-6, atol=1e-5)
