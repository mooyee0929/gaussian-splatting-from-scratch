"""Tests for the improvement switches: each new path against a reference or the old path."""
import math

import pytest
import torch

from gs.losses import ssim
from gs.projection import project_gaussians
from gs.rasterize_ref import rasterize_ref
from gs.sh import sh_colors
from helpers import make_camera, random_scene

pytestmark = [pytest.mark.cuda,
              pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")]


def _leaf(*ts):
    return [t.detach().clone().requires_grad_(True) for t in ts]


def _proj(n, w, h, seed, opac_min=0.05, dense=False):
    cam = make_camera(w, h, device="cuda")
    sc = random_scene(n, device="cuda", seed=seed)
    if dense:
        sc["means"] = sc["means"] * 0.3
    sc["opacities"] = sc["opacities"].clamp_min(opac_min)
    proj = project_gaussians(sc["means"], sc["scales"], sc["quats"], cam)
    colors = sh_colors(0, sc["sh"], sc["means"], cam.center)
    return cam, sc, proj, colors


@pytest.mark.parametrize("alpha_max", [0.99, 0.999])
def test_alpha_max_parity(alpha_max):
    from gs.rasterize_cuda import rasterize_cuda
    cam, sc, proj, colors = _proj(2000, 90, 70, 4, opac_min=0.9, dense=True)
    w_img = torch.randn(70, 90, 3, device="cuda")
    outs, grads = [], []
    for fn in (rasterize_ref, rasterize_cuda):
        m, con, col, op = _leaf(proj.means2d, proj.conics, colors, sc["opacities"])
        img, acc = fn(m, con, col, op, proj.depths, proj.radii, 90, 70, alpha_max=alpha_max)
        (img * w_img).sum().backward()
        outs.append(img.detach())
        grads.append([m.grad, con.grad, col.grad, op.grad])
    assert torch.allclose(outs[0], outs[1], atol=1e-5)
    for gr, gc in zip(*grads):
        assert ((gr - gc).abs().max() / gr.abs().max().clamp_min(1e-6)).item() < 1e-3


def test_alpha_max_sets_background_leak():
    """One fully opaque black Gaussian over a white background: the centre pixel shows the
    background through 1 - alpha_max, i.e. 1% with the paper's clamp and 0.1% with gsplat's."""
    from gs.rasterize_cuda import rasterize_cuda
    d = "cuda"
    m = torch.tensor([[16.0, 16.0]], device=d)                 # pixel centre (15.5..16.5)
    con = torch.tensor([[1e-3, 0.0, 1e-3]], device=d)          # very wide
    col = torch.zeros(1, 3, device=d)
    op = torch.ones(1, device=d)
    bg = torch.ones(3, device=d)
    for amax in (0.99, 0.999):
        img, _ = rasterize_cuda(m, con, col, op, torch.ones(1, device=d),
                                torch.tensor([40], device=d, dtype=torch.int32), 32, 32, bg,
                                alpha_max=amax)
        assert abs(img[16, 16, 0].item() - (1 - amax)) < 1e-5


def _cuda_proj(sc, cam, bbox):
    from gs.project_cuda import project_cuda
    return project_cuda(sc["means"], sc["scales"], sc["quats"], sc["sh"], cam, 0,
                        opacities=sc["opacities"], bbox=bbox)


def test_gsplat_bbox_is_lossless_and_paper_bbox_truncates():
    """With gsplat's footprint the render equals one where every Gaussian covers every tile;
    with the paper's 3-sigma square, opaque Gaussians lose visible tails at tile borders."""
    from gs.rasterize_cuda import rasterize_cuda
    cam, sc, _, _ = _proj(300, 160, 128, 6, opac_min=0.9)
    sc["scales"] = sc["scales"] * 2.0
    full = None
    imgs = {}
    for bbox in ("paper", "gsplat"):
        proj, colors = _cuda_proj(sc, cam, bbox)
        imgs[bbox], _ = rasterize_cuda(proj.means2d, proj.conics, colors, sc["opacities"],
                                       proj.depths, proj.radii, 160, 128, extent=proj.extent)
        if bbox == "paper":
            big = torch.where(proj.radii[:, None] > 0, 10_000, 0).int().repeat(1, 2)
            full, _ = rasterize_cuda(proj.means2d, proj.conics, colors, sc["opacities"],
                                     proj.depths, proj.radii, 160, 128, extent=big)
    assert torch.allclose(imgs["gsplat"], full, atol=1e-6)
    assert (imgs["paper"] - full).abs().max() > 1e-3


def test_gsplat_bbox_extent_formula():
    cam, sc, _, _ = _proj(500, 96, 80, 7)
    proj, _ = _cuda_proj(sc, cam, "gsplat")
    ref = project_gaussians(sc["means"], sc["scales"], sc["quats"], cam)
    a, c = ref.cov2d[:, 0], ref.cov2d[:, 2]
    op = sc["opacities"]
    e = torch.clamp_max(torch.sqrt(2 * torch.log(op * 255)), 3.33)
    ex = torch.ceil(e * torch.sqrt(a)).int()
    vis = proj.extent[:, 0] > 0
    assert vis.sum() > 100
    assert (proj.extent[vis, 0] - ex[vis]).abs().max() <= 1   # float rounding at ceil()
    # The densifier radius is unchanged where visible, zero where gsplat culls.
    assert torch.equal(proj.radii[vis & (proj.radii > 0)], ref.radii[vis & (proj.radii > 0)])


def test_sh_split_matches_concat():
    from gs.project_cuda import project_cuda
    cam = make_camera(64, 48, device="cuda")
    sc = random_scene(800, device="cuda", seed=8, sh_degree=3)
    sh = sc["sh"]
    l1 = _leaf(sc["means"], sc["scales"], sc["quats"], sh)
    p1, c1 = project_cuda(*l1, cam, 3)
    m2, s2, q2, sh0, shN = _leaf(sc["means"], sc["scales"], sc["quats"], sh[:, :1], sh[:, 1:])
    p2, c2 = project_cuda(m2, s2, q2, sh0, cam, 3, shN=shN)
    w = torch.randn_like(c1)
    wm = torch.randn_like(p1.means2d)
    ((c1 * w).sum() + (p1.means2d * wm).sum()).backward()
    ((c2 * w).sum() + (p2.means2d * wm).sum()).backward()
    assert torch.equal(c1, c2) and torch.equal(p1.means2d, p2.means2d)
    assert torch.equal(l1[3].grad[:, :1], sh0.grad) and torch.equal(l1[3].grad[:, 1:], shN.grad)
    assert torch.equal(l1[0].grad, m2.grad)


def test_absgrad_matches_per_pixel_autograd():
    """sum over pixels of |dL_p/dmean2d|, with L_p the loss restricted to pixel p."""
    from gs.rasterize_cuda import rasterize_cuda
    w_, h_ = 24, 20
    cam, sc, proj, colors = _proj(60, w_, h_, 9, opac_min=0.3)
    g = torch.Generator(device="cuda").manual_seed(0)
    w_img = torch.randn(h_, w_, 3, device="cuda", generator=g)
    m = proj.means2d.detach().clone().requires_grad_(True)
    buf = torch.zeros_like(m)
    img, _ = rasterize_cuda(m, proj.conics, colors, sc["opacities"], proj.depths, proj.radii,
                            w_, h_, absgrad=buf)
    (img * w_img).sum().backward()
    ref = torch.zeros_like(m)
    for v in range(h_):
        for u in range(w_):
            mm = proj.means2d.detach().clone().requires_grad_(True)
            im, _ = rasterize_ref(mm, proj.conics, colors, sc["opacities"], proj.depths,
                                  proj.radii, w_, h_)
            (im[v, u] * w_img[v, u]).sum().backward()
            ref += mm.grad.abs()
    assert torch.allclose(buf, ref, rtol=1e-3, atol=1e-6)
    assert (buf >= m.grad.abs() - 1e-6).all()   # |sum| <= sum |.|


@pytest.mark.parametrize("h,w", [(37, 53), (64, 80), (130, 95)])
def test_fused_ssim_value_and_gradient(h, w):
    from gs.losses import ssim_fused
    g = torch.Generator(device="cuda").manual_seed(h)
    x = torch.rand(h, w, 3, device="cuda", generator=g)
    y = (x + 0.2 * torch.randn(h, w, 3, device="cuda", generator=g)).clamp(0, 1)
    a = x.clone().requires_grad_(True)
    b = x.clone().requires_grad_(True)
    va = ssim(a, y)
    vb = ssim_fused(b, y)
    assert abs(va.item() - vb.item()) < 1e-5
    va.backward()
    vb.backward()
    err = ((a.grad - b.grad).abs().max() / a.grad.abs().max()).item()
    assert err < 1e-4, err


def test_selective_adam_matches_adam_on_visible_rows():
    from gs.optim import SelectiveAdam
    torch.manual_seed(0)
    p0 = torch.randn(1000, 3, device="cuda")
    p_ref = torch.nn.Parameter(p0.clone())
    p_sel = torch.nn.Parameter(p0.clone())
    ref = torch.optim.Adam([p_ref], lr=1e-2, eps=1e-15)
    sel = SelectiveAdam([{"params": [p_sel], "lr": 1e-2, "name": "x"}], eps=1e-15)
    vis = torch.rand(1000, device="cuda") > 0.5
    for _ in range(5):
        g = torch.randn(1000, 3, device="cuda")
        p_ref.grad = g.clone()
        ref.step()
        p_sel.grad = g.clone()
        sel.step(torch.ones(1000, dtype=torch.bool, device="cuda"))
    assert torch.allclose(p_ref, p_sel, atol=1e-6)
    before = p_sel.detach().clone()
    p_sel.grad = torch.randn(1000, 3, device="cuda")
    sel.step(vis)
    assert torch.equal(p_sel[~vis], before[~vis])
    assert not torch.equal(p_sel[vis], before[vis])


def test_filter3d_covariance_and_opacity():
    from gs.model import apply_filter3d
    from gs.projection import covariance_3d
    sc = random_scene(200, device="cuda", seed=10)
    std = torch.rand(200, device="cuda") * 0.05
    s2, o2 = apply_filter3d(sc["scales"], sc["opacities"], std)
    cov = covariance_3d(sc["scales"], sc["quats"]) + (std ** 2)[:, None, None] * torch.eye(3, device="cuda")
    assert torch.allclose(covariance_3d(s2, sc["quats"]), cov, atol=1e-6)
    coef = torch.sqrt(torch.linalg.det(covariance_3d(sc["scales"], sc["quats"])) / torch.linalg.det(cov))
    assert torch.allclose(o2, sc["opacities"] * coef, rtol=1e-4)
    assert math.isclose(float((o2 <= sc["opacities"]).float().mean()), 1.0)
