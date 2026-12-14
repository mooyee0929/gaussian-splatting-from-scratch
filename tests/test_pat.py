"""PAT pilot kernels: per-pixel reference renderer, fragment gather, and the swap identity."""
import pytest
import torch

from gs.camera import Camera
from gs.projection import project_gaussians
from gs.rasterize_ref import ALPHA_MIN, T_MIN, bin_gaussians
from helpers import make_camera, random_scene

pytestmark = [pytest.mark.cuda,
              pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")]


def _model(n, seed, dense=True):
    from gs.model import GaussianModel
    s = random_scene(n, device="cuda", seed=seed, sh_degree=0)
    if dense:
        s["means"] = s["means"] * 0.4
        s["opacities"] = s["opacities"].clamp_min(0.3)
    sh0 = s["sh"][:, :1]
    shN = torch.zeros(n, 15, 3, device="cuda")
    op = torch.logit(s["opacities"].clamp(1e-4, 1 - 1e-4))
    return GaussianModel(s["means"], torch.log(s["scales"]), s["quats"], op, sh0, shN, 3)


def _naive_pp(model, cam, alpha_max=0.99):
    """Per-pixel loop: fragments of the pixel's tile, sorted by t*, composited front to back."""
    from gs.pat import _ray_depth, ray_quadrics
    from gs.model import render, RenderOptions
    out = render(model, cam, 0, None, backend="cuda", opts=RenderOptions(keep_aux=True))
    m2, con = out.means2d.detach(), out.proj.conics.detach()
    op, col = out.aux["opacities"].detach(), out.aux["colors"].detach()
    p = model.activated(with_sh=False)
    A6, b = ray_quadrics(p["means"], p["scales"], p["quats"], cam)
    tid, gid = bin_gaussians(m2, out.radii, out.proj.depths.detach(), cam.width, cam.height)
    tw = (cam.width + 15) // 16
    img = torch.zeros(cam.height, cam.width, 3, device="cuda")
    for y in range(cam.height):
        for x in range(cam.width):
            g = gid[tid == (y // 16) * tw + x // 16]
            if len(g) == 0:
                continue
            dx, dy = m2[g, 0] - (x + 0.5), m2[g, 1] - (y + 0.5)
            power = -0.5 * (con[g, 0] * dx * dx + con[g, 2] * dy * dy) - con[g, 1] * dx * dy
            a = torch.clamp(op[g] * torch.exp(power), max=alpha_max)
            keep = (power <= 0) & (a >= ALPHA_MIN)
            g, a = g[keep], a[keep]
            rx = torch.tensor((x + 0.5 - cam.cx) / cam.fx, device="cuda")
            ry = torch.tensor((y + 0.5 - cam.cy) / cam.fy, device="cuda")
            t, _ = _ray_depth(A6[g], b[g], rx, ry)
            order = torch.argsort(t.clamp_min(0), stable=True)
            T = 1.0
            for k in order.tolist():
                nT = T * (1 - a[k].item())
                if nT < T_MIN:
                    break
                img[y, x] += col[g[k]] * a[k] * T
                T = nT
    return img


@pytest.mark.parametrize("n,w,h,seed", [(300, 40, 34, 0), (1500, 48, 40, 1)])
def test_reference_renderer(n, w, h, seed):
    from gs.pat import render_reference
    model = _model(n, seed)
    cam = make_camera(w, h, device="cuda")
    bg = torch.zeros(3, device="cuda")
    r = render_reference(model, cam, 0, bg)
    assert (r["Gpp"] - r["G"]).abs().max().item() < 1e-5      # global order recomposited
    ref = _naive_pp(model, cam)
    assert (r["P"] - ref).abs().max().item() < 2e-4           # per-pixel exact sort
    assert (r["P"] - r["G"]).abs().max().item() > 1e-3        # the orders differ somewhere
    # Banding must not change the result.
    r2 = render_reference(model, cam, 0, bg, max_frags=1)
    for k in ("P", "A", "Gpp", "depth"):
        assert torch.allclose(r[k], r2[k], atol=1e-6)


def test_gather_recomposites_image():
    from gs.model import render, RenderOptions
    from gs.rasterize_cuda import ALPHA_MAX
    from gs._backend import ext
    model = _model(2000, 3)
    cam = make_camera(64, 48, device="cuda")
    out = render(model, cam, 0, None, backend="cuda", opts=RenderOptions(keep_aux=True))
    aux = out.aux
    tiles = torch.arange(12, device="cuda", dtype=torch.int32)
    ids, pix = ext().pat_gather(aux["ranges"], aux["point_list"], out.means2d.detach().contiguous(),
                                out.proj.conics.detach().contiguous(),
                                aux["opacities"].detach().contiguous(), tiles, 64, 48, ALPHA_MAX, 512)
    ok = pix[:, 0] >= 0
    ids, pix = ids[ok], pix[ok]
    m2, con = out.means2d.detach(), out.proj.conics.detach()
    op, col = aux["opacities"].detach(), aux["colors"].detach()
    for r in range(0, ids.shape[0], 7):
        g = ids[r][ids[r] >= 0].long()
        x, y = pix[r].tolist()
        dx, dy = m2[g, 0] - (x + 0.5), m2[g, 1] - (y + 0.5)
        power = -0.5 * (con[g, 0] * dx * dx + con[g, 2] * dy * dy) - con[g, 1] * dx * dy
        a = torch.clamp(op[g] * torch.exp(power), max=ALPHA_MAX)
        T = torch.cat([torch.ones(1, device="cuda"), torch.cumprod(1 - a, 0)[:-1]])
        c = (col[g] * (a * T)[:, None]).sum(0)
        assert torch.allclose(c, out.image[y, x].detach(), atol=1e-5)


def test_adjacent_swap_identity():
    g = torch.Generator().manual_seed(0)
    a = torch.rand(10, generator=g, dtype=torch.float64) * 0.9
    c = torch.rand(10, 3, generator=g, dtype=torch.float64)

    def comp(order):
        T, out = 1.0, torch.zeros(3, dtype=torch.float64)
        for k in order:
            out = out + c[k] * a[k] * T
            T = T * (1 - a[k])
        return out, T
    base, Tb = comp(list(range(10)))
    for i in range(9):
        order = list(range(10))
        order[i], order[i + 1] = order[i + 1], order[i]
        sw, Ts = comp(order)
        T = torch.prod(1 - a[:i])
        dC = T * a[i] * a[i + 1] * (c[i] - c[i + 1])
        assert torch.allclose(base - sw, dC)
        assert abs(Tb - Ts) < 1e-12


def test_pop_loss_backward():
    from gs.model import render, RenderOptions
    from gs.pat import pop_loss
    model = _model(1500, 4)
    cam = make_camera(64, 48, device="cuda")
    out = render(model, cam, 0, None, backend="cuda", opts=RenderOptions(keep_aux=True))
    tiles = torch.arange(12, device="cuda", dtype=torch.int32)
    loss, st = pop_loss(model, cam, out, 0.99, tiles, K=128)
    assert loss.item() > 0 and st["pop_flagged"] > 0
    loss.backward()
    for p in (model.opacities, model.sh0, model.scales):
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
