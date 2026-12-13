import torch

from gs.densify import Densifier, DensifyConfig
from gs.model import GaussianModel
from gs.train import TrainConfig, make_optimizer


def _model(n=10):
    m = GaussianModel.from_points(torch.randn(n, 3), torch.rand(n, 3), sh_degree=1)
    return m


def _take_step(model, opt):
    loss = sum((getattr(model, k) ** 2).sum() for k in ("means", "scales", "quats", "opacities", "sh0", "shN"))
    loss.backward()
    opt.step()
    opt.zero_grad()


def test_clone_split_prune_keep_optimizer_consistent():
    torch.manual_seed(0)
    model = _model(10)
    with torch.no_grad():
        model.scales[:5] = torch.log(torch.tensor(0.001))   # small -> clone
        model.scales[5:] = torch.log(torch.tensor(1.0))     # big -> split
        model.opacities[9] = -10.0                          # transparent -> pruned
    opt = make_optimizer(model, TrainConfig(), extent=1.0)
    _take_step(model, opt)
    d = Densifier(DensifyConfig(grad_threshold=0.0), extent=1.0, n=10, device="cpu")
    d.count[:] = 1
    d.grad_accum[:] = 1.0
    info = d.densify_and_prune(model, opt, prune_big=False)
    # 10 high-grad: 5 clone, 5 split (one split original has opacity -10, its 2 children too).
    assert info["cloned"] == 5 and info["split"] == 5
    # 10 + 5 clones + 10 children - 5 split originals - transparent children of #9 (2)
    assert model.num == 10 + 5 + 10 - 5 - 2
    for g in opt.param_groups:
        p = g["params"][0]
        assert p is getattr(model, g["name"])
        st = opt.state[p]
        assert st["exp_avg"].shape == p.shape and st["exp_avg_sq"].shape == p.shape
    # Split children shrink by 1.6.
    assert torch.allclose(torch.exp(model.scales).max(), torch.tensor(1.0 / 1.6), atol=1e-6)
    _take_step(model, opt)  # optimisation continues without errors


def test_opacity_reset():
    model = _model(6)
    with torch.no_grad():
        model.opacities[:] = 3.0
    opt = make_optimizer(model, TrainConfig(), extent=1.0)
    _take_step(model, opt)
    Densifier(DensifyConfig(), 1.0, 6, "cpu").reset_opacity(model, opt)
    assert torch.allclose(torch.sigmoid(model.opacities), torch.full((6,), 0.01), atol=1e-6)
    assert torch.all(opt.state[model.opacities]["exp_avg"] == 0)
