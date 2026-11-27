"""Folding trained DARL networks into standard PReLU layers."""

import pytest
import torch
from torch import nn

from darl_study.activations import DARL, darl_tracking
from darl_study.activations.deploy import fold_darl


def trained(make_act, conv=False, steps=200, seed=0):
    torch.manual_seed(seed)
    if conv:
        model = nn.Sequential(nn.Conv2d(2, 4, 3, padding=1), make_act(4), nn.Conv2d(4, 4, 3, padding=1),
                              make_act(4), nn.Flatten(), nn.Linear(4 * 5 * 5, 1))
        x = torch.randn(32, 2, 5, 5)
    else:
        model = nn.Sequential(nn.Linear(3, 6), make_act(6), nn.Linear(6, 6), make_act(6), nn.Linear(6, 1))
        x = torch.randn(64, 3)
    with torch.no_grad():  # push some units into the dead region so slopes differ
        model[0].bias.fill_(-1.0)
    y = x.flatten(1).sum(1, keepdim=True).abs()
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(steps):
        model.train()
        opt.zero_grad()
        with darl_tracking(model):
            loss = ((model(x) - y) ** 2).mean()
        loss.backward()
        opt.step()
    return model.eval(), x


@pytest.mark.parametrize("conv", [False, True])
@pytest.mark.parametrize("make_act", [
    lambda c: DARL(c, rho=0.9),
    lambda c: DARL(c, rho=0.9, signal="S"),
    lambda c: DARL(c, rho=0.9, control="shuffle", shuffle_seed=3),
    lambda c: DARL(c, control="frozen", frozen_alpha=torch.linspace(0.01, 0.3, c)),
])
def test_fold_is_bitwise_identical(make_act, conv):
    model, x = trained(make_act, conv)
    folded = fold_darl(model)
    assert not any(isinstance(m, DARL) for m in folded.modules())
    assert sum(isinstance(m, nn.PReLU) for m in folded.modules()) == 2
    with torch.no_grad():
        assert torch.equal(folded(x), model(x))
    assert all(not m.weight.requires_grad for m in folded.modules() if isinstance(m, nn.PReLU))


def test_slopes_actually_vary_per_unit():
    model, _ = trained(lambda c: DARL(c, rho=0.9))
    folded = fold_darl(model)
    w = torch.cat([m.weight for m in folded.modules() if isinstance(m, nn.PReLU)])
    assert w.max() > w.min()


def test_original_model_untouched():
    model, x = trained(lambda c: DARL(c, rho=0.9))
    before = [m.D.clone() for m in model.modules() if isinstance(m, DARL)]
    fold_darl(model)
    after = [m.D for m in model.modules() if isinstance(m, DARL)]
    assert all(torch.equal(a, b) for a, b in zip(before, after))


def test_zero_healthy_units_gives_exact_zeros():
    model, x = trained(lambda c: DARL(c, rho=0.9))
    report = {}
    folded = fold_darl(model, zero_healthy_below=1e-3, report=report)
    darls = [m for m in model.modules() if isinstance(m, DARL)]
    prelus = [m for m in folded.modules() if isinstance(m, nn.PReLU)]
    n_expected = sum(int((m.D <= 1e-3).sum()) for m in darls)
    assert report == {"folded_layers": 2, "zero_slope_units": n_expected}
    for d, p in zip(darls, prelus):
        healthy = d.D <= 1e-3
        assert torch.all(p.weight[healthy] == 0)
        assert torch.equal(p.weight[~healthy], d.alpha[~healthy])


def test_non_channel_first_rejected():
    model = nn.Sequential(nn.Linear(3, 4), DARL(4, unit_dim=2))
    with pytest.raises(ValueError):
        fold_darl(model)


def test_folded_model_exports_with_torch_export():
    model, x = trained(lambda c: DARL(c, rho=0.9))
    folded = fold_darl(model)
    exported = torch.export.export(folded, (x,)).module()
    with torch.no_grad():
        assert torch.allclose(exported(x), model(x), atol=1e-6)
