"""Tier A pipeline: pairing, controls, ReDo, metrics and statistics."""

import json

import numpy as np
import pytest
import torch
from torch import nn

from darl_study.activations import DARL
from darl_study.tier_a import core, runner, stats

S = {"name": "T", "target": "abs", "n_layers": 6, "width": 3}
D = {"alpha_min": 0.01, "alpha_max": 0.3, "p": 2.0, "rho": 0.99, "signal": "B"}
FAST = {"epochs": 4, "eval_every": 2, "redo_every": 10}


def spec(arm, seed=5, setting=S):
    return {"setting": setting, "arm": {"init": "he", **arm}, "seed": seed, "train": FAST}


def linear_state(model):
    return [t.clone() for lin in model.linears for t in (lin.weight, lin.bias)]


class TestPairing:
    @pytest.mark.parametrize("setting", [S, {"name": "T2", "target": "abs2d", "n_layers": 5, "width": 4}])
    def test_same_seed_same_initial_weights_for_all_arms(self, setting):
        ref = linear_state(core.build_model(spec({"activation": "relu"}, setting=setting))[0])
        for arm in ({"activation": "darl", "act_kwargs": D},
                    {"activation": "darl", "act_kwargs": {**D, "control": "shuffle"}},
                    {"activation": "darl", "act_kwargs": {**D, "frozen_alpha_layers": [[0.1] * setting["width"]] * (setting["n_layers"] - 1)}},
                    {"activation": "leaky_relu", "act_kwargs": {"negative_slopes": [0.2] * (setting["n_layers"] - 1)}},
                    {"activation": "prelu"}, {"activation": "selu"}, {"activation": "smooth_leaky"}):
            got = linear_state(core.build_model(spec(arm, setting=setting))[0])
            assert all(torch.equal(a, b) for a, b in zip(ref, got)), arm

    def test_different_seeds_differ(self):
        a = linear_state(core.build_model(spec({"activation": "relu"}, seed=1))[0])
        b = linear_state(core.build_model(spec({"activation": "relu"}, seed=2))[0])
        assert not all(torch.equal(x, y) for x, y in zip(a, b))

    def test_shuffle_layers_get_distinct_streams(self):
        m, _ = core.build_model(spec({"activation": "darl", "act_kwargs": {**D, "control": "shuffle"}}))
        assert len({m_.shuffle_seed for m_ in m.acts}) == len(m.acts)

    def test_seed_streams_match_legacy(self):
        from darl_study.a1.init import derive_seeds
        s = core.run_seeds(17)
        legacy = derive_seeds(17)
        assert s["init"] == legacy["init"] and s["order"] == legacy["order"]


def test_run_is_deterministic():
    sp = spec({"activation": "darl", "act_kwargs": {**D, "control": "shuffle"}})
    a, b = core.train_run(sp), core.train_run(sp)
    for r in (a, b):
        r.pop("wall_seconds")
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def test_rrelu_run_is_deterministic():
    sp = spec({"activation": "rrelu"})
    a, b = core.train_run(sp), core.train_run(sp)
    assert a["final"] == b["final"]


def test_data_targets():
    d = core.make_splits("abs2d")
    x, y = d["train"]
    assert x.shape == (3000, 2) and torch.allclose(y[:, 0], (x[:, 0] + x[:, 1]).abs())
    assert torch.allclose(y[:, 1], (x[:, 0] - x[:, 1]).abs())
    assert not torch.equal(d["train"][0][:1000], d["test"][0])


class TestControls:
    def test_controls_built_from_paired_source(self, tmp_path, monkeypatch):
        monkeypatch.setattr(runner, "REPO", tmp_path)
        exp = {"name": "e", "seeds": {"start": 3, "count": 1}, "settings": [S], "train": FAST,
               "arms": [{"name": "DARL-B", "activation": "darl", "init": "he", "act_kwargs": D},
                        {"name": "SM", "control": "slope_matched", "source": "DARL-B"},
                        {"name": "FZ", "control": "frozen", "source": "DARL-B"}]}
        assert runner._resolve_arm(exp, exp["arms"][1], S, 3) is None  # source missing
        src = core.train_run({"setting": S, "arm": exp["arms"][0], "seed": 3, "train": FAST})
        out = runner.result_path(exp, "T", "DARL-B", 3)
        out.parent.mkdir(parents=True)
        out.write_text(json.dumps(src))
        sm = runner._resolve_arm(exp, exp["arms"][1], S, 3)
        fz = runner._resolve_arm(exp, exp["arms"][2], S, 3)
        assert sm["act_kwargs"]["negative_slopes"] == src["darl"]["alpha_time_mean_layers"]
        assert fz["act_kwargs"]["frozen_alpha_layers"] == src["darl"]["alpha_final"]
        m, _ = core.build_model({"setting": S, "arm": fz, "seed": 3, "train": FAST})
        for act, a in zip(m.acts, src["darl"]["alpha_final"]):
            assert act.control == "frozen" and torch.allclose(act.alpha, torch.tensor(a, dtype=torch.float32))
        m, _ = core.build_model({"setting": S, "arm": sm, "seed": 3, "train": FAST})
        for act, a in zip(m.acts, src["darl"]["alpha_time_mean_layers"]):
            assert isinstance(act, nn.LeakyReLU) and act.negative_slope == a


def test_redo_resets_dead_unit_and_adam_state():
    m, _ = core.build_model(spec({"activation": "relu"}))
    opt = torch.optim.Adam(m.parameters())
    x = core.make_splits("abs")["train"][0]
    m(x).sum().backward()
    opt.step()
    with torch.no_grad():
        m.linears[2].weight[1] = 0.0
        m.linears[2].bias[1] = -5.0  # unit 1 of hidden layer 2 is dead
    n = core.redo_(m, opt, x, 0.025, torch.Generator().manual_seed(0))
    assert n >= 1
    assert m.linears[2].bias[1] == 0 and m.linears[2].weight[1].abs().sum() > 0
    # Outgoing weights are zeroed, except in rows of downstream units that were
    # themselves reset in the same pass (fresh incoming weights take precedence).
    w3, st3 = m.linears[3].weight[:, 1], opt.state[m.linears[3].weight]["exp_avg"]
    for r in range(w3.numel()):
        assert w3[r] == 0 or torch.all(st3[r] == 0)
    assert torch.all(opt.state[m.linears[2].weight]["exp_avg"][1] == 0)


def test_revival_rate():
    hist = [[[1, 0]], [[0, 0]], [[1, 1]], [[1, 0]]]
    rate, rev, dead = core._revival(hist)
    # dead at t: 1, 0, 2 -> revived next: 1, 0, 1
    assert (rev, dead) == (2, 3) and rate == pytest.approx(2 / 3)


def test_metrics_on_known_network():
    acts = [nn.ReLU(), nn.ReLU()]
    m = core.MLP(1, 1, 3, 2, acts)
    with torch.no_grad():
        for lin in m.linears:
            lin.weight.fill_(1.0)
            lin.bias.zero_()
        m.linears[0].bias.copy_(torch.tensor([0.0, -100.0]))  # unit 1 of layer 1 dead
    rec = core.measure(m, core.make_splits("abs"), core.DEFAULT_TRAIN, 0, full=True)
    assert rec["dead"][0] == [0, 1]
    assert rec["dead_frac"] == pytest.approx(0.25) and rec["collapsed"] == 0


class TestStats:
    def test_holm(self):
        assert stats.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])

    def test_exact_wilcoxon_minimum_p(self):
        # n = 10, all differences one sign, distinct magnitudes -> p = 2 / 2^10 (Sec. 3.7)
        t = stats.paired_test(np.zeros(10), np.arange(1, 11), binary=False)
        assert t["method"] == "exact Wilcoxon" and t["p"] == pytest.approx(2 / 2 ** 10)
        assert t["effect"] == 1.0

    def test_mcnemar(self):
        t = stats.paired_test([0] * 10, [1] * 10, binary=True)
        assert t["p"] == pytest.approx(2 / 2 ** 10)

    def test_gate_ci(self):
        lo, hi = stats.clopper_pearson(47, 50)
        assert lo < 0.936 < hi
