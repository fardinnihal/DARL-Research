"""Tests for the proposal version of DARL (Sec. 3.1-3.5): signals B/S/F,
p = 2 default, frozen and shuffled controls, and Proposition 2.

Expected values are computed by hand or by a literal copy of the reference
implementation printed in proposal Sec. 3.3, never by the code under test.
"""

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from darl_study.activations import DARL, darl_tracking, deadness_signal


def step(m, z):
    m.train()
    with darl_tracking(m):
        return m(z)


class ProposalDARL(nn.Module):
    """Literal copy of the proposal Sec. 3.3 code (B/S signals, no controls)."""

    def __init__(self, num_units, a_min=0.01, a_max=0.3, p=2.0, rho=0.99, signal="B", tau=0.025):
        super().__init__()
        self.a_min, self.a_max, self.p, self.rho = a_min, a_max, p, rho
        self.signal, self.tau = signal, tau
        self.register_buffer("D", torch.zeros(num_units))

    def forward(self, z):
        if self.training:
            with torch.no_grad():
                dims = [d for d in range(z.dim()) if d != 1]
                if self.signal == "B":
                    r = (z.amax(dim=dims) <= 0).float()
                else:
                    s = F.relu(z).mean(dim=dims)
                    r = (s / (s.mean() + 1e-8) <= self.tau).float()
                self.D.mul_(self.rho).add_((1 - self.rho) * r)
        alpha = self.a_min + (self.a_max - self.a_min) * self.D.pow(self.p)
        alpha = alpha.view([1, -1] + [1] * (z.dim() - 2))
        return torch.where(z >= 0, z, alpha * z)


# ------------------------------------------------------------- signals
class TestSignals:
    def test_defaults_follow_proposal(self):
        m = DARL(4)
        assert (m.signal, m.p, m.rho, m.alpha_min, m.alpha_max, m.tau) == ("B", 2.0, 0.99, 0.01, 0.3, 0.025)

    def test_batch_dead_by_hand(self):
        z = torch.tensor([[-1.0, 1.0, 0.0], [-2.0, -1.0, -3.0]])
        # unit0 max -1 -> dead; unit1 max 1 -> alive; unit2 max 0 -> dead (z <= 0)
        assert torch.equal(deadness_signal(z, "B"), torch.tensor([1.0, 0.0, 1.0]))

    def test_batch_dead_counts_negative_zero(self):
        z = torch.tensor([[-0.0], [-0.0]])
        assert deadness_signal(z, "B").item() == 1.0

    def test_soft_dormancy_by_hand(self):
        # s = [0.0005, 5, 5]; mean 3.3335; scores [1.5e-4, 1.5, 1.5]; tau .025
        z = torch.tensor([[0.001, 5.0, 5.0], [-1.0, 5.0, 5.0]])
        assert torch.equal(deadness_signal(z, "S", tau=0.025), torch.tensor([1.0, 0.0, 0.0]))
        # B does NOT flag the barely-active unit: that is the S/B difference.
        assert torch.equal(deadness_signal(z, "B"), torch.tensor([0.0, 0.0, 0.0]))

    def test_sparse_healthy_unit_not_flagged_by_B_but_by_F(self):
        # Fires on 1 of 20 inputs: F says 0.95, B says 0 (proposal Sec. 3.1 motivation).
        z = -torch.ones(20, 1)
        z[3, 0] = 2.0
        assert deadness_signal(z, "B").item() == 0.0
        assert deadness_signal(z, "F").item() == pytest.approx(0.95)

    def test_soft_with_tau_zero_equals_batch_dead(self):
        g = torch.Generator().manual_seed(0)
        for _ in range(50):
            z = torch.randn(8, 6, generator=g) - 1.5
            assert torch.equal(deadness_signal(z, "S", tau=0.0), deadness_signal(z, "B"))

    def test_conv_pools_batch_and_space(self):
        z = -torch.ones(2, 2, 3, 3)
        z[1, 1, 2, 0] = 0.5  # channel 1 alive at one position
        assert torch.equal(deadness_signal(z, "B"), torch.tensor([1.0, 0.0]))

    def test_unknown_signal_rejected(self):
        with pytest.raises(ValueError):
            DARL(3, signal="X")


# ------------------------------------------------ reference equivalence
@pytest.mark.parametrize("signal", ["B", "S"])
@pytest.mark.parametrize("shape", [(16, 5), (4, 5, 3, 3)])
def test_matches_proposal_reference_code(signal, shape):
    g = torch.Generator().manual_seed(1)
    ours = DARL(5, signal=signal, rho=0.9)
    ref = ProposalDARL(5, signal=signal, rho=0.9)
    for t in range(200):
        shift = 2.0 if t % 3 else -0.5
        z = torch.randn(*shape, generator=g) - shift
        z_ref = z.clone().requires_grad_(True)
        z_ours = z.clone().requires_grad_(True)
        ref.train()
        out_ref = ref(z_ref)
        out = step(ours, z_ours)
        assert torch.allclose(ours.D, ref.D, atol=1e-6)
        assert torch.allclose(out, out_ref, atol=1e-6)
        gz = torch.randn_like(out)
        (out * gz).sum().backward()
        (out_ref * gz).sum().backward()
        assert torch.allclose(z_ours.grad, z_ref.grad, atol=1e-6)


def test_p2_slope_by_hand():
    m = DARL(1, rho=0.0)
    m.reset_state(0.5)
    assert m.alpha.item() == pytest.approx(0.01 + 0.29 * 0.25)


# ------------------------------------------------------- Proposition 2
@pytest.mark.parametrize("p,rho", [(1.0, 0.9), (2.0, 0.99), (2.0, 0.9)])
def test_proposition2_slope_speed_bound(p, rho):
    g = torch.Generator().manual_seed(2)
    m = DARL(6, p=p, rho=rho)
    bound = p * (m.alpha_max - m.alpha_min) * (1 - rho)
    prev = m.alpha.clone()
    worst = 0.0
    for t in range(500):
        z = torch.randn(8, 6, generator=g) - (3.0 if (t // 40) % 2 else -3.0)
        step(m, z)
        worst = max(worst, float((m.alpha - prev).abs().max()))
        prev = m.alpha.clone()
    assert worst <= bound + 1e-6


# ---------------------------------------------------------- controls
class TestFrozen:
    def test_uses_fixed_slopes_and_never_updates(self):
        fa = torch.tensor([0.05, 0.2, 0.3])
        m = DARL(3, control="frozen", frozen_alpha=fa)
        z = -torch.ones(4, 3)
        out = step(m, z)
        assert torch.equal(out, -fa.expand(4, 3))
        assert torch.equal(m.D, torch.zeros(3)) and int(m.num_updates) == 0
        assert torch.equal(m.eval()(z), out)

    def test_needs_alpha_and_validates(self):
        with pytest.raises(ValueError):
            DARL(3, control="frozen")
        with pytest.raises(ValueError):
            DARL(3, frozen_alpha=torch.ones(3))
        with pytest.raises(ValueError):
            DARL(3, control="frozen", frozen_alpha=torch.tensor([0.1, 0.0, 0.2]))
        with pytest.raises(ValueError):
            DARL(3, control="frozen", frozen_alpha=torch.tensor([0.1, 0.2]))

    def test_state_dict_round_trip(self):
        fa = torch.tensor([0.05, 0.2, 0.3])
        a = DARL(3, control="frozen", frozen_alpha=fa)
        b = DARL(3, control="frozen", frozen_alpha=torch.full((3,), 0.1))
        b.load_state_dict(a.state_dict())
        assert torch.equal(b.alpha, fa)


class TestShuffle:
    def _seq(self, n=60, units=6, seed=3):
        g = torch.Generator().manual_seed(seed)
        return [torch.randn(10, units, generator=g) - (1.5 if t % 4 else -1.0) for t in range(n)]

    def test_state_matches_unshuffled_and_slopes_are_permutation(self):
        plain, shuf = DARL(6, rho=0.9), DARL(6, rho=0.9, control="shuffle", shuffle_seed=7)
        perms = set()
        for z in self._seq():
            step(plain, z)
            out = step(shuf, z)
            assert torch.equal(plain.D, shuf.D)  # D from each unit's own signal
            applied = shuf.applied_alpha(training_step=True)
            assert torch.equal(applied.sort().values, shuf.alpha.sort().values)
            neg = z < 0
            exp = torch.where(neg, applied.view(1, -1) * z, z)
            assert torch.equal(out, exp)
            perms.add(tuple(shuf.train_perm.tolist()))
        assert len(perms) > 10  # a fresh permutation each step

    def test_eval_uses_one_fixed_permutation(self):
        m = DARL(6, control="shuffle", shuffle_seed=7)
        for z in self._seq(20):
            step(m, z)
        z = -torch.ones(3, 6)
        o1, o2 = m.eval()(z), m(z)
        assert torch.equal(o1, o2)
        assert torch.equal(o1[0], -m.alpha[m.eval_perm])
        m.train()
        assert torch.equal(m(z), o1)  # untracked train-mode forward uses the eval permutation

    def test_deterministic_and_resumable(self):
        seq = self._seq(40)
        a = DARL(6, control="shuffle", shuffle_seed=11)
        outs = [step(a, z) for z in seq]
        b = DARL(6, control="shuffle", shuffle_seed=11)
        for z in seq[:15]:
            step(b, z)
        c = DARL(6, control="shuffle", shuffle_seed=11)
        for z in self._seq(7, seed=99):  # desynchronise c's stream before loading
            step(c, z)
        c.load_state_dict(b.state_dict())  # restores D, perms and the RNG stream
        for z, o in zip(seq[15:], outs[15:]):
            assert torch.equal(step(c, z), o)

    def test_different_seeds_differ(self):
        a, b = DARL(6, control="shuffle", shuffle_seed=1), DARL(6, control="shuffle", shuffle_seed=2)
        for z in self._seq(10):
            step(a, z)
            step(b, z)
        assert not torch.equal(a.train_perm, b.train_perm) or not torch.equal(a.eval_perm, b.eval_perm)
