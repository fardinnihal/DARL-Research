"""Mechanism controls: inverse, noise, random, random_fixed, shuffle_every."""
import pytest
import torch

from darl_study.activations import DARL, darl_tracking
from darl_study.activations.darl import darl_slope


def step(m, z):
    m.train()
    with darl_tracking(m):
        return m(z)


def dead_input(n=4):
    z = torch.randn(32, n).abs()
    z[:, 0] = -z[:, 0]  # unit 0 dead on the whole batch
    return z


def test_inverse_gives_leak_to_healthy_units():
    m = DARL(4, rho=0.5, control="inverse")
    z = dead_input()
    for _ in range(20):
        step(m, z)
    a = m.applied_alpha()
    assert a[0] == pytest.approx(0.01, abs=1e-3) and torch.all(a[1:] > 0.29)
    assert torch.allclose(a, darl_slope(1 - m.D, 0.01, 0.3, 2.0))


def test_noise_jitters_only_in_training_and_stays_in_range():
    m = DARL(64, rho=0.9, control="noise", noise_std=0.05, shuffle_seed=1)
    ref = DARL(64, rho=0.9)
    z = torch.randn(16, 64)
    out, out_ref = step(m, z), step(ref, z)
    assert torch.equal(m.D, ref.D)  # same state dynamics
    assert not torch.equal(out, out_ref)
    m.eval(); ref.eval()
    assert torch.equal(m(z), ref(z))  # no noise at eval
    a = m._effective_alpha(True)
    assert torch.all(a >= 0.01) and torch.all(a <= 0.3)


def test_noise_requires_std():
    with pytest.raises(ValueError):
        DARL(4, control="noise")
    with pytest.raises(ValueError):
        DARL(4, noise_std=0.1)


def test_random_ignores_state_and_is_seeded():
    a, b = DARL(8, control="random", shuffle_seed=3), DARL(8, control="random", shuffle_seed=3)
    z = torch.randn(16, 8)
    assert torch.equal(step(a, z), step(b, z))
    assert torch.all(a.D == 0) and int(a.num_updates) == 0
    a.eval()
    assert torch.allclose(a.applied_alpha(), torch.full((8,), 0.155))


def test_random_fixed_is_constant_heterogeneous():
    m = DARL(16, control="random_fixed", shuffle_seed=5)
    a0 = m.applied_alpha().clone()
    for _ in range(5):
        step(m, torch.randn(8, 16) - 3)
    assert torch.equal(m.applied_alpha(), a0) and a0.max() > a0.min()
    assert torch.all(m.D == 0)


@pytest.mark.parametrize("k", [1, 3, 10])
def test_shuffle_every_k(k):
    m = DARL(16, rho=0.9, control="shuffle", shuffle_seed=0, shuffle_every=k)
    perms = []
    for _ in range(3 * k):
        step(m, torch.randn(8, 16))
        perms.append(m.train_perm.clone())
    changes = sum(not torch.equal(perms[i], perms[i - 1]) for i in range(1, len(perms)))
    assert changes == (len(perms) - 1 if k == 1 else 2)


def test_shuffle_every_1_matches_default():
    a = DARL(8, rho=0.9, control="shuffle", shuffle_seed=2)
    b = DARL(8, rho=0.9, control="shuffle", shuffle_seed=2, shuffle_every=1)
    z = torch.randn(16, 8)
    for _ in range(5):
        assert torch.equal(step(a, z), step(b, z))
    assert a._hparams() == b._hparams()


def test_new_controls_checkpoint_roundtrip():
    m = DARL(8, rho=0.9, control="noise", noise_std=0.1, shuffle_seed=4)
    for _ in range(3):
        step(m, torch.randn(4, 8))
    m2 = DARL(8, rho=0.9, control="noise", noise_std=0.1, shuffle_seed=4)
    m2.load_state_dict(m.state_dict())
    z = torch.randn(4, 8)
    assert torch.equal(step(m, z), step(m2, z))
