"""Proposition 3: zero-mean slope noise adds (sigma^2/2) * sum_j G_jj * sum_x (z_j(x) 1[z_j(x)<0])^2
to the expected loss, to second order (exact for a linear read-out and squared loss)."""
import torch


def test_noise_penalty_matches_second_order_formula():
    torch.manual_seed(0)
    B, W = 64, 6
    z = torch.randn(B, W, dtype=torch.float64)          # pre-activations of the last hidden layer
    alpha = torch.rand(W, dtype=torch.float64) * 0.3
    v = torch.randn(W, dtype=torch.float64)              # linear read-out
    y = torch.randn(B, dtype=torch.float64)
    sigma = 0.05

    def loss(a):  # a: (..., W) slopes, one draw per unit shared across the batch (as in DARL "noise")
        h = torch.where(z >= 0, z, a.unsqueeze(-2) * z)
        return ((h @ v - y) ** 2).mean(-1)

    base = loss(alpha)
    eps = torch.randn(400_000, W, dtype=torch.float64)
    mc = loss(alpha + sigma * eps).mean()
    neg = torch.where(z < 0, z, torch.zeros_like(z))
    penalty = sigma ** 2 * (v ** 2 * (neg ** 2).mean(0)).sum()  # (sigma^2/2) * G_jj, G_jj = 2 v_j^2 mean_x(.)
    assert abs(float(mc - base - penalty)) < 0.02 * float(penalty)


def test_penalty_gradient_pushes_negative_preactivations_up():
    z = torch.tensor([-1.0, -0.2, 0.5], requires_grad=True)
    pen = (torch.where(z < 0, z, torch.zeros_like(z)) ** 2).sum()
    pen.backward()
    assert torch.all(z.grad[:2] < 0) and z.grad[2] == 0  # descent increases negative z toward the kink
