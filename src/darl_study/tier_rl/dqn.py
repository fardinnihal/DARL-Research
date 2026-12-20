"""Tier RL: DQN on MinAtar (Young & Tian 2019, github.com/kenjyoung/MinAtar) at a high replay
ratio, the regime in which dormant units and loss of plasticity appear (Sokar et al. 2023).

Network (MinAtar DQN): conv 3x3 16 channels -> rectifier -> FC 128 -> rectifier -> Q-values.
Training: Adam lr 1e-4, batch 32, replay 100k, gamma 0.99, target update every 1,000 updates,
epsilon 1 -> 0.1 over the first 100k steps, learning starts at 5k steps, ``replay_ratio``
gradient updates per environment step. Score: mean return of episodes finished in the last
10% of steps. ReDo (tau 0.025, every 1,000 updates) resets dormant conv channels and FC units.
"""

from __future__ import annotations

import copy
import math
import time
from typing import Any, Dict

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from darl_study import arms
from darl_study.activations import DARL, darl_tracking

TASKS = {g: dict(game=g, steps=250_000, replay_ratio=4, buffer=100_000, batch=32, lr=1e-4, gamma=0.99,
                 target_every=1000, eps_end=0.1, eps_steps=100_000, start=5000, redo_every=1000, redo_tau=0.025)
         for g in ("breakout", "space_invaders", "asterix", "freeway", "seaquest")}


class QNet(nn.Module):
    def __init__(self, in_ch, n_actions, act1, act2):
        super().__init__()
        self.conv, self.act1 = nn.Conv2d(in_ch, 16, 3), act1
        self.fc, self.act2 = nn.Linear(16 * 8 * 8, 128), act2
        self.out = nn.Linear(128, n_actions)

    def forward(self, x, keep=False):
        z1 = self.conv(x)
        h1 = self.act1(z1)
        z2 = self.fc(h1.flatten(1))
        h2 = self.act2(z2)
        q = self.out(h2)
        return (q, (z1, h1, z2, h2)) if keep else q


def _clear(opt, prm, idx):
    st = opt.state.get(prm)
    if st:
        st["exp_avg"][idx] = 0.0
        st["exp_avg_sq"][idx] = 0.0


@torch.no_grad()
def redo_dqn_(net: QNet, opt, x, tau, gen) -> int:
    _, (z1, h1, z2, h2) = net(x, keep=True)
    n = 0
    s1 = h1.abs().mean((0, 2, 3))
    m1 = (s1 / (s1.mean() + 1e-8)) <= tau
    if m1.any():
        k = int(m1.sum())
        fan = net.conv.in_channels * 9
        net.conv.weight[m1] = torch.randn(k, *net.conv.weight.shape[1:], generator=gen) * math.sqrt(2.0 / fan)
        net.conv.bias[m1] = 0.0
        w = net.fc.weight.view(128, 16, 64)
        w[:, m1, :] = 0.0
        _clear(opt, net.conv.weight, (m1,))
        _clear(opt, net.conv.bias, (m1,))
        st = opt.state.get(net.fc.weight)
        if st:
            st["exp_avg"].view(128, 16, 64)[:, m1, :] = 0.0
            st["exp_avg_sq"].view(128, 16, 64)[:, m1, :] = 0.0
        n += k
    s2 = h2.abs().mean(0)
    m2 = (s2 / (s2.mean() + 1e-8)) <= tau
    if m2.any():
        k = int(m2.sum())
        net.fc.weight[m2] = torch.randn(k, 1024, generator=gen) * math.sqrt(2.0 / 1024)
        net.fc.bias[m2] = 0.0
        net.out.weight[:, m2] = 0.0
        _clear(opt, net.fc.weight, (m2,))
        _clear(opt, net.fc.bias, (m2,))
        _clear(opt, net.out.weight, (slice(None), m2))
        n += k
    return n


@torch.no_grad()
def _health(net, x):
    _, (z1, h1, z2, h2) = net(x, keep=True)
    d1 = (z1.amax((0, 2, 3)) <= 0)
    d2 = (z2.amax(0) <= 0)
    s1, s2 = h1.abs().mean((0, 2, 3)), h2.abs().mean(0)
    dorm = torch.cat([(s1 / (s1.mean() + 1e-8)) <= 0.025, (s2 / (s2.mean() + 1e-8)) <= 0.025])
    return float(torch.cat([d1, d2]).float().mean()), float(dorm.float().mean())


def train_run(spec: Dict[str, Any]) -> Dict[str, Any]:
    from minatar import Environment
    torch.set_num_threads(1)
    task, arm, seed = spec["task"], spec["arm"], spec["seed"]
    cfg = {**TASKS[task], **spec.get("override", {})}
    t0 = time.perf_counter()
    ss = np.random.SeedSequence(seed).spawn(4)
    s_env, s_init, s_act, s_rest = (int(k.generate_state(1)[0]) for k in ss)
    env = Environment(cfg["game"])
    env.seed(s_env % 2**31)
    rng = np.random.RandomState(s_rest % 2**32)
    torch.manual_seed(s_init)
    shp = env.state_shape()
    a_seeds = np.random.SeedSequence(s_act).generate_state(2)
    net = QNet(shp[2], env.num_actions(), arms.make(arm, 16, int(a_seeds[0])), arms.make(arm, 128, int(a_seeds[1])))
    tgt = copy.deepcopy(net)  # target net (DARL slopes are copied with the state dict, never updated)
    for m in tgt.modules():
        if isinstance(m, DARL):
            m.update_enabled = False
    opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"])
    use_redo = arms.uses_redo(arm)
    l2 = cfg.get("l2init") if arm.endswith("-L2Init") else None  # step 2 variant V-b; step 5 any *-L2Init arm
    if arm.endswith("-L2Init") and l2 is None:
        raise ValueError(f"{arm}: l2init must be given (selected on held-out seeds)")
    theta0 = [p.detach().clone() for p in net.parameters()] if l2 else None
    gen = torch.Generator().manual_seed(s_rest)
    N = cfg["buffer"]
    S = np.zeros((N, shp[2], shp[0], shp[1]), np.bool_)
    S2 = np.zeros_like(S)
    A = np.zeros(N, np.int64)
    R = np.zeros(N, np.float32)
    T = np.zeros(N, np.bool_)
    ptr = size = 0
    env.reset()
    s = env.state().transpose(2, 0, 1)
    ep_ret, ep_returns, updates, n_redo = 0.0, [], 0, 0
    curve = []
    status = "completed"
    try:
        for step in range(cfg["steps"]):
            eps = max(cfg["eps_end"], 1 - (1 - cfg["eps_end"]) * step / cfg["eps_steps"])
            if step < cfg["start"] or rng.rand() < eps:
                a = rng.randint(env.num_actions())
            else:
                with torch.no_grad():
                    net.eval()
                    a = int(net(torch.from_numpy(s).float()[None]).argmax())
                    net.train()
            r, term = env.act(a)
            s2 = env.state().transpose(2, 0, 1)
            S[ptr], S2[ptr], A[ptr], R[ptr], T[ptr] = s, s2, a, r, term
            ptr, size = (ptr + 1) % N, min(size + 1, N)
            ep_ret += r
            s = s2
            if term:
                ep_returns.append((step, ep_ret))
                ep_ret = 0.0
                env.reset()
                s = env.state().transpose(2, 0, 1)
            if step >= cfg["start"]:
                for _ in range(cfg["replay_ratio"]):
                    idx = rng.randint(size, size=cfg["batch"])
                    xb = torch.from_numpy(S[idx]).float()
                    with torch.no_grad():
                        q2 = tgt(torch.from_numpy(S2[idx]).float()).max(1).values
                        y = torch.from_numpy(R[idx]) + cfg["gamma"] * (1 - torch.from_numpy(T[idx]).float()) * q2
                    with darl_tracking(net):
                        q = net(xb).gather(1, torch.from_numpy(A[idx])[:, None]).squeeze(1)
                    loss = F.smooth_l1_loss(q, y)
                    if l2:  # L2-Init (Kumar et al. 2023)
                        loss = loss + l2 * sum(((p - p0) ** 2).sum() for p, p0 in zip(net.parameters(), theta0))
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    updates += 1
                    if updates % cfg["target_every"] == 0:
                        tgt.load_state_dict(net.state_dict())
                    if use_redo and updates % cfg["redo_every"] == 0:
                        n_redo += redo_dqn_(net, opt, torch.from_numpy(S[rng.randint(size, size=256)]).float(),
                                            cfg["redo_tau"], gen)
                if not math.isfinite(float(loss.detach())):
                    raise FloatingPointError("non-finite loss")
            if (step + 1) % (cfg["steps"] // 25) == 0:
                dead, dorm = _health(net, torch.from_numpy(S[rng.randint(size, size=1024)]).float())
                recent = [r_ for t_, r_ in ep_returns if t_ > step - cfg["steps"] // 25]
                curve.append({"step": step + 1, "return": float(np.mean(recent)) if recent else None,
                              "dead_frac": dead, "dormant_frac": dorm})
    except FloatingPointError:
        status = "nonfinite"
    res = {"spec": spec, "status": status, "wall_seconds": time.perf_counter() - t0, "curve": curve,
           "redo_resets": n_redo if use_redo else None, "updates": updates}
    if status == "completed":
        last = [r_ for t_, r_ in ep_returns if t_ >= 0.9 * cfg["steps"]]
        res["summary"] = {"final_return": float(np.mean(last)) if last else float("nan"),
                          "mean_return": float(np.mean([r_ for _, r_ in ep_returns])),
                          "final_dead_frac": curve[-1]["dead_frac"], "final_dormant_frac": curve[-1]["dormant_frac"]}
    return res
