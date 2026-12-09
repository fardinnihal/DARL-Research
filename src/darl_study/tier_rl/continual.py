"""WP3: continual RL on MinAtar (game switching; cf. Abbas et al. 2023, "Loss of plasticity in
continual deep reinforcement learning"). Pre-registered in proposal/PREREG_WP3.md.

One DQN (same network as darl_study.tier_rl.dqn, input padded to 10 channels, 6 actions) plays
the five MinAtar games in a fixed order, then the same order again (2 cycles). The network,
optimiser and target net are never reset; at every game switch the replay buffer is emptied and
epsilon restarts (1 -> 0.1 over ``eps_steps``), so each segment must be learned by the network
itself. Score of a segment: mean return of episodes finished in its last 20% of steps.
Plasticity measure per game: return in cycle 2 divided by return in cycle 1.
"""

from __future__ import annotations

import copy
import math
import time
from typing import Any, Dict

import numpy as np
import torch
import torch.nn.functional as F

from darl_study import arms
from darl_study.activations import DARL, darl_tracking
from darl_study.tier_rl.dqn import QNet, _health, redo_dqn_

GAMES = ("breakout", "space_invaders", "asterix", "freeway", "seaquest")
C = 10  # max channels over the five games
TASKS = {"continual": dict(seg_steps=60_000, cycles=2, replay_ratio=4, buffer=50_000, batch=32, lr=1e-4,
                           gamma=0.99, target_every=1000, eps_end=0.1, eps_steps=20_000, start=2000,
                           redo_every=1000, redo_tau=0.025)}


def _state(env):
    s = env.state().transpose(2, 0, 1)
    out = np.zeros((C, 10, 10), np.bool_)
    out[: s.shape[0]] = s
    return out


def train_run(spec: Dict[str, Any]) -> Dict[str, Any]:
    from minatar import Environment

    torch.set_num_threads(1)
    arm, seed = spec["arm"], spec["seed"]
    cfg = {**TASKS[spec["task"]], **spec.get("override", {})}
    t0 = time.perf_counter()
    ss = np.random.SeedSequence(seed).spawn(4)
    s_env, s_init, s_act, s_rest = (int(k.generate_state(1)[0]) for k in ss)
    rng = np.random.RandomState(s_rest % 2**32)
    torch.manual_seed(s_init)
    a_seeds = np.random.SeedSequence(s_act).generate_state(2)
    net = QNet(C, 6, arms.make(arm, 16, int(a_seeds[0])), arms.make(arm, 128, int(a_seeds[1])))
    tgt = copy.deepcopy(net)
    for m in tgt.modules():
        if isinstance(m, DARL):
            m.update_enabled = False
    opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"])
    use_redo = arms.uses_redo(arm)
    gen = torch.Generator().manual_seed(s_rest)
    N = cfg["buffer"]
    S = np.zeros((N, C, 10, 10), np.bool_)
    S2 = np.zeros_like(S)
    A = np.zeros(N, np.int64)
    R = np.zeros(N, np.float32)
    T = np.zeros(N, np.bool_)
    updates, n_redo, segments = 0, 0, []
    status = "completed"
    try:
        for cyc in range(cfg["cycles"]):
            for gi, game in enumerate(GAMES):
                env = Environment(game)
                env.seed(int(s_env + 1000 * cyc + gi) % 2**31)
                env.reset()
                s = _state(env)
                ptr = size = 0
                ep_ret, ep_returns = 0.0, []
                L = cfg["seg_steps"]
                for step in range(L):
                    eps = max(cfg["eps_end"], 1 - (1 - cfg["eps_end"]) * step / cfg["eps_steps"])
                    if step < cfg["start"] or rng.rand() < eps:
                        a = rng.randint(6)
                    else:
                        with torch.no_grad():
                            net.eval()
                            a = int(net(torch.from_numpy(s).float()[None]).argmax())
                            net.train()
                    r, term = env.act(a)
                    s2 = _state(env)
                    S[ptr], S2[ptr], A[ptr], R[ptr], T[ptr] = s, s2, a, r, term
                    ptr, size = (ptr + 1) % N, min(size + 1, N)
                    ep_ret += r
                    s = s2
                    if term:
                        ep_returns.append((step, ep_ret))
                        ep_ret = 0.0
                        env.reset()
                        s = _state(env)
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
                last = [r_ for t_, r_ in ep_returns if t_ >= 0.8 * L]
                dead, dorm = _health(net, torch.from_numpy(S[rng.randint(size, size=1024)]).float())
                segments.append({"cycle": cyc, "game": game, "return": float(np.mean(last)) if last else float("nan"),
                                 "n_episodes": len(ep_returns), "dead_frac": dead, "dormant_frac": dorm})
    except FloatingPointError:
        status = "nonfinite"
    res = {"spec": spec, "status": status, "wall_seconds": time.perf_counter() - t0, "segments": segments,
           "updates": updates, "redo_resets": n_redo if use_redo else None}
    if status == "completed":
        c1 = {s_["game"]: s_["return"] for s_ in segments if s_["cycle"] == 0}
        c2 = {s_["game"]: s_["return"] for s_ in segments if s_["cycle"] == cfg["cycles"] - 1}
        ratio = {g: (c2[g] / c1[g]) if c1[g] > 0 else float("nan") for g in GAMES}
        res["summary"] = {"ratio_mean": float(np.nanmean(list(ratio.values()))),
                          "final_dead_frac": segments[-1]["dead_frac"], "final_dormant_frac": segments[-1]["dormant_frac"],
                          **{f"c1_{g}": c1[g] for g in GAMES}, **{f"c2_{g}": c2[g] for g in GAMES}}
    return res
