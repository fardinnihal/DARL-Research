"""Tier D: character-level GPT on Tiny Shakespeare (architecture and schedule follow
nanoGPT's ``shakespeare_char`` config, github.com/karpathy/nanoGPT; own implementation).

The rectifier sits in each block's MLP (4x expansion). Per arm we report validation
loss, dead MLP units, exact-zero sparsity of the MLP hidden layer, and, for DARL with
``anneal_frac`` > 0, the same after DARL-anneal (proposal H4: sparsity kept).

Tasks:
  shakespeare   6 layers, 6 heads, 384-d, block 256, batch 64, dropout 0.2, AdamW lr 1e-3
                (cosine to 1e-4, 100 warm-up), 5000 iterations.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from darl_study import arms
from darl_study.activations import DARL, darl_tracking

REPO = Path(__file__).resolve().parents[3]
TASKS = {
    "shakespeare": dict(n_layer=6, n_head=6, n_embd=384, block=256, batch=64, dropout=0.2, lr=1e-3,
                        min_lr=1e-4, warmup=100, iters=5000, wd=0.1, eval_iters=100, anneal_frac=0.0),
    # laptop-sized variant used in the paper (fixed before any Tier D result): 4 layers, 256-d, block 128
    "shakespeare_small": dict(n_layer=4, n_head=4, n_embd=256, block=128, batch=64, dropout=0.2, lr=1e-3,
                              min_lr=1e-4, warmup=100, iters=5000, wd=0.1, eval_iters=100, anneal_frac=0.0),
}


def device() -> torch.device:
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


class Act2D(nn.Module):
    """Applies a (B, C) activation to (B, T, C) by flattening tokens into the batch."""

    def __init__(self, act: nn.Module):
        super().__init__()
        self.act = act

    def forward(self, x):
        b, t, c = x.shape
        return self.act(x.reshape(b * t, c)).reshape(b, t, c)


class Block(nn.Module):
    def __init__(self, cfg, act):
        super().__init__()
        d = cfg["n_embd"]
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.fc, self.fc_out = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)
        self.act = Act2D(act)
        self.n_head, self.p = cfg["n_head"], cfg["dropout"]
        self.drop = nn.Dropout(cfg["dropout"])
        self.stats = None  # dict of running per-unit stats while evaluating

    def forward(self, x):
        b, t, c = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(c, dim=2)
        q, k, v = (z.view(b, t, self.n_head, c // self.n_head).transpose(1, 2) for z in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=self.p if self.training else 0.0)
        x = x + self.drop(self.proj(y.transpose(1, 2).reshape(b, t, c)))
        z = self.fc(self.ln2(x))
        h = self.act(z)
        if self.stats is not None:
            zf, hf = z.detach().flatten(0, 1), h.detach().flatten(0, 1)
            self.stats["dead"] &= (zf <= 0).all(0)
            self.stats["zeros"] += (hf == 0).float().sum(0)
            self.stats["n"] += zf.shape[0]
        return x + self.drop(self.fc_out(h))


class GPT(nn.Module):
    def __init__(self, cfg, vocab, acts):
        super().__init__()
        self.tok, self.pos = nn.Embedding(vocab, cfg["n_embd"]), nn.Embedding(cfg["block"], cfg["n_embd"])
        self.drop = nn.Dropout(cfg["dropout"])
        self.blocks = nn.ModuleList(Block(cfg, a) for a in acts)
        self.ln_f, self.head = nn.LayerNorm(cfg["n_embd"]), nn.Linear(cfg["n_embd"], vocab, bias=False)
        self.tok.weight = self.head.weight  # weight tying, as in nanoGPT
        self.apply(self._init)
        for n, p in self.named_parameters():
            if n.endswith("proj.weight") or n.endswith("fc_out.weight"):
                nn.init.normal_(p, 0.0, 0.02 / math.sqrt(2 * cfg["n_layer"]))

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0.0, 0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, 0.0, 0.02)

    def forward(self, idx):
        t = idx.shape[1]
        x = self.drop(self.tok(idx) + self.pos(torch.arange(t, device=idx.device)))
        for b in self.blocks:
            x = b(x)
        return self.head(self.ln_f(x))


def _data():
    text = (REPO / "data/shakespeare/input.txt").read_text()
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    ids = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    n = int(0.9 * len(ids))
    return ids[:n], ids[n:], len(chars)


def _batch(ids, cfg, gen, dev):
    ix = torch.randint(len(ids) - cfg["block"] - 1, (cfg["batch"],), generator=gen)
    x = torch.stack([ids[i:i + cfg["block"]] for i in ix])
    y = torch.stack([ids[i + 1:i + 1 + cfg["block"]] for i in ix])
    return x.to(dev), y.to(dev)


@torch.no_grad()
def _evaluate(model, ids, cfg, dev, seed, n_batches):
    """Validation loss; dead MLP units (z <= 0 on every probed token) and exact-zero sparsity."""
    model.eval()
    gen = torch.Generator().manual_seed(10_000 + seed)
    w = 4 * cfg["n_embd"]
    for blk in model.blocks:
        blk.stats = {"dead": torch.ones(w, dtype=torch.bool, device=dev), "zeros": torch.zeros(w, device=dev), "n": 0}
    losses = []
    for _ in range(n_batches):
        x, y = _batch(ids, cfg, gen, dev)
        losses.append(float(F.cross_entropy(model(x).flatten(0, 1), y.flatten())))
    d = torch.cat([blk.stats["dead"].cpu() for blk in model.blocks])
    zr = torch.cat([(blk.stats["zeros"] / blk.stats["n"]).cpu() for blk in model.blocks])
    for blk in model.blocks:
        blk.stats = None
    model.train()
    return {"val_loss": float(np.mean(losses)), "dead_frac": float(d.float().mean()),
            "sparsity": float(zr.mean()), "live_sparsity": float(zr[~d].mean()) if (~d).any() else None}


def train_run(spec: Dict[str, Any]) -> Dict[str, Any]:
    task, arm, seed = spec["task"], spec["arm"], spec["seed"]
    cfg = {**TASKS[task], **spec.get("override", {})}
    t0 = time.perf_counter()
    dev = device()
    torch.manual_seed(seed)
    train_ids, val_ids, vocab = _data()
    width = 4 * cfg["n_embd"]
    act_seeds = np.random.SeedSequence(seed).generate_state(cfg["n_layer"])
    acts = [arms.make(arm, width, int(s)) for s in act_seeds]
    for a in acts:
        if isinstance(a, DARL):
            a.check_finite = False  # avoids a device sync per call
    model = GPT(cfg, vocab, acts).to(dev)
    darl = [m for m in model.modules() if isinstance(m, DARL)]
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": cfg["wd"]}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=cfg["lr"], betas=(0.9, 0.99))
    gen = torch.Generator().manual_seed(seed)
    iters = cfg["iters"]
    n_anneal = int(cfg["anneal_frac"] * iters)
    start_anneal = iters - n_anneal
    pre_anneal, status, curve = None, "completed", []
    try:
        for it in range(iters):
            if n_anneal and it >= start_anneal:
                if pre_anneal is None:
                    pre_anneal = _evaluate(model, val_ids, cfg, dev, seed, cfg["eval_iters"])
                for m in darl:
                    m.anneal_level = min(1.0, (it - start_anneal + 1) / max(1, n_anneal // 2))
            lr = (cfg["lr"] * (it + 1) / cfg["warmup"] if it < cfg["warmup"] else
                  cfg["min_lr"] + 0.5 * (cfg["lr"] - cfg["min_lr"]) *
                  (1 + math.cos(math.pi * (it - cfg["warmup"]) / max(1, iters - cfg["warmup"]))))
            for g in opt.param_groups:
                g["lr"] = lr
            x, y = _batch(train_ids, cfg, gen, dev)
            with darl_tracking(model):
                loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if (it + 1) % 500 == 0:
                lv = float(loss)
                if not math.isfinite(lv):
                    raise FloatingPointError("non-finite loss")
                curve.append({"iter": it + 1, "train_loss": lv})
    except FloatingPointError:
        status = "nonfinite"
    res = {"spec": spec, "status": status, "wall_seconds": None, "curve": curve}
    if status == "completed":
        res["summary"] = _evaluate(model, val_ids, cfg, dev, seed, cfg["eval_iters"])
        if pre_anneal:
            res["pre_anneal"] = pre_anneal
    if darl:
        res["alpha_mean_final"] = float(torch.cat([m.applied_alpha().cpu() for m in darl]).mean())
    res["wall_seconds"] = time.perf_counter() - t0
    return res
