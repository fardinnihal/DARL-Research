"""MNIST / CIFAR-10 as uint8 tensors, decoded once from the Hugging Face parquet
files in data/hf/ and cached as data/<name>.pt.

    x: (N, H, W) or (N, H, W, C) uint8,  y: (N,) int64
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data"


def _decode(parquet: Path) -> Tuple[torch.Tensor, torch.Tensor]:
    import pyarrow.parquet as pq
    from PIL import Image

    t = pq.read_table(parquet).to_pydict()
    img_key = next(k for k in t if k in ("image", "img"))
    lab_key = next(k for k in t if k in ("label", "labels"))
    xs = [np.array(Image.open(io.BytesIO(d["bytes"]))) for d in t[img_key]]
    return torch.from_numpy(np.stack(xs)), torch.tensor(t[lab_key], dtype=torch.long)


def load(name: str) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
    """name in {"mnist", "cifar10"} -> {"train": (x, y), "test": (x, y)}."""
    prefix = {"mnist": "mnist", "cifar10": "c10"}[name]
    cache = DATA / f"{name}.pt"
    if cache.exists():
        return torch.load(cache)
    out = {s: _decode(DATA / "hf" / f"{prefix}_{s}.parquet") for s in ("train", "test")}
    torch.save(out, cache)
    return out
