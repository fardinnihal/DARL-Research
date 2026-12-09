"""Build data/imagenet32/ci.npy for Continual ImageNet: (1000, 700, 3, 32, 32) uint8.

    python scripts/build_imagenet32.py
Source: ImageNet-1k downsampled to 32x32 (Hugging Face benjamin-paine/imagenet-1k-32x32, training
split, parquet). For each class, the first 700 images in file order are kept (as Dohare et al. 2024:
700 images per class, 600 train / 100 test).
"""
import io
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

D = Path(__file__).resolve().parents[1] / "data" / "imagenet32"
K = 700
out = np.zeros((1000, K, 3, 32, 32), np.uint8)
cnt = np.zeros(1000, int)
for f in sorted(D.glob("train-*.parquet")):
    pf = pq.ParquetFile(f)
    for g in range(pf.num_row_groups):
        lab = pf.read_row_group(g, columns=["label"]).column("label").to_numpy()
        if all(cnt[l] >= K for l in set(lab.tolist())):
            continue
        imgs = pf.read_row_group(g, columns=["image"]).column("image").to_pylist()
        for l, im in zip(lab, imgs):
            if cnt[l] < K:
                a = np.asarray(Image.open(io.BytesIO(im["bytes"])).convert("RGB"))
                assert a.shape == (32, 32, 3), a.shape
                out[l, cnt[l]] = a.transpose(2, 0, 1)
                cnt[l] += 1
    print(f.name, "classes complete:", int((cnt >= K).sum()), flush=True)
assert (cnt >= K).all(), f"only {(cnt >= K).sum()} classes have {K} images"
np.save(D / "ci.npy", out)
print("wrote", D / "ci.npy", out.shape)
