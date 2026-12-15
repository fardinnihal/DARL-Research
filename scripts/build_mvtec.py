"""Build data/mvtec/mvtec64.npz from the MVTec AD images in data/mvtec/img (proposal/PREREG_STEP4.md).

    .venv/bin/python scripts/build_mvtec.py
Every image of a product is resized to 64x64 RGB (Lanczos; grayscale products are replicated to 3
channels). Keys: '<product>/good' (train + test good images) and '<product>/bad' (all defect images),
uint8 arrays of shape (n, 3, 64, 64). Defect types are kept in '<product>/bad_type'.
"""
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1] / "data" / "mvtec"


def load(f):
    return np.asarray(Image.open(f).convert("RGB").resize((64, 64), Image.LANCZOS)).transpose(2, 0, 1)


def main():
    out, n_expected = {}, len(open(ROOT / "files.txt").read().split())
    files = sorted((ROOT / "img").rglob("*.png"))
    assert len(files) == n_expected, f"{len(files)} of {n_expected} images present"
    for prod in sorted(p.name for p in (ROOT / "img").iterdir() if p.is_dir()):
        good = sorted((ROOT / "img" / prod).glob("*/good/*.png"))
        bad = sorted(f for f in (ROOT / "img" / prod / "test").glob("*/*.png") if f.parent.name != "good")
        out[f"{prod}/good"] = np.stack([load(f) for f in good])
        out[f"{prod}/bad"] = np.stack([load(f) for f in bad])
        out[f"{prod}/bad_type"] = np.array([f.parent.name for f in bad])
        print(f"{prod:12s} good {len(good):4d}  bad {len(bad):4d}  types {len(set(out[f'{prod}/bad_type']))}")
    np.savez_compressed(ROOT / "mvtec64.npz", **out)
    print("saved", ROOT / "mvtec64.npz")


if __name__ == "__main__":
    main()
