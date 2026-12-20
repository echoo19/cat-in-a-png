"""Screen training arrays against frozen evaluation images, without rewriting them.

Run from the project root after clean.py and oxford.py. A high correlation
flags a candidate, not proof of identity. No classifier outputs are used.
"""

import json
import os
from itertools import combinations
from pathlib import Path

if __name__ == "__main__":
    for variable in (
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OMP_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[variable] = "4"

import cv2
import numpy as np
from PIL import Image, ImageOps

ROOT = Path("data")
THRESHOLD = 0.965


def features(images):
    """16x16 mean-centered unit vectors, constant thumbnails set to zero."""
    small = np.array(
        [
            cv2.resize(
                cv2.cvtColor(x, cv2.COLOR_RGB2GRAY),
                (16, 16),
                interpolation=cv2.INTER_AREA,
            )
            for x in images
        ],
        dtype=np.float32,
    ).reshape(len(images), 256)
    small -= small.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(small, axis=1, keepdims=True)
    np.divide(small, norms, out=small, where=norms > 0)
    return small


def load(stem):
    with np.load(ROOT / (stem + ".npz")) as z:
        return features(z["x"]), z["names"]


def demos():
    images, names = [], []
    photos = sorted(Path("assets/physical_tests").glob("*/*.jpg"))
    if not photos:
        raise FileNotFoundError("No photos under assets/physical_tests")
    for path in [Path("assets/target_cat_1024.png"), *photos]:
        with Image.open(path) as source:
            im = ImageOps.exif_transpose(source).convert("RGB")
            for mode, thumbnail in (
                ("full", im.resize((64, 64), Image.Resampling.BICUBIC)),
                (
                    "crop",
                    ImageOps.fit(
                        im,
                        (64, 64),
                        method=Image.Resampling.BICUBIC,
                        centering=(0.5, 0.42),
                    ),
                ),
            ):
                images.append(np.asarray(thumbnail))
                names.append(str(path) + "/" + mode)
    return features(images), np.array(names)


def matches(query, reference):
    x, names = query
    y, targets = reference
    rows = []
    for flipped in (False, True):
        subset = y.reshape(-1, 16, 16)[:, :, ::-1].reshape(-1, 256) if flipped else y
        for start in range(0, len(x), 256):
            scores = x[start : start + 256] @ subset.T
            for i, j in zip(*np.nonzero(scores >= THRESHOLD)):
                rows.append(
                    {
                        "row": int(start + i),
                        "name": str(names[start + i]),
                        "other": str(targets[j]),
                        "flipped": flipped,
                        "correlation": float(scores[i, j]),
                    }
                )
    return rows


def main():
    cv2.setNumThreads(1)
    frozen = {
        "demo": demos(),
        "val": load("v2_clean_val"),
        "test": load("v2_clean_test"),
        "oxford_test": load("oxford_test"),
    }
    report = {
        "threshold": THRESHOLD,
        "method": "16x16 INTER_AREA grayscale, zero-mean normalized correlation, both horizontal orientations",
        "reference_rows": {k: len(v[0]) for k, v in frozen.items()},
        "evaluation_pairs": {},
        "training": {},
    }
    for other, key in combinations(frozen, 2):
        report["evaluation_pairs"][key + "_vs_" + other] = matches(
            frozen[key], frozen[other]
        )
    index = {}
    reference = tuple(np.concatenate(parts) for parts in zip(*frozen.values()))
    for key, stem in (("base", "v2_clean_train"), ("oxford", "oxford_train")):
        data = load(stem)
        pairs = matches(data, reference)
        index[key] = sorted({p["row"] for p in pairs})
        report["training"][key] = {
            "source": stem,
            "size": len(data[0]),
            "dropped": len(index[key]),
            "matches": pairs,
        }
        print(key, "drop", len(index[key]), "of", len(data[0]), flush=True)
    print(
        "Frozen split matches",
        {k: len(v) for k, v in report["evaluation_pairs"].items()},
    )
    for name, payload in (("screen_audit", report), ("screen", index)):
        temp = ROOT / (name + ".tmp")
        temp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
        temp.replace(ROOT / (name + ".json"))


if __name__ == "__main__":
    main()
