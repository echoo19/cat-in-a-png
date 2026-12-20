"""Run in training/ after prepare.sh. Check every retained 64×64 RGB example."""

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def rows():
    screen = json.loads(Path("data/screen.json").read_text())
    for key, split, name in [
        ("base", "train", "v2_clean_train"),
        ("oxford", "train", "oxford_train"),
        ("base", "validation", "v2_clean_val"),
        ("base", "test", "v2_clean_test"),
        ("oxford", "external", "oxford_test"),
    ]:
        drop = set(screen[key]) if split == "train" else set()
        with np.load(f"data/{name}.npz") as d:
            sizes = d["sizes"]
            n = sum(sizes[: len(sizes) // 2])
            for i, (x, identifier) in enumerate(zip(d["x"], d["names"], strict=True)):
                if i not in drop:
                    yield [
                        split,
                        "cat" if i < n else "other",
                        str(identifier),
                        hashlib.sha256(x.tobytes()).hexdigest(),
                    ]


def sample(split, n):
    # First n Microsoft examples per class, in the recorded split order.
    with np.load(f"data/v2_clean_{split}.npz") as d:
        k = sum(d["sizes"][:3])
        idx = np.r_[0:n, k : k + n]
        return {"x": d["x"][idx], "names": d["names"][idx], "sizes": np.array([n, n])}


if __name__ == "__main__":
    header = ["split", "label", "source_id", "sha256_rgb64"]
    write = sys.argv[1:] == ["--write"]
    if write:
        with open("splits.csv", "w", newline="") as f:
            csv.writer(f, lineterminator="\n").writerows([header, *rows()])
    with open("splits.csv", newline="") as f:
        saved = csv.reader(f)
        assert next(saved) == header
        for count, (a, b) in enumerate(zip(rows(), saved, strict=True), 1):
            if a != b:
                raise ValueError((a, b))
    print(count, "source IDs, labels and RGB hashes match")
    for split, n in [("train", 16), ("test", 100)]:
        data = sample(split, n)
        dest = Path(f"../examples/{split}.npz")
        if write:
            np.savez_compressed(dest, **data)
        with np.load(dest) as stored:
            for key, values in data.items():
                np.testing.assert_array_equal(stored[key], values)
