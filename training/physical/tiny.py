"""Use 100 training negatives per synset and all domestic cats. Hold out official val."""

import hashlib
import io
import urllib.request
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image


def main():
    path = Path("data/tiny.zip")
    if not path.exists():
        urllib.request.urlretrieve(
            "https://cs231n.stanford.edu/tiny-imagenet-200.zip", path
        )
    with path.open("rb") as f:
        assert (
            hashlib.file_digest(f, "sha256").hexdigest()
            == "6198c8ae015e2b3e007c7841da39ec069199b9aa3bfa943a462022fe5e43c821"
        )
    cats = {"n02123045", "n02123394", "n02124075"}
    rng = np.random.default_rng(117)
    with ZipFile(path) as z:
        prefix = "tiny-imagenet-200/"
        words = z.read(prefix + "wnids.txt").decode().splitlines()
        rows = {k: [] for k in ("train", "val", "test")}
        labels = [
            r.split()[:2]
            for r in z.read(prefix + "val/val_annotations.txt").decode().splitlines()
        ]
        for w in sorted(words):
            y = int(w not in cats)
            for i in rng.permutation(500)[: 100 if y else 500]:
                rows["train"].append((prefix + f"train/{w}/images/{w}_{i}.JPEG", y, w))
            paths = [prefix + "val/images/" + name for name, wn in labels if wn == w]
            rng.shuffle(paths)
            for split, slice_ in [("val", paths[:25]), ("test", paths[25:])]:
                rows[split].extend((p, y, w) for p in slice_[: 3 if y else 25])
        for split, items in rows.items():
            if split != "train":
                rng.shuffle(items)
                items = [v for v in items if not v[1]] + [v for v in items if v[1]][
                    :537
                ]
            names, ys, wn = zip(*items)
            images = np.stack(
                [
                    np.asarray(Image.open(io.BytesIO(z.read(n))).convert("RGB"))
                    for n in names
                ]
            )
            np.savez(
                path.parent / f"tiny_{split}.npz",
                x=images,
                y=ys,
                names=names,
                synsets=wn,
            )


if __name__ == "__main__":
    main()
