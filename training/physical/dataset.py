"""Class-balanced central-subject task. Original splits remain disjoint."""

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path("data")


def cifar(split):
    folder = ROOT / "cifar-10-batches-bin"

    def batch(name):
        return np.fromfile(folder / (name + ".bin"), np.uint8).reshape(-1, 3073)

    raw = (
        np.concatenate([batch(f"data_batch_{i}") for i in range(1, 6)])
        if split != "test"
        else batch("test_batch")
    )
    y = raw[:, 0]
    ids = []
    for c in [3, 0, 1, 2, 4, 5, 6, 7, 8, 9]:
        idx = np.where(y == c)[0]
        ids.extend(
            idx[:4500]
            if split == "train" and c == 3
            else idx[:1100]
            if split == "train"
            else idx[-500:]
            if c == 3
            else idx[-32:]
        )
    x = raw[ids, 1:].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    return (
        np.stack([np.asarray(Image.fromarray(im).resize((64, 64))) for im in x]),
        y[ids],
        np.array([f"cifar/{'test' if split == 'test' else 'train'}/{i}" for i in ids]),
    )


def prepare(split, tiny=False):
    data = np.load(ROOT / (split + ".npz"))
    cat, dog = np.split(data["x"], 2)
    names = data["names"]
    n = len(cat)
    if split != "train":
        dog = dog[: 750 if tiny else 1212]
    p = np.stack(
        [
            np.array(Image.fromarray(im).resize((64, 64)))
            for im in np.concatenate((cat, dog))
        ]
    )
    c, cy, cn = cifar(split)
    rows = [(p[:n], names[:n]), (c[cy == 3], cn[cy == 3])]
    neg = [(p[n:], names[n : n + len(dog)]), (c[cy != 3], cn[cy != 3])]
    if tiny:
        a = np.load(ROOT / f"tiny_{split}.npz")
        rows.append((a["x"][a["y"] == 0], a["names"][a["y"] == 0]))
        neg.append((a["x"][a["y"] == 1], a["names"][a["y"] == 1]))
    sizes = [len(x) for x, _ in rows + neg]
    images, ids = zip(*(rows + neg))
    print(split, sizes, flush=True)
    np.savez(
        ROOT / f"v2_{'full' if tiny else 'base'}_{split}.npz",
        x=np.concatenate(images),
        names=np.concatenate(ids),
        sizes=sizes,
    )


def load(split, full, device="cuda", oxford=False, screen=False):
    def read(d, key):
        x = d["x"]
        sizes = d["sizes"]
        if screen and split == "train":
            dropped = json.loads((ROOT / "screen.json").read_text())[key]
            keep = np.ones(len(x), dtype=bool)
            keep[dropped] = False
            x = x[keep]
            sizes = np.array(
                [int(v.sum()) for v in np.split(keep, np.cumsum(sizes)[:-1])]
            )
        return torch.from_numpy(x).to(device), sizes.tolist()

    z = np.load(ROOT / f"v2_{'clean' if full else 'base'}_{split}.npz")
    x, sizes = read(z, "base")
    if oxford and split == "train":
        assert full
        ox = np.load(ROOT / "oxford_train.npz")
        ox, (p, q) = read(ox, "oxford")
        cat, dog = ox.split([p, q])
        g = list(x.split(sizes))
        x = torch.cat((cat, *g[:3], dog, *g[3:]))
        sizes[0] += p
        sizes[3] += q
    y = (torch.arange(len(x), device=device) >= sum(sizes[: len(sizes) // 2])).long()
    return x, y, sizes


def epoch_ids(sizes, device="cuda", balanced_sources=False):
    n = sum(sizes[: len(sizes) // 2])
    ids = [torch.arange(n, device=device)]
    offset = n
    ratios = [0.58, 0.24, 0.18] if balanced_sources else [0.52, 0.18, 0.30]
    for length, fraction in zip(
        sizes[len(sizes) // 2 :], ratios if len(sizes) == 6 else [0.60, 0.40]
    ):
        ids.append(
            offset + torch.randperm(length, device=device)[: round(n * fraction)]
        )
        offset += length
    order = torch.cat(ids)
    return order[torch.randperm(len(order), device=device)]


if __name__ == "__main__":
    import sys

    for split in ("train", "val", "test"):
        prepare(split, "--full" in sys.argv)
