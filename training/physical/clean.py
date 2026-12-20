"""Filter near duplicates across splits and demo inputs by horizontal difference hash."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path("data")


def sig(im):
    z = np.array(im.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
    return int.from_bytes(np.packbits(z[:, 1:] > z[:, :-1]).tobytes())


def main():
    tables = [defaultdict(list) for _ in range(5)]

    def close(h):
        for i, t in enumerate(tables):
            for value, name in t[(h >> (13 * i)) & 8191]:
                if (value ^ h).bit_count() <= 4:
                    return name

    def add(h, name):
        for i, t in enumerate(tables):
            t[(h >> (13 * i)) & 8191].append((h, name))

    def insert(im, name):
        add(sig(im), name)
        add(sig(im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)), name)

    for f in [
        Path("assets/target_cat_1024.png"),
        *sorted(Path("assets/physical_tests").glob("*/*.jpg")),
    ]:
        insert(Image.open(f), str(f))
    report = {}
    for split in ["test", "val", "train"]:
        d = ROOT / f"v2_full_{split}.npz"
        z = np.load(d)
        x = z["x"]
        names = z["names"]
        keep = np.ones(len(x), dtype=bool)
        omit = {}
        for i, a in enumerate(x):
            other = close(sig(Image.fromarray(a)))
            if other:
                omit[str(names[i])] = other
                keep[i] = False
        for a, n in zip(x[keep], names[keep]):
            insert(Image.fromarray(a), str(n))
        sizes = [
            int(chunk.sum()) for chunk in np.split(keep, np.cumsum(z["sizes"])[:-1])
        ]
        report[split] = {"sizes": sizes, "omit": omit}
        np.savez(
            ROOT / f"v2_clean_{split}.npz", x=x[keep], names=names[keep], sizes=sizes
        )
        print(split, sizes, len(omit), flush=True)
    (ROOT / "v2_audit.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
