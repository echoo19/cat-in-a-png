"""Screen the additional Oxford domain against the frozen splits and demo set."""

import io
import json
from collections import defaultdict

import numpy as np
import pyarrow.parquet as pq
from clean import ROOT, sig
from oxford_fetch import fetch
from PIL import Image, ImageOps


def main():
    tables = [defaultdict(list) for _ in range(6)]

    def close(h):
        for i, t in enumerate(tables):
            for value, name in t[(h >> (11 * i)) & 2047]:
                if (value ^ h).bit_count() <= 5:
                    return name

    def add(im, name):
        for v in (im, im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)):
            h = sig(v)
            for i, t in enumerate(tables):
                t[(h >> (11 * i)) & 2047].append((h, name))

    from pathlib import Path

    for f in [
        Path("assets/target_cat_1024.png"),
        *sorted(Path("assets/physical_tests").glob("*/*.jpg")),
    ]:
        add(Image.open(f), str(f))
    for key in ("test", "val", "train"):
        d = np.load(ROOT / f"v2_clean_{key}.npz")
        for x, k in zip(d["x"], d["names"]):
            add(Image.fromarray(x), str(k))
    report = {}
    for key in ("test", "train"):
        omit = {}
        samples = [[], []]
        for batch in pq.ParquetFile(fetch(key)).iter_batches(
            32, columns=["image", "label_cat_dog", "image_id"]
        ):
            for row in batch.to_pylist():
                name = "oxford/" + str(row["image_id"])
                im = (
                    ImageOps.exif_transpose(
                        Image.open(io.BytesIO(row["image"]["bytes"]))
                    )
                    .convert("RGB")
                    .resize((64, 64))
                )
                collision = close(sig(im))
                if collision:
                    omit[name] = collision
                    continue
                samples[row["label_cat_dog"]].append((np.array(im), name))
                add(im, name)
        sizes = list(map(len, samples))
        report[key] = {"sizes": sizes, "omit": omit}
        x, names = zip(*(samples[0] + samples[1]))
        np.savez(ROOT / f"oxford_{key}.npz", x=np.stack(x), names=names, sizes=sizes)
        print(key, sizes, len(omit), flush=True)
    (ROOT / "oxford_audit.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
