"""Prepare the Microsoft archive once. No pickle or extraction required."""

import hashlib
import io
import json
import urllib.request
from multiprocessing import Pool
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageOps

ROOT = Path("data")
ZIP = ROOT / "pets.zip"
URL = "https://download.microsoft.com/download/3/E/1/3E1C3F21-ECDB-4869-8368-6DEBA77B919F/kagglecatsanddogs_5340.zip"
SHA = "b7974bd00a84a99921f36ee4403f089853777b5ae8d151c76a86e64900334af9"
SIZE = 80


def rgb(im):
    return ImageOps.exif_transpose(im).convert("RGB")


def signature(im):
    small = np.asarray(im.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
    return np.packbits(small[:, 1:] > small[:, :-1]).view(np.uint64)[0]


def initialize():
    global archive
    archive = ZipFile(ZIP)


def read(name):
    try:
        with Image.open(io.BytesIO(archive.read(name))) as im:
            im = rgb(im)
            if min(im.size) < 48:
                return
            pair = signature(im), signature(ImageOps.mirror(im))
            return (
                name,
                int("/Dog/" in name),
                pair,
                np.array(im.resize((SIZE, SIZE), Image.Resampling.BICUBIC)),
            )
    except (OSError, ValueError, SyntaxError):
        return


def main():
    ROOT.mkdir(exist_ok=True)
    if not ZIP.exists():
        urllib.request.urlretrieve(URL, ZIP)
    with ZIP.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == SHA
    names = sorted(n for n in ZipFile(ZIP).namelist() if n.endswith(".jpg"))
    rng = np.random.default_rng(1931)
    rng.shuffle(names)
    hashes = np.zeros((len(names), 2), np.uint64)
    kept = [[], []]
    omitted = {"invalid_or_small": [], "similar": []}
    count = 0
    with Pool(8, initializer=initialize) as pool:
        for name, row in zip(names, pool.imap(read, names, chunksize=32)):
            if row is None:
                omitted["invalid_or_small"].append(name)
                continue
            _, y, pair, x = row
            if np.any(np.bitwise_count(hashes[:count] ^ pair[0]) <= 5):
                omitted["similar"].append(name)
                continue
            hashes[count] = pair
            count += 1
            kept[y].append((name, y, x))
    n = min(map(len, kept))
    np.save(ROOT / "signatures.npy", hashes[:count])
    report = {"sha256": SHA, "valid_unique": list(map(len, kept)), "omitted": omitted}
    for split, lo, hi in [
        ("train", 0, n - 2000),
        ("val", n - 2000, n - 1000),
        ("test", n - 1000, n),
    ]:
        rows = kept[0][lo:hi] + kept[1][lo:hi]
        ns, ys, xs = zip(*rows)
        np.savez(ROOT / f"{split}.npz", x=np.stack(xs), y=ys, names=ns)
        report[split] = ns
        print(split, len(ns))
    (ROOT / "splits.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
