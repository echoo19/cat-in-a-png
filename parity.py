"""Compare every test prediction using independent CPU implementations."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import csv
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image

from independent import predict

if __name__ == "__main__":
    p = np.array(Image.open("cat.png"))
    with np.load(sys.argv[1]) as d:
        x, names, sizes = d["x"], d["names"], d["sizes"]
    with ProcessPoolExecutor(max_workers=min(os.cpu_count() or 1, 8)) as pool:
        other = np.array(list(pool.map(predict, [p] * len(x), x, chunksize=32)))
    from classify import load
    from verify import scores

    fast = scores(x, load("cat.png"))
    y = np.arange(len(x)) >= sum(sizes[: len(sizes) // 2])
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        ["id", "label", "torch_cat", "torch_other", "numpy_cat", "numpy_other"]
    )
    for name, label, a, b in zip(names, y, fast, other, strict=True):
        writer.writerow([name, "other" if label else "cat", *a, *b])
    print("Maximum logit difference", abs(fast - other).max(), file=sys.stderr)
    print("Correct", sum(fast.argmax(1) == y), "of", len(y), file=sys.stderr)
    np.testing.assert_allclose(other, fast, rtol=0, atol=0.0001)
    np.testing.assert_array_equal(other.argmax(1), fast.argmax(1))
