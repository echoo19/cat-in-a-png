"""Independent single-image inference. Install only NumPy and Pillow."""

import math
import sys

import numpy as np
from PIL import Image, ImageOps


def predict(p, rgb):
    # Build the filter sequence directly from image coordinates.
    assert p.shape == (192, 192) and p.dtype == np.uint8
    rows = list(range(0, 192, 3))
    rows[0], rows[16] = rows[16], rows[0]
    blocks = np.array([p[y : y + 3, x : x + 3] for y in rows for x in range(0, 192, 3)])
    weights = blocks / 127.5 - 1
    x = rgb.transpose(2, 0, 1) / 127.5 - 1
    start = 0
    for layer, channels in enumerate([16, 16, 20, 20, 24, 36, 48], start=1):
        c, h, w = x.shape
        end = start + c * channels
        k = weights[start:end].reshape(channels, 9 * c)
        start = end
        padded = np.pad(x, ((0, 0), (1, 1), (1, 1)))
        patches = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(1, 2))
        group = 9 if layer == 1 else 36
        u = patches.transpose(1, 2, 0, 3, 4).reshape(h * w, -1, group)
        u = u - (0.99 if layer == 1 else 0.985) * u.mean(-1, keepdims=True)
        x = (k @ u.reshape(h * w, -1).T).reshape(channels, h, w)
        if layer in (1, 3, 5):
            x = x.reshape(channels, h // 2, 2, w // 2, 2).max(axis=(2, 4))
        g = x.reshape(1 if layer == 7 else channels // 4, -1)
        z = (
            (g - g.mean(1, keepdims=True)) / np.sqrt(g.var(1, keepdims=True) + 1e-5)
        ).reshape(x.shape)
        x = 0.5 * z * (1 + np.vectorize(math.erf, otypes=[float])(z / math.sqrt(2)))
    assert start == len(blocks)
    return 8 * x.reshape(2, -1).mean(1)


if __name__ == "__main__":
    with Image.open(sys.argv[1]) as model:
        pixels = np.array(model)
    for path in sys.argv[2:]:
        with Image.open(path) as photo:
            im = ImageOps.exif_transpose(photo).convert("RGB")
            rgb = np.asarray(im.resize((64, 64), Image.Resampling.BICUBIC))
        z = predict(pixels, rgb)
        print(path, ("cat", "not a cat")[z.argmax()], z)
