"""Run a seven-layer classifier with an ordinary grayscale PNG as its only weights."""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps


def scale(pixels):
    return (torch.from_numpy(np.array(pixels)).float() - 127.5) / 127.5


def load(path):
    with Image.open(path) as im:
        if (
            im.format != "PNG"
            or im.mode != "L"
            or im.size != (192, 192)
            or im.n_frames != 1
            or "transparency" in im.info
            or Path(path).read_bytes()[24:26] != b"\x08\x00"
        ):
            raise ValueError("Expected a 192 × 192 grayscale PNG, 8 bits per pixel")
        return scale(im)


def preprocess(path):
    with Image.open(path) as im:
        rgb = ImageOps.exif_transpose(im).convert("RGB")
        return scale(rgb.resize((64, 64), Image.Resampling.BICUBIC)).permute(2, 0, 1)


def kernels(w):
    # Move the first filters away from the edge of the printed page.
    w = torch.cat((w[48:51], w[3:48], w[:3], w[51:]))
    tiles = w.unfold(0, 3, 3).unfold(1, 3, 3).reshape(-1, 3, 3)
    start, inputs = 0, 3
    for outputs in (16, 16, 20, 20, 24, 36, 48):
        stop = start + inputs * outputs
        yield tiles[start:stop].reshape(outputs, inputs, 3, 3)
        start, inputs = stop, outputs
    assert start == len(tiles)


def forward(x, w):
    for i, k in enumerate(kernels(w)):
        # Center each patch group by applying the equivalent linear map to its weights.
        width, alpha = (9, 0.99) if i == 0 else (36, 0.985)
        f = k.reshape(len(k), -1, width)
        centered = f - alpha * f.mean(2, keepdim=True)
        x = F.conv2d(x, centered.reshape_as(k), padding=1)
        if i in (0, 2, 4):
            x = F.max_pool2d(x, 2)
        x = F.gelu(F.group_norm(x, 1 if i == 6 else len(k) // 4))
    return 8 * x.mean((2, 3)).reshape(len(x), 2, 24).mean(-1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("photos", nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    weights = load(args.model)
    for photo in args.photos:
        logits = forward(preprocess(photo)[None], weights)[0]
        label = ("cat", "not a cat")[logits.argmax()]
        print(f"{photo}  {label}  (logits {logits[0]:.5f}, {logits[1]:.5f})")
