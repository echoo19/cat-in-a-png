"""Exchange the two output classes by editing only the model PNG."""

import sys
from pathlib import Path

import numpy as np
from PIL import Image


def swap(pixels):
    # The last 48 outputs use 36 tiles each. Exchange two groups of 24.
    tiles = (
        pixels.reshape(64, 3, 64, 3).transpose(0, 2, 1, 3).reshape(4096, 3, 3).copy()
    )
    last = tiles[-48 * 36 :].reshape(2, 24, 36, 3, 3)
    last[:] = last[::-1].copy()
    return tiles.reshape(64, 64, 3, 3).transpose(0, 2, 1, 3).reshape(192, 192)


if __name__ == "__main__":
    source, destination = map(Path, sys.argv[1:])
    if source.resolve() == destination.resolve():
        raise ValueError("Choose a different output file")
    with Image.open(source) as im:
        assert im.mode == "L" and im.size == (192, 192)
        Image.fromarray(swap(np.array(im))).save(destination, format="PNG")
