"""Verify the pixel mapping, perturbations and independent implementation offline."""

import argparse
import hashlib
import json
import struct
import zlib
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from classify import forward, kernels, load, scale
from independent import predict
from swap import swap


def chunks(path):
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    pos = 8
    while pos < len(data):
        n, kind = struct.unpack_from(">I4s", data, pos)
        (crc,) = struct.unpack_from(">I", data, pos + 8 + n)
        assert crc == zlib.crc32(data[pos + 4 : pos + 8 + n])
        yield kind.decode("ascii")
        pos += n + 12


@torch.no_grad()
def scores(rgb, weights):
    return torch.cat(
        [
            forward(scale(a).permute(0, 3, 1, 2), weights)
            for a in np.array_split(rgb, (len(rgb) + 63) // 64)
        ]
    ).numpy()


def verify(model, split, target, checkpoint):
    if not __debug__:
        raise RuntimeError("Enable Python assertions to run verification")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    parts = list(chunks(model))
    assert parts[0] == "IHDR" and parts[-1] == "IEND"
    assert len(parts) > 2 and set(parts[1:-1]) == {"IDAT"}
    w = load(model).requires_grad_()
    p = np.array(Image.open(model))
    ids = torch.arange(p.size)
    order = torch.cat([k.flatten() for k in kernels(ids.view_as(w))])
    assert torch.equal(order.sort().values, ids)
    torch.manual_seed(254)
    z = forward(torch.randn(6, 3, 64, 64), w)
    (grad,) = torch.autograd.grad((z[:, 0] - z[:, 1]).sum(), w)
    active = int(torch.count_nonzero(grad))
    assert active == p.size and torch.isfinite(grad).all()
    result = {
        "sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
        "chunks": parts,
        "pixels": p.size,
        "nonzero_gradients": active,
    }
    if checkpoint:
        shadow = torch.load(checkpoint, map_location="cpu", weights_only=True)["p"]
        np.testing.assert_array_equal(shadow.round().clamp(0, 255).numpy(), p)
        result["checkpoint_round_trip"] = True
    with np.load(split) as d:
        x, sizes = d["x"], d["sizes"]
    assert len(x) == sum(sizes) and x.dtype == np.uint8 and x.shape[1:] == (64, 64, 3)
    n = sum(sizes[: len(sizes) // 2])
    assert 2 * n == len(x)
    labels = np.arange(len(x)) >= n
    clean = scores(x, w)
    idx = np.r_[0:4, n : n + 4]
    other = np.array([predict(p, x[i]) for i in idx])
    np.testing.assert_allclose(clean[idx], other, rtol=0, atol=0.0001)
    result["independent_max_error_8_examples"] = float(abs(clean[idx] - other).max())
    edited = swap(p)
    np.testing.assert_array_equal(swap(edited), p)
    flipped = scores(x, scale(edited))
    np.testing.assert_allclose(flipped, clean[:, ::-1], rtol=0, atol=0.0001)
    result["swapped_max_error"] = float(abs(clean[:, ::-1] - flipped).max())
    result["label_flips"] = int((clean.argmax(1) != flipped.argmax(1)).sum())
    result["examples"] = len(labels)
    rng = np.random.default_rng(90214)
    rng.standard_normal(p.shape)  # Match the draw order in training/physical/ablate.py.
    permuted = rng.permutation(p.ravel()).reshape(p.shape)
    tests = {"model": clean, "swapped": flipped, "shuffled": scores(x, scale(permuted))}
    if target:
        tests["untrained_portrait"] = scores(x, load(target))
    result["correct"] = {
        k: int((v.argmax(1) == labels).sum()) for k, v in tests.items()
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, nargs="?", default=Path("cat.png"))
    parser.add_argument("--split", type=Path, default=Path("examples/test.npz"))
    parser.add_argument("--target", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    verify(**vars(parser.parse_args()))
