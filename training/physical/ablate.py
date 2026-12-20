"""Frozen-model interventions. Always use the same split and seed."""

import argparse
import csv
import json

import model as net
import numpy as np
import torch
import torch.nn.functional as F
from bench import BASE, describe, read, scores, tensor
from dataset import load
from PIL import Image, ImageOps


def variants(p, t, seed):
    rng = np.random.default_rng(seed)
    a = p.cpu().numpy()
    r = torch.as_tensor(rng.standard_normal(a.shape), device=p.device, dtype=p.dtype)
    shuffled = torch.as_tensor(
        rng.permutation(a.ravel()).reshape(a.shape), device=p.device
    )
    yield "deployed", p
    yield "target", t
    yield "flat", torch.full_like(p, 128)
    yield "permuted", shuffled
    yield "rotated", p.rot90(2, (0, 1))
    for i in [0, 1, 2, 3, 4, 5, 6, 7]:
        yield f"toggle_bit_{i}", (p.long() ^ (1 << i)).float()
    for i in [1, 2, 3, 4, 5, 6, 7]:
        yield f"clear_low_{i}", (p // (1 << i)) * (1 << i)
        yield f"low_{i}_only", 127.5 + p % (1 << i) - ((1 << i) - 1) / 2
    for s in [1, 3, 6, 10, 20]:
        yield f"noise_{s}", (p + r * s).round().clamp(0, 255)
    yield "half_cell_shift", ((p + p.roll(1, 1)) / 2).round()
    yield "full_cell_shift", p.roll(1, 1)
    for f in [0.05, 0.25, 0.50]:
        mask = torch.as_tensor(rng.random(a.shape) < f, device=p.device)
        yield "permute_at_" + str(f), torch.where(mask, shuffled, p)
    yield "mirror", p.flip(1)
    yield "remove_target", 127.5 + p - t
    for k in [3, 9, 25]:
        smooth = F.avg_pool2d(p[None, None], k, 1, k // 2, count_include_pad=False)[
            0, 0
        ]
        yield f"blur_{k}", smooth.round()
        yield f"highpass_{k}", (127.5 + p - smooth).clamp(0, 255).round()

    def layout(p):
        k = len(p) // 4
        return (
            torch.cat([p[k : k + 3], p[3:k], p[:3], p[k + 3 :]])
            if net.ARCH == "v4"
            else p
        )

    tiles = (
        layout(p)
        .view(len(p) // 3, 3, len(p) // 3, 3)
        .permute(0, 2, 1, 3)
        .reshape(-1, 9)
    )
    start, c = 0, 3
    for i, d in enumerate(net.WIDTHS[len(p)]):
        end = start + c * d
        q = tiles.clone()
        q[start:end] = torch.as_tensor(
            rng.permutation(q[start:end].cpu().numpy().flatten()).reshape(
                end - start, 9
            ),
            device=p.device,
        )
        yield (
            f"shuffle_layer_{i + 1}",
            layout(
                q.view(len(p) // 3, len(p) // 3, 3, 3).permute(0, 2, 1, 3).reshape_as(p)
            ),
        )
        start, c = end, d
    for subject in [
        "noncat_03_dalmatian_dog",
        "noncat_09_car_ferrari",
        "noncat_05_bird_oriole",
    ]:
        from pathlib import Path

        path = Path("assets/physical_tests/non_cats") / (subject + ".jpg")
        q = np.array(ImageOps.fit(Image.open(path).convert("L"), a.shape))
        yield subject, torch.as_tensor(q, device=p.device).float()


def main(name, split, seed):
    run = BASE / name
    cfg = json.loads((run / "config.json").read_text())
    net.ARCH = cfg["arch"]
    x, y, sizes = load(split, True, "cpu")
    x = tensor(x, "cuda")
    y = y.numpy()
    p = read(run / "best.png", "cuda")
    t = read(run / "target.png", "cuda")
    z = scores(p, x)
    rows = []
    for label, q in variants(p, t, seed):
        out = scores(q, x)
        m = describe(out, y, sizes)
        rows.append(
            {
                "intervention": label,
                "balanced": m["balanced"],
                "cat_recall": m["cat_recall"],
                "specificity": m["specificity"],
                "prediction_changes": int(np.sum((out < 0.5) != (z < 0.5))),
                "mean_abs_score_change": float(abs(out - z).mean()),
            }
        )
    with (run / (split + "_ablations.csv")).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(name, split, len(rows), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--seed", type=int, default=90214)
    main(**vars(ap.parse_args()))
