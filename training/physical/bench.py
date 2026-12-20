"""Paired, frozen evaluation. Keep the test split out of model selection."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import cv2
import model as net
import numpy as np
import torch
from channel import warp
from dataset import load
from PIL import Image, ImageOps
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

BASE = Path("artifacts/physical")


def photo(x, rng):
    # Independent simulated classification inputs after approximate square framing.
    xy = np.array([[0, 0], [63, 0], [63, 63], [0, 63]], np.float32)
    scale = rng.uniform(0.84, 1.18)
    angle = rng.uniform(-0.17, 0.17)
    c, s = np.cos(angle), np.sin(angle)
    dest = (
        (xy - 31.5) @ np.array([[c, -s], [s, c]]) * scale
        + 31.5
        + rng.uniform(-5, 5, 2)
        + rng.normal(0, 1.5, (4, 2))
    )
    a = cv2.warpPerspective(
        x,
        cv2.getPerspectiveTransform(xy, dest.astype(np.float32)),
        (64, 64),
        borderValue=(235, 235, 235),
    )
    if rng.random() < 0.6:
        a = cv2.GaussianBlur(a, (5, 5), rng.uniform(0.25, 1))
    a = (a.astype(np.float32) / 255) ** rng.uniform(0.78, 1.32)
    a = (a * rng.uniform(0.7, 1.10) + rng.uniform(0.005, 0.11)) * rng.uniform(
        0.9, 1.1, 3
    )
    a *= 1 + np.linspace(-1, 1, 64)[None, :, None] * rng.uniform(-0.15, 0.15)
    a = np.clip(a * 255 + rng.normal(0, 2, a.shape), 0, 255).astype(np.uint8)
    return cv2.imdecode(cv2.imencode(".jpg", a, [1, int(rng.integers(55, 97))])[1], 1)


def distort(x, seed):
    rng = np.random.default_rng(seed)
    return np.stack([photo(a, rng) for a in x])


def print_crop(path):
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    w, h = im.size
    s = min(w, h)
    x0 = round((w - s) * 0.5)
    y0 = max(0, min(h - s, round(h * (0.42 if h > w else 0.5) - s / 2)))
    im = im.crop((x0, y0, x0 + s, y0 + s))
    if s > 1600:
        im = im.resize((1600, 1600), Image.Resampling.LANCZOS)
    f = io.BytesIO()
    im.save(f, format="JPEG", quality=95, subsampling=0)
    return np.asarray(Image.open(f).resize((64, 64), Image.Resampling.BICUBIC))


def demos():
    paths = sorted(Path("assets/physical_tests").glob("*/*.jpg"))
    x = np.stack([print_crop(f) for f in paths])
    return (
        x,
        np.array([int(f.parent.name != "cats") for f in paths]),
        [f.name for f in paths],
    )


def tensor(x, device):
    return (
        torch.as_tensor(x, device=device).permute(0, 3, 1, 2).float() - 127.5
    ) / 127.5


@torch.no_grad()
def scores(p, x):
    z = torch.cat([net.model(b, p) for b in x.split(256)])
    return z.softmax(1)[:, 0].cpu().numpy()


def stats(a):
    return {
        "mean": float(np.mean(a)),
        "min": float(np.min(a)),
        "p10": float(np.percentile(a, 10)),
        "median": float(np.median(a)),
        "max": float(np.max(a)),
    }


def describe(z, y, sizes):
    hit = (z < 0.5) == y
    groups = [float(v.mean()) for v in np.split(hit, np.cumsum(sizes)[:-1])]
    sources = np.mean(np.reshape(groups, (2, -1)), axis=0)
    return {
        "accuracy": float(hit.mean()),
        "correct": int(hit.sum()),
        "n": len(y),
        "balanced": float((hit[y == 0].mean() + hit[y == 1].mean()) / 2),
        "groups": groups,
        "cat_recall": float(hit[y == 0].mean()),
        "specificity": float(hit[y == 1].mean()),
        "source_balanced": sources.tolist(),
        "macro_source": float(sources.mean()),
    }


def read(path, device):
    return torch.tensor(np.array(Image.open(path)), device=device).float()


def report(name, split, n, folder, device, seed):
    run = BASE / name
    manifest = json.loads((run / "manifest.json").read_text())
    cfg = manifest["config"]
    net.ARCH = cfg["arch"]
    png = read(run / "best.png", device)
    target = read(run / "target.png", device)
    x, y, sizes = load(split, True, "cpu")
    x, y = x.numpy(), y.numpy()
    clean = tensor(x, device)
    perturbed = tensor(distort(x, seed + 10), device)
    demo, dy, paths = demos()
    demo_views = tensor(
        np.concatenate([distort(demo, seed + 500 + i) for i in range(16)]), device
    )
    fp = torch.load(run / "best.pt", map_location=device, weights_only=True)["p"]
    assert torch.equal(png, fp.round().clamp(0, 255))
    a, b = png.cpu().numpy(), target.cpu().numpy()
    p = fp if cfg["mode"] == "free" else png
    result = {
        "run": name,
        "split": split,
        "seed": seed,
        "side": len(p),
        "count": p.numel(),
        "bytes": (run / "best.png").stat().st_size,
        "ssim": structural_similarity(a, b, data_range=255),
        "psnr": peak_signal_noise_ratio(b, a, data_range=255),
        "config": cfg,
        "selected": manifest["selected"],
        "elapsed": manifest["elapsed"],
        "groups": sizes,
    }
    for title, q in [("clean", p), ("float", fp), ("png", png), ("target", target)]:
        result[title] = describe(scores(q, clean), y, sizes)
    result["input"] = describe(scores(p, perturbed), y, sizes)
    if split == "test":
        oz = np.load("data/oxford_test.npz")
        osizes = oz["sizes"].tolist()
        oy = np.arange(sum(osizes)) >= osizes[0]
        result["oxford"] = describe(scores(p, tensor(oz["x"], device)), oy, osizes)
    ds = scores(p, tensor(demo, device))
    originals = np.stack(
        [
            np.asarray(
                ImageOps.exif_transpose(Image.open(f)).convert("RGB").resize((64, 64))
            )
            for f in sorted(Path("assets/physical_tests").glob("*/*.jpg"))
        ]
    )
    direct = scores(p, tensor(originals, device))
    dv = scores(p, demo_views).reshape(-1, len(paths))
    records = []
    dviews = []
    dclean = []
    if folder:
        summary = json.loads((folder / "report.json").read_text())
        assert (
            summary["model_sha256"]
            == hashlib.sha256((run / "best.png").read_bytes()).hexdigest()
        )
        result["locks"] = summary["summary"]
        scans = [
            (Path(r["png"]).stem, read(folder / r["png"], device))
            for r in summary["attempts"]
            if r["locked"]
        ]
    else:
        scans = [
            (
                f"warp_{i}",
                warp(
                    p,
                    np.random.default_rng(seed + i),
                    0.35 + 0.45 * (i % 4) / 3,
                    noise=4,
                ).round(),
            )
            for i in range(n)
        ]
    clean_z = scores(p, clean)
    for label, q in scans:
        wz = scores(q, clean)
        ws = describe(wz, y, sizes)
        ws["agreement"] = float(((wz < 0.5) == (clean_z < 0.5)).mean())
        both = describe(scores(q, perturbed), y, sizes)
        records.append({"label": label, "weight": ws, "joint": both})
        dviews.append(scores(q, demo_views).reshape(-1, len(paths)))
        dclean.append(scores(q, tensor(demo, device)))
    result["records"] = records
    levels = sorted({r["label"].split("_")[0] for r in records})
    result["simulation"] = {
        k: {
            phase: stats(
                [r[phase]["balanced"] for r in records if k == r["label"].split("_")[0]]
            )
            for phase in ["weight", "joint"]
        }
        for k in levels
    }
    out = run / (split + ("_" + folder.name if folder else "_bench"))
    out.mkdir(exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(result, indent=2))

    def rates(z):
        return np.mean((np.vstack(z) < 0.5) == dy, axis=0)

    with (out / "predictions.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "file",
                "truth",
                "print_prediction",
                "print_cat_softmax",
                "input_only_accuracy",
                "weight_only_accuracy",
                "joint_accuracy",
                "joint_min_correct_score",
                "joint_median_correct_score",
                "uncropped_cat_softmax",
                "easy_joint_accuracy",
                "ordinary_joint_accuracy",
                "stress_joint_accuracy",
            ]
        )
        joint = np.where(dy == 0, np.vstack(dviews), 1 - np.vstack(dviews))
        level_rates = []
        for level in ["easy", "ordinary", "stress"]:
            keep = [
                v
                for v, (label, _) in zip(dviews, scans)
                if label.startswith(level + "_")
            ]
            level_rates.append(rates(keep) if keep else [""] * len(paths))
        for row in zip(
            paths,
            np.where(dy, "not_cat", "cat"),
            np.where(ds < 0.5, "not_cat", "cat"),
            ds,
            rates(dv),
            rates(dclean),
            rates(dviews),
            joint.min(0),
            np.median(joint, axis=0),
            direct,
            *level_rates,
        ):
            writer.writerow(row)
    print(
        name,
        "SSIM",
        round(result["ssim"], 3),
        "PSNR",
        round(result["psnr"], 2),
        "clean",
        result["clean"],
        "input",
        result["input"]["balanced"],
        result["simulation"],
        "demo",
        rates(dviews).round(2),
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--folder", type=Path)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=1500)
    args = ap.parse_args()
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    for name in args.names:
        report(name, args.split, args.n, args.folder, args.device, args.seed)
