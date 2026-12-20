"""One resumable trial. Run from the checkout root."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from channel import augment, target, warp
from dataset import epoch_ids, load
from model import model
from PIL import Image
from torch.nn import functional as F

ROOT = Path("artifacts/physical")


def save(d, name, state):
    t = d / (name + ".tmp")
    torch.save(state, t)
    t.replace(d / name)


def export(d, name, p):
    t = d / (name + ".tmp")
    Image.fromarray(p.detach().round().clamp(0, 255).byte().cpu().numpy()).save(
        t, format="PNG"
    )
    t.replace(d / name)


def ste(p):
    return p + (p.round() - p).detach()


@torch.no_grad()
def val(x, y, p, subset=False):
    if subset:
        idx = torch.where(y == 1)[0][0]
        ids = torch.cat(
            (torch.arange(0, int(idx), 5), torch.arange(int(idx), len(y), 5))
        )
        x, y = x[ids], y[ids]
    z = torch.cat(
        [
            model((b.permute(0, 3, 1, 2).float() - 127.5) / 127.5, p)
            for b in x.split(256)
        ]
    )
    hits = (z.argmax(1) == y).float()
    return round(0.5 * (hits[y == 0].mean() + hits[y == 1].mean()).item(), 5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--size", type=int, default=192)
    ap.add_argument("--radius", type=float, default=32)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--lr", type=float, default=0.6)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=192)
    ap.add_argument("--stress", type=float, default=1)
    ap.add_argument("--noise", type=float, default=7)
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--mode", choices=["free", "photo", "robust"], default="robust")
    ap.add_argument("--parent")
    ap.add_argument("--arch", default="v2")
    ap.add_argument("--mixed", action="store_true")
    ap.add_argument("--smooth", type=float, default=0.0)
    ap.add_argument("--texture", type=float, default=0.0)
    ap.add_argument("--decay", type=float, default=0.0)
    ap.add_argument("--contrast", action="store_true")
    ap.add_argument("--selection", type=float, default=1.0)
    ap.add_argument("--paper", action="store_true")
    ap.add_argument("--oxford", action="store_true")
    ap.add_argument("--screen", action="store_true")
    ap.add_argument("--stem", type=float, default=0.0)
    ap.add_argument("--scans", action="store_true")
    a = ap.parse_args()
    cfg = vars(a)
    import model as network

    network.ARCH = a.arch
    d = ROOT / a.name
    d.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    x, y, sizes = load("train", a.full, oxford=a.oxford, screen=a.screen)
    vx, vy, _ = load("val", a.full)
    t = torch.tensor(target(a.size), device="cuda").float()
    if a.contrast:
        t = ((t - 127.5) * 1.19 + 127.5).round().clamp(14, 241)

    def local_mean(z):
        return F.avg_pool2d(z[None, None], 9, 1, 4, count_include_pad=False)[0, 0]

    sigma = (local_mean(t * t) - local_mean(t) ** 2).clamp_min(0).sqrt()
    scale = 1 + a.texture * ((0.38 + sigma / 19).clamp(0.38, 1.5) - 1)
    radius = (a.radius * scale).round()
    if a.stem:
        k = a.size // 4 if a.arch == "v4" else 0
        radius[k : k + 3] = a.stem
    export(d, "target.png", t)
    p = t + torch.randn_like(t) * 6
    if a.mode == "free":
        p = 127.5 + torch.randn_like(t) * 18
    if a.parent:
        p = torch.load(
            ROOT / a.parent / "best.pt", map_location="cpu", weights_only=True
        )["p"].cuda()
    if a.scans:
        # Local linearization about the parent using actual simulated JS scans.
        # Separate scene seeds for update, selection and final evaluation.
        assert a.parent and a.mode == "robust"
        anchor = p.round().clone()

        def recovered(key):
            folder = ROOT / a.parent / key
            report = json.loads((folder / "report.json").read_text())
            paths = [folder / r["png"] for r in report["attempts"] if r["locked"]]
            return torch.stack(
                [
                    torch.tensor(np.array(Image.open(f)), device="cuda").float()
                    for f in paths
                ]
            )

        teach = recovered("teach")
        tune = recovered("tune")
    if a.mode != "free":
        p.clamp_(t - radius, t + radius).clamp_(0, 255)
    p.requires_grad_()
    opt = torch.optim.AdamW([p], lr=a.lr, betas=(0.9, 0.98), weight_decay=0, fused=True)
    best = -1
    history = []
    start = time.monotonic()
    if (d / "latest.pt").exists():
        c = torch.load(d / "latest.pt", map_location="cpu", weights_only=True)
        assert c["config"] == cfg
        p.data.copy_(c["p"])
        history = c["history"]
        best = c["best"]
        opt.load_state_dict(c["opt"])
        torch.cuda.set_rng_state(c["cuda"])
        rng.bit_generator.state = c["numpy"]
        start -= history[-1]["seconds"]
    (d / "config.json").write_text(json.dumps(cfg, indent=2))
    for epoch in range(len(history), a.epochs):
        batches = epoch_ids(sizes, balanced_sources=a.oxford).split(a.batch)
        hits = torch.zeros((), device="cuda")
        for j, ids in enumerate(batches):
            at = (epoch + j / len(batches)) / a.epochs
            rate = min(
                0.12 + at * 14,
                0.53 + 0.47 * math.cos(math.pi * max(0, at - 0.07) / 0.93),
            )
            opt.param_groups[0]["lr"] = a.lr * rate
            opt.zero_grad(set_to_none=True)
            z = augment(x[ids])
            q = p if a.mode == "free" else ste(p)
            if a.mode == "robust" and rng.random() < 0.85:
                if a.scans and rng.random() < 0.75:
                    delta = q - anchor
                    shift = delta.lerp(
                        F.avg_pool2d(delta[None, None], 3, 1, 1)[0, 0],
                        rng.uniform(0.0, 0.5),
                    )
                    frame = teach[int(rng.integers(len(teach)))]
                    q = ste(
                        (
                            frame
                            + shift * rng.uniform(0.75, 1.5)
                            + torch.randn_like(frame) * rng.uniform(0, 2.8)
                        ).clamp(0, 255)
                    )
                else:
                    q = ste(
                        warp(
                            q,
                            rng,
                            a.stress * min(1, 0.15 + at * 3) * rng.uniform(0.35, 1.3),
                            a.noise,
                            paper=a.paper,
                        )
                    )
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if a.mixed:
                    clean_count = len(z) // 3
                    left = model(z[:clean_count], ste(p)) if clean_count else None
                    z = z[clean_count:]
                out = model(z, q)
                if a.mixed and left is not None:
                    out = torch.cat([left, out])
                loss = F.cross_entropy(out, y[ids], label_smoothing=0.04)
            loss.backward()
            if a.smooth:
                p.grad.lerp_(F.avg_pool2d(p.grad[None, None], 3, 1, 1)[0, 0], a.smooth)
            opt.step()
            with torch.no_grad():
                hits += (out.argmax(1) == y[ids]).sum()
                if a.mode != "free":
                    if a.decay:
                        p.sub_((p - t) * (rate * a.decay) / scale.square())
                    if a.scans:
                        p.clamp_(anchor - 5, anchor + 5)
                    p.clamp_(t - radius, t + radius).clamp_(0, 255)
        q = p.detach() if a.mode == "free" else p.detach().round()
        clean = val(vx, vy, q)
        scores = (
            [
                val(
                    vx,
                    vy,
                    warp(
                        q,
                        np.random.default_rng(i + 300),
                        stress * a.selection,
                        paper=a.paper,
                    ).round(),
                    True,
                )
                for i, stress in enumerate([0.65, 0.85, 1, 1, 1.15, 1.35])
            ]
            if a.mode != "free"
            else [clean]
        )
        if a.scans:
            scores.extend(
                [val(vx, vy, (f + (q - anchor)).clamp(0, 255), True) for f in tune]
            )
        score = (
            clean
            if a.mode != "robust"
            else float(0.20 * clean + 0.55 * np.mean(scores) + 0.25 * min(scores))
        )
        row = {
            "epoch": epoch + 1,
            "train": hits.item() / sum(map(len, batches)),
            "clean": clean,
            "scan": scores,
            "score": score,
            "seconds": time.monotonic() - start,
        }
        print(json.dumps(row), flush=True)
        history.append(row)
        if score > best:
            best = score
            save(d, "best.pt", {"p": p.detach().cpu(), "row": row, "config": cfg})
            export(d, "best.png", p)
        save(
            d,
            "latest.pt",
            {
                "p": p.detach().cpu(),
                "config": cfg,
                "opt": opt.state_dict(),
                "best": best,
                "history": history,
                "cuda": torch.cuda.get_rng_state(),
                "numpy": rng.bit_generator.state,
            },
        )
        (d / "history.json").write_text(json.dumps(history, indent=2))
    state = torch.load(d / "best.pt", weights_only=True)
    manifest = {
        "config": cfg,
        "selected": state["row"],
        "png": "best.png",
        "elapsed": history[-1]["seconds"],
    }
    (d / "manifest.tmp").write_text(json.dumps(manifest, indent=2))
    (d / "manifest.tmp").replace(d / "manifest.json")


if __name__ == "__main__":
    main()
