"""Randomized post-rectification channel in physical units, independent of input augmentation."""

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def target(s):
    im = Image.open("assets/target_cat_1024.png").resize(
        (s, s), Image.Resampling.LANCZOS
    )
    u, v = np.meshgrid(*[np.linspace(-1, 1, s)] * 2)
    # Deliberate darkroom vignette before training for marker-free edge detection.
    falloff = 1 - 0.42 * np.maximum(abs(u), abs(v)) ** 6
    return np.clip(np.rint(32 + np.asarray(im) * 0.77 * falloff), 28, 224).astype(
        np.uint8
    )


def warp(p, rng, strength=1.0, noise=7.0, mm=185, paper=False):
    s = p.shape[0]
    device = p.device
    a = strength
    scale = s / mm

    def tensor(v):
        return torch.as_tensor(v, device=device, dtype=torch.float32)

    u = torch.linspace(-1, 1, s, device=device)
    y, x = torch.meshgrid(u, u, indexing="ij")
    # Residual subpixel offset, edge error, smooth local warping and radial distortion
    coarse = tensor(rng.normal(size=(1, 2, 3, 3)))
    delta = F.interpolate(coarse, (s, s), mode="bicubic", align_corners=True)[
        0
    ].permute(1, 2, 0)
    grid = torch.stack([x, y], dim=2)
    offset = (
        delta * rng.uniform(0.08, 0.40)
        + tensor(rng.normal(0, 0.17, 2))
        + grid * (x * x + y * y - 1).unsqueeze(-1) * rng.uniform(-0.38, 0.38)
    )
    grid = grid + offset * (a * scale * 2 / (s - 1))
    if paper:
        # Model the sharper transition between print cells. Ordinary bilinear
        # grid sampling incorrectly mixes cells even close to their centers.
        shift = offset * (a * scale)
        d = shift - shift.round()
        grid = grid - rng.uniform(0.1, 0.77) * torch.sin(6.283185 * d) / (
            np.pi * (s - 1)
        )
    sigma = max(0.03, rng.uniform(0.1, 0.59) * a * scale)
    k = torch.exp(
        -torch.arange(-2, 3, device=device).float().square() / (2 * sigma * sigma)
    )
    k = k / k.sum()
    z = F.conv2d(
        F.pad(p[None, None], (2, 2, 2, 2), "replicate"),
        (k[:, None] * k[None, :])[None, None],
    )
    z = (
        F.grid_sample(
            z, grid[None], mode="bilinear", padding_mode="border", align_corners=True
        )[0, 0]
        / 255
    )
    if paper:
        # Asymmetric ink spread and paper leakage after sub-cell edge fitting.
        sigma = rng.uniform(0.12, 0.35) * scale
        dx = (1 - x.abs()) * ((s - 1) * 0.5)
        dy = (1 - y.abs()) * ((s - 1) * 0.5)
        edge = tensor(rng.normal(0, 0.14, (4,)))
        ex = torch.where(x < 0, edge[0], edge[1])
        ey = torch.where(y < 0, edge[2], edge[3])
        bleed = torch.sigmoid(-(torch.minimum(dx + ex, dy + ey) + 0.5) / (sigma * 0.56))
        z = z + (1 - z) * bleed * a
    z = (z.clamp(0.001, 1) ** np.exp(a * rng.uniform(-0.40, 0.40))) * rng.uniform(
        0.70, 1.07
    ) + rng.uniform(0, 0.14)
    z = z * (1 + a * (rng.uniform(-0.2, 0.2) * x + rng.uniform(-0.15, 0.15) * y))
    z = (
        z
        + a * noise * rng.uniform(0.25, 1.2) * tensor(rng.standard_normal((s, s))) / 255
    ).clamp(0, 1)
    q = z.detach().flatten()[::7].sort()[0]
    return (
        (z - q[len(q) // 100])
        / (q[-1 - len(q) // 100] - q[len(q) // 100]).clamp_min(0.15)
    ).clamp(0, 1) * 255


def augment(images, factor=1.0):
    n = len(images)

    def rand(*dims):
        return torch.rand((n, *dims), device=images.device) - 0.5

    x = (images.permute(0, 3, 1, 2).float() - 127.5) / 127.5
    u = torch.linspace(-1, 1, 64, device=x.device)
    v, u = torch.meshgrid(u, u, indexing="ij")
    angle = rand(1, 1) * 0.46 * factor
    xx = u * rand(1, 1).sign()
    a, b = angle.cos(), angle.sin()
    scale = (1 + factor * (rand(1, 1) * 0.36 - 0.08)) / (
        1 + (rand(1, 1) * u + rand(1, 1) * v) * factor * 0.13
    )
    gx = scale * (xx * a - v * b) + rand(1, 1) * 0.34 * factor
    gy = scale * (xx * b + v * a) + rand(1, 1) * 0.34 * factor
    grid = torch.stack((gx, gy), dim=3)
    x = F.grid_sample(x, grid, align_corners=True, padding_mode="reflection")
    mask = (torch.maximum(abs(gx), abs(gy)) > 1) & (rand(1, 1) > 0)
    x = torch.where(mask[:, None], rand(1, 1, 1) * 1.2 + 0.38, x)
    x = x.lerp(F.avg_pool2d(x, 3, 1, 1), torch.relu(rand(1, 1, 1)) * 1.3 * factor)
    gray = x.mean(1, keepdim=True)
    x = x.lerp(gray, rand(1, 1, 1) + 0.25)
    x = (
        x * (1 + rand(1, 1, 1) * 0.65 * factor)
        + rand(3, 1, 1) * 0.3
        + rand(1, 1, 1) * 0.52 * factor
        + rand(1, 1, 1) * u * 0.3
    ).clamp(-1, 1)
    return x.contiguous(memory_format=torch.channels_last)
