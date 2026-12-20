"""Synthetic US Letter print and handheld camera, independent of the scanner.

Use render(p, seed, level, frame) for a decoded BGR image and the projected
outer print boundaries in OpenCV pixel-center coordinates (TL, TR, BR, BL).
Use render_jpeg for the original compressed bytes. Keep the seed fixed and
vary frame from 0 through 4 to model one burst. No marks are added to p.

These are sensitivity tests with illustrative ranges, not device calibration.
Coordinates on the page are in mm, centered at the print. Light, print, lens
and desk are stable across a burst. Small pose changes, exposure, focus and
sensor noise vary between shots.
"""

from functools import lru_cache

import cv2
import numpy as np

PRINT_MM = 185.0
PAGE_HALF = np.array([215.9, 279.4]) / 2
CORNERS = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * (PRINT_MM / 2)
# BGR values for stained wood, pale oak, gray laminate, walnut, blue-gray.
DESKS = ((44, 72, 106), (151, 190, 214), (160, 158, 156), (36, 43, 55), (112, 93, 77))


@lru_cache(maxsize=1)
def _print(pixels, size, severity, seed):
    """Screen at about 100 lines/inch on a ~300 dpi raster, with ink spread."""
    rng = np.random.default_rng([seed, 81])
    # Integral replication keeps the actual print boundaries at +/- PRINT_MM/2.
    width = size * round(300 * PRINT_MM / 25.4 / size)
    p = np.frombuffer(pixels, np.uint8).reshape(size, size)
    gray = p.astype(np.float32) / 255
    gain = rng.uniform(0.025, 0.055) + severity * 0.024
    gray -= (4 * gain) * gray * (1 - gray)
    gray **= rng.uniform(0.94, 1.12)
    gray = cv2.resize(gray, (width, width), interpolation=cv2.INTER_NEAREST)
    # Rotated dot screen. Convert the periodic response to a uniform threshold
    # via its empirical CDF so target ink coverage is preserved on flat tones.
    freq = rng.uniform(83, 118) * PRINT_MM / 25.4 / width * (2 * np.pi)
    t = rng.uniform(0.22, 0.58)
    x = np.arange(width, dtype=np.float32) * freq
    a, b = x * float(np.cos(t)), x * float(np.sin(t))
    screen = np.cos(a[:, None] + b) + np.cos(b[:, None] - a)
    index = np.rint((screen + 2) * 512).astype(np.int32)
    hist = np.bincount(index.ravel())
    threshold = ((hist.cumsum() - hist * 0.5) / index.size).astype(np.float32)
    dots = np.clip(0.5 + (gray - threshold[index]) * 6, 0, 1)
    ink = rng.uniform(13, 27)
    reflectance = ink + (246 - ink) * dots
    # Approximate spread and finite sensor area before decimating the dots.
    sigma_mm = rng.uniform(0.070, 0.090) + 0.015 * severity
    return cv2.GaussianBlur(reflectance, (0, 0), sigma_mm * width / PRINT_MM)


def _projection(rng, shot, s, width, height, frame):
    """Forward corner model and inverse pixel-to-sheet map share one surface."""
    tilt = np.deg2rad(rng.uniform(*[(1, 6), (5, 18), (17, 31)][s]))
    azimuth = rng.uniform(-np.pi, np.pi)
    roll = np.deg2rad(rng.uniform(-1, 1) * (3, 9, 15)[s])
    wobble = shot.normal(0, 0.002, 3) + rng.normal(0, 0.0013, 3) * frame
    rot = cv2.Rodrigues(
        np.array([tilt * np.cos(azimuth), tilt * np.sin(azimuth), roll]) + wobble
    )[0]
    focal = width * rng.uniform(1.03, 1.33)
    principal = (np.array([width, height]) - 1) / 2
    fill = rng.uniform(*[(0.77, 0.83), (0.67, 0.81), (0.60, 0.76)][s])
    distance = PRINT_MM * focal / fill / width + shot.normal(0, 0.85)
    offset = rng.uniform(-1, 1, 2) * (3, 8, 12)[s]
    offset += rng.normal(0, 0.42, 2) * frame + shot.normal(0, 0.7, 2)
    axis = int(rng.integers(2))
    bow = rng.uniform(*[(0, 0.30), (0.15, 1.50), (1.5, 4.0)][s])
    radial = rng.choice([-1, 1]) * rng.uniform(0.25, 1) * (0.003, 0.017, 0.050)[s]

    def surface(u):
        # Cylindrical arch lifting the middle of the paper toward the camera.
        return -bow * np.maximum(0, 1 - (u / float(PAGE_HALF[axis])) ** 2)

    xyz = np.column_stack([CORNERS, surface(CORNERS[:, axis])]) @ rot.T
    # Keep the full print in view. The surrounding page may leave the frame.
    for _ in range(8):
        origin = np.array([*offset, distance])
        uv = (xyz[:, :2] + offset) / (xyz[:, 2:] + distance)
        corners = principal + focal * uv * (1 + radial * (uv**2).sum(1, keepdims=True))
        if np.all(np.abs(corners - principal) < principal - width * 0.035):
            break
        distance *= 1.04

    # Invert the smooth camera model on a sparse mesh. The mesh nodes coincide
    # with resize pixel centers. One extra node per side avoids extrapolation.
    step = 8

    def expand(field):
        return cv2.resize(
            field.astype(np.float32), (width + 2 * step, height + 2 * step)
        )[step:-step, step:-step]

    def rays(n):
        return ((np.arange(-1, n // step + 1) + 0.5) * step - n / 2) / focal

    xd, yd = np.meshgrid(rays(width), rays(height))
    krr = radial * (xd**2 + yd**2)
    scale = 1.0
    for _ in range(5):
        scale = 1 / (1 + krr * scale**2)
    ray = np.stack([xd * scale, yd * scale, np.ones_like(xd)], axis=-1) @ rot
    eye = -origin @ rot
    z = 0.0
    for _ in range(5):
        xy = eye[:2] + ray[:, :, :2] * ((z - eye[2]) / ray[:, :, 2])[:, :, None]
        z = surface(xy[:, :, axis])
    return corners, xy[:, :, 0], xy[:, :, 1], xd**2 + yd**2, expand


def render_jpeg(p_uint8, seed, level="ordinary", frame=0, phone=False):
    """Return (JPEG bytes, 4x2 float64 print corners). Seed and frame >= 0."""
    p = np.asarray(p_uint8)
    if p.ndim != 2 or p.shape[0] != p.shape[1] or p.dtype != np.uint8:
        raise ValueError("expected a square uint8 grayscale image")
    s = ("easy", "ordinary", "stress").index(level)
    rng = np.random.default_rng([seed, 23])
    shot = np.random.default_rng([seed, 47, frame])
    width = (1440, 1440, 1080)[s]
    height = width * 4 // 3
    if phone:
        width, height = 1080, 1920
    corners, x, y, r2, expand = _projection(rng, shot, s, width, height, frame)
    raster = _print(p.tobytes(), len(p), s, seed)
    pixels_mm = len(raster) / PRINT_MM

    def print_map(v):
        return expand((v + PRINT_MM / 2) * pixels_mm - 0.5)

    gray = cv2.remap(
        raster,
        print_map(x),
        print_map(y),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=246,
    )
    # Texture and soft contact shadow stay attached to the desk in mm.
    desk_color = np.array(DESKS[rng.integers(len(DESKS))], dtype=np.float32)
    grain = np.sin(0.74 * y + 0.08 * x + 0.9 * np.cos(0.044 * x)) + 0.6 * np.sin(
        2.8 * y + 0.2 * x
    )
    shade = np.maximum(np.abs(x - 1) - PAGE_HALF[0], np.abs(y - 2) - PAGE_HALF[1])
    grain = 1 + 0.034 * grain - 0.28 * np.exp(-np.maximum(shade, 0) / 2.4)
    outside = (np.abs(expand(x)) > PAGE_HALF[0]) | (np.abs(expand(y)) > PAGE_HALF[1])
    gray[outside] = expand(grain)[outside]

    # Broad directional light plus a soft shadow from one side of the page.
    theta = rng.uniform(-np.pi, np.pi)
    d = x * np.cos(theta) + y * np.sin(theta)
    shadow = 0.5 + 0.5 * np.tanh((d - rng.uniform(-65, 70)) / rng.uniform(14, 58))
    illum = 1 - shadow * rng.uniform(0.45, 1) * (0.04, 0.19, 0.38)[s]
    illum -= d * (0.02, 0.07, 0.14)[s] / 100 + 0.09 * r2
    exposure = rng.uniform(*[(0.960, 1.01), (0.94, 1.11), (0.86, 1.29)][s])
    gray *= expand(illum) * (exposure + shot.normal(0, 0.008))
    blur = rng.uniform(*[(0.48, 0.69), (0.62, 1.03), (0.9, 1.55)][s])
    blur *= shot.uniform(0.9, 1.1)
    noise = rng.uniform(0.6, 1) * (2.4, 5.8, 10)[s]
    # Shared luminance noise and slight channel imbalance after white balance.
    tint = rng.uniform(-1, 1) * (0.018, 0.050, 0.095)[s]
    noise_map = shot.standard_normal(gray.shape, dtype=np.float32) * noise
    camera = np.empty((*gray.shape, 3), np.uint8)
    for i, white in enumerate([1 - tint, 1.0, 1 + tint]):
        channel = gray * white
        channel[outside] *= desk_color[i]
        channel = cv2.GaussianBlur(channel, (0, 0), blur)
        channel += noise_map
        camera[:, :, i] = np.rint(np.clip(channel, 0, 255))
    quality = int(rng.integers(*[(93, 98), (82, 95), (63, 86)][s]))
    ok, encoded = cv2.imencode(".jpg", camera, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return encoded.tobytes(), corners


def render(p_uint8, seed, level="ordinary", frame=0, phone=False):
    """Return (decoded BGR uint8 image, 4x2 float64 print corners)."""
    jpeg, corners = render_jpeg(p_uint8, seed, level, frame, phone)
    return cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR), corners
