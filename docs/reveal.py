"""Draw the numerical model as a looping data visualization. Run from repo root."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
W = 384
p = np.array(Image.open(HERE.parent / "cat.png"))
assert p.shape == (192, 192)
# Tile 33*64+20 = 2132. Layer 6 starts at 1504, so this is output 26, input 4.
tile = p[99:102, 60:63]
font = ImageFont.truetype(str(HERE / "fonts/IBMPlexMono-Medium.ttf"), 26)
frames, durations = [], []


def add(im, ms):
    frames.append(im)
    durations.append(ms)


def ease(t):
    return t * t * (3 - 2 * t)


def numbers(fill, weights, opacity):
    im = Image.new("L", (W, W))
    draw = ImageDraw.Draw(im)
    for (row, col), pixel in np.ndenumerate(tile):
        x, y = col * 128, row * 128
        gray = round(20 + (int(pixel) - 20) * fill)
        draw.rectangle((x, y, x + 127, y + 127), fill=gray)
        value = f"{pixel / 127.5 - 1:+.3f}" if weights else str(pixel)
        ink = 248 if gray < 120 else 9
        draw.text(
            (x + 64, y + 64),
            value,
            font=font,
            anchor="mm",
            fill=round(gray + (ink - gray) * opacity),
        )
    return im


def view(t):
    # Integral pixel sampling throughout. The final frame repeats each byte 2×2.
    span = 3 * 64 ** ease(t)

    def axis(origin):
        start = origin * (192 - span) / 189
        return (start + (np.arange(W) + 0.5) * span / W).astype(int)

    return Image.fromarray(p[np.ix_(axis(99), axis(60))])


add(numbers(0, True, 1), 1350)
for i in range(1, 9):
    add(numbers(0, True, 1 - ease(i / 8)), 40)
for i in range(1, 15):
    t = ease(i / 14)
    add(numbers(t, False, t), 40 if i < 14 else 900)
for i in range(1, 13):
    add(numbers(1, False, 1 - ease(i / 12)), 40)
assert np.array_equal(frames[-1], view(0))
for i in range(1, 68):
    add(view(i / 67), 50 if i < 67 else 3200)
assert np.array_equal(frames[-1], p.repeat(2, 0).repeat(2, 1))
for i in range(42, 0, -1):
    add(view(i / 43), 50)
for i in range(17):
    t = ease(i / 16)
    add(numbers(1 - t, True, max(0, 2 * t - 1)), 40)
out = HERE / "reveal.gif"
frames[0].save(
    out,
    save_all=True,
    append_images=frames[1:],
    duration=durations,
    loop=0,
    optimize=False,
)
with Image.open(out) as gif:
    for i in range(gif.n_frames):
        gif.seek(i)
        if gif.info["duration"] >= 3200:
            np.testing.assert_array_equal(
                np.asarray(gif.convert("L")), p.repeat(2, 0).repeat(2, 1)
            )
            break
    else:
        raise ValueError("Missing full model frame")
print(out.stat().st_size, "bytes")
