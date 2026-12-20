"""Evaluate synthetic JPEG bursts using the web scanner's actual lock criteria.

Run from the repository root with
    .venv/bin/python physical/optical_eval.py model.png out_dir --seed 1800 --count 15
Only recovered PNGs and a JSON report are written. Use a separate directory per
experiment. This measures recovery in Node on the host, without classifier data.
"""

import argparse
import base64
import hashlib
import json
import struct
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

if __package__:
    from . import scene
else:
    import scene

SCANNER = Path(__file__).resolve().parents[1] / "web/src/scanner.js"
# One process pins the same scanner implementation for the entire experiment.
# Each message contains width, height, reset flag (little endian), then RGBA.
# No simulated ground truth crosses this boundary.
BRIDGE = r"""
import {readSync} from 'node:fs';
import {pathToFileURL} from 'node:url';
const {MultiFrameScanner, rgbaToLuma} = await import(pathToFileURL(process.argv[1]));
const scanner = new MultiFrameScanner(+process.argv[2], +process.argv[3] || undefined);
console.log(JSON.stringify({target: scanner.targetFrames}));
function read(buffer) {
  let n = 0;
  while (n < buffer.length) {
    const got = readSync(0, buffer, n, buffer.length - n);
    if (!got) {
      if (n) throw Error('incomplete frame');
      return false;
    }
    n += got;
  }
  return true;
}
const header = Buffer.alloc(12);
let rgba = Buffer.alloc(0);
while (read(header)) {
  const w = header.readUInt32LE(0), h = header.readUInt32LE(4);
  if (header.readUInt32LE(8)) scanner.reset();
  if (rgba.length !== w*h*4) rgba = Buffer.alloc(w*h*4);
  if (!read(rgba)) throw Error('missing frame');
  const start = performance.now();
  const result = scanner.pushFrame(rgbaToLuma(rgba,w,h),w,h,rgba);
  const ms = performance.now() - start;
  const {detected,acceptable,locked,progress,guidance,method,corners,
         edgeResidualCells,pxPerCell,framesUsed,recoveredNormalized} = result;
  const pixels = locked ? Buffer.from(recoveredNormalized.map(Math.round)).toString('base64') : null;
  await new Promise(done=>process.stdout.write(JSON.stringify({detected,acceptable,locked,progress,guidance,method,
    corners,edgeResidualCells,pxPerCell,framesUsed,ms,pixels})+'\n', done));
}
"""


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def correlation(a, b):
    if a.std() == 0 or b.std() == 0:
        return None
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


def tile_centered(a):
    blocks = a.reshape(len(a) // 3, 3, len(a) // 3, 3)
    return blocks - blocks.mean((1, 3), keepdims=True)


def attempt(node, p, out, level, seed, limit, phone=False, cap=1920, turns=0):
    started = time.perf_counter()
    frames = []
    recovered = None
    for i in range(limit):
        image, truth = scene.render(np.rot90(p, turns), seed, level, i, phone)
        if image.shape[0] > cap:
            size = (round(image.shape[1] * cap / image.shape[0]), cap)
            truth = (truth + 0.5) * np.array(size) / image.shape[1::-1] - 0.5
            image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        h, w = image.shape[:2]
        rgba = cv2.cvtColor(image, cv2.COLOR_BGR2RGBA)
        node.stdin.write(struct.pack("<III", w, h, i == 0))
        node.stdin.write(memoryview(rgba))
        node.stdin.flush()
        f = json.loads(node.stdout.readline())
        pixels = f.pop("pixels")
        f["frame"] = i
        f["true_corners"] = truth.tolist()
        if "corners" in f:
            distance = np.linalg.norm(truth - f["corners"], axis=1)
            pitch = np.linalg.norm(
                truth - np.roll(truth, 1, axis=0), axis=1
            ).mean() / len(p)
            f["corner_error_cells"] = float(distance.mean() / pitch)
        frames.append(f)
        if f["locked"]:
            recovered = np.frombuffer(base64.b64decode(pixels), np.uint8).reshape(
                p.shape
            )
            break

    locked = recovered is not None
    entry = {
        "level": level,
        "seed": seed,
        "print_turns": turns,
        "locked": locked,
        "png": None,
        "elapsed_ms": (time.perf_counter() - started) * 1000,
        "scan_ms": sum(f["ms"] for f in frames),
        "frames": frames,
        "frames_used": frames[-1].get("framesUsed", 0),
        "mae": None,
        "correlation": None,
        "tile_correlation": None,
        "corner_error_cells": None,
    }
    if locked:
        name = f"{level}_{seed}.png"
        temp = out / (name + ".tmp.png")
        if not cv2.imwrite(str(temp), recovered):
            raise OSError(f"could not save {temp}")
        temp.replace(out / name)
        accepted = [f for f in frames if f.get("acceptable")][-entry["frames_used"] :]
        entry.update(
            png=name,
            mae=float(np.abs(recovered.astype(float) - p).mean()),
            correlation=correlation(p, recovered),
            corner_error_cells=float(
                np.mean([f["corner_error_cells"] for f in accepted])
            ),
        )
        if len(p) % 3 == 0:
            entry["tile_correlation"] = correlation(
                tile_centered(p), tile_centered(recovered)
            )
    return entry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--seed", type=int, default=1800)
    parser.add_argument("--count", type=int, default=15)
    parser.add_argument("--phone", action="store_true")
    parser.add_argument("--rotate", action="store_true")
    parser.add_argument("--cap", type=int, default=1920)
    levels = ["easy", "ordinary", "stress"]
    parser.add_argument("--levels", nargs="+", choices=levels, default=levels)
    parser.add_argument(
        "--frames", type=int, help="override the web scanner's target burst length"
    )
    parser.add_argument(
        "--max-frames", type=int, help="stop after this many shots (default target + 3)"
    )
    args = parser.parse_args()
    counts = (args.count, args.frames, args.max_frames)
    if args.seed < 0 or any(n is not None and n < 1 for n in counts):
        parser.error("seed must be nonnegative and counts must be positive")
    cv2.setNumThreads(2)
    p = cv2.imread(str(args.model), cv2.IMREAD_UNCHANGED)
    if p is None or p.dtype != np.uint8 or p.ndim != 2 or len(p) != p.shape[1]:
        parser.error("expected a square 8-bit grayscale model")
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    report = {
        "model": str(args.model),
        "model_sha256": digest(args.model),
        "size": len(p),
        "scanner_sha256": digest(SCANNER),
        "scene_sha256": digest(scene.__file__),
        "inference_sha256": digest(SCANNER.with_name("inference.js")),
        "phone": args.phone,
        "cap": args.cap,
        "rotate": args.rotate,
        "seed": args.seed,
        "count": args.count,
        "levels": args.levels,
        "notes": (
            "Synthetic JPEGs only. scan_ms includes RGBA conversion to luma and pushFrame in Node. "
            "elapsed_ms includes rendering and transport. MAE and correlations compare recovered "
            "PNG bytes with original model bytes. Tile correlation removes each 3x3 tile mean. "
            "Corner error is averaged over frames used for lock, divided by true mean cell pitch."
        ),
        "attempts": [],
        "summary": {},
    }
    command = [
        "node",
        "--input-type=module",
        "-e",
        BRIDGE,
        str(SCANNER),
        str(len(p)),
        str(args.frames or 0),
    ]
    with subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as node:
        target = json.loads(node.stdout.readline())["target"]
        if digest(SCANNER) != report["scanner_sha256"]:
            raise RuntimeError("scanner changed during startup")
        limit = args.max_frames or target + 3
        report.update(target_frames=target, max_frames=limit)
        for level in args.levels:
            summary = report["summary"][level] = {"attempts": 0, "locks": 0}
            for seed in range(args.seed, args.seed + args.count):
                row = attempt(
                    node,
                    p,
                    out,
                    level,
                    seed,
                    limit,
                    args.phone,
                    args.cap,
                    seed % 4 if args.rotate else 0,
                )
                report["attempts"].append(row)
                summary["attempts"] += 1
                summary["locks"] += int(row["locked"])
                temp = out / "report.json.tmp"
                temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
                temp.replace(out / "report.json")
                print(
                    level,
                    seed,
                    "locked" if row["locked"] else "miss",
                    len(row["frames"]),
                    "frames",
                    round(row["elapsed_ms"]),
                    "ms",
                    flush=True,
                )
    print(json.dumps(report["summary"]))


if __name__ == "__main__":
    main()
