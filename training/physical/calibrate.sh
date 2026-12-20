#!/usr/bin/env bash
# Use only the development seeds, never the held-out camera trials.
set -eu
base=artifacts/physical/$1
python physical/optical_eval.py "$base/best.png" "$base/teach" --seed 3250 --count 44 --levels ordinary --phone --rotate
python physical/optical_eval.py "$base/best.png" "$base/tune" --seed 1290 --count 8 --levels ordinary --phone --rotate
