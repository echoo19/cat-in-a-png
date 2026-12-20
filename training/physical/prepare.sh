#!/usr/bin/env bash
set -eu
mkdir -p data artifacts/physical
python prepare.py
python physical/cifar_fetch.py
python physical/tiny.py
python physical/dataset.py --full
python physical/clean.py
python physical/oxford.py
python physical/screen.py
