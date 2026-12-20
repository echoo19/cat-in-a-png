# Train and reproduce

The [training code](physical/train.py) optimizes the grayscale values directly. A straight-through rounding step, projection around a fixed portrait and simulated capture noise make the result printable. [Method and layer shapes](../docs/methodology.md) · [Selection rule](../docs/selection.md) · [Epoch histories](curves) · [Results](../docs/results.md)

## Rebuild the four datasets

Start at the repository root on Linux with Python 3.12. The recorded training environment used PyTorch 2.11, CUDA 12.8 and a 12 GB RTX 4070 Ti. Data preparation uses CPU, curl, several GB of disk space and a network connection unless the source archives are cached. The simulator uses Node 26.

```sh
python -m venv .venv
source .venv/bin/activate
cd training
python -m pip install -r physical/requirements.txt
bash physical/prepare.sh
python index_data.py
```

[Data sources and rules](data_notes.md) cover Microsoft Cats and Dogs, CIFAR-10, Tiny ImageNet and Oxford-IIIT Pet. The fetchers verify archive hashes. If a server throttles downloads, place the matching files in `training/data/` under the names `pets.zip`, `cifar.tar.gz`, `tiny.zip`, `ox_train.parquet` and `ox_test.parquet` before rerunning. The original environments used the exact versions in [requirements.txt](physical/requirements.txt). Use normal Python with assertions enabled.

[index_data.py](index_data.py) compares every prepared image with the [manifest](splits.csv). It contains 60,141 candidate training examples, 3,150 validation images, 3,150 held-out test images and 3,645 separate Oxford test images. The two small [sample archives](../examples) contain the first 16 training and 100 test examples per Microsoft class, using the same preprocessing. The full image collections stay with their providers. The [screening records](audits) and [example credits](../docs/sources.md) document excluded images and reserved demo subjects.

## Train the model

Stay in `training/`. Run the base model, then refine it using simulated recoveries. Checkpoint selection uses validation data. Training resumes from the most recent completed epoch in `artifacts/physical/<run>/`.

```sh
python physical/run.py configs/inset.json
if cmp -s artifacts/physical/inset/best.png calibration/parent.png; then
    cp -R calibration/teach calibration/tune artifacts/physical/inset/
else
    bash physical/calibrate.sh inset
fi
python physical/run.py configs/insetPlus.json
```

The release used base epoch 112 of 114 and refinement epoch 19 of 30. CUDA trajectories may vary. The archived 44 training and eight validation captures match the supplied parent and development scanner. Fresh calibration uses the later scanner, so treat it as a new run. Compare your `artifacts/physical/insetPlus/best.png` with [the release](../cat.png). The released [checkpoint](checkpoint.pt) contains the selected float shadow, configuration and validation row. It is optional for all inference.

To reproduce the matched unconstrained and photo-only controls, run `python physical/run.py configs/v4free.json configs/v4photo.json`.

## Evaluate the released model without retraining

After data preparation, return to the repo root for the [CPU verification commands](../docs/proof.md). To repeat the optical simulation, stay in `training/` and use an empty output directory. The benchmark uses the same JavaScript [scanner](web/src/scanner.js) as the demonstration. This is a synthetic experiment.

```sh
d=artifacts/physical/replay
mkdir -p "$d"
cp ../cat.png "$d/best.png"
cp checkpoint.pt "$d/best.pt"
cp calibration/{target.png,manifest.json} "$d/"
cp configs/insetPlus.json "$d/config.json"
python physical/optical_eval.py "$d/best.png" "$d/confirm" --seed 7900 --count 30 --phone --rotate
python physical/bench.py replay --split test --seed 19000 --folder "$d/confirm" --device cpu
```

Use `python physical/ablate.py replay --split test` on CUDA for the [extended interventions](../docs/ablations/interventions.csv). The optical benchmark loads the checkpoint to score the float control separately. All reconstructed classifiers use only the recovered bytes.
