# What survived the print simulation?

The deployed network scored **2,688/3,150 (85.33%)** after loading its PNG in a clean CPU process. This is a balanced test of domestic cats against varied other subjects. Of 1,575 cats it recognized 1,242. Of 1,575 negatives it rejected 1,446.

All three physical-model experiments below use the same v4 topology, screened training split and 144-epoch budget. Checkpoints were selected using validation data. The last two have the same portrait constraint. The middle model received query augmentation only. The release also experienced weight degradation. For the simulated comparison, both models locked on exactly the same 27 of 30 ordinary scenes.

| Training | Digital test | Simulated scan only | Simulated scan and distorted query |
|---|---:|---:|---:|
| Unconstrained floating point | 90.38% | — | — |
| Photo and byte rounding | 87.94% | 71.68% | 65.41% |
| **Released robust photo** | **85.33%** | **83.85%** | **79.36%** |

Robust training cost 2.60 percentage points of clean accuracy relative to the photo-only model. It gained 12.18 points after ordinary simulated scanning, with a 13.95-point advantage when both inputs were degraded. The unconstrained baseline is a floating-point control without a printable portrait. For curiosity, clipping and rounding that model to bytes gave 90.03%. Its separate weight perturbations in free.json are synthetic grid tests, outside the optical comparison.

## What each measurement means

| Scene | Locks | Clean queries, mean | Median | Worst | Distorted queries, mean |
|---|---:|---:|---:|---:|---:|
| Easy | 30/30 | 84.96% | 85.27% | 79.68% | 80.70% |
| Ordinary | 27/30 | 83.85% | 84.60% | 79.68% | 79.36% |
| Stress | 25/30 | 63.85% | 62.95% | 50.19% | 60.55% |

These means are **conditional on obtaining a model**. Each accepted camera burst produces one network used unchanged for all 3,150 queries. The original PNG with distorted queries scored 81.27%. Query distortion uses one fixed draw per subject, independent of the training augmentations and the weight simulation, with approximate framing, projective warp, white borders, blur, shading, noise and JPEG. The query simulation begins with the 64-pixel thumbnail. The weight simulation renders the full sheet. Only the separate browser trials exercise the live interface with both complete PDF pages.

The ordinary recoveries differed from the original by 17.24 gray levels on average. Mean correlation after subtracting each tile mean was 0.958. Mean corner error was 0.162 cells. Recovered networks agreed with the clean network on 91.28% of decisions. Full [per-burst table](evidence/insetPlus_trials.csv) and [scan report](evidence/insetPlus_scanner.json) include misses. These 30 trials per condition cover a synthetic family and share base seeds across severity levels. They are not estimates of a phone’s real-world success rate.

![Individual synthetic recoveries](robustness_plots/simulated_scans.png)

## Test composition and bias

| Source | Cats | Others | Cat recall | Specificity | Balanced accuracy |
|---|---:|---:|---:|---:|---:|
| Microsoft | 1,000 | 750 | 81.80% | 91.20% | 86.50% |
| CIFAR-10 | 500 | 288 | 78.00% | 86.46% | 82.23% |
| Tiny ImageNet | 75 | 537 | 45.33% | 95.53% | 70.43% |
| Separate Oxford test | 1,169 | 2,476 | 73.99% | 91.24% | 82.62% |

The primary score pools the first three sources. The unweighted mean of their balanced accuracies is **79.72%**. Source alone is predictive. Always answering cat for Microsoft and CIFAR and other for Tiny would get 64.67% overall. The poor Tiny cat recall is especially important. This model is useful for the defined benchmark and remains fallible on unfamiliar photos.

The preserved 1,024² digital classifier correctly classified 1,836/2,000 Microsoft cats and dogs (91.80%). That task, architecture, and training distribution differ. For a paired sensitivity check on the same 200 Microsoft validation subjects, the old model went from 92.5% to 52.0% under a half-grid-cell horizontal shift. The new model went from 85.0% to 72.5%. At 0.08° rotation the old and new scores were 51.0% and 84.5%. A grid cell spans different physical distances in the two models.

## What carries the classification signal?

The physical model's float shadow scored 85.08%. Exact rounding, lossless PNG loading and the standalone verifier all gave 85.33%. The clean process kept only the inference and verifier scripts, PNG and test array in its working directory and denied Python socket operations. Direct and folded logits differed by at most 0.00000334 on the synthetic verifier batch. All 36,864 derivatives were nonzero. A bijection check covers every pixel exactly once.

The untouched portrait gave 50.0%, as did a flat raster. A random permutation gave 49.65%. Removing the target and using only the learned residual about midgray gave 49.46%. A high-pass image after subtraction of a 25-pixel box blur retained 79.84%. Considerable low-frequency structure can be removed. That finding limits any claim that every recognizable feature of the cat is essential.

Clearing the bottom three bits gave 85.08%, clearing four gave 82.92%, and clearing six gave 60.63%. The bottom four bits alone gave 48.79%. The 294,912 raw bits are an upper bound on the numerical representation. The 27,127-byte PNG uses all 256 gray levels, with marginal histogram entropy of 7.69 bits per pixel. None of these numbers measures an independent reliable payload through paper. See [all interventions](ablations/interventions.csv).

## Demonstration

[Predictions](predictions.csv) cover all 23 candidates. The main score uses the square crop and JPEG settings in the combined PDF. The uncropped column uses the original downloadable photograph. For each image we applied 16 query variants per recovered network. Joint scores pool successful locks, with separate severity columns. The white cat, first kitten and rabbit are clean classification errors. The original six recommended subjects were curated. The five-page PDF uses the first four. Their performance cannot estimate generalization.

**Physical evidence is pending.** No printer, real iPhone, or Safari camera was used in this evaluation.
