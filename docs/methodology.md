# What the paper carries

The model is a grayscale portrait by construction. During optimization the classifier must stay close to a deliberately chosen cat portrait. The scanner estimates a new, noisy set of weights from reflected light. It has no reference portrait, separate decoder, lookup table or learned state. A good scan need not reproduce the original bytes.

## From a byte to a dot product

There are 36,864 **independent scalar positions** in the 192 × 192 lossless grayscale PNG. The same formula applies everywhere. For intensity p the signed weight is (p − 127.5) / 127.5. An RGB query photograph is oriented using EXIF and resized to 64 × 64 with bicubic interpolation in Python. Apply the same normalization to each RGB component. A rectified camera crop approximates that query.

1. Swap the three rows starting at row zero with those starting at height / 4, using zero-based indices. The swap moves the first filters off the exposed print edge. It is fixed for any image of this architecture.
2. Traverse 3 × 3 tiles left to right, then top to bottom. Every tile contains one spatial filter. Each output channel takes one tile for each input channel in order. Repeat through the layers below.
3. For each dot product, take a zero-padded 3 × 3 patch. Subtract 99% of the nine-element mean per color in the first layer. Elsewhere subtract 98.5% of the mean of each consecutive block of four input channels and their 36 spatial values. Multiply by the original signed weights and sum. This conditioning suppresses slow brightness variation.
4. Apply the indicated max pool (2 × 2, stride 2), then group normalization with population variance and epsilon 0.00001, then exact GELU. There are no biases, affine normalization parameters, running statistics or external features.
5. Average over spatial positions and the first versus second half of final channels. Multiply each average by eight. These two logits are ordered cat, other. A larger cat logit favors a domestic cat. Softmax scores are model outputs, without probability calibration.

| Layer | Channels | Scalars | Pool | Normalization groups |
|---|---|---:|---|---:|
| 1 | 3 → 16 | 432 | yes | 4 |
| 2 | 16 → 16 | 2,304 | no | 4 |
| 3 | 16 → 20 | 2,880 | yes | 5 |
| 4 | 20 → 20 | 3,600 | no | 5 |
| 5 | 20 → 24 | 4,320 | yes | 6 |
| 6 | 24 → 36 | 7,776 | no | 9 |
| 7 | 36 → 48 | 15,552 | no | 1 |

For a group of m elements let H = I − α 11ᵀ/m. Symmetry gives wᵀ(Hx) = (Hw)ᵀx. Browser inference conditions the filters once. The independent Python verifier calculates both sides. H retains a fraction 1 − α of the constant mode, so it is invertible. The numerical inspector shows original signed parameters, before this linear operation. The PDF repeats samples to print larger constant cells. Printer dots and camera sensor pixels are not additional parameters.

## Optimization

We resized [AdinaVoicu’s CC0 photograph](https://commons.wikimedia.org/wiki/File:Tabby_cat_with_blue_eyes-3336579.jpg), adjusted tone and darkened the perimeter to leave a strong natural transition to white paper. Training optimizes a real-valued shadow in byte units. The forward pass rounds it to bytes, with a straight-through surrogate derivative. After each AdamW step, decay the displacement from the portrait and project each value into its allowed interval and [0,255]. We smooth the gradient by mixing it with a 3 × 3 local average. The penalty is stronger in smooth areas. The radius is round(16 × s), where s = 1 + 0.78 × (clip(0.38 + local standard deviation / 19, 0.38, 1.5) − 1). The 9 × 9 local statistic is computed on the tone-adjusted target. Rows 48–50 use radius 27. These rows contain the first 48 filters and 16 second-layer filters. The target is needed only for training and comparisons.

One training example is a query. A simulated scan affects the entire model shared across a minibatch. Independently augment queries with random affine and perspective distortions, reflections, partial paper margins, blur, color and lighting. With probability 0.85 also transform all weights using a randomized channel that approximates residual shifts, smooth distortions, lens error, blur, paper leakage at the perimeter, sensor noise, tone changes and percentile stretching. Ramp the corruption over the first part of training. Optimize cross entropy with 0.04 label smoothing. We keep float32 shadow values and use BF16 autocast on CUDA.

The second stage measures structured residuals from 44 simulated tilted prints run through the actual JavaScript scanner. On 75% of corrupted batches, use one measured recovery plus a random locally smoothed, gain-adjusted displacement from its parent and small noise. The local approximation is bounded to ±5 levels from the parent. Eight separate simulated development captures contribute to checkpoint selection. The selected model has no training residuals or calibration constants at inference. Every evaluation scan is freshly reconstructed.

## Physical simulation

A Letter sheet has a 185 mm square centred on it. Each 0.964 mm cell spans about 11.4 printer dots at 300 dpi. The independent scene simulator uses integral replication, dot gain, an angled screen, spread, tilt, a bowed surface, radial distortion, desk texture, exposure, shadows, tint, blur, noise and JPEG. Each scene holds the print and lighting fixed while pose and capture noise fluctuate. Six accepted frames form a recovery. We allow up to nine frames per trial. Each trial begins with an empty scanner. We rotate the print by a quarter turn times seed modulo four. Camera arrays are 1080 × 1920 for the final comparison.

| Setting | Tilt | Bow | Gaussian blur in sensor pixels | JPEG quality |
|---|---:|---:|---:|---:|
| Easy | 1–6° | 0–0.30 mm | 0.48–0.69 | 93–97 |
| Ordinary | 5–18° | 0.15–1.5 mm | 0.62–1.03 | 82–94 |
| Stress | 17–31° | 1.5–4 mm | 0.9–1.55 | 63–85 |

These are chosen parameter ranges. The simulator keeps the full square in view and can back the camera away to fit it. It cannot establish performance on a printer or phone. Captures first go through the same JavaScript geometry, rectification, per-frame percentile normalization, averaging, final percentile stretch and byte rounding as the application. The simulator's true corners are used only for scoring.

For orientation, mean-center and L2 normalize each of the last layer’s 3 × 3 filters for a diagnostic calculation. Add the resulting vectors across the first 24 output channels and subtract the last 24, retaining the input channel axis. Divide the squared norm by 36 × 48. Structured class filters tend to agree more in the correct orientation. Try four rotations and require a best score at least 2 and a ratio at least 1.5 to the runner up. This heuristic can reject valid captures or admit unrelated images. It cannot authenticate the paper. Only the orientation is applied to the actual recovered bytes.

## Related work

[Expectation over transformations](https://proceedings.mlr.press/v80/athalye18b.html) motivates averaging a loss across physical views. [StegaStamp](https://www.matthewtancik.com/stegastamp) illustrates the difficulty of a print channel. This experiment directly uses its analog output as CNN parameters. [Joshi and colleagues](https://pmc.ncbi.nlm.nih.gov/articles/PMC7235046/) studied weight noise in analog storage. [Quant-Noise](https://arxiv.org/abs/2004.07320) and [quantization-aware training](https://arxiv.org/abs/1712.05877) inform the training strategy. [Group normalization](https://arxiv.org/abs/1803.08494) avoids any stored statistics. No priority claim is made.
