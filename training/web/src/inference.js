/**
 * Zero-dependency browser-native neural network inference engine.
 *
 * Strictly parameter-free operations: contains ZERO trained weights, ZERO biases,
 * ZERO fallback classifiers, and ZERO external dependencies. All learned parameters
 * come exclusively from the user-supplied grayscale pixel array (scanned from paper
 * or loaded from a lossless PNG).
 *
 * Supports:
 *  - Physical v3 tile-packed architectures (GELU + 4-channel 36-weight 98.5% centering)
 *  - Physical v2 tile-packed architectures (ReLU + per-tile 90% centering)
 *  - Preserved Digital v1 1024x1024 architecture (exact backward compatibility)
 *  - Marker-free last-layer orientation solver (zero reference image!)
 */

export const PHYSICAL_WIDTHS = {
  144: [16, 16, 16, 16, 16, 28, 28],
  168: [16, 16, 20, 20, 24, 24, 44],
  192: [16, 16, 20, 20, 24, 36, 48],
  240: [16, 20, 28, 28, 36, 40, 56],
};

export const DEFAULT_PHYSICAL_SPEC = {
  family: "physical_v4",
  arch: "v4",
  side: 192,
  tile: 3,
  inputSize: 64,
  widths: PHYSICAL_WIDTHS[192],
  poolAfter: [0, 2, 4],
  stemRowSwap: true,
  alphaFirst: 0.99,
  alphaRest: 0.985,
  centerMode: "group4_36",
  activation: "gelu",
  logitScale: 8.0,
  classes: ["cat", "not_cat"],
};

export const DIGITAL_V1_SPEC = {
  family: "digital_v1",
  side: 1024,
  inputSize: 80,
  channels: [32, 32, 96, 96, 120, 120, 224, 224],
  keep: 0.01,
  logitScale: 4.0,
  classes: ["cat", "dog"],
};

export function specForSide(side, override = null) {
  if (side === 1024) return { ...DIGITAL_V1_SPEC };
  if (PHYSICAL_WIDTHS[side]) {
    // Derive explicit architecture defaults cleanly so partial overrides never silently inherit v4 flags
    const arch =
      override?.arch ||
      (override?.family === "physical_v2"
        ? "v2"
        : override?.family === "physical_v3"
        ? "v3"
        : "v4");
    const archDefaults =
      arch === "v2"
        ? { family: "physical_v2", arch: "v2", stemRowSwap: false, alphaFirst: 0.99, alphaRest: 0.9, centerMode: "tile9", activation: "relu" }
        : arch === "v3"
        ? { family: "physical_v3", arch: "v3", stemRowSwap: false, alphaFirst: 0.99, alphaRest: 0.985, centerMode: "group4_36", activation: "gelu" }
        : { family: "physical_v4", arch: "v4", stemRowSwap: true, alphaFirst: 0.99, alphaRest: 0.985, centerMode: "group4_36", activation: "gelu" };
    return {
      ...DEFAULT_PHYSICAL_SPEC,
      ...archDefaults,
      ...(override || {}),
      side,
      widths: (override && override.side === side && override.widths) || PHYSICAL_WIDTHS[side],
    };
  }
  throw new Error(`Unsupported model grid side ${side}×${side}`);
}

/** Exact GELU matching PyTorch F.gelu (exact erf formulation) */
function erfApprox(x) {
  const sign = x < 0 ? -1 : 1;
  const ax = Math.abs(x);
  const t = 1.0 / (1.0 + 0.3275911 * ax);
  const y =
    1.0 -
    ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t +
      0.254829592) *
      t *
      Math.exp(-ax * ax);
  return sign * y;
}

const INV_SQRT2 = 0.7071067811865475;
function gelu(x) {
  return 0.5 * x * (1.0 + erfApprox(x * INV_SQRT2));
}

export function softmax2(l0, l1) {
  const m = l0 > l1 ? l0 : l1;
  const e0 = Math.exp(l0 - m);
  const e1 = Math.exp(l1 - m);
  const s = e0 + e1;
  return [e0 / s, e1 / s];
}

// ============================================================================
// Marker-Free Automatic Orientation Solver (exact match to physical/orientation.py)
// Uses ONLY generic final-layer tile contrast — ZERO reference photograph!
// ============================================================================

/** Rotate a square side×side buffer by `turns` counterclockwise 90° steps (matches np.rot90). */
export function rotateSquarePixelsCCW(pixels, side, turns) {
  const k = ((turns % 4) + 4) % 4;
  const out = pixels instanceof Uint8Array ? new Uint8Array(pixels.length) : new Float32Array(pixels.length);
  if (k === 0) {
    out.set(pixels);
    return out;
  }
  for (let y = 0; y < side; y++) {
    const dstRow = y * side;
    for (let x = 0; x < side; x++) {
      let sx, sy;
      if (k === 1) {
        sx = side - 1 - y;
        sy = x;
      } else if (k === 2) {
        sx = side - 1 - x;
        sy = side - 1 - y;
      } else {
        sx = y;
        sy = side - 1 - x;
      }
      out[dstRow + x] = pixels[sy * side + sx];
    }
  }
  return out;
}

/**
 * Signed agreement between final-layer filters with unit-L2 per-tile normalization.
 * Exact match to physical/orientation.py::class_score.
 */
export function orientationClassScore(pixels, side, widths = null) {
  const wArr = widths || PHYSICAL_WIDTHS[side];
  if (!wArr || wArr.length < 2) return 0;
  const inputs = wArr[wArr.length - 2];
  const outputs = wArr[wArr.length - 1];
  const tilesPerSide = side / 3;
  const totalTiles = tilesPerSide * tilesPerSide;
  const count = outputs * inputs;
  const startTile = totalTiles - count;

  const halfOut = outputs >> 1;
  const vecLen = inputs * 9;
  const contrast = new Float64Array(vecLen);
  const tmp = new Float64Array(9);

  for (let oc = 0; oc < outputs; oc++) {
    const sign = oc < halfOut ? 1.0 : -1.0;
    for (let ic = 0; ic < inputs; ic++) {
      const tileIdx = startTile + oc * inputs + ic;
      const ty = (tileIdx / tilesPerSide) | 0;
      const tx = tileIdx - ty * tilesPerSide;
      const baseY = ty * 3;
      const baseX = tx * 3;

      let mean = 0.0;
      for (let ky = 0; ky < 3; ky++) {
        const r = (baseY + ky) * side + baseX;
        for (let kx = 0; kx < 3; kx++) {
          const v = pixels[r + kx];
          tmp[ky * 3 + kx] = v;
          mean += v;
        }
      }
      mean /= 9.0;

      let normSq = 0.0;
      for (let j = 0; j < 9; j++) {
        const c = tmp[j] - mean;
        tmp[j] = c;
        normSq += c * c;
      }
      const invNorm = normSq > 0 ? 1.0 / Math.sqrt(normSq) : 0.0;
      const dstBase = ic * 9;
      for (let j = 0; j < 9; j++) {
        contrast[dstBase + j] += sign * tmp[j] * invNorm;
      }
    }
  }

  let dot = 0.0;
  for (let i = 0; i < vecLen; i++) dot += contrast[i] * contrast[i];
  return dot / (inputs * outputs);
}

/**
 * Evaluate all 4 cardinal rotations (0, 90, 180, 270° CCW) and select the upright
 * orientation strictly from final-layer weight structure (no reference image).
 * Apply ONLY to camera scans, never to lossless PNG imports.
 */
export function selectBestOrientation(pixels, side, widths = null) {
  const scores = [0, 0, 0, 0];
  let bestTurns = 0;
  let bestScore = -1;
  let runnerUpScore = -1;

  for (let k = 0; k < 4; k++) {
    const rot = rotateSquarePixelsCCW(pixels, side, k);
    const sc = orientationClassScore(rot, side, widths);
    scores[k] = sc;
    if (sc > bestScore) {
      runnerUpScore = bestScore;
      bestScore = sc;
      bestTurns = k;
    } else if (sc > runnerUpScore) {
      runnerUpScore = sc;
    }
  }

  const ratio = bestScore / Math.max(runnerUpScore, 1e-6);
  const reliable = bestScore >= 2.0 && ratio >= 1.5;

  return {
    pixels: rotateSquarePixelsCCW(pixels, side, bestTurns),
    turnsCCW: bestTurns,
    rotationDegCCW: bestTurns * 90,
    scores,
    bestScore,
    runnerUpScore,
    ratio,
    reliable,
  };
}

/**
 * Unpack physical v2/v3 3x3 non-overlapping tiles from a side x side grayscale
 * pixel array (Uint8Array or Float32Array in [0, 255]) into per-layer kernels.
 */
export function buildPhysicalModel(pixels, specOverride = null) {
  const side = Math.round(Math.sqrt(pixels.length));
  if (side * side !== pixels.length) {
    throw new Error(`Expected square pixel buffer, got length ${pixels.length}`);
  }
  const spec = specForSide(side, specOverride);
  if (spec.family === "digital_v1") {
    return buildDigitalV1Model(pixels);
  }

  const tilesPerSide = side / 3;
  const numTiles = tilesPerSide * tilesPerSide;
  const tiles = new Float32Array(numTiles * 9);

  // v4 interior stem placement: swap pixel rows 0..2 with rows k..k+2 (k = side/4) BEFORE tile extraction!
  const doStemSwap = spec.arch === "v4" || spec.family === "physical_v4" || Boolean(spec.stemRowSwap);
  const swapTileRow = (side >> 2) / 3;

  // Exact match to: w.view(s//3, 3, s//3, 3).permute(0, 2, 1, 3).reshape(-1, 3, 3)
  let tIdx = 0;
  for (let ty = 0; ty < tilesPerSide; ty++) {
    let srcTy = ty;
    if (doStemSwap) {
      if (ty === 0) srcTy = swapTileRow;
      else if (ty === swapTileRow) srcTy = 0;
    }
    const baseY = srcTy * 3;
    for (let tx = 0; tx < tilesPerSide; tx++) {
      const baseX = tx * 3;
      const dst = tIdx * 9;
      for (let ky = 0; ky < 3; ky++) {
        const rowOff = (baseY + ky) * side + baseX;
        for (let kx = 0; kx < 3; kx++) {
          tiles[dst + ky * 3 + kx] = (pixels[rowOff + kx] - 127.5) / 127.5;
        }
      }
      tIdx++;
    }
  }

  const isGroup36 =
    spec.arch === "v4" ||
    spec.arch === "v3" ||
    spec.family === "physical_v4" ||
    spec.family === "physical_v3" ||
    spec.centerMode === "group4_36";
  const layers = [];
  let cIn = 3;
  let startTile = 0;
  const widths = spec.widths;

  for (let i = 0; i < widths.length; i++) {
    const cOut = widths[i];
    const count = cOut * cIn;
    const kernel = new Float32Array(count * 9);

    if (!isGroup36 || i === 0) {
      // Per-tile 3x3 mean subtraction (9 weights): alphaFirst (0.99) for stem, alphaRest (0.90) for v2 hidden
      const alpha = i === 0 ? spec.alphaFirst : spec.alphaRest;
      for (let k = 0; k < count; k++) {
        const src = (startTile + k) * 9;
        let sum = 0.0;
        for (let j = 0; j < 9; j++) sum += tiles[src + j];
        const off = alpha * (sum / 9.0);
        const dst = k * 9;
        for (let j = 0; j < 9; j++) kernel[dst + j] = tiles[src + j] - off;
      }
    } else {
      // v3 hidden layers: group 4 consecutive input-channel 3x3 tiles (36 weights), subtract alphaRest (0.985) * mean36
      const alpha = spec.alphaRest;
      const groupsPerOut = cIn >> 2;
      const totalGroups = cOut * groupsPerOut;
      for (let g = 0; g < totalGroups; g++) {
        const src = (startTile + (g << 2)) * 9;
        let sum = 0.0;
        for (let j = 0; j < 36; j++) sum += tiles[src + j];
        const off = alpha * (sum / 36.0);
        const dst = g * 36;
        for (let j = 0; j < 36; j++) kernel[dst + j] = tiles[src + j] - off;
      }
    }

    layers.push({ cIn, cOut, kernel });
    startTile += count;
    cIn = cOut;
  }

  if (startTile !== numTiles) {
    throw new Error(`Tile count mismatch: consumed ${startTile}, expected ${numTiles}`);
  }

  return {
    family: spec.family,
    spec,
    side,
    parameterCount: side * side,
    pixelsFloat: Float32Array.from(pixels),
    layers,
  };
}

/** Fast 3x3 stride-1 padding-1 zero-padded 2D convolution on CHW Float32Array */
function conv3x3Pad1(input, cIn, h, w, kernel, cOut) {
  const hw = h * w;
  const out = new Float32Array(cOut * hw);

  for (let oc = 0; oc < cOut; oc++) {
    const outBase = oc * hw;
    const kOcBase = oc * cIn * 9;

    for (let ic = 0; ic < cIn; ic++) {
      const inBase = ic * hw;
      const kBase = kOcBase + ic * 9;
      const k00 = kernel[kBase],
        k01 = kernel[kBase + 1],
        k02 = kernel[kBase + 2];
      const k10 = kernel[kBase + 3],
        k11 = kernel[kBase + 4],
        k12 = kernel[kBase + 5];
      const k20 = kernel[kBase + 6],
        k21 = kernel[kBase + 7],
        k22 = kernel[kBase + 8];

      // Fast interior (y = 1..h-2, x = 1..w-2): zero bounds checks!
      for (let y = 1; y < h - 1; y++) {
        const rPrev = inBase + (y - 1) * w;
        const rCurr = inBase + y * w;
        const rNext = inBase + (y + 1) * w;
        const oRow = outBase + y * w;
        for (let x = 1; x < w - 1; x++) {
          out[oRow + x] +=
            input[rPrev + x - 1] * k00 +
            input[rPrev + x] * k01 +
            input[rPrev + x + 1] * k02 +
            input[rCurr + x - 1] * k10 +
            input[rCurr + x] * k11 +
            input[rCurr + x + 1] * k12 +
            input[rNext + x - 1] * k20 +
            input[rNext + x] * k21 +
            input[rNext + x + 1] * k22;
        }
      }

      // Border rows (y = 0 and y = h - 1) and border cols (x = 0 and x = w - 1)
      const borderRows = [0, h - 1];
      for (let bi = 0; bi < 2; bi++) {
        const y = borderRows[bi];
        const oRow = outBase + y * w;
        for (let x = 0; x < w; x++) {
          let acc = 0.0;
          for (let ky = -1; ky <= 1; ky++) {
            const iy = y + ky;
            if (iy < 0 || iy >= h) continue;
            const iRow = inBase + iy * w;
            const kr = kBase + (ky + 1) * 3;
            for (let kx = -1; kx <= 1; kx++) {
              const ix = x + kx;
              if (ix < 0 || ix >= w) continue;
              acc += input[iRow + ix] * kernel[kr + kx + 1];
            }
          }
          out[oRow + x] += acc;
        }
      }
      for (let y = 1; y < h - 1; y++) {
        const oRow = outBase + y * w;
        for (let bx = 0; bx < 2; bx++) {
          const x = bx === 0 ? 0 : w - 1;
          let acc = 0.0;
          for (let ky = -1; ky <= 1; ky++) {
            const iRow = inBase + (y + ky) * w;
            const kr = kBase + (ky + 1) * 3;
            for (let kx = -1; kx <= 1; kx++) {
              const ix = x + kx;
              if (ix < 0 || ix >= w) continue;
              acc += input[iRow + ix] * kernel[kr + kx + 1];
            }
          }
          out[oRow + x] += acc;
        }
      }
    }
  }
  return out;
}

function maxPool2x2(input, c, h, w) {
  const nh = h >> 1;
  const nw = w >> 1;
  const hw = h * w;
  const nhw = nh * nw;
  const out = new Float32Array(c * nhw);
  for (let ch = 0; ch < c; ch++) {
    const inBase = ch * hw;
    const outBase = ch * nhw;
    for (let y = 0; y < nh; y++) {
      const r0 = inBase + (y << 1) * w;
      const r1 = r0 + w;
      const oRow = outBase + y * nw;
      for (let x = 0; x < nw; x++) {
        const x2 = x << 1;
        let m = input[r0 + x2];
        const v1 = input[r0 + x2 + 1];
        if (v1 > m) m = v1;
        const v2 = input[r1 + x2];
        if (v2 > m) m = v2;
        const v3 = input[r1 + x2 + 1];
        if (v3 > m) m = v3;
        out[oRow + x] = m;
      }
    }
  }
  return out;
}

/** Parameter-free GroupNorm (exact population variance + 1e-5) + activation in-place */
function groupNormAndActInPlace(x, c, h, w, groups, activation) {
  const cpg = c / groups;
  const hw = h * w;
  const gSize = cpg * hw;
  const isGelu = activation === "gelu";

  for (let g = 0; g < groups; g++) {
    const start = g * gSize;
    const end = start + gSize;
    let sum = 0.0;
    for (let i = start; i < end; i++) sum += x[i];
    const mean = sum / gSize;
    let sq = 0.0;
    for (let i = start; i < end; i++) {
      const d = x[i] - mean;
      sq += d * d;
    }
    const invStd = 1.0 / Math.sqrt(sq / gSize + 1e-5);
    if (isGelu) {
      for (let i = start; i < end; i++) x[i] = gelu((x[i] - mean) * invStd);
    } else {
      for (let i = start; i < end; i++) {
        const v = (x[i] - mean) * invStd;
        x[i] = v > 0 ? v : 0;
      }
    }
  }
}

/**
 * Run forward pass on an RGB CHW Float32Array (3 * S * S) normalized to [-1, 1].
 * Returns { logits: [l0, l1], scores: [p0, p1], prediction, confidence, elapsedMs }.
 */
export function runInference(modelObj, rgbChwFloat) {
  const t0 = performance.now();
  if (modelObj.family === "digital_v1") {
    return runDigitalV1Inference(modelObj, rgbChwFloat, t0);
  }

  const { spec, layers } = modelObj;
  let h = spec.inputSize;
  let w = spec.inputSize;
  let x = rgbChwFloat;
  const poolSet = new Set(spec.poolAfter);
  const lastIdx = layers.length - 1;

  for (let i = 0; i < layers.length; i++) {
    const { cIn, cOut, kernel } = layers[i];
    x = conv3x3Pad1(x, cIn, h, w, kernel, cOut);
    if (poolSet.has(i)) {
      x = maxPool2x2(x, cOut, h, w);
      h >>= 1;
      w >>= 1;
    }
    const groups = i === lastIdx ? 1 : Math.max(1, cOut >> 2);
    groupNormAndActInPlace(x, cOut, h, w, groups, spec.activation);
  }

  // Final logits: logitScale * spatial-and-channel mean over each half of last channels
  const cLast = layers[lastIdx].cOut;
  const half = cLast >> 1;
  const hw = h * w;
  let s0 = 0.0;
  let s1 = 0.0;
  const halfElems = half * hw;
  for (let i = 0; i < halfElems; i++) s0 += x[i];
  for (let i = halfElems; i < cLast * hw; i++) s1 += x[i];

  const l0 = spec.logitScale * (s0 / halfElems);
  const l1 = spec.logitScale * (s1 / halfElems);
  const scores = softmax2(l0, l1);
  const predIdx = l0 >= l1 ? 0 : 1;

  return {
    logits: [l0, l1],
    scores,
    prediction: spec.classes[predIdx],
    confidence: scores[predIdx],
    elapsedMs: performance.now() - t0,
  };
}

/**
 * Convert an RGBA Uint8ClampedArray (from Canvas getImageData) of size SxS
 * into exact CHW Float32Array normalized via (x - 127.5) / 127.5.
 */
export function rgbaToChwNormalized(rgba, size) {
  const hw = size * size;
  const out = new Float32Array(3 * hw);
  for (let i = 0; i < hw; i++) {
    const p = i << 2;
    out[i] = (rgba[p] - 127.5) / 127.5;
    out[hw + i] = (rgba[p + 1] - 127.5) / 127.5;
    out[2 * hw + i] = (rgba[p + 2] - 127.5) / 127.5;
  }
  return out;
}

// ============================================================================
// Preserved Digital v1 (1024x1024, 1,048,576 weights) exact browser inference
// ============================================================================
export function buildDigitalV1Model(pixels) {
  const spec = DIGITAL_V1_SPEC;
  const w = new Float32Array(1048576);
  for (let i = 0; i < 1048576; i++) w[i] = (pixels[i] - 127.5) / 127.5;

  const layers = [];
  let offset = 0;
  let cIn = 3;
  for (let i = 0; i < spec.channels.length; i++) {
    const cOut = spec.channels[i];
    const k = i === 0 ? 4 : 3;
    const count = cOut * cIn * k * k;
    const raw = w.subarray(offset, offset + count);
    if (i === 0) {
      const kern = new Float32Array(count);
      for (let oc = 0; oc < cOut; oc++) {
        for (let ic = 0; ic < cIn; ic++) {
          const base = (oc * cIn + ic) * 16;
          let sum = 0;
          for (let j = 0; j < 16; j++) sum += raw[base + j];
          const off = (1 - spec.keep) * (sum / 16);
          for (let j = 0; j < 16; j++) kern[base + j] = raw[base + j] - off;
        }
      }
      layers.push({ cIn, cOut, k: 4, kernel: kern });
    } else {
      const kern = new Float32Array(count);
      const groups = cIn >> 2;
      for (let oc = 0; oc < cOut; oc++) {
        for (let ky = 0; ky < 3; ky++) {
          for (let kx = 0; kx < 3; kx++) {
            const ohwiBase = ((oc * 3 + ky) * 3 + kx) * cIn;
            for (let g = 0; g < groups; g++) {
              const gBase = ohwiBase + (g << 2);
              const mean =
                (raw[gBase] + raw[gBase + 1] + raw[gBase + 2] + raw[gBase + 3]) * 0.25;
              const off = (1 - spec.keep) * mean;
              for (let j = 0; j < 4; j++) {
                const ic = (g << 2) + j;
                kern[(oc * cIn + ic) * 9 + ky * 3 + kx] = raw[gBase + j] - off;
              }
            }
          }
        }
      }
      layers.push({ cIn, cOut, k: 3, kernel: kern });
    }
    offset += count;
    cIn = cOut;
  }

  const headRaw = w.subarray(offset, offset + 2 * cIn);
  const head = new Float32Array(2 * cIn);
  const hGroups = cIn >> 2;
  for (let oc = 0; oc < 2; oc++) {
    for (let g = 0; g < hGroups; g++) {
      const base = oc * cIn + (g << 2);
      const mean =
        (headRaw[base] + headRaw[base + 1] + headRaw[base + 2] + headRaw[base + 3]) * 0.25;
      const off = (1 - spec.keep) * mean;
      for (let j = 0; j < 4; j++) head[base + j] = headRaw[base + j] - off;
    }
  }

  return {
    family: "digital_v1",
    spec,
    side: 1024,
    parameterCount: 1048576,
    pixelsFloat: Float32Array.from(pixels),
    layers,
    head,
  };
}

function forwardDigitalV1Single(modelObj, rgbChw) {
  const { layers, head } = modelObj;
  let h = 80,
    w = 80;
  const stem = layers[0];
  const nh = 40,
    nw = 40;
  let x = new Float32Array(stem.cOut * nh * nw);
  for (let oc = 0; oc < stem.cOut; oc++) {
    const oBase = oc * nh * nw;
    for (let ic = 0; ic < 3; ic++) {
      const iBase = ic * h * w;
      const kBase = (oc * 3 + ic) * 16;
      for (let oy = 0; oy < nh; oy++) {
        for (let ox = 0; ox < nw; ox++) {
          let acc = 0;
          const sy = oy * 2 - 1;
          const sx = ox * 2 - 1;
          for (let ky = 0; ky < 4; ky++) {
            const iy = sy + ky;
            if (iy < 0 || iy >= h) continue;
            for (let kx = 0; kx < 4; kx++) {
              const ix = sx + kx;
              if (ix < 0 || ix >= w) continue;
              acc += rgbChw[iBase + iy * w + ix] * stem.kernel[kBase + ky * 4 + kx];
            }
          }
          x[oBase + oy * nw + ox] += acc;
        }
      }
    }
  }
  h = nh;
  w = nw;
  groupNormAndActInPlace(x, 32, h, w, 4, "gelu");

  for (let i = 1; i < layers.length; i++) {
    const L = layers[i];
    x = conv3x3Pad1(x, L.cIn, h, w, L.kernel, L.cOut);
    if (i === 2 || i === 4 || i === 6) {
      x = maxPool2x2(x, L.cOut, h, w);
      h >>= 1;
      w >>= 1;
    }
    groupNormAndActInPlace(x, L.cOut, h, w, L.cOut >> 3, "gelu");
  }

  const cLast = 224;
  const hw = h * w;
  const gap = new Float32Array(cLast);
  for (let c = 0; c < cLast; c++) {
    let s = 0;
    const base = c * hw;
    for (let j = 0; j < hw; j++) s += x[base + j];
    gap[c] = s / hw;
  }

  let l0 = 0,
    l1 = 0;
  for (let c = 0; c < cLast; c++) {
    l0 += gap[c] * head[c];
    l1 += gap[c] * head[cLast + c];
  }
  return [4 * l0, 4 * l1];
}

function flipHorizontalChw(chw, h, w) {
  const hw = h * w;
  const out = new Float32Array(3 * hw);
  for (let c = 0; c < 3; c++) {
    const base = c * hw;
    for (let y = 0; y < h; y++) {
      const row = base + y * w;
      for (let x = 0; x < w; x++) out[row + x] = chw[row + (w - 1 - x)];
    }
  }
  return out;
}

function runDigitalV1Inference(modelObj, rgbChw, t0) {
  const a = forwardDigitalV1Single(modelObj, rgbChw);
  const b = forwardDigitalV1Single(modelObj, flipHorizontalChw(rgbChw, 80, 80));
  const l0 = 0.5 * (a[0] + b[0]);
  const l1 = 0.5 * (a[1] + b[1]);
  const scores = softmax2(l0, l1);
  const predIdx = l0 >= l1 ? 0 : 1;
  return {
    logits: [l0, l1],
    scores,
    prediction: modelObj.spec.classes[predIdx],
    confidence: scores[predIdx],
    elapsedMs: performance.now() - t0,
  };
}
