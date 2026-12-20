import { selectBestOrientation } from "./inference.js";

/**
 * Pure zero-dependency JavaScript markerless optical scanner & perspective rectifier.
 *
 * Strictly generic computer vision: ZERO reference photograph, ZERO QR codes,
 * ZERO barcodes, ZERO fiducial markers, ZERO external libraries or WASM.
 *
 * Pipeline:
 *  1. Fast integral-image adaptive + Otsu dark-interior quad detector (320px working res).
 *  2. Full-resolution subpixel 4-edge scanline profiling + Huber-IRLS straight line fitting
 *     + smooth quadratic edge-bow estimation (Coons correction for lens distortion / curved paper).
 *  3. Exact 8-DOF homography + Coons bow offset + 3x3 inner-50%-core cell sampling.
 *  4. Multi-frame quality-gated averaging + generic p1..p99 uint8 tone stretch + marker-free
 *     final-layer orientation solver (zero reference photo).
 */

export function rgbaToLuma(rgba, width, height) {
  const n = width * height;
  const luma = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const p = i << 2;
    // Rec.709 luminance
    luma[i] = 0.2126 * rgba[p] + 0.7152 * rgba[p + 1] + 0.0722 * rgba[p + 2];
  }
  return luma;
}

export function orderCornersUpright(pts) {
  // Polar-angle cyclic sort around centroid -> guarantees 4 distinct vertices in exact
  // clockwise screen-space order [TL, TR, BR, BL] even for 45°-rotated or tilted quads!
  let cx = 0, cy = 0;
  for (let i = 0; i < 4; i++) {
    cx += pts[i][0];
    cy += pts[i][1];
  }
  cx *= 0.25;
  cy *= 0.25;

  const sorted = pts
    .map((p) => [p[0], p[1]])
    .sort((a, b) => Math.atan2(a[1] - cy, a[0] - cx) - Math.atan2(b[1] - cy, b[0] - cx));

  let tlIdx = 0;
  let minSum = Infinity;
  for (let i = 0; i < 4; i++) {
    const s = sorted[i][0] + sorted[i][1];
    if (s < minSum) {
      minSum = s;
      tlIdx = i;
    }
  }
  return [
    sorted[tlIdx],
    sorted[(tlIdx + 1) % 4],
    sorted[(tlIdx + 2) % 4],
    sorted[(tlIdx + 3) % 4],
  ];
}

function polyArea(pts) {
  let a = 0;
  const n = pts.length;
  for (let i = 0; i < n; i++) {
    const p = pts[i];
    const q = pts[(i + 1) % n];
    a += p[0] * q[1] - q[0] * p[1];
  }
  return Math.abs(a) * 0.5;
}

function cross2(o, a, b) {
  return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
}

function convexHull(pts) {
  if (pts.length <= 3) return pts.slice();
  const sorted = pts.slice().sort((a, b) => (a[0] !== b[0] ? a[0] - b[0] : a[1] - b[1]));
  const lower = [];
  for (let i = 0; i < sorted.length; i++) {
    const p = sorted[i];
    while (lower.length >= 2 && cross2(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) {
      lower.pop();
    }
    lower.push(p);
  }
  const upper = [];
  for (let i = sorted.length - 1; i >= 0; i--) {
    const p = sorted[i];
    while (upper.length >= 2 && cross2(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) {
      upper.pop();
    }
    upper.push(p);
  }
  lower.pop();
  upper.pop();
  return lower.concat(upper);
}

/** Reduce a convex hull polygon to its best 4-vertex approximating quadrilateral */
function hullToQuad(hull) {
  if (hull.length < 4) return null;
  if (hull.length === 4) return hull;
  // Iteratively drop the vertex with smallest triangle area (Visvalingam-Whyatt) until 4 remain.
  // For a convex hull of a photo quad, this cleanly collapses rounded corners to exact 4 vertices!
  const pts = hull.slice();
  while (pts.length > 4) {
    let minIdx = 0;
    let minArea = Infinity;
    const n = pts.length;
    for (let i = 0; i < n; i++) {
      const prev = pts[(i + n - 1) % n];
      const curr = pts[i];
      const next = pts[(i + 1) % n];
      const area = Math.abs(cross2(prev, curr, next)) * 0.5;
      if (area < minArea) {
        minArea = area;
        minIdx = i;
      }
    }
    pts.splice(minIdx, 1);
  }
  return pts;
}

function isConvexQuad(q) {
  let sign = 0;
  for (let i = 0; i < 4; i++) {
    const c = cross2(q[i], q[(i + 1) % 4], q[(i + 2) % 4]);
    if (Math.abs(c) < 1e-6) return false;
    const s = c > 0 ? 1 : -1;
    if (sign === 0) sign = s;
    else if (s !== sign) return false;
  }
  return true;
}

function validateQuad(rawQuad, imgW, imgH, allowRect = false) {
  const q = orderCornersUpright(rawQuad);
  if (!isConvexQuad(q)) return -1;
  const area = polyArea(q);
  const frac = area / (imgW * imgH);
  if (frac < 0.05 || frac > 0.92) return -1;

  const edges = [];
  const lens = [];
  for (let i = 0; i < 4; i++) {
    const e = [q[(i + 1) % 4][0] - q[i][0], q[(i + 1) % 4][1] - q[i][1]];
    edges.push(e);
    lens.push(Math.hypot(e[0], e[1]));
  }
  const minSide = Math.min(...lens);
  if (minSide < Math.min(imgW, imgH) * 0.16) return -1;

  for (let i = 0; i < 4; i++) {
    const prev = edges[(i + 3) % 4];
    const curr = edges[i];
    const v1x = -prev[0], v1y = -prev[1];
    const v2x = curr[0], v2y = curr[1];
    const cosA = (v1x * v2x + v1y * v2y) / (Math.hypot(v1x, v1y) * Math.hypot(v2x, v2y) + 1e-9);
    const ang = (Math.acos(Math.max(-1, Math.min(1, cosA))) * 180) / Math.PI;
    if (ang < 50 || ang > 130) return -1;
  }

  const r1 = Math.max(lens[0], lens[2]) / (Math.min(lens[0], lens[2]) + 1e-6);
  const r2 = Math.max(lens[1], lens[3]) / (Math.min(lens[1], lens[3]) + 1e-6);
  const aspect =
    Math.max(lens[0] + lens[2], lens[1] + lens[3]) /
    (Math.min(lens[0] + lens[2], lens[1] + lens[3]) + 1e-6);
  const maxAspect = allowRect ? 2.0 : 1.55;
  if (r1 > 1.75 || r2 > 1.75 || aspect > maxAspect) return -1;

  const cx = (q[0][0] + q[1][0] + q[2][0] + q[3][0]) * 0.25;
  const cy = (q[0][1] + q[1][1] + q[2][1] + q[3][1]) * 0.25;
  const centerPen = Math.hypot(cx / imgW - 0.5, cy / imgH - 0.5);
  return frac * 2.0 - Math.abs(aspect - 1.0) * (allowRect ? 0.25 : 0.8) - centerPen * 0.45;
}

function borderContrastScore(luma, w, h, q) {
  const cx = (q[0][0] + q[1][0] + q[2][0] + q[3][0]) * 0.25;
  const cy = (q[0][1] + q[1][1] + q[2][1] + q[3][1]) * 0.25;
  let inSum = 0, outSum = 0, cnt = 0;
  for (let i = 0; i < 4; i++) {
    const p0 = q[i], p1 = q[(i + 1) % 4];
    const ex = p1[0] - p0[0], ey = p1[1] - p0[1];
    const L = Math.hypot(ex, ey);
    if (L < 10) continue;
    let nx = ey / L, ny = -ex / L;
    const mx = 0.5 * (p0[0] + p1[0]), my = 0.5 * (p0[1] + p1[1]);
    if (nx * (mx - cx) + ny * (my - cy) < 0) { nx = -nx; ny = -ny; }
    const step = Math.max(3, L * 0.04);
    for (let k = 0; k < 9; k++) {
      const t = 0.15 + (0.7 * k) / 8;
      const bx = p0[0] * (1 - t) + p1[0] * t;
      const by = p0[1] * (1 - t) + p1[1] * t;
      const ix = Math.round(bx - nx * step), iy = Math.round(by - ny * step);
      const ox = Math.round(bx + nx * step), oy = Math.round(by + ny * step);
      if (ix >= 0 && ix < w && iy >= 0 && iy < h && ox >= 0 && ox < w && oy >= 0 && oy < h) {
        inSum += luma[iy * w + ix];
        outSum += luma[oy * w + ox];
        cnt++;
      }
    }
  }
  if (cnt === 0) return [128, 128];
  return [inSum / cnt, outSum / cnt];
}

function downsampleLumaArea(luma, w, h, sw, sh) {
  const out = new Float32Array(sw * sh);
  const rx = w / sw;
  const ry = h / sh;
  for (let y = 0; y < sh; y++) {
    const y0 = Math.floor(y * ry);
    const y1 = Math.min(h, Math.max(y0 + 1, Math.floor((y + 1) * ry)));
    for (let x = 0; x < sw; x++) {
      const x0 = Math.floor(x * rx);
      const x1 = Math.min(w, Math.max(x0 + 1, Math.floor((x + 1) * rx)));
      let s = 0, c = 0;
      for (let yy = y0; yy < y1; yy++) {
        const row = yy * w;
        for (let xx = x0; xx < x1; xx++) {
          s += luma[row + xx];
          c++;
        }
      }
      out[y * sw + x] = s / c;
    }
  }
  return out;
}

function computeOtsuThreshold(luma) {
  const hist = new Uint32Array(256);
  const n = luma.length;
  for (let i = 0; i < n; i++) {
    const v = luma[i] < 0 ? 0 : luma[i] > 255 ? 255 : luma[i] | 0;
    hist[v]++;
  }
  let sum = 0;
  for (let t = 0; t < 256; t++) sum += t * hist[t];
  let sumB = 0, wB = 0, maxVar = -1, bestT = 128;
  for (let t = 0; t < 256; t++) {
    wB += hist[t];
    if (wB === 0) continue;
    const wF = n - wB;
    if (wF === 0) break;
    sumB += t * hist[t];
    const mB = sumB / wB;
    const mF = (sum - sumB) / wF;
    const d = mB - mF;
    const v = wB * wF * d * d;
    if (v > maxVar) { maxVar = v; bestT = t; }
  }
  return bestT;
}

function buildIntegral(luma, w, h) {
  const stride = w + 1;
  const ii = new Float64Array((h + 1) * stride);
  for (let y = 0; y < h; y++) {
    let rowSum = 0;
    const src = y * w;
    const dst = (y + 1) * stride;
    const prev = y * stride;
    for (let x = 0; x < w; x++) {
      rowSum += luma[src + x];
      ii[dst + x + 1] = ii[prev + x + 1] + rowSum;
    }
  }
  return ii;
}

function morphClose3x3(mask, w, h, iters = 2) {
  let cur = mask;
  const tmp = new Uint8Array(w * h);
  for (let it = 0; it < iters; it++) {
    tmp.fill(0);
    for (let y = 1; y < h - 1; y++) {
      const r = y * w;
      for (let x = 1; x < w - 1; x++) {
        if (
          cur[r + x] || cur[r + x - 1] || cur[r + x + 1] ||
          cur[r - w + x] || cur[r + w + x] ||
          cur[r - w + x - 1] || cur[r - w + x + 1] ||
          cur[r + w + x - 1] || cur[r + w + x + 1]
        ) {
          tmp[r + x] = 1;
        }
      }
    }
    const next = new Uint8Array(w * h);
    for (let y = 1; y < h - 1; y++) {
      const r = y * w;
      for (let x = 1; x < w - 1; x++) {
        if (
          tmp[r + x] && tmp[r + x - 1] && tmp[r + x + 1] &&
          tmp[r - w + x] && tmp[r + w + x] &&
          tmp[r - w + x - 1] && tmp[r - w + x + 1] &&
          tmp[r + w + x - 1] && tmp[r + w + x + 1]
        ) {
          next[r + x] = 1;
        }
      }
    }
    cur = next;
  }
  return cur;
}

/**
 * Remove foreground (1) pixels connected to the outer image boundary (e.g. dark desk
 * surrounding a white paper sheet). Intentionally does NOT flood-fill global interior holes,
 * so a white sheet of paper inside a dark desk is never collapsed into one giant blob.
 */
function removeBorderConnected(mask, w, h) {
  const n = w * h;
  const clean = Uint8Array.from(mask);
  const q = new Int32Array(n);
  let head = 0, tail = 0;

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      if (x < 3 || x >= w - 3 || y < 3 || y >= h - 3) {
        const idx = y * w + x;
        if (clean[idx]) { clean[idx] = 0; q[tail++] = idx; }
      }
    }
  }
  while (head < tail) {
    const idx = q[head++];
    const cy = (idx / w) | 0;
    const cx = idx - cy * w;
    if (cx > 0 && clean[idx - 1]) { clean[idx - 1] = 0; q[tail++] = idx - 1; }
    if (cx < w - 1 && clean[idx + 1]) { clean[idx + 1] = 0; q[tail++] = idx + 1; }
    if (cy > 0 && clean[idx - w]) { clean[idx - w] = 0; q[tail++] = idx - w; }
    if (cy < h - 1 && clean[idx + w]) { clean[idx + w] = 0; q[tail++] = idx + w; }
  }
  return clean;
}

function harvestQuadsFromMask(mask, small, sw, sh, scale, label, allowRect = false) {
  const visited = new Uint8Array(sw * sh);
  const queue = new Int32Array(sw * sh);
  const minArea = sw * sh * 0.04;
  const maxArea = sw * sh * 0.92;
  const found = [];

  for (let y = 1; y < sh - 1; y++) {
    for (let x = 1; x < sw - 1; x++) {
      const start = y * sw + x;
      if (!mask[start] || visited[start]) continue;

      let head = 0, tail = 0;
      queue[tail++] = start;
      visited[start] = 1;
      const boundary = [];
      let area = 0;
      let touchesImgEdge = false;

      while (head < tail) {
        const idx = queue[head++];
        area++;
        const cy = (idx / sw) | 0;
        const cx = idx - cy * sw;
        let isBorder = false;
        if (cx === 0 || cx === sw - 1 || cy === 0 || cy === sh - 1) {
          isBorder = true;
          touchesImgEdge = true;
        } else {
          const nbs = [idx - 1, idx + 1, idx - sw, idx + sw];
          for (let k = 0; k < 4; k++) {
            const ni = nbs[k];
            if (!mask[ni]) {
              isBorder = true;
            } else if (!visited[ni]) {
              visited[ni] = 1;
              queue[tail++] = ni;
            }
          }
        }
        if (isBorder) boundary.push([cx, cy]);
      }

      if (touchesImgEdge) continue; // Ignore background desk touching camera border
      if (area < minArea || area > maxArea || boundary.length < 20) continue;
      const hull = convexHull(boundary);
      const hullArea = polyArea(hull);
      if (hullArea <= 0 || hullArea < sw * sh * 0.05 || hullArea > maxArea) continue;
      // Without global hole filling, bright fur/highlights leave interior voids; allow solidity >= 0.18
      // while enforcing tight quad-to-hull fit (>= 0.78).
      if (area / hullArea < 0.18) continue;

      const quad = hullToQuad(hull);
      if (!quad) continue;
      const quadArea = polyArea(quad);
      if (quadArea < 0.78 * hullArea || quadArea > 1.25 * hullArea) continue;
      const sc = validateQuad(quad, sw, sh, allowRect);
      if (sc <= 0) continue;

      const qOrd = orderCornersUpright(quad);
      const [inM, outM] = borderContrastScore(small, sw, sh, qOrd);
      // In live test-photo mode (allowRect), require an actual brighter paper border outside the photo
      if (allowRect && outM - inM < 14.0) continue;
      const contrastBonus = Math.max(-0.5, Math.min(1.5, (outM - inM) / 50.0));
      found.push({
        score: sc + contrastBonus,
        method: label,
        quad: qOrd.map(([qx, qy]) => [qx / scale, qy / scale]),
      });
    }
  }
  return found;
}

export function detectCoarseQuad(luma, w, h, allowRect = false) {
  const scale = Math.min(1.0, 320.0 / Math.max(w, h));
  const sw = Math.max(64, Math.round(w * scale));
  const sh = Math.max(64, Math.round(h * scale));
  const small = downsampleLumaArea(luma, w, h, sw, sh);

  let candidates = [];

  // Hypothesis 1: Otsu dark interior with border desk removal (no global hole fill)
  const otsuT = computeOtsuThreshold(small);
  const m1 = new Uint8Array(sw * sh);
  for (let i = 0; i < sw * sh; i++) m1[i] = small[i] < otsuT ? 1 : 0;
  candidates = candidates.concat(
    harvestQuadsFromMask(removeBorderConnected(morphClose3x3(m1, sw, sh, 2), sw, sh), small, sw, sh, scale, "otsu_dark", allowRect)
  );

  // Hypothesis 1b: Higher threshold (paper_p92 - 24) catches lighter photo interiors surrounded by bright white paper
  const sortedS = Float32Array.from(small).sort();
  const paperRef = sortedS[Math.floor(0.92 * (sortedS.length - 1))];
  const hiT = Math.max(otsuT, paperRef - 24.0);
  const m1b = new Uint8Array(sw * sh);
  for (let i = 0; i < sw * sh; i++) m1b[i] = small[i] < hiT ? 1 : 0;
  candidates = candidates.concat(
    harvestQuadsFromMask(removeBorderConnected(morphClose3x3(m1b, sw, sh, 2), sw, sh), small, sw, sh, scale, "paper_margin_dark", allowRect)
  );

  // Hypothesis 2: Integral-image adaptive local threshold (handles 30%+ shadows)
  const ii = buildIntegral(small, sw, sh);
  const stride = sw + 1;
  const rad = Math.max(18, Math.floor(Math.min(sw, sh) / 5));
  const m2 = new Uint8Array(sw * sh);
  for (let y = 0; y < sh; y++) {
    const y0 = Math.max(0, y - rad);
    const y1 = Math.min(sh, y + rad + 1);
    const r0 = y0 * stride;
    const r1 = y1 * stride;
    const row = y * sw;
    for (let x = 0; x < sw; x++) {
      const x0 = Math.max(0, x - rad);
      const x1 = Math.min(sw, x + rad + 1);
      const sum = ii[r1 + x1] - ii[r0 + x1] - ii[r1 + x0] + ii[r0 + x0];
      const mean = sum / ((y1 - y0) * (x1 - x0));
      m2[row + x] = small[row + x] < mean - 10.0 ? 1 : 0;
    }
  }
  candidates = candidates.concat(
    harvestQuadsFromMask(removeBorderConnected(morphClose3x3(m2, sw, sh, 2), sw, sh), small, sw, sh, scale, "adaptive_dark", allowRect)
  );

  if (candidates.length === 0) return null;
  candidates.sort((a, b) => b.score - a.score);
  return candidates[0];
}

function bilinearSample(luma, w, h, x, y) {
  const cx = x < 0 ? 0 : x > w - 1.0001 ? w - 1.0001 : x;
  const cy = y < 0 ? 0 : y > h - 1.0001 ? h - 1.0001 : y;
  const x0 = cx | 0;
  const y0 = cy | 0;
  const dx = cx - x0;
  const dy = cy - y0;
  const r0 = y0 * w + x0;
  const r1 = r0 + w;
  return (
    (luma[r0] * (1 - dx) + luma[r0 + 1] * dx) * (1 - dy) +
    (luma[r1] * (1 - dx) + luma[r1 + 1] * dx) * dy
  );
}

/** Huber-IRLS normalized straight line a*x + b*y + c = 0 (a^2 + b^2 = 1) */
function fitLineIRLS(pts, iters = 8) {
  const n = pts.length;
  const weights = new Float64Array(n).fill(1.0);
  let a = 0, b = 1, c = 0;

  for (let it = 0; it < iters; it++) {
    let wSum = 1e-12, mx = 0, my = 0;
    for (let i = 0; i < n; i++) {
      wSum += weights[i];
      mx += weights[i] * pts[i][0];
      my += weights[i] * pts[i][1];
    }
    mx /= wSum;
    my /= wSum;

    let cxx = 0, cxy = 0, cyy = 0;
    for (let i = 0; i < n; i++) {
      const dx = pts[i][0] - mx;
      const dy = pts[i][1] - my;
      const wi = weights[i];
      cxx += wi * dx * dx;
      cxy += wi * dx * dy;
      cyy += wi * dy * dy;
    }

    // Smallest eigenvector of 2x2 symmetric matrix [[cxx, cxy], [cxy, cyy]]
    const theta = 0.5 * Math.atan2(2 * cxy, cxx - cyy);
    // Eigenvector for smaller eigenvalue is perpendicular to principal axis
    a = -Math.sin(theta);
    b = Math.cos(theta);
    // Verify smaller variance direction
    const v1 = a * a * cxx + 2 * a * b * cxy + b * b * cyy;
    const v2 = b * b * cxx - 2 * a * b * cxy + a * a * cyy;
    if (v2 < v1) {
      const ta = a;
      a = b;
      b = -ta;
    }
    c = -(a * mx + b * my);

    const res = new Float64Array(n);
    for (let i = 0; i < n; i++) res[i] = Math.abs(a * pts[i][0] + b * pts[i][1] + c);
    const sorted = Float64Array.from(res).sort();
    const mad = sorted[n >> 1] + 1e-6;
    const delta = Math.max(0.8, 1.5 * mad);
    for (let i = 0; i < n; i++) {
      weights[i] = res[i] <= delta ? 1.0 : delta / (res[i] + 1e-9);
    }
  }

  const res = new Float64Array(n);
  for (let i = 0; i < n; i++) res[i] = Math.abs(a * pts[i][0] + b * pts[i][1] + c);
  res.sort();
  return { a, b, c, medianResidual: res[n >> 1] };
}

function intersectLines(l1, l2) {
  const det = l1.a * l2.b - l2.a * l1.b;
  if (Math.abs(det) < 1e-9) return null;
  return [
    (l1.b * l2.c - l2.b * l1.c) / det,
    (l1.c * l2.a - l2.c * l1.a) / det,
  ];
}

/**
 * Full-res subpixel 4-edge refinement + quadratic Coons bow estimation for
 * gently curved paper or barrel lens distortion.
 */
export function refineQuadSubpixel(luma, w, h, coarseQuad, nSamples = 64) {
  const q = orderCornersUpright(coarseQuad);
  const cx = (q[0][0] + q[1][0] + q[2][0] + q[3][0]) * 0.25;
  const cy = (q[0][1] + q[1][1] + q[2][1] + q[3][1]) * 0.25;

  const lines = [];
  const edgePointSets = [];
  const residuals = [];

  for (let i = 0; i < 4; i++) {
    const p0 = q[i], p1 = q[(i + 1) % 4];
    const ex = p1[0] - p0[0], ey = p1[1] - p0[1];
    const L = Math.hypot(ex, ey);
    let nx = ey / (L + 1e-9), ny = -ex / (L + 1e-9);
    if (nx * (0.5 * (p0[0] + p1[0]) - cx) + ny * (0.5 * (p0[1] + p1[1]) - cy) < 0) {
      nx = -nx;
      ny = -ny;
    }

    const searchHalf = Math.max(12, Math.min(48, L * 0.045));
    const nSteps = Math.round(searchHalf * 2) + 1;
    const stepSize = (2 * searchHalf) / (nSteps - 1);
    const prof = new Float32Array(nSteps);
    const profS = new Float32Array(nSteps - 2);
    const gradS = new Float32Array(nSteps - 4);
    const edgePts = [];

    for (let s = 0; s < nSamples; s++) {
      const t = 0.08 + (0.84 * s) / (nSamples - 1);
      const bx = p0[0] * (1 - t) + p1[0] * t;
      const by = p0[1] * (1 - t) + p1[1] * t;
      const xMin = bx - searchHalf * Math.abs(nx);
      const xMax = bx + searchHalf * Math.abs(nx);
      const yMin = by - searchHalf * Math.abs(ny);
      const yMax = by + searchHalf * Math.abs(ny);
      if (xMin < 2 || xMax >= w - 2 || yMin < 2 || yMax >= h - 2) continue;

      for (let k = 0; k < nSteps; k++) {
        const off = -searchHalf + k * stepSize;
        prof[k] = bilinearSample(luma, w, h, bx + off * nx, by + off * ny);
      }
      for (let k = 0; k < nSteps - 2; k++) {
        profS[k] = 0.25 * prof[k] + 0.5 * prof[k + 1] + 0.25 * prof[k + 2];
      }
      let bestK = 0, bestVal = -Infinity;
      let bestAbsK = 0, bestAbsVal = -Infinity;
      for (let k = 0; k < nSteps - 4; k++) {
        const g = profS[k + 2] - profS[k];
        gradS[k] = g;
        if (g > bestVal) { bestVal = g; bestK = k; }
        const ag = Math.abs(g);
        if (ag > bestAbsVal) { bestAbsVal = ag; bestAbsK = k; }
      }

      const useAbs = bestVal < 10.0;
      const kIdx = useAbs ? bestAbsK : bestK;
      const peak = useAbs ? bestAbsVal : bestVal;
      if (peak < 8.0) continue;

      let sub = 0;
      if (kIdx > 0 && kIdx < gradS.length - 1) {
        const ym = useAbs ? Math.abs(gradS[kIdx - 1]) : gradS[kIdx - 1];
        const y0 = useAbs ? Math.abs(gradS[kIdx]) : gradS[kIdx];
        const yp = useAbs ? Math.abs(gradS[kIdx + 1]) : gradS[kIdx + 1];
        const denom = ym - 2 * y0 + yp;
        if (Math.abs(denom) > 1e-6) {
          sub = Math.max(-0.5, Math.min(0.5, (0.5 * (ym - yp)) / denom));
        }
      }
      const bestOff = -searchHalf + (kIdx + 2 + sub) * stepSize;
      edgePts.push([bx + bestOff * nx, by + bestOff * ny, t]);
    }

    edgePointSets.push(edgePts);
    if (edgePts.length < 10) {
      lines.push(fitLineIRLS([p0, p1], 2));
      residuals.push(5.0);
    } else {
      const fit = fitLineIRLS(edgePts, 8);
      lines.push(fit);
      residuals.push(fit.medianResidual);
    }
  }

  const corners = [
    intersectLines(lines[3], lines[0]),
    intersectLines(lines[0], lines[1]),
    intersectLines(lines[1], lines[2]),
    intersectLines(lines[2], lines[3]),
  ];
  if (corners.some((c) => c === null)) {
    return { corners: q, edgeResidualPx: 99, edgeBows: [0, 0, 0, 0] };
  }

  const refined = orderCornersUpright(corners);
  let maxJump = 0;
  for (let i = 0; i < 4; i++) {
    maxJump = Math.max(maxJump, Math.hypot(refined[i][0] - q[i][0], refined[i][1] - q[i][1]));
  }
  const sideEst = Math.hypot(q[1][0] - q[0][0], q[1][1] - q[0][1]);
  if (maxJump > sideEst * 0.12) {
    return {
      corners: q,
      edgeResidualPx: residuals.reduce((a, b) => a + b, 0) / 4 + 10,
      edgeBows: [0, 0, 0, 0],
    };
  }

  // Estimate smooth quadratic mid-edge bow sag (px along outward normal) for Coons correction
  // of barrel lens distortion & gently curved paper! Regularized & clamped to prevent overfitting noise.
  const edgeBows = [0, 0, 0, 0];
  const rcx = (refined[0][0] + refined[1][0] + refined[2][0] + refined[3][0]) * 0.25;
  const rcy = (refined[0][1] + refined[1][1] + refined[2][1] + refined[3][1]) * 0.25;
  for (let i = 0; i < 4; i++) {
    const pts = edgePointSets[i];
    if (pts.length < 20) continue;
    const p0 = refined[i], p1 = refined[(i + 1) % 4];
    const ex = p1[0] - p0[0], ey = p1[1] - p0[1];
    const L = Math.hypot(ex, ey) + 1e-9;
    let nx = ey / L, ny = -ex / L;
    if (nx * (0.5 * (p0[0] + p1[0]) - rcx) + ny * (0.5 * (p0[1] + p1[1]) - rcy) < 0) {
      nx = -nx; ny = -ny;
    }
    // Robust least-squares sag: signed_dist(t) ≈ bow * 4 * t * (1 - t)
    const ratios = [];
    for (let k = 0; k < pts.length; k++) {
      const [px, py] = pts[k];
      const t = ((px - p0[0]) * ex + (py - p0[1]) * ey) / (L * L);
      if (t < 0.18 || t > 0.82) continue;
      const basis = 4 * t * (1 - t);
      const sd = (px - p0[0]) * nx + (py - p0[1]) * ny;
      if (Math.abs(sd) < L * 0.04) ratios.push(sd / basis);
    }
    if (ratios.length >= 12) {
      ratios.sort((a, b) => a - b);
      const medBow = ratios[ratios.length >> 1];
      // Only activate Coons bow correction if statistically meaningful (> 1.0 camera px)
      edgeBows[i] = Math.abs(medBow) > 1.0 ? Math.max(-L * 0.03, Math.min(L * 0.03, medBow)) : 0;
    }
  }

  return {
    corners: refined,
    edgeResidualPx: residuals.reduce((a, b) => a + b, 0) / 4,
    edgeBows,
  };
}

/** Solve 8-DOF homography H mapping 4 src points -> 4 dst points (3x3 Float64Array, H[8]=1) */
export function solveHomography(src4, dst4) {
  const A = [];
  const B = [];
  for (let i = 0; i < 4; i++) {
    const [x, y] = src4[i];
    const [u, v] = dst4[i];
    A.push([x, y, 1, 0, 0, 0, -u * x, -u * y]);
    B.push(u);
    A.push([0, 0, 0, x, y, 1, -v * x, -v * y]);
    B.push(v);
  }
  // Gaussian elimination with partial pivoting
  const n = 8;
  for (let col = 0; col < n; col++) {
    let pivot = col;
    for (let r = col + 1; r < n; r++) {
      if (Math.abs(A[r][col]) > Math.abs(A[pivot][col])) pivot = r;
    }
    if (pivot !== col) {
      [A[col], A[pivot]] = [A[pivot], A[col]];
      [B[col], B[pivot]] = [B[pivot], B[col]];
    }
    const div = A[col][col];
    if (Math.abs(div) < 1e-12 || !Number.isFinite(div)) return null;
    for (let c = col; c < n; c++) A[col][c] /= div;
    B[col] /= div;
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const f = A[r][col];
      for (let c = col; c < n; c++) A[r][c] -= f * A[col][c];
      B[r] -= f * B[col];
    }
  }
  return new Float64Array([B[0], B[1], B[2], B[3], B[4], B[5], B[6], B[7], 1.0]);
}

/**
 * Rectify & sample every cell of a gridSize x gridSize weight image using
 * 3x3 inner-50%-core subsampling + optional smooth Coons edge-bow offset.
 */
export function rectifyAndSampleCells(luma, w, h, corners, gridSize = 192, edgeBows = [0, 0, 0, 0]) {
  const dst = orderCornersUpright(corners);
  const src = [
    [0, 0],
    [gridSize, 0],
    [gridSize, gridSize],
    [0, gridSize],
  ];
  const H = solveHomography(src, dst);
  if (!H) return null;

  // Precompute outward edge normals for Coons bow correction
  const rcx = (dst[0][0] + dst[1][0] + dst[2][0] + dst[3][0]) * 0.25;
  const rcy = (dst[0][1] + dst[1][1] + dst[2][1] + dst[3][1]) * 0.25;
  const normals = [];
  const hasBow = edgeBows.some((b) => Math.abs(b) > 0.01);
  if (hasBow) {
    for (let i = 0; i < 4; i++) {
      const p0 = dst[i], p1 = dst[(i + 1) % 4];
      const ex = p1[0] - p0[0], ey = p1[1] - p0[1];
      const L = Math.hypot(ex, ey) + 1e-9;
      let nx = ey / L, ny = -ex / L;
      if (nx * (0.5 * (p0[0] + p1[0]) - rcx) + ny * (0.5 * (p0[1] + p1[1]) - rcy) < 0) {
        nx = -nx; ny = -ny;
      }
      normals.push([nx * edgeBows[i], ny * edgeBows[i]]);
    }
  }

  const out = new Float32Array(gridSize * gridSize);
  const offs = [0.25, 0.5, 0.75];
  const invS = 1.0 / gridSize;

  for (let gy = 0; gy < gridSize; gy++) {
    const rowBase = gy * gridSize;
    for (let gx = 0; gx < gridSize; gx++) {
      let acc = 0;
      for (let oy = 0; oy < 3; oy++) {
        const uy = gy + offs[oy];
        const v = uy * invS;
        for (let ox = 0; ox < 3; ox++) {
          const ux = gx + offs[ox];
          const u = ux * invS;
          const denom = H[6] * ux + H[7] * uy + 1.0;
          let cx = (H[0] * ux + H[1] * uy + H[2]) / denom;
          let cy = (H[3] * ux + H[4] * uy + H[5]) / denom;
          if (hasBow) {
            const bu = 4 * u * (1 - u);
            const bv = 4 * v * (1 - v);
            // Edge 0 = Top (v=0), Edge 1 = Right (u=1), Edge 2 = Bottom (v=1), Edge 3 = Left (u=0)
            cx += (1 - v) * bu * normals[0][0] + u * bv * normals[1][0] + v * bu * normals[2][0] + (1 - u) * bv * normals[3][0];
            cy += (1 - v) * bu * normals[0][1] + u * bv * normals[1][1] + v * bu * normals[2][1] + (1 - u) * bv * normals[3][1];
          }
          acc += bilinearSample(luma, w, h, cx, cy);
        }
      }
      out[rowBase + gx] = acc / 9.0;
    }
  }
  return out;
}

/** Generic p1..p99 percentile stretch matching PHYSICAL_INTERFACE.md (zero reference photo) */
export function normalizeP1P99(grid) {
  const sorted = Float32Array.from(grid).sort();
  const n = sorted.length;
  const p1 = sorted[Math.floor(0.01 * (n - 1))];
  const p99 = sorted[Math.floor(0.99 * (n - 1))];
  const scale = Math.max(p99 - p1, 1.0);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const v = (grid[i] - p1) / scale;
    out[i] = (v < 0 ? 0 : v > 1 ? 1 : v) * 255.0;
  }
  return out;
}

/** Round normalized [0, 255] grid to exact uint8 bytes so live inference & exported PNG match bit-for-bit */
export function normalizeP1P99ToUint8(grid) {
  const norm = normalizeP1P99(grid);
  const out = new Uint8Array(norm.length);
  for (let i = 0; i < norm.length; i++) {
    const v = Math.round(norm[i]);
    out[i] = v < 0 ? 0 : v > 255 ? 255 : v;
  }
  return out;
}

/**
 * Measure white-balanced chromatic dispersion inside a detected quad.
 * A monochrome B&W print under warm tungsten or cool daylight has uniform RGB ratio
 * (dispersion < 0.05), whereas a color photograph has strong chromatic variance (> 0.14).
 */
export function measureQuadChromaDispersion(rgba, w, h, corners) {
  if (!rgba) return 0;
  const dst = orderCornersUpright(corners);
  const H = solveHomography(
    [
      [0, 0],
      [1, 0],
      [1, 1],
      [0, 1],
    ],
    dst
  );
  if (!H) return 0;
  const N = 16;
  const rs = new Float32Array(N * N);
  const gs = new Float32Array(N * N);
  const bs = new Float32Array(N * N);
  let mR = 0, mG = 0, mB = 0, cnt = 0;
  for (let j = 0; j < N; j++) {
    const v = 0.1 + (0.8 * j) / (N - 1);
    for (let i = 0; i < N; i++) {
      const u = 0.1 + (0.8 * i) / (N - 1);
      const denom = H[6] * u + H[7] * v + 1.0;
      const x = Math.round((H[0] * u + H[1] * v + H[2]) / denom);
      const y = Math.round((H[3] * u + H[4] * v + H[5]) / denom);
      if (x < 0 || x >= w || y < 0 || y >= h) continue;
      const p = (y * w + x) << 2;
      const r = rgba[p], g = rgba[p + 1], b = rgba[p + 2];
      rs[cnt] = r; gs[cnt] = g; bs[cnt] = b;
      mR += r; mG += g; mB += b;
      cnt++;
    }
  }
  if (cnt < 16) return 0;
  mR = Math.max(12, mR / cnt);
  mG = Math.max(12, mG / cnt);
  mB = Math.max(12, mB / cnt);
  let disp = 0;
  for (let i = 0; i < cnt; i++) {
    const rn = rs[i] / mR;
    const gn = gs[i] / mG;
    const bn = bs[i] / mB;
    disp += Math.abs(rn - gn) + Math.abs(bn - gn);
  }
  return disp / cnt;
}

/** Compute quality diagnostics & subtle user guidance for one live scan frame */
export function analyzeScanFrame(luma, w, h, gridSize = 192, explicitCorners = null, rgba = null) {
  let coarseQuad, method;
  if (explicitCorners) {
    coarseQuad = orderCornersUpright(explicitCorners);
    method = "manual";
  } else {
    const det = detectCoarseQuad(luma, w, h, false);
    if (!det) {
      return {
        detected: false,
        guidance: "Point at the printed cat photograph.",
      };
    }
    coarseQuad = det.quad;
    method = det.method;
  }

  const ref = explicitCorners
    ? { corners: coarseQuad, edgeResidualPx: 0, edgeBows: [0, 0, 0, 0] }
    : refineQuadSubpixel(luma, w, h, coarseQuad, 64);
  const corners = ref.corners;
  let sideSum = 0;
  for (let i = 0; i < 4; i++) {
    const a = corners[i], b = corners[(i + 1) % 4];
    sideSum += Math.hypot(b[0] - a[0], b[1] - a[1]);
  }
  const sidePx = sideSum * 0.25;
  const pxPerCell = sidePx / gridSize;
  const edgeResidualCells = ref.edgeResidualPx / Math.max(pxPerCell, 1e-6);

  if (!explicitCorners && pxPerCell < 2.2) {
    return {
      detected: true,
      acceptable: false,
      corners,
      pxPerCell,
      edgeResidualCells,
      guidance: "Move closer.",
    };
  }

  // Reject strongly chromatic (color) photographs during model scan — the model print is monochrome!
  const chromaDispersion = rgba ? measureQuadChromaDispersion(rgba, w, h, corners) : 0;
  if (!explicitCorners && chromaDispersion > 0.14) {
    return {
      detected: true,
      acceptable: false,
      corners,
      pxPerCell,
      edgeResidualCells,
      chromaDispersion,
      guidance: "Point at the monochrome model photograph.",
    };
  }

  const grid = rectifyAndSampleCells(luma, w, h, corners, gridSize, ref.edgeBows);
  if (!grid) {
    return { detected: false, guidance: "Point at the printed cat photograph." };
  }
  let clipHi = 0, clipLo = 0;
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] > 250) clipHi++;
    else if (grid[i] < 5) clipLo++;
  }
  const clipHiFrac = clipHi / grid.length;
  const clipLoFrac = clipLo / grid.length;

  const sortedG = Float32Array.from(grid).sort();
  const dynamicRange =
    sortedG[Math.floor(0.95 * (sortedG.length - 1))] -
    sortedG[Math.floor(0.05 * (sortedG.length - 1))];

  let acceptable = true;
  let guidance = "Hold steady.";
  if (!explicitCorners && dynamicRange < 28) {
    acceptable = false;
    guidance = "Point at the printed cat photograph.";
  } else if (!explicitCorners && clipHiFrac > 0.14) {
    acceptable = false;
    guidance = "Reduce glare.";
  } else if (!explicitCorners && clipLoFrac > 0.14) {
    acceptable = false;
    guidance = "Improve lighting.";
  } else if (!explicitCorners && edgeResidualCells > 0.85) {
    acceptable = false;
    guidance = "Hold steady.";
  }

  return {
    detected: true,
    acceptable,
    method,
    corners,
    edgeBows: ref.edgeBows,
    pxPerCell,
    edgeResidualPx: ref.edgeResidualPx,
    edgeResidualCells,
    chromaDispersion,
    dynamicRange,
    clipHiFrac,
    clipLoFrac,
    grid,
    guidance,
  };
}

/** Multi-frame aligned scan accumulator for live handheld scanning */
export class MultiFrameScanner {
  constructor(gridSize = 192, targetFrames = 6, widths = null) {
    this.gridSize = gridSize;
    this.targetFrames = targetFrames;
    this.widths = widths;
    this.reset();
  }

  reset() {
    this.grids = [];
    this.lastCorners = null;
    this.reports = [];
    this.missedFrames = 0;
  }

  pushFrame(luma, w, h, rgba = null) {
    const res = analyzeScanFrame(luma, w, h, this.gridSize, null, rgba);
    if (!res.detected) {
      this.missedFrames++;
      // Reset burst on prolonged loss so frames from two different prints are never blended!
      // Keep this.lastCorners intact across transient 1-4 frame drops so stability check stays active.
      if (this.missedFrames >= 5) {
        this.reset();
      }
      return { ...res, progress: this.grids.length / this.targetFrames, locked: false };
    }

    if (!res.acceptable) {
      this.missedFrames++;
      if (this.missedFrames >= 6) {
        this.reset();
      }
      return { ...res, progress: this.grids.length / this.targetFrames, locked: false };
    }

    this.missedFrames = 0;

    // Check handheld stability between consecutive frames
    if (this.lastCorners) {
      let maxDelta = 0;
      for (let i = 0; i < 4; i++) {
        maxDelta = Math.max(
          maxDelta,
          Math.hypot(res.corners[i][0] - this.lastCorners[i][0], res.corners[i][1] - this.lastCorners[i][1])
        );
      }
      const side = Math.hypot(res.corners[1][0] - res.corners[0][0], res.corners[1][1] - res.corners[0][1]);
      if (maxDelta > Math.max(14, side * 0.04)) {
        // Camera jumped significantly -> start fresh burst on new steady hold
        this.grids = [normalizeP1P99(res.grid)];
        this.reports = [res];
        this.lastCorners = res.corners;
        return { ...res, guidance: "Hold steady.", progress: 1 / this.targetFrames, locked: false };
      }
    }

    this.lastCorners = res.corners;
    // Normalize each frame before multi-frame averaging so iPhone AE drift doesn't bias weights
    this.grids.push(normalizeP1P99(res.grid));
    this.reports.push(res);

    if (this.grids.length >= this.targetFrames) {
      const n = this.gridSize * this.gridSize;
      const avg = new Float32Array(n);
      for (let f = 0; f < this.grids.length; f++) {
        const g = this.grids[f];
        for (let i = 0; i < n; i++) avg[i] += g[i];
      }
      for (let i = 0; i < n; i++) avg[i] /= this.grids.length;

      // Exact integer uint8 quantization + marker-free 0/90/180/270 orientation check
      const quantized = normalizeP1P99ToUint8(avg);
      const orientation = selectBestOrientation(quantized, this.gridSize, this.widths);
      if (!orientation.reliable) {
        // Reject non-model photographs / blurry mis-crops honestly (zero reference photo!)
        this.reset();
        return {
          ...res,
          orientation,
          progress: 0,
          locked: false,
          guidance: "Point at the printed cat photograph.",
        };
      }

      return {
        ...res,
        progress: 1.0,
        locked: true,
        framesUsed: this.grids.length,
        recoveredRaw: avg,
        recoveredNormalized: orientation.pixels,
        orientation,
        guidance: "Model loaded.",
      };
    }

    return {
      ...res,
      guidance: "Hold steady.",
      progress: this.grids.length / this.targetFrames,
      locked: false,
    };
  }
}

/**
 * Rectify an RGB camera frame (RGBA Uint8ClampedArray) into an SxS RGB CHW
 * Float32Array normalized to [-1, 1], using 5x5 area-averaged subgrid sampling
 * per output pixel to eliminate halftone, fur, and paper-grain aliasing.
 */
export function extractClassifierInputRGB(rgba, w, h, inputSize = 64, quad = null) {
  const hw = inputSize * inputSize;
  const out = new Float32Array(3 * hw);
  const subOffs = [0.1, 0.3, 0.5, 0.7, 0.9];
  const inv25 = 1.0 / 25.0;
  const maxX = w - 1.0001;
  const maxY = h - 1.0001;

  if (quad) {
    const dst = orderCornersUpright(quad);
    const src = [
      [0, 0],
      [inputSize, 0],
      [inputSize, inputSize],
      [0, inputSize],
    ];
    const H = solveHomography(src, dst);
    if (H) {
      for (let y = 0; y < inputSize; y++) {
      for (let x = 0; x < inputSize; x++) {
        let accR = 0, accG = 0, accB = 0;
        for (let sy = 0; sy < 5; sy++) {
          const uy = y + subOffs[sy];
          for (let sx = 0; sx < 5; sx++) {
            const ux = x + subOffs[sx];
            const denom = H[6] * ux + H[7] * uy + 1.0;
            let cx = (H[0] * ux + H[1] * uy + H[2]) / denom;
            let cy = (H[3] * ux + H[4] * uy + H[5]) / denom;
            if (cx < 0) cx = 0; else if (cx > maxX) cx = maxX;
            if (cy < 0) cy = 0; else if (cy > maxY) cy = maxY;
            const x0 = cx | 0, y0 = cy | 0;
            const dx = cx - x0, dy = cy - y0;
            const p00 = (y0 * w + x0) << 2;
            const p10 = p00 + 4;
            const p01 = p00 + (w << 2);
            const p11 = p01 + 4;
            const w00 = (1 - dx) * (1 - dy);
            const w10 = dx * (1 - dy);
            const w01 = (1 - dx) * dy;
            const w11 = dx * dy;
            accR += rgba[p00] * w00 + rgba[p10] * w10 + rgba[p01] * w01 + rgba[p11] * w11;
            accG += rgba[p00 + 1] * w00 + rgba[p10 + 1] * w10 + rgba[p01 + 1] * w01 + rgba[p11 + 1] * w11;
            accB += rgba[p00 + 2] * w00 + rgba[p10 + 2] * w10 + rgba[p01 + 2] * w01 + rgba[p11 + 2] * w11;
          }
        }
        const idx = y * inputSize + x;
        out[idx] = (accR * inv25 - 127.5) / 127.5;
        out[hw + idx] = (accG * inv25 - 127.5) / 127.5;
        out[2 * hw + idx] = (accB * inv25 - 127.5) / 127.5;
      }
    }
      return out;
    }
  }

  // Fallback: centered square crop (82% of min dimension) with 5x5 area-averaged sampling
  const side = Math.min(w, h) * 0.82;
  const xStart = (w - side) * 0.5;
  const yStart = (h - side) * 0.5;
  const step = side / inputSize;
  for (let y = 0; y < inputSize; y++) {
    for (let x = 0; x < inputSize; x++) {
      let accR = 0, accG = 0, accB = 0;
      for (let sy = 0; sy < 5; sy++) {
        let cy = yStart + (y + subOffs[sy]) * step;
        if (cy < 0) cy = 0; else if (cy > maxY) cy = maxY;
        const y0 = cy | 0, dy = cy - y0;
        for (let sx = 0; sx < 5; sx++) {
          let cx = xStart + (x + subOffs[sx]) * step;
          if (cx < 0) cx = 0; else if (cx > maxX) cx = maxX;
          const x0 = cx | 0, dx = cx - x0;
          const p00 = (y0 * w + x0) << 2;
          const p10 = p00 + 4;
          const p01 = p00 + (w << 2);
          const p11 = p01 + 4;
          const w00 = (1 - dx) * (1 - dy);
          const w10 = dx * (1 - dy);
          const w01 = (1 - dx) * dy;
          const w11 = dx * dy;
          accR += rgba[p00] * w00 + rgba[p10] * w10 + rgba[p01] * w01 + rgba[p11] * w11;
          accG += rgba[p00 + 1] * w00 + rgba[p10 + 1] * w10 + rgba[p01 + 1] * w01 + rgba[p11 + 1] * w11;
          accB += rgba[p00 + 2] * w00 + rgba[p10 + 2] * w10 + rgba[p01 + 2] * w01 + rgba[p11 + 2] * w11;
        }
      }
      const idx = y * inputSize + x;
      out[idx] = (accR * inv25 - 127.5) / 127.5;
      out[hw + idx] = (accG * inv25 - 127.5) / 127.5;
      out[2 * hw + idx] = (accB * inv25 - 127.5) / 127.5;
    }
  }
  return out;
}
