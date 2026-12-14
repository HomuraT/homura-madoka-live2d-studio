import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import { PNG } from 'pngjs';
import {
  assertSourcesExist,
  chromaKeyGreen,
  clamp,
  createAtomicPackWriter,
  createEmpty,
  interpPiecewise,
  loadRequiredPng,
  smoothstep,
} from '../rigkit/index.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, '..', '..');
const SCRATCH_DIR =
  process.env.RIG_SCRATCH_DIR || path.join(REPO_ROOT, 'assets-src', 'scratch');

fs.mkdirSync(SCRATCH_DIR, { recursive: true });

const W = 864;
const H = 1152;
const MID_X = 432;

// ---------------------------------------------------------------------------
// Generic pixel utilities
// ---------------------------------------------------------------------------

function copyRegion(src, filterFn) {
  const out = createEmpty(src.width, src.height);
  for (let y = 0; y < src.height; y++) {
    for (let x = 0; x < src.width; x++) {
      const idx = (y * src.width + x) * 4;
      const r = src.data[idx];
      const g = src.data[idx + 1];
      const b = src.data[idx + 2];
      const a = src.data[idx + 3];
      if (a === 0) continue;
      const res = filterFn(x, y, r, g, b, a);
      if (res) {
        if (Array.isArray(res)) {
          out.data[idx] = clamp(Math.round(res[0]), 0, 255);
          out.data[idx + 1] = clamp(Math.round(res[1]), 0, 255);
          out.data[idx + 2] = clamp(Math.round(res[2]), 0, 255);
          out.data[idx + 3] = clamp(Math.round(res[3]), 0, 255);
        } else {
          out.data[idx] = r;
          out.data[idx + 1] = g;
          out.data[idx + 2] = b;
          out.data[idx + 3] = a;
        }
      }
    }
  }
  return out;
}

/**
 * Upgraded chroma keyer: wraps rigkit's chromaKeyGreen with white-lace green neutralizer
 * and tiny isolated compression-speckle removal so lace ruffles & silhouettes are razor-clean.
 */
function chromaKeyClean(src, { minComponentPx = 12, neutralizeWhiteLace = true } = {}) {
  const out = chromaKeyGreen(src);
  const w = out.width;
  const h = out.height;

  if (neutralizeWhiteLace) {
    for (let i = 0; i < w * h * 4; i += 4) {
      const a = out.data[i + 3];
      if (a === 0) continue;
      const r = out.data[i];
      const g = out.data[i + 1];
      const b = out.data[i + 2];
      const maxRB = r > b ? r : b;
      const minRB = r < b ? r : b;
      // Neutralize any faint green tint on white/grey/lavender/pink pixels (zero green in Homura/Madoka!)
      if (g > maxRB + 2) {
        out.data[i + 1] = maxRB;
      }
      // Extra polish on semi-translucent outer white lace edges that had faint green cast
      if (a < 235 && minRB > 140 && g > maxRB - 2) {
        const avgRB = Math.round((r + b) * 0.5);
        out.data[i + 1] = Math.min(out.data[i + 1], avgRB);
      }
    }
  }

  // Remove tiny isolated compression dust specks (< minComponentPx)
  if (minComponentPx > 1) {
    const visited = new Uint8Array(w * h);
    const queue = new Int32Array(w * h);
    const members = [];
    for (let p = 0; p < w * h; p++) {
      if (visited[p] || out.data[p * 4 + 3] <= 8) continue;
      let head = 0;
      let tail = 0;
      queue[tail++] = p;
      visited[p] = 1;
      members.length = 0;
      while (head < tail) {
        const cur = queue[head++];
        members.push(cur);
        const cx = cur % w;
        const cy = (cur - cx) / w;
        if (cx > 0) {
          const n = cur - 1;
          if (!visited[n] && out.data[n * 4 + 3] > 8) {
            visited[n] = 1;
            queue[tail++] = n;
          }
        }
        if (cx < w - 1) {
          const n = cur + 1;
          if (!visited[n] && out.data[n * 4 + 3] > 8) {
            visited[n] = 1;
            queue[tail++] = n;
          }
        }
        if (cy > 0) {
          const n = cur - w;
          if (!visited[n] && out.data[n * 4 + 3] > 8) {
            visited[n] = 1;
            queue[tail++] = n;
          }
        }
        if (cy < h - 1) {
          const n = cur + w;
          if (!visited[n] && out.data[n * 4 + 3] > 8) {
            visited[n] = 1;
            queue[tail++] = n;
          }
        }
      }
      if (members.length < minComponentPx) {
        for (let k = 0; k < members.length; k++) {
          const idx = members[k] * 4;
          out.data[idx] = 0;
          out.data[idx + 1] = 0;
          out.data[idx + 2] = 0;
          out.data[idx + 3] = 0;
        }
      }
    }
  }
  return out;
}

/**
 * Exact inverse alpha-matting for ultra-thin dark facial strokes (brows, creases, closed eyes, nose, closed mouth)
 * against pure #00FF00 chroma green so 1.5px anti-aliased strokes never get eaten by standard chroma keying.
 */
function extractThinDarkStroke(rawRgbPng, targetRGB, region, { distLo = 26, distHi = 62, boost = 1.15 } = {}) {
  const out = createEmpty(rawRgbPng.width, rawRgbPng.height);
  const { x0, x1, y0, y1 } = region;
  const [tr, tg, tb] = targetRGB;
  const maxTargetRB = Math.max(tr, tb, 1);

  for (let y = y0; y <= y1; y++) {
    for (let x = x0; x <= x1; x++) {
      const i = (y * rawRgbPng.width + x) * 4;
      const r = rawRgbPng.data[i];
      const g = rawRgbPng.data[i + 1];
      const b = rawRgbPng.data[i + 2];
      const dist = Math.hypot(r, 255 - g, b);
      if (dist <= distLo) continue;

      const gate = smoothstep(distLo, distHi, dist);
      const aFromG = clamp((255 - g) / Math.max(40, 255 - tg), 0, 1);
      const aFromRB = clamp(Math.max(r, b) / Math.max(40, maxTargetRB), 0, 1);
      const alpha = clamp(Math.max(aFromG, aFromRB * 0.72) * boost * gate, 0, 1);
      if (alpha < 0.04) continue;

      // Un-premultiply safely & despill toward target dark stroke color on fringe pixels
      const unR = clamp(r / Math.max(0.28, alpha), 0, 255);
      const unB = clamp(b / Math.max(0.28, alpha), 0, 255);
      const unG = clamp((g - 255 * (1 - alpha)) / Math.max(0.28, alpha), 0, Math.max(unR, unB));
      const mixT = clamp((alpha - 0.25) / 0.65, 0, 1);
      const outR = Math.round(tr * (1 - mixT) + unR * mixT);
      const outB = Math.round(tb * (1 - mixT) + unB * mixT);
      const outG = Math.min(Math.max(outR, outB), Math.round(tg * (1 - mixT) + unG * mixT));

      out.data[i] = outR;
      out.data[i + 1] = outG;
      out.data[i + 2] = outB;
      out.data[i + 3] = Math.round(alpha * 255);
    }
  }
  return out;
}

/**
 * Extracts subtle nose dot or closed mouth line directly from master_front.png
 * by diffing against clean local skin median — ZERO chroma-green interaction!
 */
function extractFromSkinDiff(masterPng, faceEarlessPng, region, gain = 4.8, threshold = 11) {
  const out = createEmpty(masterPng.width, masterPng.height);
  const { x0, x1, y0, y1 } = region;
  for (let y = y0; y <= y1; y++) {
    for (let x = x0; x <= x1; x++) {
      const i = (y * masterPng.width + x) * 4;
      const mr = masterPng.data[i];
      const mg = masterPng.data[i + 1];
      const mb = masterPng.data[i + 2];
      const fr = faceEarlessPng.data[i];
      const fg = faceEarlessPng.data[i + 1];
      const fb = faceEarlessPng.data[i + 2];
      // Focus on darker strokes than clean skin
      const darkDiff = Math.max(0, fr - mr) + Math.max(0, fg - mg) + Math.max(0, fb - mb);
      if (darkDiff > threshold) {
        const alpha = clamp(((darkDiff - threshold) * gain) / 255, 0, 1);
        out.data[i] = clamp(Math.round(mr * 0.85), 0, 255);
        out.data[i + 1] = clamp(Math.round(mg * 0.82), 0, 255);
        out.data[i + 2] = clamp(Math.round(mb * 0.82), 0, 255);
        out.data[i + 3] = Math.round(alpha * 255);
      }
    }
  }
  return out;
}

/**
 * Extracts luminous glowing starry-eye overlays from pure #00FF00 chroma green
 * preserving silky bright white/gold/lavender/pink glow with zero green halo.
 */
function extractGlowingStars(rawRgbPng, region, tintRGB) {
  const out = createEmpty(rawRgbPng.width, rawRgbPng.height);
  const { x0, x1, y0, y1 } = region;
  const [tr, tg, tb] = tintRGB;
  for (let y = y0; y <= y1; y++) {
    for (let x = x0; x <= x1; x++) {
      const i = (y * rawRgbPng.width + x) * 4;
      const r = rawRgbPng.data[i];
      const g = rawRgbPng.data[i + 1];
      const b = rawRgbPng.data[i + 2];
      const cMax = Math.max(r, b);
      if (cMax < 26 && g > 185) continue;
      const alpha = clamp((cMax - 22) / 210, 0, 1);
      if (alpha < 0.04) continue;
      const coreMix = smoothstep(0.35, 0.92, alpha);
      const outR = Math.round(tr * (1 - coreMix) + 255 * coreMix);
      const outG = Math.round(tg * (1 - coreMix) + 255 * coreMix);
      const outB = Math.round(tb * (1 - coreMix) + 255 * coreMix);
      out.data[i] = outR;
      out.data[i + 1] = outG;
      out.data[i + 2] = outB;
      out.data[i + 3] = Math.round(alpha * 255);
    }
  }
  return out;
}

function despillDarkStrokes(png) {
  for (let i = 0; i < png.data.length; i += 4) {
    const a = png.data[i + 3];
    if (a === 0) continue;
    const r = png.data[i];
    const g = png.data[i + 1];
    const b = png.data[i + 2];
    const lum = 0.299 * r + 0.587 * g + 0.114 * b;
    const maxRB = r > b ? r : b;
    if (g > maxRB) {
      png.data[i + 1] = maxRB;
    }
    if (lum < 170 && png.data[i + 1] > (r + b) * 0.46) {
      png.data[i + 1] = Math.round((r + b) * 0.44);
    }
  }
  return png;
}

/**
 * Color-aware Commercial 7-Layer Jelly Eye Splitter (works for Homura violet AND Madoka rose-pink!).
 * Uses 2D connected components to separate curved double-eyelid crease from main eye body,
 * robust percentile iris ellipse fitting so sclera slivers never leak into iris/highlights,
 * and zero-green dark-stroke despill on lashes & creases.
 */
function splitJewelEye(rawFeaturesPng, region, palette) {
  const { x0, x1, y0, y1, maxRx = 18.5, maxRy = 19.5 } = region;
  const { isIrisColor, strokeRGB, scleraShadowRGB, irisFillTop, irisFillBot } = palette;

  // 1. Build clean combined eye + crease RGBA inside [x0..x1, y0..y1]
  const rw = x1 - x0 + 1;
  const rh = y1 - y0 + 1;
  const eyeRawClean = chromaKeyClean(rawFeaturesPng, { minComponentPx: 2, neutralizeWhiteLace: true });
  const eyeAll = createEmpty(W, H);
  const fgMask = new Uint8Array(rw * rh);

  for (let y = y0; y <= y1; y++) {
    for (let x = x0; x <= x1; x++) {
      const i = (y * W + x) * 4;
      const lx = x - x0;
      const ly = y - y0;
      if (eyeRawClean.data[i + 3] > 10) {
        eyeAll.data[i] = eyeRawClean.data[i];
        eyeAll.data[i + 1] = eyeRawClean.data[i + 1];
        eyeAll.data[i + 2] = eyeRawClean.data[i + 2];
        eyeAll.data[i + 3] = eyeRawClean.data[i + 3];
        fgMask[ly * rw + lx] = 1;
      } else {
        const r = rawFeaturesPng.data[i];
        const g = rawFeaturesPng.data[i + 1];
        const b = rawFeaturesPng.data[i + 2];
        const dist = Math.hypot(r, 255 - g, b);
        if (dist > 34 && g < 228) {
          const gate = smoothstep(34, 70, dist);
          const alpha = clamp(((255 - g) / Math.max(40, 255 - strokeRGB[1])) * 1.15 * gate, 0, 1);
          if (alpha > 0.08) {
            eyeAll.data[i] = strokeRGB[0];
            eyeAll.data[i + 1] = strokeRGB[1];
            eyeAll.data[i + 2] = strokeRGB[2];
            eyeAll.data[i + 3] = Math.round(alpha * 255);
            fgMask[ly * rw + lx] = 1;
          }
        }
      }
    }
  }

  // 2. 4-connected components on strong foreground (alpha > 45) inside eye box so
  //    delicate double-eyelid creases detach cleanly from upper lashes even when ~2px apart!
  const strongMask = new Uint8Array(rw * rh);
  for (let ly = 0; ly < rh; ly++) {
    for (let lx = 0; lx < rw; lx++) {
      const i = ((y0 + ly) * W + (x0 + lx)) * 4;
      if (eyeAll.data[i + 3] > 52) strongMask[ly * rw + lx] = 1;
    }
  }
  const compId = new Int32Array(rw * rh).fill(-1);
  const comps = [];
  const q = new Int32Array(rw * rh);
  for (let p = 0; p < rw * rh; p++) {
    if (!strongMask[p] || compId[p] !== -1) continue;
    const cid = comps.length;
    let head = 0, tail = 0;
    q[tail++] = p;
    compId[p] = cid;
    let cnt = 0, sumY = 0, minY = rh, maxY = -1;
    while (head < tail) {
      const cur = q[head++];
      const cx = cur % rw;
      const cy = (cur - cx) / rw;
      cnt++;
      sumY += cy;
      if (cy < minY) minY = cy;
      if (cy > maxY) maxY = cy;
      const nbrs = [
        [cx - 1, cy],
        [cx + 1, cy],
        [cx, cy - 1],
        [cx, cy + 1],
      ];
      for (const [nx, ny] of nbrs) {
        if (nx < 0 || nx >= rw || ny < 0 || ny >= rh) continue;
        const np = ny * rw + nx;
        if (strongMask[np] && compId[np] === -1) {
          compId[np] = cid;
          q[tail++] = np;
        }
      }
    }
    comps.push({ cid, cnt, meanY: sumY / cnt, minY, maxY });
  }

  comps.sort((a, b) => b.cnt - a.cnt);
  const mainCompId = comps.length > 0 ? comps[0].cid : -1;
  const mainMeanY = comps.length > 0 ? comps[0].meanY : rh * 0.5;
  const creaseCompIds = new Set(
    comps
      .filter((c) => c.cid !== mainCompId && c.cnt >= 5 && c.meanY < mainMeanY - 5)
      .map((c) => c.cid)
  );
  // Propagate soft fringe pixels (alpha 10..52) to nearest labeled component within 2px
  const finalLabel = new Int32Array(compId);
  for (let ly = 0; ly < rh; ly++) {
    for (let lx = 0; lx < rw; lx++) {
      const idx = ly * rw + lx;
      if (finalLabel[idx] !== -1 || !fgMask[idx]) continue;
      let found = -1;
      for (let rad = 1; rad <= 2 && found === -1; rad++) {
        for (let dy = -rad; dy <= rad && found === -1; dy++) {
          for (let dx = -rad; dx <= rad; dx++) {
            const nx = lx + dx, ny = ly + dy;
            if (nx >= 0 && nx < rw && ny >= 0 && ny < rh && compId[ny * rw + nx] !== -1) {
              found = compId[ny * rw + nx];
              break;
            }
          }
        }
      }
      finalLabel[idx] = found;
    }
  }

  const creasePng = createEmpty(W, H);
  const eyeClean = createEmpty(W, H);
  for (let ly = 0; ly < rh; ly++) {
    for (let lx = 0; lx < rw; lx++) {
      const cid = finalLabel[ly * rw + lx];
      if (cid === -1) continue;
      const x = x0 + lx;
      const y = y0 + ly;
      const i = (y * W + x) * 4;
      if (creaseCompIds.has(cid)) {
        creasePng.data[i] = eyeAll.data[i];
        creasePng.data[i + 1] = eyeAll.data[i + 1];
        creasePng.data[i + 2] = eyeAll.data[i + 2];
        creasePng.data[i + 3] = eyeAll.data[i + 3];
      } else if (cid === mainCompId || comps.find((c) => c.cid === cid)?.cnt >= 10) {
        eyeClean.data[i] = eyeAll.data[i];
        eyeClean.data[i + 1] = eyeAll.data[i + 1];
        eyeClean.data[i + 2] = eyeAll.data[i + 2];
        eyeClean.data[i + 3] = eyeAll.data[i + 3];
      }
    }
  }
  despillDarkStrokes(creasePng);

  // 3. Robust iris ellipse fit using 3rd-97th percentile of strict jewel-iris chroma pixels
  const irisXs = [];
  const irisYs = [];
  for (let y = y0; y <= y1; y++) {
    for (let x = x0; x <= x1; x++) {
      const i = (y * W + x) * 4;
      const r = eyeClean.data[i];
      const g = eyeClean.data[i + 1];
      const b = eyeClean.data[i + 2];
      const a = eyeClean.data[i + 3];
      if (a > 140 && isIrisColor(r, g, b)) {
        irisXs.push(x);
        irisYs.push(y);
      }
    }
  }
  irisXs.sort((a, b) => a - b);
  irisYs.sort((a, b) => a - b);
  const qVal = (arr, qFrac) => arr[clamp(Math.floor(arr.length * qFrac), 0, arr.length - 1)];

  const cx = irisXs.length > 20 ? (qVal(irisXs, 0.04) + qVal(irisXs, 0.96)) * 0.5 : (x0 + x1) * 0.5;
  const cy = irisYs.length > 20 ? (qVal(irisYs, 0.04) + qVal(irisYs, 0.96)) * 0.5 : (y0 + y1) * 0.5;
  const rx = irisXs.length > 20 ? clamp((qVal(irisXs, 0.97) - qVal(irisXs, 0.03)) * 0.53, 13, maxRx) : 16;
  const ry = irisYs.length > 20 ? clamp((qVal(irisYs, 0.97) - qVal(irisYs, 0.03)) * 0.53, 14, maxRy) : 16;

  // 4. Classify eye pixels cleanly: interior (white sclera + jewel iris) vs lashes (upper arch + outer wings + lower rim)
  const isLash = new Uint8Array(W * H);
  const isInterior = new Uint8Array(W * H);

  for (let y = y0; y <= y1; y++) {
    for (let x = x0; x <= x1; x++) {
      const i = (y * W + x) * 4;
      const r = eyeClean.data[i];
      const g = eyeClean.data[i + 1];
      const b = eyeClean.data[i + 2];
      const a = eyeClean.data[i + 3];
      if (a < 14) continue;

      const lum = 0.299 * r + 0.587 * g + 0.114 * b;
      const dIris = Math.hypot((x - cx) / rx, (y - cy) / ry);
      const irisChroma = isIrisColor(r, g, b);

      const isAboveIrisUpperLash = y < cy - ry * 0.82 && lum < 175 && !irisChroma;
      const isOuterWingOrSideLash = dIris > 1.04 && lum < 172;
      const isLowerRimLash = y > cy + ry * 0.88 && lum < 178 && !irisChroma;

      if (isAboveIrisUpperLash || isOuterWingOrSideLash || isLowerRimLash) {
        isLash[y * W + x] = 1;
      } else {
        isInterior[y * W + x] = 1;
      }
    }
  }

  const scleraPng = createEmpty(W, H);
  const irisPng = createEmpty(W, H);
  const hlMainPng = createEmpty(W, H);
  const hlSubPng = createEmpty(W, H);
  const lashesUpperPng = createEmpty(W, H);
  const lashesLowerPng = createEmpty(W, H);

  // 5. Build smooth continuous shaded sclera aperture (always includes full iris ellipse interior -> zero bottom notches!)
  const colTop = new Int32Array(W).fill(9999);
  const colBot = new Int32Array(W).fill(-1);
  for (let y = y0; y <= y1; y++) {
    for (let x = x0; x <= x1; x++) {
      const dIris = Math.hypot((x - cx) / rx, (y - cy) / ry);
      if (isInterior[y * W + x] || dIris <= 1.0) {
        if (y < colTop[x]) colTop[x] = y;
        if (y > colBot[x]) colBot[x] = y;
      }
    }
  }

  for (let x = x0; x <= x1; x++) {
    if (colBot[x] < colTop[x]) continue;
    const topY = Math.max(y0, colTop[x] - 2);
    const botY = Math.min(y1, colBot[x] + 1);
    const span = Math.max(1, botY - topY);
    for (let y = topY; y <= botY; y++) {
      const t = (y - topY) / span;
      const shadow = Math.max(0, 1 - t / 0.36);
      const i = (y * W + x) * 4;
      scleraPng.data[i] = Math.round(253 - shadow * (253 - scleraShadowRGB[0]));
      scleraPng.data[i + 1] = Math.round(252 - shadow * (252 - scleraShadowRGB[1]));
      scleraPng.data[i + 2] = Math.round(255 - shadow * (255 - scleraShadowRGB[2]));
      scleraPng.data[i + 3] = y === topY ? 200 : y === botY ? 215 : 255;
    }
  }

  // 6. Separate lashes, pure oval jewel iris, main highlight, and sub highlights (strictly inside iris!)
  for (let y = y0; y <= y1; y++) {
    for (let x = x0; x <= x1; x++) {
      const i = (y * W + x) * 4;
      const r = eyeClean.data[i];
      const g = eyeClean.data[i + 1];
      const b = eyeClean.data[i + 2];
      const a = eyeClean.data[i + 3];
      if (a < 10) continue;

      if (isLash[y * W + x]) {
        if (y >= cy + ry * 0.58) {
          lashesLowerPng.data[i] = r;
          lashesLowerPng.data[i + 1] = g;
          lashesLowerPng.data[i + 2] = b;
          lashesLowerPng.data[i + 3] = a;
        } else {
          lashesUpperPng.data[i] = r;
          lashesUpperPng.data[i + 1] = g;
          lashesUpperPng.data[i + 2] = b;
          lashesUpperPng.data[i + 3] = a;
        }
        continue;
      }

      const dx = (x - cx) / (rx * 1.06);
      const dy = (y - cy) / (ry * 1.06);
      const d = Math.hypot(dx, dy);
      if (d > 1.04) continue;

      const edgeFade = d < 0.90 ? 1 : Math.max(0, (1.04 - d) / 0.14);
      const lum = 0.299 * r + 0.587 * g + 0.114 * b;
      const sat = Math.max(r, g, b) - Math.min(r, g, b);

      // Highlights STRICTLY inside the jewel iris (d < 0.84) so sclera NEVER leaks into highlights!
      const isMainHighlight = d < 0.84 && lum > 218 && sat < 58 && y < cy + ry * 0.18 && x < cx + rx * 0.22;
      const isSubHighlight =
        !isMainHighlight &&
        d < 0.80 &&
        ((lum > 220 && sat < 68) || (lum > 196 && sat < 86 && (x > cx + 2 || y > cy + 4)));

      if (isMainHighlight) {
        hlMainPng.data[i] = r;
        hlMainPng.data[i + 1] = g;
        hlMainPng.data[i + 2] = b;
        hlMainPng.data[i + 3] = Math.round(a * edgeFade);
        const tY = clamp((y - (cy - ry)) / (2 * ry), 0, 1);
        irisPng.data[i] = Math.round(irisFillTop[0] * (1 - tY) + irisFillBot[0] * tY);
        irisPng.data[i + 1] = Math.round(irisFillTop[1] * (1 - tY) + irisFillBot[1] * tY);
        irisPng.data[i + 2] = Math.round(irisFillTop[2] * (1 - tY) + irisFillBot[2] * tY);
        irisPng.data[i + 3] = Math.round(a * edgeFade);
      } else if (isSubHighlight) {
        hlSubPng.data[i] = r;
        hlSubPng.data[i + 1] = g;
        hlSubPng.data[i + 2] = b;
        hlSubPng.data[i + 3] = Math.round(a * 0.9 * edgeFade);
        const tY = clamp((y - (cy - ry)) / (2 * ry), 0, 1);
        irisPng.data[i] = Math.round(r * 0.45 + (irisFillTop[0] * (1 - tY) + irisFillBot[0] * tY) * 0.55);
        irisPng.data[i + 1] = Math.round(g * 0.45 + (irisFillTop[1] * (1 - tY) + irisFillBot[1] * tY) * 0.55);
        irisPng.data[i + 2] = Math.round(b * 0.45 + (irisFillTop[2] * (1 - tY) + irisFillBot[2] * tY) * 0.55);
        irisPng.data[i + 3] = Math.round(a * edgeFade);
      } else {
        irisPng.data[i] = r;
        irisPng.data[i + 1] = g;
        irisPng.data[i + 2] = b;
        irisPng.data[i + 3] = Math.round(a * edgeFade);
      }
    }
  }

  despillDarkStrokes(lashesUpperPng);
  despillDarkStrokes(lashesLowerPng);

  return {
    scleraPng,
    irisPng,
    hlMainPng,
    hlSubPng,
    lashesUpperPng,
    lashesLowerPng,
    creasePng,
    center: [cx, cy],
  };
}

/**
 * Splits cheerful open anime mouth into 4 hardware-stenciled AIUEO layers:
 * mouth_cavity (stencil mask), mouth_teeth, mouth_tongue, mouth_lip_open.
 */
function splitOpenMouth(rawHappyPng, region, strokeRGB) {
  const clean = chromaKeyClean(rawHappyPng, { minComponentPx: 4, neutralizeWhiteLace: true });
  const { x0, x1, y0, y1 } = region;

  const cavity = createEmpty(W, H);
  const teeth = createEmpty(W, H);
  const tongue = createEmpty(W, H);
  const lipOpen = createEmpty(W, H);

  // Measure mouth vertical bounds
  let minY = y1;
  let maxY = y0;
  for (let y = y0; y <= y1; y++) {
    for (let x = x0; x <= x1; x++) {
      if (clean.data[(y * W + x) * 4 + 3] > 30) {
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }
  const spanY = Math.max(8, maxY - minY);

  for (let y = y0; y <= y1; y++) {
    for (let x = x0; x <= x1; x++) {
      const i = (y * W + x) * 4;
      let r = clean.data[i];
      let g = clean.data[i + 1];
      let b = clean.data[i + 2];
      let a = clean.data[i + 3];

      // Recover thin dark outer lip line against green
      if (a < 18) {
        const rr = rawHappyPng.data[i];
        const rg = rawHappyPng.data[i + 1];
        const rb = rawHappyPng.data[i + 2];
        const dist = Math.hypot(rr, 255 - rg, rb);
        if (dist > 48 && rg < 215) {
          a = Math.round(clamp(((255 - rg) / 210) * smoothstep(48, 86, dist), 0, 1) * 255);
          r = strokeRGB[0];
          g = strokeRGB[1];
          b = strokeRGB[2];
        }
      }
      if (a < 18) continue;

      const lum = 0.299 * r + 0.587 * g + 0.114 * b;
      const relY = (y - minY) / spanY;
      const isOutline = lum < 118 || (relY < 0.16 && lum < 155);
      const isTeeth = !isOutline && lum > 205 && r - b < 38 && relY <= 0.45;
      const isTongue = !isOutline && !isTeeth && r > 175 && g > 95 && relY >= 0.34;

      if (isOutline) {
        lipOpen.data[i] = r;
        lipOpen.data[i + 1] = g;
        lipOpen.data[i + 2] = b;
        lipOpen.data[i + 3] = a;
        cavity.data[i] = 132;
        cavity.data[i + 1] = 54;
        cavity.data[i + 2] = 74;
        cavity.data[i + 3] = Math.round(a * 0.85);
      } else {
        cavity.data[i] = 142;
        cavity.data[i + 1] = 58;
        cavity.data[i + 2] = 78;
        cavity.data[i + 3] = a;
        if (isTeeth) {
          teeth.data[i] = Math.min(255, r + 6);
          teeth.data[i + 1] = Math.min(255, g + 6);
          teeth.data[i + 2] = Math.min(255, b + 8);
          teeth.data[i + 3] = a;
        } else if (isTongue) {
          tongue.data[i] = r;
          tongue.data[i + 1] = g;
          tongue.data[i + 2] = b;
          tongue.data[i + 3] = a;
        } else {
          cavity.data[i] = r;
          cavity.data[i + 1] = g;
          cavity.data[i + 2] = b;
          cavity.data[i + 3] = a;
        }
      }
    }
  }
  despillDarkStrokes(cavity);
  despillDarkStrokes(lipOpen);
  return { cavity, teeth, tongue, lipOpen };
}

function buildNeckShadow(bodyInnerPng, ncx, ncy, nrx = 32, nry = 20, tint = [125, 86, 118]) {
  const neckShadow = createEmpty(W, H);
  for (let y = Math.max(0, ncy - 26); y <= Math.min(H - 1, ncy + 26); y++) {
    for (let x = Math.max(0, ncx - 38); x <= Math.min(W - 1, ncx + 38); x++) {
      const bi = (y * W + x) * 4;
      if (bodyInnerPng.data[bi + 3] < 120 || bodyInnerPng.data[bi] < 140) continue;
      const d = Math.hypot((x - ncx) / nrx, (y - ncy) / nry);
      if (d < 1.0) {
        const falloff = Math.pow(1 - d, 1.5);
        neckShadow.data[bi] = tint[0];
        neckShadow.data[bi + 1] = tint[1];
        neckShadow.data[bi + 2] = tint[2];
        neckShadow.data[bi + 3] = Math.round(falloff * 110);
      }
    }
  }
  return neckShadow;
}

/**
 * Generates subtle skin-matched tucked anime ears for 2.5D negative-X parallax peek on yaw.
 */
function buildMatchedEars(faceBasePng, earY, leftEarX, rightEarX, lineRGB) {
  // Sample cheek skin color from faceBasePng
  const sampleIdx = (Math.round(earY) * W + MID_X) * 4;
  const sr = faceBasePng.data[sampleIdx] || 252;
  const sg = faceBasePng.data[sampleIdx + 1] || 235;
  const sb = faceBasePng.data[sampleIdx + 2] || 226;

  function drawEar(cx, cy, side) {
    const out = createEmpty(W, H);
    const rx = 11;
    const ry = 21;
    for (let y = Math.floor(cy - ry - 3); y <= Math.ceil(cy + ry + 3); y++) {
      for (let x = Math.floor(cx - rx - 3); x <= Math.ceil(cx + rx + 3); x++) {
        const dx = (x - cx) / rx;
        const dy = (y - cy) / ry;
        const tiltDx = dx - dy * 0.14 * side;
        const d = Math.hypot(tiltDx, dy);
        if (d > 1.08) continue;
        const i = (y * W + x) * 4;
        if (d > 0.86) {
          const edgeA = clamp((1.08 - d) / 0.22, 0, 1);
          out.data[i] = lineRGB[0];
          out.data[i + 1] = lineRGB[1];
          out.data[i + 2] = lineRGB[2];
          out.data[i + 3] = Math.round(edgeA * 235);
        } else {
          const innerShadow = smoothstep(0.05, 0.72, Math.hypot(tiltDx - 0.12 * side, dy - 0.08));
          const mixS = (1 - innerShadow) * 0.14;
          out.data[i] = Math.round(sr * (1 - mixS) + (sr - 26) * mixS);
          out.data[i + 1] = Math.round(sg * (1 - mixS) + (sg - 42) * mixS);
          out.data[i + 2] = Math.round(sb * (1 - mixS) + (sb - 38) * mixS);
          out.data[i + 3] = 255;
        }
      }
    }
    return out;
  }

  return {
    earR: drawEar(rightEarX, earY, -1),
    earL: drawEar(leftEarX, earY, 1),
  };
}

/**
 * Generates crisp 256x256 portrait avatar.png centered on the character's head & eyes.
 */
function buildPortraitAvatar(masterCleanPng, cropBox, bgRGB) {
  const size = 256;
  const out = new PNG({ width: size, height: size });
  const { x0, y0, w, h } = cropBox;
  for (let py = 0; py < size; py++) {
    const sy = y0 + ((py + 0.5) / size) * h;
    const yFloor = clamp(Math.floor(sy), 0, H - 2);
    const fy = sy - yFloor;
    for (let px = 0; px < size; px++) {
      const sx = x0 + ((px + 0.5) / size) * w;
      const xFloor = clamp(Math.floor(sx), 0, W - 2);
      const fx = sx - xFloor;

      let r = 0, g = 0, b = 0, a = 0;
      const weights = [
        [(1 - fx) * (1 - fy), yFloor * W + xFloor],
        [fx * (1 - fy), yFloor * W + xFloor + 1],
        [(1 - fx) * fy, (yFloor + 1) * W + xFloor],
        [fx * fy, (yFloor + 1) * W + xFloor + 1],
      ];
      for (const [wt, idx] of weights) {
        const k = idx * 4;
        const pa = masterCleanPng.data[k + 3] / 255;
        r += masterCleanPng.data[k] * pa * wt;
        g += masterCleanPng.data[k + 1] * pa * wt;
        b += masterCleanPng.data[k + 2] * pa * wt;
        a += pa * wt;
      }
      const di = (py * size + px) * 4;
      out.data[di] = clamp(Math.round(r + bgRGB[0] * (1 - a)), 0, 255);
      out.data[di + 1] = clamp(Math.round(g + bgRGB[1] * (1 - a)), 0, 255);
      out.data[di + 2] = clamp(Math.round(b + bgRGB[2] * (1 - a)), 0, 255);
      out.data[di + 3] = 255;
    }
  }
  return out;
}

function alphaComposite(dst, src, dx = 0, dy = 0, opacity = 1) {
  const dw = dst.width;
  const dh = dst.height;
  for (let y = 0; y < src.height; y++) {
    const ty = Math.round(y + dy);
    if (ty < 0 || ty >= dh) continue;
    for (let x = 0; x < src.width; x++) {
      const tx = Math.round(x + dx);
      if (tx < 0 || tx >= dw) continue;
      const si = (y * src.width + x) * 4;
      const sa = (src.data[si + 3] / 255) * opacity;
      if (sa <= 0.001) continue;
      const di = (ty * dw + tx) * 4;
      const da = dst.data[di + 3] / 255;
      const outA = sa + da * (1 - sa);
      if (outA > 0) {
        dst.data[di] = Math.round((src.data[si] * sa + dst.data[di] * da * (1 - sa)) / outA);
        dst.data[di + 1] = Math.round((src.data[si + 1] * sa + dst.data[di + 1] * da * (1 - sa)) / outA);
        dst.data[di + 2] = Math.round((src.data[si + 2] * sa + dst.data[di + 2] * da * (1 - sa)) / outA);
        dst.data[di + 3] = Math.round(outA * 255);
      }
    }
  }
}

function fillBg(png, r, g, b) {
  for (let i = 0; i < png.data.length; i += 4) {
    png.data[i] = r;
    png.data[i + 1] = g;
    png.data[i + 2] = b;
    png.data[i + 3] = 255;
  }
}

function writeSanityAndAudit(packId, masterClean, targetDir, rig, auditParts) {
  const partsDir = path.join(targetDir, 'parts');
  const comp = createEmpty(W * 3, H);
  fillBg(comp, 22, 26, 38);

  // Panel 1: Despilled original master
  alphaComposite(comp, masterClean, 0, 0, 1);

  // Panel 2: Neutral rig composite in exact zIndex order (skipping closed eyes, open mouth, starry, props)
  const neutralSkip = new Set([
    'eye_R_closed', 'eye_L_closed', 'eye_R_starry', 'eye_L_starry',
    'mouth_cavity', 'mouth_tongue', 'mouth_teeth', 'mouth_lip_open', 'mouth_pout',
  ]);
  for (const p of rig.parts) {
    if (!p.visible || p.opacity <= 0 || neutralSkip.has(p.id)) continue;
    const img = PNG.sync.read(fs.readFileSync(path.join(partsDir, `${p.id}.png`)));
    alphaComposite(comp, img, W + p.bounds.x, p.bounds.y, p.opacity);
  }

  // Panel 3: Starry + Open Mouth + All Props showcase!
  const showcaseSkip = new Set(['eye_R_closed', 'eye_L_closed', 'mouth_closed', 'mouth_pout']);
  for (const p of rig.parts) {
    if (showcaseSkip.has(p.id)) continue;
    const img = PNG.sync.read(fs.readFileSync(path.join(partsDir, `${p.id}.png`)));
    const op = p.id.endsWith('_starry') || p.id.startsWith('prop_') ? 1 : p.opacity;
    alphaComposite(comp, img, W * 2 + p.bounds.x, p.bounds.y, op);
  }

  fs.writeFileSync(path.join(SCRATCH_DIR, `${packId}_sanity_compare.png`), PNG.sync.write(comp));

  // Zoomed Eye & Mouth Layer Audit Grid (5 cols x 3 rows, 160x140 cells)
  const cellW = 160;
  const cellH = 140;
  const cols = 5;
  const rows = Math.ceil(auditParts.length / cols);
  const grid = createEmpty(cols * cellW, rows * cellH);
  fillBg(grid, 34, 40, 56);
  // Subtle checkerboard inside each cell
  for (let y = 0; y < grid.height; y++) {
    for (let x = 0; x < grid.width; x++) {
      if ((((x >> 3) + (y >> 3)) & 1) === 0) {
        const i = (y * grid.width + x) * 4;
        grid.data[i] = 44;
        grid.data[i + 1] = 52;
        grid.data[i + 2] = 72;
      }
    }
  }
  auditParts.forEach((item, idx) => {
    const col = idx % cols;
    const row = Math.floor(idx / cols);
    const p = rig.parts.find((x) => x.id === item.id);
    if (!p) return;
    const img = PNG.sync.read(fs.readFileSync(path.join(partsDir, `${p.id}.png`)));
    const scale = Math.min(2, Math.floor(Math.min((cellW - 16) / img.width, (cellH - 16) / img.height)) || 1);
    const ox = col * cellW + Math.floor((cellW - img.width * scale) * 0.5);
    const oy = row * cellH + Math.floor((cellH - img.height * scale) * 0.5);
    for (let sy = 0; sy < img.height; sy++) {
      for (let sx = 0; sx < img.width; sx++) {
        const si = (sy * img.width + sx) * 4;
        const sa = img.data[si + 3] / 255;
        if (sa <= 0.01) continue;
        for (let dy = 0; dy < scale; dy++) {
          for (let dx = 0; dx < scale; dx++) {
            const tx = ox + sx * scale + dx;
            const ty = oy + sy * scale + dy;
            if (tx < 0 || tx >= grid.width || ty < 0 || ty >= grid.height) continue;
            const di = (ty * grid.width + tx) * 4;
            grid.data[di] = Math.round(img.data[si] * sa + grid.data[di] * (1 - sa));
            grid.data[di + 1] = Math.round(img.data[si + 1] * sa + grid.data[di + 1] * (1 - sa));
            grid.data[di + 2] = Math.round(img.data[si + 2] * sa + grid.data[di + 2] * (1 - sa));
            grid.data[di + 3] = 255;
          }
        }
      }
    }
  });
  fs.writeFileSync(path.join(SCRATCH_DIR, `${packId}_eye_mouth_audit.png`), PNG.sync.write(grid));
  console.log(`[${packId}] Wrote sanity compare & eye/mouth audit to ${SCRATCH_DIR}`);
}

// ===========================================================================
// CHARACTER 1: 晓美焰 (Akemi Homura) — 46 Commercial NB3 RGBA Parts
// ===========================================================================
function buildHomura() {
  const srcDir = path.join(REPO_ROOT, 'assets-src', 'homura');
  const targetDir = path.join(REPO_ROOT, 'public', 'characters', 'homura');
  const required = [
    'master_front.png',
    'sheet_face_earless.png',
    'sheet_body_inner.png',
    'sheet_back_hair.png',
    'sheet_bangs.png',
    'sheet_hair_sides.png',
    'sheet_headband_arms_skirt.png',
    'sheet_jacket_torso.png',
    'sheet_features_neutral.png',
    'sheet_expr_happy_open.png',
    'sheet_bow_pout_starry_props.png',
  ];
  assertSourcesExist(srcDir, required);

  const rawMaster = loadRequiredPng(srcDir, 'master_front.png', W, H);
  const rawFace = loadRequiredPng(srcDir, 'sheet_face_earless.png', W, H);
  const rawBody = loadRequiredPng(srcDir, 'sheet_body_inner.png', W, H);
  const rawBackHair = loadRequiredPng(srcDir, 'sheet_back_hair.png', W, H);
  const rawBangs = loadRequiredPng(srcDir, 'sheet_bangs.png', W, H);
  const rawSides = loadRequiredPng(srcDir, 'sheet_hair_sides.png', W, H);
  const rawHeadArmsSkirt = loadRequiredPng(srcDir, 'sheet_headband_arms_skirt.png', W, H);
  const rawJacket = loadRequiredPng(srcDir, 'sheet_jacket_torso.png', W, H);
  const rawFeatures = loadRequiredPng(srcDir, 'sheet_features_neutral.png', W, H);
  const rawHappy = loadRequiredPng(srcDir, 'sheet_expr_happy_open.png', W, H);
  const rawBowProps = loadRequiredPng(srcDir, 'sheet_bow_pout_starry_props.png', W, H);

  const masterClean = chromaKeyClean(rawMaster);
  const faceBase = chromaKeyClean(rawFace);
  const bodyFull = chromaKeyClean(rawBody);
  const backHair = chromaKeyClean(rawBackHair);
  const hairBangs = chromaKeyClean(rawBangs);
  const hairSides = chromaKeyClean(rawSides);
  const headArmsSkirt = chromaKeyClean(rawHeadArmsSkirt);
  const jacketTorso = chromaKeyClean(rawJacket);
  const bowPropsClean = chromaKeyClean(rawBowProps);

  // Split Homura's pointed white-trimmed black bodice waistcoat ABOVE skirt_pleated
  // Exact measured white V-hem contour from sheet_body_inner.png
  const vHemPts = [
    [300, 770],
    [324, 794],
    [354, 818],
    [384, 838],
    [408, 796],
    [432, 750],
    [456, 797],
    [480, 837],
    [510, 817],
    [540, 793],
    [564, 768],
  ];
  const bodiceWaist = copyRegion(bodyFull, (x, y, r, g, b, a) => {
    if (y < 410 || y > 844) return false;
    const maxY = interpPiecewise(x, vHemPts);
    if (y > maxY + 1) return false;
    const fade = y > maxY - 2 ? clamp((maxY + 1 - y) / 3, 0, 1) : 1;
    return [r, g, b, Math.round(a * fade)];
  });

  // Split headband, arm_R, arm_L, skirt_pleated (completely disjoint in sheet_headband_arms_skirt!)
  const headband = copyRegion(headArmsSkirt, (x, y) => y <= 195);
  const armR = copyRegion(headArmsSkirt, (x, y) => y >= 390 && x <= 338 && (y < 710 || x < 240 - (y - 710) * 0.25));
  const armL = copyRegion(headArmsSkirt, (x, y) => y >= 390 && x >= 526 && (y < 710 || x > 624 + (y - 710) * 0.25));
  const skirtPleated = copyRegion(
    headArmsSkirt,
    (x, y) => y >= 690 && x >= 175 && x <= 689 && !(x < 240 - (y - 710) * 0.25) && !(x > 624 + (y - 710) * 0.25)
  );

  // Split hair sides
  const hairSideR = copyRegion(hairSides, (x) => x < MID_X);
  const hairSideL = copyRegion(hairSides, (x) => x >= MID_X);

  // Split bow, pout, starry, soul gem, clockwork time shield
  const waistRibbon = copyRegion(bowPropsClean, (x, y) => x >= 340 && x <= 525 && y >= 395 && y <= 625);
  const mouthPout = despillDarkStrokes(copyRegion(bowPropsClean, (x, y) => x >= 400 && x <= 465 && y >= 316 && y <= 362));
  const propSoulGem = copyRegion(bowPropsClean, (x, y) => x >= 60 && x <= 265 && y >= 240 && y <= 530);
  const propHandShield = copyRegion(bowPropsClean, (x, y) => x >= 560 && x <= 858 && y >= 635 && y <= 995);

  const starryR = extractGlowingStars(rawBowProps, { x0: 332, x1: 416, y0: 224, y1: 306 }, [225, 195, 255]);
  const starryL = extractGlowingStars(rawBowProps, { x0: 452, x1: 534, y0: 224, y1: 306 }, [225, 195, 255]);

  // Facial micro-parts
  const homuraStroke = [56, 44, 68];
  const browR = despillDarkStrokes(extractThinDarkStroke(rawFeatures, homuraStroke, { x0: 338, x1: 414, y0: 214, y1: 240 }));
  const browL = despillDarkStrokes(extractThinDarkStroke(rawFeatures, homuraStroke, { x0: 448, x1: 526, y0: 214, y1: 240 }));
  const nose = extractFromSkinDiff(rawMaster, rawFace, { x0: 424, x1: 440, y0: 298, y1: 318 }, 5.5, 10);
  const mouthClosed = extractFromSkinDiff(rawMaster, rawFace, { x0: 410, x1: 454, y0: 326, y1: 348 }, 5.2, 10);

  const homuraEyePalette = {
    isIrisColor: (r, g, b) => b - g > 28 && 0.299 * r + 0.587 * g + 0.114 * b < 200,
    strokeRGB: homuraStroke,
    scleraShadowRGB: [215, 210, 232],
    irisFillTop: [72, 54, 128],
    irisFillBot: [188, 140, 228],
  };
  const eyeR = splitJewelEye(rawFeatures, { x0: 334, x1: 418, y0: 238, y1: 298, maxRx: 17.5, maxRy: 17.0 }, homuraEyePalette);
  const eyeL = splitJewelEye(rawFeatures, { x0: 444, x1: 530, y0: 238, y1: 298, maxRx: 17.5, maxRy: 17.0 }, homuraEyePalette);

  const eyeRClosed = despillDarkStrokes(extractThinDarkStroke(rawHappy, homuraStroke, { x0: 340, x1: 410, y0: 252, y1: 288 }, { distLo: 28, distHi: 68, boost: 1.25 }));
  const eyeLClosed = despillDarkStrokes(extractThinDarkStroke(rawHappy, homuraStroke, { x0: 454, x1: 524, y0: 252, y1: 288 }, { distLo: 28, distHi: 68, boost: 1.25 }));
  const openMouth = splitOpenMouth(rawHappy, { x0: 400, x1: 464, y0: 318, y1: 360 }, homuraStroke);

  const neckShadow = buildNeckShadow(bodyFull, MID_X, 376, 30, 18, [118, 86, 128]);
  const { earR, earL } = buildMatchedEars(faceBase, 282, 534, 330, [145, 108, 118]);

  const headPivot = [432, 366];
  const neckPivot = [432, 412];
  const mouthCenter = [432, 336];

  const writer = createAtomicPackWriter(targetDir, 'homura', W, H);
  const reg = (cfg) => writer.registerPart(cfg);

  reg({ id: 'back_hair', name: 'Back Hair (Waist-Length)', nameZh: '黑长直后发（三段摆锤）', group: 'hair', png: backHair, pivotPx: [432, 185], meshCols: 16, meshRows: 16 });
  reg({ id: 'arm_R', name: 'Right Arm & Bolero Sleeve', nameZh: '右臂与白色短袖', group: 'body', png: armR, pivotPx: [315, 455], meshCols: 10, meshRows: 14 });
  reg({ id: 'arm_L', name: 'Left Arm & Bolero Sleeve', nameZh: '左臂与白色短袖', group: 'body', png: armL, pivotPx: [549, 455], meshCols: 10, meshRows: 14 });
  reg({ id: 'body_inner', name: 'Inner Body, Neck & Argyle Tights', nameZh: '内搭躯干、延伸颈部与菱格长袜', group: 'body', png: bodyFull, pivotPx: neckPivot, meshCols: 16, meshRows: 36 });
  reg({ id: 'neck_shadow', name: 'Dynamic Chin Shadow', nameZh: '动态下颌颈影', group: 'body', png: neckShadow, pivotPx: [432, 376], meshCols: 6, meshRows: 4, clipBy: 'body_inner' });
  reg({ id: 'skirt_pleated', name: 'Pleated Diamond Skirt', nameZh: '菱格百褶魔法裙摆', group: 'body', png: skirtPleated, pivotPx: [432, 720], meshCols: 16, meshRows: 14 });
  reg({ id: 'bodice_waist', name: 'Pointed Charcoal Waistcoat', nameZh: '黑底白边马甲下摆', group: 'body', png: bodiceWaist, pivotPx: [432, 620], meshCols: 12, meshRows: 14 });
  reg({ id: 'jacket_torso', name: 'White Bolero & Lavender Collar', nameZh: '白色短外套与淡紫水手领', group: 'body', png: jacketTorso, pivotPx: [432, 430], meshCols: 14, meshRows: 12 });
  reg({ id: 'waist_ribbon', name: 'Violet Satin Bow & Diamond Brooch', nameZh: '深紫缎带领结与紫晶菱形胸针', group: 'accessory', png: waistRibbon, pivotPx: [432, 442], meshCols: 8, meshRows: 12 });

  reg({ id: 'ear_R', name: 'Right Ear (2.5D Depth)', nameZh: '右耳（反视差景深）', group: 'head', png: earR, pivotPx: [330, 282], meshCols: 4, meshRows: 4 });
  reg({ id: 'ear_L', name: 'Left Ear (2.5D Depth)', nameZh: '左耳（反视差景深）', group: 'head', png: earL, pivotPx: [534, 282], meshCols: 4, meshRows: 4 });
  reg({ id: 'face_base', name: 'Earless Porcelain Face', nameZh: '无耳脸部底模（四阶贝塞尔）', group: 'head', png: faceBase, pivotPx: headPivot, meshCols: 14, meshRows: 14 });
  reg({ id: 'nose', name: 'Nose (+2.5D Parallax)', nameZh: '鼻尖（高景深视差）', group: 'face', png: nose, pivotPx: [432, 308], meshCols: 2, meshRows: 2 });

  // 9-layer Jelly Eyes per eye
  reg({ id: 'eye_R_sclera', name: 'Right Sclera (Mask)', nameZh: '右眼眼白（蒙版）', group: 'face', png: eyeR.scleraPng, pivotPx: eyeR.center, meshCols: 8, meshRows: 4 });
  reg({ id: 'eye_L_sclera', name: 'Left Sclera (Mask)', nameZh: '左眼眼白（蒙版）', group: 'face', png: eyeL.scleraPng, pivotPx: eyeL.center, meshCols: 8, meshRows: 4 });
  reg({ id: 'eye_R_iris', name: 'Right Amethyst Iris (Jelly)', nameZh: '右眼紫晶虹膜（果冻物理）', group: 'face', png: eyeR.irisPng, pivotPx: eyeR.center, meshCols: 6, meshRows: 6, clipBy: 'eye_R_sclera' });
  reg({ id: 'eye_L_iris', name: 'Left Amethyst Iris (Jelly)', nameZh: '左眼紫晶虹膜（果冻物理）', group: 'face', png: eyeL.irisPng, pivotPx: eyeL.center, meshCols: 6, meshRows: 6, clipBy: 'eye_L_sclera' });
  reg({ id: 'eye_R_highlight_sub', name: 'Right Sub-Sparkle', nameZh: '右眼次高光', group: 'face', png: eyeR.hlSubPng, pivotPx: eyeR.center, meshCols: 4, meshRows: 4, clipBy: 'eye_R_sclera' });
  reg({ id: 'eye_L_highlight_sub', name: 'Left Sub-Sparkle', nameZh: '左眼次高光', group: 'face', png: eyeL.hlSubPng, pivotPx: eyeL.center, meshCols: 4, meshRows: 4, clipBy: 'eye_L_sclera' });
  reg({ id: 'eye_R_highlight_main', name: 'Right Main Highlight', nameZh: '右眼果冻主高光', group: 'face', png: eyeR.hlMainPng, pivotPx: eyeR.center, meshCols: 4, meshRows: 4, clipBy: 'eye_R_sclera' });
  reg({ id: 'eye_L_highlight_main', name: 'Left Main Highlight', nameZh: '左眼果冻主高光', group: 'face', png: eyeL.hlMainPng, pivotPx: eyeL.center, meshCols: 4, meshRows: 4, clipBy: 'eye_L_sclera' });
  reg({ id: 'eye_R_starry', name: 'Right Starry Sparkle', nameZh: '右眼魔法星芒', group: 'face', png: starryR, pivotPx: eyeR.center, meshCols: 4, meshRows: 4, clipBy: 'eye_R_sclera', opacity: 0 });
  reg({ id: 'eye_L_starry', name: 'Left Starry Sparkle', nameZh: '左眼魔法星芒', group: 'face', png: starryL, pivotPx: eyeL.center, meshCols: 4, meshRows: 4, clipBy: 'eye_L_sclera', opacity: 0 });
  reg({ id: 'eye_R_lashes_lower', name: 'Right Lower Lash', nameZh: '右眼下睫毛', group: 'face', png: eyeR.lashesLowerPng, pivotPx: eyeR.center, meshCols: 6, meshRows: 2 });
  reg({ id: 'eye_L_lashes_lower', name: 'Left Lower Lash', nameZh: '左眼下睫毛', group: 'face', png: eyeL.lashesLowerPng, pivotPx: eyeL.center, meshCols: 6, meshRows: 2 });
  reg({ id: 'eye_R_lashes_upper', name: 'Right Upper Lash', nameZh: '右眼上睫毛（路径变形）', group: 'face', png: eyeR.lashesUpperPng, pivotPx: eyeR.center, meshCols: 8, meshRows: 4 });
  reg({ id: 'eye_L_lashes_upper', name: 'Left Upper Lash', nameZh: '左眼上睫毛（路径变形）', group: 'face', png: eyeL.lashesUpperPng, pivotPx: eyeL.center, meshCols: 8, meshRows: 4 });
  reg({ id: 'eye_R_crease', name: 'Right Double Eyelid', nameZh: '右眼双眼皮褶皱', group: 'face', png: eyeR.creasePng, pivotPx: eyeR.center, meshCols: 6, meshRows: 2 });
  reg({ id: 'eye_L_crease', name: 'Left Double Eyelid', nameZh: '左眼双眼皮褶皱', group: 'face', png: eyeL.creasePng, pivotPx: eyeL.center, meshCols: 6, meshRows: 2 });
  reg({ id: 'eye_R_closed', name: 'Right Closed Smile', nameZh: '右眼温柔闭眼', group: 'face', png: eyeRClosed, pivotPx: eyeR.center, meshCols: 8, meshRows: 4 });
  reg({ id: 'eye_L_closed', name: 'Left Closed Smile', nameZh: '左眼温柔闭眼', group: 'face', png: eyeLClosed, pivotPx: eyeL.center, meshCols: 8, meshRows: 4 });

  // 6-layer AIUEO/VBridger Mouth
  reg({ id: 'mouth_cavity', name: 'Mouth Cavity (Mask)', nameZh: '口腔内壁（蒙版）', group: 'face', png: openMouth.cavity, pivotPx: mouthCenter, meshCols: 8, meshRows: 6 });
  reg({ id: 'mouth_tongue', name: 'Mouth Tongue', nameZh: '舌头（蒙版裁剪）', group: 'face', png: openMouth.tongue, pivotPx: mouthCenter, meshCols: 6, meshRows: 4, clipBy: 'mouth_cavity' });
  reg({ id: 'mouth_teeth', name: 'Upper Teeth', nameZh: '上排牙齿（蒙版裁剪）', group: 'face', png: openMouth.teeth, pivotPx: mouthCenter, meshCols: 6, meshRows: 2, clipBy: 'mouth_cavity' });
  reg({ id: 'mouth_lip_open', name: 'Open Lip Outline', nameZh: '张口唇线（A/I/E）', group: 'face', png: openMouth.lipOpen, pivotPx: mouthCenter, meshCols: 8, meshRows: 6 });
  reg({ id: 'mouth_pout', name: 'Rounded Pout O/U', nameZh: '嘟嘴圆唇（O/U 专用）', group: 'face', png: mouthPout, pivotPx: mouthCenter, meshCols: 6, meshRows: 6 });
  reg({ id: 'mouth_closed', name: 'Closed Calm Lips', nameZh: '闭口沉静唇线', group: 'face', png: mouthClosed, pivotPx: mouthCenter, meshCols: 8, meshRows: 4 });

  // Brows, Front Hair & Headband
  reg({ id: 'brow_R', name: 'Right Eyebrow (Path)', nameZh: '右眉毛（三点曲线）', group: 'face', png: browR, pivotPx: [379, 229], meshCols: 8, meshRows: 2 });
  reg({ id: 'brow_L', name: 'Left Eyebrow (Path)', nameZh: '左眉毛（三点曲线）', group: 'face', png: browL, pivotPx: [483, 229], meshCols: 8, meshRows: 2 });
  reg({ id: 'hair_side_R', name: 'Right Side Hair Lock', nameZh: '右侧长发（三段摆）', group: 'hair', png: hairSideR, pivotPx: [345, 130], meshCols: 10, meshRows: 14 });
  reg({ id: 'hair_side_L', name: 'Left Side Hair Lock', nameZh: '左侧长发（三段摆）', group: 'hair', png: hairSideL, pivotPx: [519, 130], meshCols: 10, meshRows: 14 });
  reg({ id: 'hair_bangs', name: 'Front Bangs & Crown', nameZh: '前刘海与头顶发冠', group: 'hair', png: hairBangs, pivotPx: [432, 118], meshCols: 14, meshRows: 12 });
  reg({ id: 'headdress_headband', name: 'Lavender Satin Headband', nameZh: '淡紫缎面发箍', group: 'accessory', png: headband, pivotPx: [432, 128], meshCols: 10, meshRows: 4 });

  // Toggleable Signature Magical Girl Props (default hidden, enabled via Studio Props shelf!)
  reg({ id: 'prop_soul_gem', name: 'Purple Soul Gem', nameZh: '紫色灵魂宝石', group: 'accessory', png: propSoulGem, pivotPx: [162, 396], meshCols: 6, meshRows: 6, visible: false, includeInSanity: false });
  reg({ id: 'prop_hand_shield', name: 'Clockwork Time Shield', nameZh: '时间之盾', group: 'accessory', png: propHandShield, pivotPx: [705, 818], meshCols: 8, meshRows: 8, visible: false, includeInSanity: false });

  writer.writeAvatar(buildPortraitAvatar(masterClean, { x0: 256, y0: 54, w: 352, h: 352 }, [240, 236, 252]));

  const rig = writer.commit({
    modelName: '晓美焰 Akemi Homura · NB3 Flagship Live2D',
    version: '1.0.0-nb3-flagship',
    headPivot,
    neckPivot,
    eyeLCenter: eyeL.center.map((v) => Number(v.toFixed(2))),
    eyeRCenter: eyeR.center.map((v) => Number(v.toFixed(2))),
    mouthCenter,
  });

  console.log(`[homura] Committed ${rig.parts.length} RGBA parts to ${targetDir}`);
  writeSanityAndAudit('homura', masterClean, targetDir, rig, [
    { id: 'eye_R_sclera' }, { id: 'eye_R_iris' }, { id: 'eye_R_highlight_main' }, { id: 'eye_R_highlight_sub' }, { id: 'eye_R_starry' },
    { id: 'eye_R_lashes_upper' }, { id: 'eye_R_lashes_lower' }, { id: 'eye_R_crease' }, { id: 'eye_R_closed' }, { id: 'brow_R' },
    { id: 'mouth_cavity' }, { id: 'mouth_teeth' }, { id: 'mouth_tongue' }, { id: 'mouth_lip_open' }, { id: 'mouth_pout' },
  ]);
}

// ===========================================================================
// CHARACTER 2: 鹿目圆 (Kaname Madoka) — 49 Commercial NB3 RGBA Parts
// ===========================================================================
function buildMadoka() {
  const srcDir = path.join(REPO_ROOT, 'assets-src', 'madoka');
  const targetDir = path.join(REPO_ROOT, 'public', 'characters', 'madoka');
  const required = [
    'master_front.png',
    'sheet_face_earless.png',
    'sheet_body_inner.png',
    'sheet_back_hair_twintails.png',
    'sheet_bangs_ahoge.png',
    'sheet_headbows_arms_skirt.png',
    'sheet_sides_waistbows.png',
    'sheet_features_neutral.png',
    'sheet_expr_happy_open.png',
    'sheet_expr_pout_starry_props.png',
  ];
  assertSourcesExist(srcDir, required);

  const rawMaster = loadRequiredPng(srcDir, 'master_front.png', W, H);
  const rawFace = loadRequiredPng(srcDir, 'sheet_face_earless.png', W, H);
  const rawBody = loadRequiredPng(srcDir, 'sheet_body_inner.png', W, H);
  const rawBackTwintails = loadRequiredPng(srcDir, 'sheet_back_hair_twintails.png', W, H);
  const rawBangsAhoge = loadRequiredPng(srcDir, 'sheet_bangs_ahoge.png', W, H);
  const rawBowsArmsSkirt = loadRequiredPng(srcDir, 'sheet_headbows_arms_skirt.png', W, H);
  const rawSidesWaist = loadRequiredPng(srcDir, 'sheet_sides_waistbows.png', W, H);
  const rawFeatures = loadRequiredPng(srcDir, 'sheet_features_neutral.png', W, H);
  const rawHappy = loadRequiredPng(srcDir, 'sheet_expr_happy_open.png', W, H);
  const rawPoutProps = loadRequiredPng(srcDir, 'sheet_expr_pout_starry_props.png', W, H);

  const masterClean = chromaKeyClean(rawMaster);
  const faceBase = chromaKeyClean(rawFace);
  const bodyInner = chromaKeyClean(rawBody);
  const backFull = chromaKeyClean(rawBackTwintails);
  const bangsFull = chromaKeyClean(rawBangsAhoge);
  const bowsArmsSkirt = chromaKeyClean(rawBowsArmsSkirt);
  const sidesWaist = chromaKeyClean(rawSidesWaist);
  const poutPropsClean = chromaKeyClean(rawPoutProps);

  // Split Back Hair dome + Left & Right Fluffy Twin Tails with ~14px overlap tucked neatly under bow_head_R/L!
  const twintailR = copyRegion(backFull, (x, y, r, g, b, a) => {
    const cutX = 316 - Math.max(0, y - 165) * 0.04;
    if (x > cutX + 10) return false;
    const fade = x > cutX - 4 ? clamp((cutX + 10 - x) / 14, 0, 1) : 1;
    return [r, g, b, Math.round(a * fade)];
  });
  const twintailL = copyRegion(backFull, (x, y, r, g, b, a) => {
    const cutX = 548 + Math.max(0, y - 165) * 0.04;
    if (x < cutX - 10) return false;
    const fade = x < cutX + 4 ? clamp((x - (cutX - 10)) / 14, 0, 1) : 1;
    return [r, g, b, Math.round(a * fade)];
  });
  const backHair = copyRegion(backFull, (x, y, r, g, b, a) => {
    const minX = 304 - Math.max(0, y - 165) * 0.03;
    const maxX = 560 + Math.max(0, y - 165) * 0.03;
    if (x < minX || x > maxX) return false;
    const fadeL = x < minX + 10 ? clamp((x - minX) / 10, 0, 1) : 1;
    const fadeR = x > maxX - 10 ? clamp((maxX - x) / 10, 0, 1) : 1;
    return [r, g, b, Math.round(a * fadeL * fadeR)];
  });

  // Split Ahoge + Front Bangs cleanly at crown root y=96..106
  const ahoge = copyRegion(bangsFull, (x, y, r, g, b, a) => {
    if (y > 106 || x < 385 || x > 470) return false;
    const fade = y > 96 ? clamp((106 - y) / 10, 0, 1) : 1;
    return [r, g, b, Math.round(a * fade)];
  });
  const hairBangs = copyRegion(bangsFull, (x, y, r, g, b, a) => {
    if (y < 93) return false;
    return [r, g, b, a];
  });

  // Split Head Bows, Arms, and Skirt cleanly along the verified bright-green gap line!
  const bowHeadR = copyRegion(bowsArmsSkirt, (x, y) => y <= 310 && x < MID_X);
  const bowHeadL = copyRegion(bowsArmsSkirt, (x, y) => y <= 310 && x >= MID_X);
  const isArmR = (x, y) => y >= 390 && x < MID_X && (y < 690 || x < 204 - (y - 798) * 0.72);
  const isArmL = (x, y) => y >= 390 && x >= MID_X && (y < 690 || x > 660 + (y - 798) * 0.72);
  const armR = copyRegion(bowsArmsSkirt, isArmR);
  const armL = copyRegion(bowsArmsSkirt, isArmL);
  const skirtPleated = copyRegion(bowsArmsSkirt, (x, y) => y >= 675 && !isArmR(x, y) && !isArmL(x, y));

  // Split Side Locks & Waist Bows
  const hairSideR = copyRegion(sidesWaist, (x, y) => y <= 460 && x < MID_X);
  const hairSideL = copyRegion(sidesWaist, (x, y) => y <= 460 && x >= MID_X);
  const bowWaistR = copyRegion(sidesWaist, (x, y) => y >= 620 && x < MID_X);
  const bowWaistL = copyRegion(sidesWaist, (x, y) => y >= 620 && x >= MID_X);

  // Extract Madoka's exact cinched corset bodice + scalloped collar + Soul Gem directly from masterClean
  // cleanly contoured along her natural curved waist seam (y=720 at sides dipping to y=759 at center)
  // so the corset sits seamlessly ON TOP of skirt_pleated (with bow_waist_R/L sitting on top of the side corners!)
  const madokaWaistPts = [
    [325, 718],
    [358, 738],
    [392, 749],
    [432, 759],
    [472, 749],
    [506, 738],
    [539, 718],
  ];
  const bodiceCorset = copyRegion(masterClean, (x, y, r, g, b, a) => {
    if (y < 388 || y > 764 || x < 312 || x > 552) return false;
    // Stay strictly inside bodyInner horizontal envelope so puff sleeves never leak into bodice
    if (bodyInner.data[(y * W + x) * 4 + 3] < 40) return false;
    const maxY = interpPiecewise(x, madokaWaistPts);
    if (y > maxY + 1) return false;
    const fade = y > maxY - 2 ? clamp((maxY + 1 - y) / 3, 0, 1) : 1;
    return [r, g, b, Math.round(a * fade)];
  });

  // Split Starry, Pout, Pink Soul Gem & Floating Kyubey
  const mouthPout = despillDarkStrokes(copyRegion(poutPropsClean, (x, y) => x >= 402 && x <= 462 && y >= 324 && y <= 368));
  const propSoulGem = copyRegion(poutPropsClean, (x, y) => x >= 60 && x <= 255 && y >= 320 && y <= 610);
  const propKyubey = copyRegion(poutPropsClean, (x, y) => x >= 560 && x <= 858 && y >= 295 && y <= 650);

  const starryR = extractGlowingStars(rawPoutProps, { x0: 344, x1: 416, y0: 236, y1: 320 }, [255, 220, 232]);
  const starryL = extractGlowingStars(rawPoutProps, { x0: 452, x1: 526, y0: 236, y1: 320 }, [255, 220, 232]);

  // Facial micro-parts
  const madokaStroke = [108, 62, 72];
  const browR = despillDarkStrokes(extractThinDarkStroke(rawFeatures, madokaStroke, { x0: 338, x1: 408, y0: 210, y1: 242 }));
  const browL = despillDarkStrokes(extractThinDarkStroke(rawFeatures, madokaStroke, { x0: 454, x1: 524, y0: 210, y1: 242 }));
  const nose = extractFromSkinDiff(rawMaster, rawFace, { x0: 424, x1: 440, y0: 306, y1: 324 }, 5.5, 10);
  const mouthClosed = extractFromSkinDiff(rawMaster, rawFace, { x0: 408, x1: 456, y0: 330, y1: 354 }, 5.0, 10);

  const madokaEyePalette = {
    isIrisColor: (r, g, b) => b > g + 8 && r - g > 28 && 0.299 * r + 0.587 * g + 0.114 * b < 215,
    strokeRGB: madokaStroke,
    scleraShadowRGB: [228, 212, 224],
    irisFillTop: [148, 52, 86],
    irisFillBot: [248, 172, 188],
  };
  const eyeR = splitJewelEye(rawFeatures, { x0: 340, x1: 410, y0: 242, y1: 306, maxRx: 17.5, maxRy: 19.0 }, madokaEyePalette);
  const eyeL = splitJewelEye(rawFeatures, { x0: 452, x1: 524, y0: 242, y1: 306, maxRx: 17.5, maxRy: 19.0 }, madokaEyePalette);

  const eyeRClosed = despillDarkStrokes(extractThinDarkStroke(rawHappy, madokaStroke, { x0: 342, x1: 406, y0: 268, y1: 302 }, { distLo: 28, distHi: 68, boost: 1.25 }));
  const eyeLClosed = despillDarkStrokes(extractThinDarkStroke(rawHappy, madokaStroke, { x0: 458, x1: 522, y0: 268, y1: 302 }, { distLo: 28, distHi: 68, boost: 1.25 }));
  const openMouth = splitOpenMouth(rawHappy, { x0: 402, x1: 462, y0: 324, y1: 366 }, madokaStroke);

  const neckShadow = buildNeckShadow(bodyInner, MID_X, 380, 32, 18, [152, 102, 118]);
  const { earR, earL } = buildMatchedEars(faceBase, 290, 536, 328, [165, 118, 118]);

  const headPivot = [432, 372];
  const neckPivot = [432, 418];
  const mouthCenter = [432, 342];

  const writer = createAtomicPackWriter(targetDir, 'madoka', W, H);
  const reg = (cfg) => writer.registerPart(cfg);

  reg({ id: 'back_hair', name: 'Back Hair Dome', nameZh: '樱粉后发底蓬', group: 'hair', png: backHair, pivotPx: [432, 180], meshCols: 14, meshRows: 12 });
  reg({ id: 'twintail_R', name: 'Right Fluffy Twin Tail', nameZh: '右侧蓬松双马尾（二段摆）', group: 'hair', png: twintailR, pivotPx: [305, 155], meshCols: 12, meshRows: 14 });
  reg({ id: 'twintail_L', name: 'Left Fluffy Twin Tail', nameZh: '左侧蓬松双马尾（二段摆）', group: 'hair', png: twintailL, pivotPx: [558, 155], meshCols: 12, meshRows: 14 });
  reg({ id: 'arm_R', name: 'Right Puff Sleeve & Glove', nameZh: '右臂、泡泡袖与露指手套', group: 'body', png: armR, pivotPx: [322, 462], meshCols: 10, meshRows: 14 });
  reg({ id: 'arm_L', name: 'Left Puff Sleeve & Glove', nameZh: '左臂、泡泡袖与露指手套', group: 'body', png: armL, pivotPx: [542, 462], meshCols: 10, meshRows: 14 });
  reg({ id: 'body_inner', name: 'Corset Bodice, Collar & Stockings', nameZh: '束腰马甲、蕾丝领、灵魂宝石与长袜', group: 'body', png: bodyInner, pivotPx: neckPivot, meshCols: 16, meshRows: 36 });
  reg({ id: 'neck_shadow', name: 'Dynamic Chin Shadow', nameZh: '动态下颌颈影', group: 'body', png: neckShadow, pivotPx: [432, 380], meshCols: 6, meshRows: 4, clipBy: 'body_inner' });
  reg({ id: 'skirt_pleated', name: 'Tiered Petal & Lace Skirt', nameZh: '多层花瓣蕾丝蓬蓬裙', group: 'body', png: skirtPleated, pivotPx: [432, 712], meshCols: 16, meshRows: 14 });
  reg({ id: 'bodice_corset', name: 'Pink Laced Corset & Collar', nameZh: '粉白束腰马甲与蕾丝领', group: 'body', png: bodiceCorset, pivotPx: [432, 560], meshCols: 14, meshRows: 14 });
  reg({ id: 'bow_waist_R', name: 'Right Crimson Waist Bow', nameZh: '右腰绯红蝴蝶结', group: 'accessory', png: bowWaistR, pivotPx: [324, 725], meshCols: 6, meshRows: 8 });
  reg({ id: 'bow_waist_L', name: 'Left Crimson Waist Bow', nameZh: '左腰绯红蝴蝶结', group: 'accessory', png: bowWaistL, pivotPx: [540, 725], meshCols: 6, meshRows: 8 });

  reg({ id: 'ear_R', name: 'Right Ear (2.5D Depth)', nameZh: '右耳（反视差景深）', group: 'head', png: earR, pivotPx: [328, 290], meshCols: 4, meshRows: 4 });
  reg({ id: 'ear_L', name: 'Left Ear (2.5D Depth)', nameZh: '左耳（反视差景深）', group: 'head', png: earL, pivotPx: [536, 290], meshCols: 4, meshRows: 4 });
  reg({ id: 'face_base', name: 'Earless Porcelain Face', nameZh: '无耳脸部底模（四阶贝塞尔）', group: 'head', png: faceBase, pivotPx: headPivot, meshCols: 14, meshRows: 14 });
  reg({ id: 'nose', name: 'Nose (+2.5D Parallax)', nameZh: '鼻尖（高景深视差）', group: 'face', png: nose, pivotPx: [432, 315], meshCols: 2, meshRows: 2 });

  // 9-layer Jelly Eyes per eye
  reg({ id: 'eye_R_sclera', name: 'Right Sclera (Mask)', nameZh: '右眼眼白（蒙版）', group: 'face', png: eyeR.scleraPng, pivotPx: eyeR.center, meshCols: 8, meshRows: 4 });
  reg({ id: 'eye_L_sclera', name: 'Left Sclera (Mask)', nameZh: '左眼眼白（蒙版）', group: 'face', png: eyeL.scleraPng, pivotPx: eyeL.center, meshCols: 8, meshRows: 4 });
  reg({ id: 'eye_R_iris', name: 'Right Rose-Pink Iris (Jelly)', nameZh: '右眼蔷薇宝石虹膜（果冻物理）', group: 'face', png: eyeR.irisPng, pivotPx: eyeR.center, meshCols: 6, meshRows: 6, clipBy: 'eye_R_sclera' });
  reg({ id: 'eye_L_iris', name: 'Left Rose-Pink Iris (Jelly)', nameZh: '左眼蔷薇宝石虹膜（果冻物理）', group: 'face', png: eyeL.irisPng, pivotPx: eyeL.center, meshCols: 6, meshRows: 6, clipBy: 'eye_L_sclera' });
  reg({ id: 'eye_R_highlight_sub', name: 'Right Sub-Sparkle', nameZh: '右眼次高光', group: 'face', png: eyeR.hlSubPng, pivotPx: eyeR.center, meshCols: 4, meshRows: 4, clipBy: 'eye_R_sclera' });
  reg({ id: 'eye_L_highlight_sub', name: 'Left Sub-Sparkle', nameZh: '左眼次高光', group: 'face', png: eyeL.hlSubPng, pivotPx: eyeL.center, meshCols: 4, meshRows: 4, clipBy: 'eye_L_sclera' });
  reg({ id: 'eye_R_highlight_main', name: 'Right Main Highlight', nameZh: '右眼果冻主高光', group: 'face', png: eyeR.hlMainPng, pivotPx: eyeR.center, meshCols: 4, meshRows: 4, clipBy: 'eye_R_sclera' });
  reg({ id: 'eye_L_highlight_main', name: 'Left Main Highlight', nameZh: '左眼果冻主高光', group: 'face', png: eyeL.hlMainPng, pivotPx: eyeL.center, meshCols: 4, meshRows: 4, clipBy: 'eye_L_sclera' });
  reg({ id: 'eye_R_starry', name: 'Right Starry Sparkle', nameZh: '右眼魔法星芒', group: 'face', png: starryR, pivotPx: eyeR.center, meshCols: 4, meshRows: 4, clipBy: 'eye_R_sclera', opacity: 0 });
  reg({ id: 'eye_L_starry', name: 'Left Starry Sparkle', nameZh: '左眼魔法星芒', group: 'face', png: starryL, pivotPx: eyeL.center, meshCols: 4, meshRows: 4, clipBy: 'eye_L_sclera', opacity: 0 });
  reg({ id: 'eye_R_lashes_lower', name: 'Right Lower Lash', nameZh: '右眼下睫毛', group: 'face', png: eyeR.lashesLowerPng, pivotPx: eyeR.center, meshCols: 6, meshRows: 2 });
  reg({ id: 'eye_L_lashes_lower', name: 'Left Lower Lash', nameZh: '左眼下睫毛', group: 'face', png: eyeL.lashesLowerPng, pivotPx: eyeL.center, meshCols: 6, meshRows: 2 });
  reg({ id: 'eye_R_lashes_upper', name: 'Right Upper Lash', nameZh: '右眼上睫毛（路径变形）', group: 'face', png: eyeR.lashesUpperPng, pivotPx: eyeR.center, meshCols: 8, meshRows: 4 });
  reg({ id: 'eye_L_lashes_upper', name: 'Left Upper Lash', nameZh: '左眼上睫毛（路径变形）', group: 'face', png: eyeL.lashesUpperPng, pivotPx: eyeL.center, meshCols: 8, meshRows: 4 });
  reg({ id: 'eye_R_crease', name: 'Right Double Eyelid', nameZh: '右眼双眼皮褶皱', group: 'face', png: eyeR.creasePng, pivotPx: eyeR.center, meshCols: 6, meshRows: 2 });
  reg({ id: 'eye_L_crease', name: 'Left Double Eyelid', nameZh: '左眼双眼皮褶皱', group: 'face', png: eyeL.creasePng, pivotPx: eyeL.center, meshCols: 6, meshRows: 2 });
  reg({ id: 'eye_R_closed', name: 'Right Happy Closed', nameZh: '右眼微笑闭眼', group: 'face', png: eyeRClosed, pivotPx: eyeR.center, meshCols: 8, meshRows: 4 });
  reg({ id: 'eye_L_closed', name: 'Left Happy Closed', nameZh: '左眼微笑闭眼', group: 'face', png: eyeLClosed, pivotPx: eyeL.center, meshCols: 8, meshRows: 4 });

  // 6-layer AIUEO/VBridger Mouth
  reg({ id: 'mouth_cavity', name: 'Mouth Cavity (Mask)', nameZh: '口腔内壁（蒙版）', group: 'face', png: openMouth.cavity, pivotPx: mouthCenter, meshCols: 8, meshRows: 6 });
  reg({ id: 'mouth_tongue', name: 'Mouth Tongue', nameZh: '舌头（蒙版裁剪）', group: 'face', png: openMouth.tongue, pivotPx: mouthCenter, meshCols: 6, meshRows: 4, clipBy: 'mouth_cavity' });
  reg({ id: 'mouth_teeth', name: 'Upper Teeth', nameZh: '上排牙齿（蒙版裁剪）', group: 'face', png: openMouth.teeth, pivotPx: mouthCenter, meshCols: 6, meshRows: 2, clipBy: 'mouth_cavity' });
  reg({ id: 'mouth_lip_open', name: 'Open Lip Outline', nameZh: '张口唇线（A/I/E）', group: 'face', png: openMouth.lipOpen, pivotPx: mouthCenter, meshCols: 8, meshRows: 6 });
  reg({ id: 'mouth_pout', name: 'Rounded Pout O/U', nameZh: '嘟嘴圆唇（O/U 专用）', group: 'face', png: mouthPout, pivotPx: mouthCenter, meshCols: 6, meshRows: 6 });
  reg({ id: 'mouth_closed', name: 'Closed Sweet Smile', nameZh: '闭口甜美微笑', group: 'face', png: mouthClosed, pivotPx: mouthCenter, meshCols: 8, meshRows: 4 });

  // Brows, Front Hair, Twin-Tail Bows & Ahoge
  reg({ id: 'brow_R', name: 'Right Eyebrow (Path)', nameZh: '右眉毛（三点曲线）', group: 'face', png: browR, pivotPx: [374, 225], meshCols: 8, meshRows: 2 });
  reg({ id: 'brow_L', name: 'Left Eyebrow (Path)', nameZh: '左眉毛（三点曲线）', group: 'face', png: browL, pivotPx: [488, 225], meshCols: 8, meshRows: 2 });
  reg({ id: 'hair_side_R', name: 'Right Side Hair Lock', nameZh: '右侧修脸发（三段摆）', group: 'hair', png: hairSideR, pivotPx: [345, 165], meshCols: 10, meshRows: 12 });
  reg({ id: 'hair_side_L', name: 'Left Side Hair Lock', nameZh: '左侧修脸发（三段摆）', group: 'hair', png: hairSideL, pivotPx: [518, 165], meshCols: 10, meshRows: 12 });
  reg({ id: 'hair_bangs', name: 'Feathery Bangs & Crown', nameZh: '羽毛刘海与头顶发冠', group: 'hair', png: hairBangs, pivotPx: [432, 128], meshCols: 14, meshRows: 12 });
  reg({ id: 'bow_head_R', name: 'Right Crimson Twin-Tail Bow', nameZh: '右侧绯红双马尾缎带结', group: 'accessory', png: bowHeadR, pivotPx: [312, 152], meshCols: 6, meshRows: 8 });
  reg({ id: 'bow_head_L', name: 'Left Crimson Twin-Tail Bow', nameZh: '左侧绯红双马尾缎带结', group: 'accessory', png: bowHeadL, pivotPx: [552, 152], meshCols: 6, meshRows: 8 });
  reg({ id: 'ahoge', name: 'Bouncy Crown Ahoge', nameZh: '高弹头顶呆毛', group: 'hair', png: ahoge, pivotPx: [414, 96], meshCols: 6, meshRows: 6 });

  // Toggleable Signature Magical Girl Props (default hidden, enabled via Studio Props shelf!)
  reg({ id: 'prop_soul_gem', name: 'Pink Soul Gem', nameZh: '粉色灵魂宝石', group: 'accessory', png: propSoulGem, pivotPx: [154, 460], meshCols: 6, meshRows: 6, visible: false, includeInSanity: false });
  reg({ id: 'prop_kyubey', name: 'Floating Kyubey', nameZh: '悬浮丘比（QB）', group: 'accessory', png: propKyubey, pivotPx: [712, 468], meshCols: 8, meshRows: 8, visible: false, includeInSanity: false });

  writer.writeAvatar(buildPortraitAvatar(masterClean, { x0: 210, y0: 44, w: 444, h: 444 }, [255, 240, 246]));

  const rig = writer.commit({
    modelName: '鹿目圆 Kaname Madoka · NB3 Flagship Live2D',
    version: '1.0.0-nb3-flagship',
    headPivot,
    neckPivot,
    eyeLCenter: eyeL.center.map((v) => Number(v.toFixed(2))),
    eyeRCenter: eyeR.center.map((v) => Number(v.toFixed(2))),
    mouthCenter,
  });

  console.log(`[madoka] Committed ${rig.parts.length} RGBA parts to ${targetDir}`);
  writeSanityAndAudit('madoka', masterClean, targetDir, rig, [
    { id: 'eye_R_sclera' }, { id: 'eye_R_iris' }, { id: 'eye_R_highlight_main' }, { id: 'eye_R_highlight_sub' }, { id: 'eye_R_starry' },
    { id: 'eye_R_lashes_upper' }, { id: 'eye_R_lashes_lower' }, { id: 'eye_R_crease' }, { id: 'eye_R_closed' }, { id: 'brow_R' },
    { id: 'mouth_cavity' }, { id: 'mouth_teeth' }, { id: 'mouth_tongue' }, { id: 'mouth_lip_open' }, { id: 'mouth_pout' },
  ]);
}

buildHomura();
buildMadoka();
