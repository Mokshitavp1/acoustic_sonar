/**
 * dsp.js — Pure-JavaScript Acoustic Sonar DSP Engine
 *
 * Mirrors the verified Python pipeline from scan_once.py / stereo_doa.py:
 *   1. Softly tapered log-chirp or band-limited noise-woosh pulse generation
 *   2. Fast radix-2 FFT / IFFT
 *   3. Frequency-domain band-pass filter (rejects voices, fans, room rumble)
 *   4. FFT cross-correlation + Hilbert analytic envelope
 *   5. Direct-path (t0) self-alignment (cancels browser/OS audio latency)
 *   6. Distance-compensated peak detection + sub-sample stereo ITD bearing
 */

export const SPEED_OF_SOUND = 343.0; // m/s (~20 C)

export function nextPow2(n) {
  let p = 1;
  while (p < n) p <<= 1;
  return p;
}

/**
 * In-place iterative Cooley-Tukey radix-2 FFT.
 * @param {Float64Array} re
 * @param {Float64Array} im
 * @param {boolean} inverse
 */
export function fft(re, im, inverse = false) {
  const n = re.length;
  // Bit-reversal permutation
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      let t = re[i]; re[i] = re[j]; re[j] = t;
      t = im[i]; im[i] = im[j]; im[j] = t;
    }
  }

  for (let len = 2; len <= n; len <<= 1) {
    const ang = ((inverse ? 2 : -2) * Math.PI) / len;
    const wlenRe = Math.cos(ang);
    const wlenIm = Math.sin(ang);
    const half = len >> 1;
    for (let i = 0; i < n; i += len) {
      let wRe = 1.0;
      let wIm = 0.0;
      for (let j = 0; j < half; j++) {
        const uRe = re[i + j];
        const uIm = im[i + j];
        const vRe = re[i + j + half] * wRe - im[i + j + half] * wIm;
        const vIm = re[i + j + half] * wIm + im[i + j + half] * wRe;
        re[i + j] = uRe + vRe;
        im[i + j] = uIm + vIm;
        re[i + j + half] = uRe - vRe;
        im[i + j + half] = uIm - vIm;
        const nextWRe = wRe * wlenRe - wIm * wlenIm;
        wIm = wRe * wlenIm + wIm * wlenRe;
        wRe = nextWRe;
      }
    }
  }

  if (inverse) {
    for (let i = 0; i < n; i++) {
      re[i] /= n;
      im[i] /= n;
    }
  }
}

/**
 * Generate a softly Tukey-windowed transmit pulse (Float32Array).
 */
export function generatePulse({
  fStart = 12000,
  fEnd = 16000,
  durationSec = 0.18,
  sampleRate = 48000,
  mode = "log_chirp",
  gain = 0.35,
  tukeyAlpha = 0.5,
} = {}) {
  const n = Math.floor(durationSec * sampleRate);
  const out = new Float32Array(n);

  if (mode === "noise_woosh") {
    // Deterministic seeded Gaussian-ish noise, then FFT band-pass filtered.
    let s = 1337;
    const rand = () => {
      s = (s * 1664525 + 1013904223) >>> 0;
      return s / 4294967296;
    };
    const raw = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const u1 = Math.max(1e-7, rand());
      const u2 = rand();
      raw[i] = Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
    }
    const filtered = bandpassFFT(raw, sampleRate, fStart, fEnd, 0);
    for (let i = 0; i < n; i++) out[i] = filtered[i];
  } else if (mode === "linear_chirp") {
    const k = (fEnd - fStart) / durationSec;
    for (let i = 0; i < n; i++) {
      const t = i / sampleRate;
      const phase = 2.0 * Math.PI * (fStart * t + 0.5 * k * t * t);
      out[i] = Math.cos(phase);
    }
  } else {
    // Logarithmic (exponential) chirp — smooth perceptual sweep
    const f0 = Math.max(100, fStart);
    const f1 = Math.max(f0 + 1, fEnd);
    const ratio = f1 / f0;
    const lnR = Math.log(ratio);
    for (let i = 0; i < n; i++) {
      const t = i / sampleRate;
      const phase = 2.0 * Math.PI * f0 * durationSec * ((Math.pow(ratio, t / durationSec) - 1.0) / lnR);
      out[i] = Math.cos(phase);
    }
  }

  // Tukey taper removes start/stop clicks
  let peak = 0;
  for (let i = 0; i < n; i++) {
    let w = 1.0;
    const x = i / Math.max(1, n - 1);
    if (tukeyAlpha > 0) {
      const halfA = tukeyAlpha / 2.0;
      if (x < halfA) w = 0.5 * (1.0 + Math.cos(Math.PI * ((2.0 * x) / tukeyAlpha - 1.0)));
      else if (x > 1.0 - halfA) w = 0.5 * (1.0 + Math.cos(Math.PI * ((2.0 * x) / tukeyAlpha - 2.0 / tukeyAlpha + 1.0)));
    }
    out[i] *= w;
    const a = Math.abs(out[i]);
    if (a > peak) peak = a;
  }

  if (peak > 0) {
    const scale = gain / peak;
    for (let i = 0; i < n; i++) out[i] *= scale;
  }
  return out;
}

/**
 * Smooth cosine-tapered FFT band-pass filter.
 */
export function bandpassFFT(signal, sampleRate, fStart, fEnd, marginHz = 500) {
  const n = signal.length;
  const nFft = nextPow2(n);
  const re = new Float64Array(nFft);
  const im = new Float64Array(nFft);
  for (let i = 0; i < n; i++) re[i] = signal[i];
  fft(re, im, false);

  const low = Math.max(50, Math.min(fStart, fEnd) - marginHz);
  const high = Math.min(sampleRate * 0.48, Math.max(fStart, fEnd) + marginHz);
  const edge = 300;

  for (let k = 0; k < nFft; k++) {
    const freq = k <= nFft / 2 ? (k * sampleRate) / nFft : ((nFft - k) * sampleRate) / nFft;
    let g = 1.0;
    if (freq < low - edge || freq > high + edge) g = 0.0;
    else if (freq < low) g = 0.5 * (1.0 + Math.cos(Math.PI * ((low - freq) / edge)));
    else if (freq > high) g = 0.5 * (1.0 + Math.cos(Math.PI * ((freq - high) / edge)));
    re[k] *= g;
    im[k] *= g;
  }

  fft(re, im, true);
  return re.subarray(0, n);
}

/**
 * Fast FFT cross-correlation + analytic Hilbert envelope.
 * Returns { corr, env } aligned so index `k` corresponds to lag `k - (em.length - 1)`.
 */
function correlateWithEnvelope(recorded, emitted) {
  const lenR = recorded.length;
  const lenE = emitted.length;
  const fullLen = lenR + lenE - 1;
  const nFft = nextPow2(fullLen);

  const rRe = new Float64Array(nFft);
  const rIm = new Float64Array(nFft);
  const eRe = new Float64Array(nFft);
  const eIm = new Float64Array(nFft);

  for (let i = 0; i < lenR; i++) rRe[i] = recorded[i];
  for (let i = 0; i < lenE; i++) eRe[i] = emitted[i];

  fft(rRe, rIm, false);
  fft(eRe, eIm, false);

  // R * conj(E)
  const cRe = new Float64Array(nFft);
  const cIm = new Float64Array(nFft);
  for (let k = 0; k < nFft; k++) {
    cRe[k] = rRe[k] * eRe[k] + rIm[k] * eIm[k];
    cIm[k] = rIm[k] * eRe[k] - rRe[k] * eIm[k];
  }

  // Analytic signal via Hilbert trick (double positive frequencies, zero negative)
  const aRe = new Float64Array(cRe);
  const aIm = new Float64Array(cIm);
  const half = nFft >> 1;
  for (let k = 1; k < half; k++) {
    aRe[k] *= 2.0;
    aIm[k] *= 2.0;
  }
  for (let k = half + 1; k < nFft; k++) {
    aRe[k] = 0.0;
    aIm[k] = 0.0;
  }

  fft(cRe, cIm, true);
  fft(aRe, aIm, true);

  // Circularly shift so lag = -(lenE - 1) .. +(lenR - 1) maps linearly to 0 .. fullLen - 1
  const corr = new Float64Array(fullLen);
  const env = new Float64Array(fullLen);
  const offset = lenE - 1;
  for (let i = 0; i < fullLen; i++) {
    const src = (i - offset + nFft) % nFft;
    corr[i] = cRe[src];
    env[i] = Math.hypot(aRe[src], aIm[src]);
  }
  return { corr, env };
}

function medianOf(arr) {
  const copy = Array.from(arr).sort((a, b) => a - b);
  const mid = copy.length >> 1;
  return copy.length % 2 === 0 ? 0.5 * (copy[mid - 1] + copy[mid]) : copy[mid];
}

function parabolicPeak(arr, idx) {
  if (idx <= 0 || idx >= arr.length - 1) return idx;
  const y0 = arr[idx - 1];
  const y1 = arr[idx];
  const y2 = arr[idx + 1];
  const denom = y0 - 2.0 * y1 + y2;
  if (Math.abs(denom) < 1e-12) return idx;
  const d = Math.max(-0.5, Math.min(0.5, (0.5 * (y0 - y2)) / denom));
  return idx + d;
}

/**
 * Estimate horizontal azimuth angle (deg, negative=left, positive=right)
 * using FFT-upsampled sub-sample Interaural Time Difference (ITD).
 */
function estimateAzimuthDeg(corrL, corrR, peakIdx, sampleRate, micSpacingM = 0.065, windowMs = 0.55, upsample = 6) {
  const halfWin = Math.max(8, Math.floor(windowMs * 1e-3 * sampleRate));
  const start = Math.max(0, peakIdx - halfWin);
  const end = Math.min(corrL.length, corrR.length, peakIdx + halfWin);
  const nOrig = end - start;
  if (nOrig < 8) return { angleDeg: 0, confidence: 0 };

  // Zero-mean
  let meanL = 0, meanR = 0;
  for (let i = 0; i < nOrig; i++) {
    meanL += corrL[start + i];
    meanR += corrR[start + i];
  }
  meanL /= nOrig;
  meanR /= nOrig;

  const nPad = nextPow2(nOrig * upsample);
  const lRe = new Float64Array(nPad);
  const lIm = new Float64Array(nPad);
  const rRe = new Float64Array(nPad);
  const rIm = new Float64Array(nPad);

  // Zero-pad in time domain isn't upsampling — use direct FFT cross-correlation with frequency zero-pad!
  const nSrc = nextPow2(nOrig);
  const flRe = new Float64Array(nSrc);
  const flIm = new Float64Array(nSrc);
  const frRe = new Float64Array(nSrc);
  const frIm = new Float64Array(nSrc);
  let normL2 = 0, normR2 = 0;
  for (let i = 0; i < nOrig; i++) {
    const vl = corrL[start + i] - meanL;
    const vr = corrR[start + i] - meanR;
    flRe[i] = vl;
    frRe[i] = vr;
    normL2 += vl * vl;
    normR2 += vr * vr;
  }
  const denom = Math.sqrt(normL2 * normR2);
  if (denom < 1e-12) return { angleDeg: 0, confidence: 0 };

  fft(flRe, flIm, false);
  fft(frRe, frIm, false);

  // Cross-spectrum R * conj(L), zero-padded to nPad for sub-sample interpolation!
  const halfSrc = nSrc >> 1;
  for (let k = 0; k <= halfSrc; k++) {
    const cRe = frRe[k] * flRe[k] + frIm[k] * flIm[k];
    const cIm = frIm[k] * flRe[k] - frRe[k] * flIm[k];
    if (k === 0 || k === halfSrc) {
      lRe[k] = cRe;
      lIm[k] = cIm;
    } else {
      lRe[k] = cRe;
      lIm[k] = cIm;
      lRe[nPad - k] = cRe;
      lIm[nPad - k] = -cIm;
    }
  }
  fft(lRe, lIm, true);

  // Effective rate scaled by nPad / nSrc
  const effRate = sampleRate * (nPad / nSrc);
  const maxItdSec = micSpacingM / SPEED_OF_SOUND;
  const maxLag = Math.max(1, Math.ceil(maxItdSec * effRate));

  // Search circular lags [-maxLag, +maxLag]
  const xcorrSlice = new Float64Array(2 * maxLag + 1);
  let bestLocal = 0;
  let bestVal = -Infinity;
  for (let i = -maxLag; i <= maxLag; i++) {
    const idx = (i + nPad) % nPad;
    const v = lRe[idx];
    xcorrSlice[i + maxLag] = v;
    if (v > bestVal) {
      bestVal = v;
      bestLocal = i + maxLag;
    }
  }

  const peakLag = parabolicPeak(xcorrSlice, bestLocal) - maxLag;
  const itdSec = peakLag / effRate;
  // Negate lag so right-side echoes map to positive angles (+deg)
  const sinTheta = Math.max(-0.996, Math.min(0.996, (-itdSec * SPEED_OF_SOUND) / micSpacingM));
  const angleDeg = Math.max(-80, Math.min(80, (Math.asin(sinTheta) * 180) / Math.PI));

  // Scale normalized correlation accounting for IFFT nPad / nSrc factor
  const confidence = Math.max(0, Math.min(1, (bestVal * (nPad / nSrc)) / denom));
  return { angleDeg, confidence };
}

/**
 * Main entry point: analyze a single captured stereo/mono recording.
 *
 * Returns { echoes, isStereo, t0Ms, maxRangeM, radialProfile }.
 */
export function analyzeRecording({
  emitted,
  recLeft,
  recRight = null,
  sampleRate = 48000,
  fStart = 12000,
  fEnd = 16000,
  minRangeM = 0.5,
  maxRangeM = 4.5,
  maxEchoes = 36,
  sensitivity = 0.14,
  micSpacingM = 0.065,
}) {
  // Detect genuine stereo vs mono duplicate
  let isStereo = false;
  if (recRight && recRight.length === recLeft.length) {
    let maxDiff = 0;
    for (let i = 0; i < recLeft.length; i += 4) {
      const d = Math.abs(recLeft[i] - recRight[i]);
      if (d > maxDiff) maxDiff = d;
    }
    isStereo = maxDiff > 1e-6;
  }

  const fl = bandpassFFT(recLeft, sampleRate, fStart, fEnd);
  const fr = isStereo ? bandpassFFT(recRight, sampleRate, fStart, fEnd) : fl;

  const { corr: corrL, env: envL } = correlateWithEnvelope(fl, emitted);
  const { corr: corrR, env: envR } = isStereo
    ? correlateWithEnvelope(fr, emitted)
    : { corr: corrL, env: envL };

  const fullLen = envL.length;
  const envGeo = new Float64Array(fullLen);
  const posSamples = [];
  for (let i = 0; i < fullLen; i++) {
    const v = Math.sqrt(envL[i] * envR[i]);
    envGeo[i] = v;
    if (v > 0 && i % 8 === 0) posSamples.push(v);
  }
  if (posSamples.length === 0) {
    throw new Error("No mic signal captured. Check microphone permission and speaker volume.");
  }

  const globalFloor = medianOf(posSamples) + 1e-12;
  const lagOffset = emitted.length - 1;
  let burstStart = -1;
  for (let i = lagOffset; i < fullLen; i++) {
    if (envGeo[i] > 8.0 * globalFloor) {
      burstStart = i;
      break;
    }
  }
  if (burstStart < 0) {
    throw new Error("Could not detect the direct swoosh reference. Try raising speaker volume slightly.");
  }

  const burstEnd = Math.min(fullLen, burstStart + 2 * emitted.length);
  let ref = burstStart;
  let refVal = -1;
  for (let i = burstStart; i < burstEnd; i++) {
    if (envGeo[i] > refVal) {
      refVal = envGeo[i];
      ref = i;
    }
  }
  const t0Ms = ((ref - lagOffset) / sampleRate) * 1000.0;

  const minIdx = ref + Math.floor(((2.0 * minRangeM) / SPEED_OF_SOUND) * sampleRate);
  const maxIdx = Math.min(fullLen, ref + Math.floor(((2.0 * maxRangeM) / SPEED_OF_SOUND) * sampleRate));
  if (maxIdx <= minIdx + 12) {
    throw new Error("Recording window too short for the requested scan range.");
  }

  const segLen = maxIdx - minIdx;
  const segComp = new Float64Array(segLen);
  const segRanges = new Float64Array(segLen);
  let maxComp = 0;
  const floorStep = Math.max(1, Math.floor(segLen / 512));
  const floorSample = [];

  for (let i = 0; i < segLen; i++) {
    const r = ((minIdx + i - ref) / sampleRate) * (SPEED_OF_SOUND / 2.0);
    segRanges[i] = r;
    const val = envGeo[minIdx + i] * Math.pow(r / minRangeM, 0.72);
    segComp[i] = val;
    if (val > maxComp) maxComp = val;
    if (i % floorStep === 0) floorSample.push(val);
  }

  const localFloor = medianOf(floorSample) + 1e-12;
  const peakThresh = Math.max(localFloor * 1.4, maxComp * sensitivity);
  const minDist = Math.max(4, Math.floor(((2.0 * 0.18) / SPEED_OF_SOUND) * sampleRate));

  // Local maxima with minimum peak distance
  const rawPeaks = [];
  for (let i = 1; i < segLen - 1; i++) {
    const v = segComp[i];
    if (v >= peakThresh && v >= segComp[i - 1] && v >= segComp[i + 1]) {
      if (rawPeaks.length === 0 || i - rawPeaks[rawPeaks.length - 1].i >= minDist) {
        rawPeaks.push({ i, v });
      } else if (v > rawPeaks[rawPeaks.length - 1].v) {
        rawPeaks[rawPeaks.length - 1] = { i, v };
      }
    }
  }

  rawPeaks.sort((a, b) => b.v - a.v);
  const chosen = rawPeaks.slice(0, maxEchoes);
  const topVal = chosen.length > 0 ? chosen[0].v : 1.0;

  const echoes = [];
  for (const pk of chosen) {
    const absIdx = minIdx + pk.i;
    const rangeM = segRanges[pk.i];
    let angleDeg = 0;
    let confidence = 0.85;
    if (isStereo) {
      const est = estimateAzimuthDeg(corrL, corrR, absIdx, sampleRate, micSpacingM, 0.55, 6);
      // Reject noisy/multipath bounces and extreme grazing angles where sin(theta) saturates.
      if (est.confidence < 0.38 || Math.abs(est.angleDeg) > 74) continue;
      angleDeg = est.angleDeg;
      confidence = est.confidence;
    }
    const rad = (angleDeg * Math.PI) / 180.0;
    echoes.push({
      x: rangeM * Math.sin(rad),
      y: rangeM * Math.cos(rad),
      rangeM,
      angleDeg,
      strength: Math.max(0, Math.min(1, pk.v / topVal)),
      confidence,
    });
  }

  echoes.sort((a, b) => a.rangeM - b.rangeM);

  // Downsample radial profile for clean shockwave ring intensity modulation
  const bins = 96;
  const radialProfile = new Float32Array(bins);
  for (let b = 0; b < bins; b++) {
    const s = Math.floor((b * segLen) / bins);
    const e = Math.min(segLen, Math.floor(((b + 1) * segLen) / bins));
    let m = 0;
    for (let i = s; i < e; i++) if (segComp[i] > m) m = segComp[i];
    radialProfile[b] = maxComp > 0 ? Math.min(1, m / maxComp) : 0;
  }

  return { echoes, isStereo, t0Ms, maxRangeM, radialProfile };
}

/**
 * Merge echoes from multiple quick scans, keeping only surfaces that repeat
 * consistently across pings — dramatically cutting phantom multipath echoes
 * and angle jitter.
 */
export function mergeMultiScanResults(results, clusterDistM = 0.65) {
  if (!results || results.length === 0) {
    throw new Error("No scan results to merge.");
  }
  if (results.length === 1) return results[0];

  const isStereo = results.some((r) => r.isStereo);
  const all = [];
  results.forEach((res, scanIdx) => {
    for (const e of res.echoes) {
      all.push({ ...e, scanIdx });
    }
  });

  // Greedy spatial clustering
  const clusters = [];
  for (const pt of all) {
    let best = null;
    let bestDist = clusterDistM;
    for (const c of clusters) {
      const d = Math.hypot(pt.x - c.mx, pt.y - c.my);
      if (d < bestDist) {
        bestDist = d;
        best = c;
      }
    }
    if (best) {
      best.pts.push(pt);
      const n = best.pts.length;
      best.mx = best.pts.reduce((s, p) => s + p.x, 0) / n;
      best.my = best.pts.reduce((s, p) => s + p.y, 0) / n;
    } else {
      clusters.push({ pts: [pt], mx: pt.x, my: pt.y });
    }
  }

  // Keep clusters seen in at least 2 distinct scans (real walls persist!)
  const minScans = Math.min(2, results.length);
  const echoes = [];
  for (const c of clusters) {
    const distinctScans = new Set(c.pts.map((p) => p.scanIdx)).size;
    if (distinctScans < minScans) continue;
    const n = c.pts.length;
    const x = c.mx;
    const y = c.my;
    const rangeM = Math.hypot(x, y);
    const angleDeg = isStereo ? (Math.atan2(x, y) * 180) / Math.PI : 0;
    const strength = c.pts.reduce((s, p) => s + p.strength, 0) / n;
    const confidence = c.pts.reduce((s, p) => s + p.confidence, 0) / n;
    echoes.push({ x, y, rangeM, angleDeg, strength, confidence, hits: distinctScans });
  }

  echoes.sort((a, b) => a.rangeM - b.rangeM);
  return {
    echoes,
    isStereo,
    t0Ms: results[results.length - 1].t0Ms,
    maxRangeM: results[0].maxRangeM,
    radialProfile: results[results.length - 1].radialProfile,
    scanCount: results.length,
  };
}

/**
 * Sample room data matching a realistic office/bedroom for instant 3D preview
 * before granting microphone access. Clearly labeled as DEMO DATA in the UI.
 */
export function buildSampleRoom() {
  const pts = [
    [-2.85, 0.95, 0.55],
    [-2.55, 1.55, 0.68],
    [-2.35, 2.25, 0.72],
    [-1.85, 2.65, 0.80],
    [-1.15, 2.90, 0.86],
    [-0.45, 3.05, 0.94],
    [0.25, 3.10, 1.00],
    [0.95, 2.85, 0.88],
    [1.65, 2.45, 0.78],
    [1.25, 1.45, 0.72],
    [1.90, 1.15, 0.82],
    [2.75, 1.85, 0.76],
    [3.15, 1.25, 0.62],
  ];
  const echoes = pts.map(([x, y, strength]) => {
    const rangeM = Math.hypot(x, y);
    const angleDeg = (Math.atan2(x, y) * 180) / Math.PI;
    return { x, y, rangeM, angleDeg, strength, confidence: 0.95 };
  });
  return {
    echoes: echoes.sort((a, b) => a.rangeM - b.rangeM),
    isStereo: true,
    t0Ms: 0,
    maxRangeM: 4.5,
    radialProfile: new Float32Array(96),
    isDemo: true,
  };
}
