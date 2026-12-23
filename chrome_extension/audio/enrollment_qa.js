/**
 * Voice Lock Enrollment Quality Assurance (Plan v2 Feature 5.3 / 6.3).
 *
 * Evaluates a grabbed or uploaded speaker reference clip of up to 10 seconds for:
 *   1. Speech activity duration (< 1.0s active -> TOO_SHORT)
 *   2. RMS & active speech level (<-42 dBFS overall or <-36 dBFS active -> TOO_QUIET)
 *   3. Hard clipping (peak >= 0.985 and clipped ratio >= 0.3% -> CLIPPING)
 *   4. SNR floor & multi-window spectral/energy stability (and optional CAM++ half-clip cosine)
 *      -> HIGH_NOISE_OR_OVERLAP
 *
 * Pure JS, zero allocations on audio thread (runs on-demand during enrollment).
 *
 * `message` is a key of _locales with its values. The side panel shows it in the user's language.
 */

function percentile(sortedArr, p) {
  if (sortedArr.length === 0) return -100;
  const idx = Math.min(sortedArr.length - 1, Math.max(0, Math.floor((p / 100) * sortedArr.length)));
  return sortedArr[idx];
}

function nextPow2(n) {
  let p = 1;
  while (p < n) p <<= 1;
  return p;
}

function makeRadix2(n) {
  const rev = new Uint16Array(n);
  const cos = new Float64Array(n / 2);
  const sin = new Float64Array(n / 2);
  for (let i = 0; i < n; i++) rev[i] = (rev[i >> 1] >> 1) | ((i & 1) * (n >> 1));
  for (let i = 0; i < n / 2; i++) {
    cos[i] = Math.cos((-2 * Math.PI * i) / n);
    sin[i] = Math.sin((-2 * Math.PI * i) / n);
  }
  return (re, im) => {
    for (let i = 0; i < n; i++) {
      const j = rev[i];
      if (j > i) {
        const tr = re[i], ti = im[i];
        re[i] = re[j]; im[i] = im[j];
        re[j] = tr; im[j] = ti;
      }
    }
    for (let size = 2; size <= n; size <<= 1) {
      const half = size >> 1;
      const step = n / size;
      for (let i = 0; i < n; i += size) {
        for (let k = 0; k < half; k++) {
          const idx = k * step;
          const wr = cos[idx], wi = sin[idx];
          const a = i + k, b = a + half;
          const vr = re[b] * wr - im[b] * wi;
          const vi = re[b] * wi + im[b] * wr;
          re[b] = re[a] - vr; im[b] = im[a] - vi;
          re[a] += vr; im[a] += vi;
        }
      }
    }
  };
}

function vecCosine(a, b) {
  let dot = 0.0;
  let na = 0.0;
  let nb = 0.0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  return dot / (Math.sqrt(na * nb) + 1e-9);
}

/**
 * Evaluate enrollment audio clip quality.
 *
 * @param {Float32Array|{left: Float32Array, right?: Float32Array}} input
 * @param {number} sampleRate
 * @param {object} [options]
 * @param {[Float32Array, Float32Array]|null} [options.halfEmbeddings] Optional first/second-half speaker embeddings
 */
export function evaluateEnrollmentClip(input, sampleRate = 16000, options = {}) {
  let mono;
  if (input && input.left instanceof Float32Array) {
    const n = input.left.length;
    mono = new Float32Array(n);
    const r = input.right instanceof Float32Array ? input.right : input.left;
    for (let i = 0; i < n; i++) mono[i] = 0.5 * (input.left[i] + r[i]);
  } else if (input instanceof Float32Array) {
    mono = input;
  } else {
    mono = new Float32Array(0);
  }

  const sr = Math.max(8000, Number(sampleRate) || 16000);
  const n = mono.length;
  const totalSec = n / sr;

  if (n === 0 || totalSec < 0.25) {
    return {
      status: "fail",
      badge: "TOO_SHORT",
      badges: ["TOO_SHORT"],
      message: ["qaShort", totalSec.toFixed(1)],
      metrics: {
        totalSec: +totalSec.toFixed(2),
        activeSec: 0,
        rmsDb: -100,
        activeRmsDb: -100,
        noiseFloorDb: -100,
        snrDb: 0,
        peak: 0,
        clipPct: 0,
        stabilityScore: 0,
        halfCosine: null,
      },
    };
  }

  // 1. Overall RMS, peak, clipping ratio
  let sumSq = 0.0;
  let peak = 0.0;
  let clippedCount = 0;
  for (let i = 0; i < n; i++) {
    const s = Number.isFinite(mono[i]) ? mono[i] : 0.0;
    const a = Math.abs(s);
    sumSq += s * s;
    if (a > peak) peak = a;
    if (a >= 0.985) clippedCount += 1;
  }
  const rms = Math.sqrt(sumSq / n);
  const rmsDb = 20.0 * Math.log10(rms + 1e-10);
  const clipRatio = clippedCount / n;

  // 2. Frame-wise energy (25 ms window, 10 ms hop)
  const winLen = Math.max(160, Math.round(0.025 * sr));
  const hop = Math.max(80, Math.round(0.010 * sr));
  const numFrames = Math.max(1, Math.floor((n - winLen) / hop) + 1);
  const frameDb = new Float32Array(numFrames);
  const frameRms = new Float32Array(numFrames);

  for (let f = 0; f < numFrames; f++) {
    const st = f * hop;
    let e = 0.0;
    for (let i = 0; i < winLen; i++) {
      const s = mono[st + i];
      e += s * s;
    }
    const fr = Math.sqrt(e / winLen);
    frameRms[f] = fr;
    frameDb[f] = 20.0 * Math.log10(fr + 1e-10);
  }

  const sortedDb = Array.from(frameDb).sort((a, b) => a - b);
  const noiseFloorDb = percentile(sortedDb, 15);
  const speechRefDb = percentile(sortedDb, 85);
  const snrDb = Math.max(0.0, speechRefDb - noiseFloorDb);

  // Adaptive speech activity mask with 2-frame hangover smoothing
  const actThresh = Math.max(-44.0, Math.min(speechRefDb - 18.0, Math.max(noiseFloorDb + 6.0, speechRefDb - 24.0)));
  const rawActive = new Uint8Array(numFrames);
  for (let f = 0; f < numFrames; f++) {
    if (frameDb[f] >= actThresh && frameDb[f] >= -44.0) rawActive[f] = 1;
  }
  const activeMask = new Uint8Array(numFrames);
  let hang = 0;
  for (let f = 0; f < numFrames; f++) {
    if (rawActive[f]) {
      activeMask[f] = 1;
      hang = 2;
    } else if (hang > 0) {
      activeMask[f] = 1;
      hang -= 1;
    }
  }

  let activeFrames = 0;
  let activeSqSum = 0.0;
  const activeIndices = [];
  for (let f = 0; f < numFrames; f++) {
    if (activeMask[f]) {
      activeFrames += 1;
      activeSqSum += frameRms[f] * frameRms[f];
      activeIndices.push(f);
    }
  }
  const activeSec = activeFrames * 0.010;
  const activeRmsDb = activeFrames > 0 ? 20.0 * Math.log10(Math.sqrt(activeSqSum / activeFrames) + 1e-10) : -100.0;

  // 3. Multi-window spectral stability across 16 log-spaced speech bands (120 Hz .. min(6800, 0.45*sr) Hz)
  const nFft = nextPow2(winLen);
  const nBins = nFft / 2 + 1;
  const fft = makeRadix2(nFft);
  const hann = new Float64Array(winLen);
  for (let i = 0; i < winLen; i++) hann[i] = 0.5 - 0.5 * Math.cos((2.0 * Math.PI * i) / (winLen - 1));

  const nBands = 16;
  const fMin = 120.0;
  const fMax = Math.min(6800.0, sr * 0.45);
  const bandEdges = new Int32Array(nBands + 1);
  for (let b = 0; b <= nBands; b++) {
    const hz = fMin * Math.pow(fMax / fMin, b / nBands);
    bandEdges[b] = Math.max(1, Math.min(nBins - 1, Math.round((hz * nFft) / sr)));
  }

  const re = new Float64Array(nFft);
  const im = new Float64Array(nFft);
  const firstHalfSpec = new Float64Array(nBands);
  const secondHalfSpec = new Float64Array(nBands);
  const qSpecs = [new Float64Array(nBands), new Float64Array(nBands), new Float64Array(nBands), new Float64Array(nBands)];
  const qCounts = [0, 0, 0, 0];
  let nH1 = 0;
  let nH2 = 0;
  let flatSum = 0.0;

  // Subsample up to 120 active frames for fast < 5 ms spectral analysis
  const stride = Math.max(1, Math.floor(activeIndices.length / 120));
  const halfCut = Math.floor(activeIndices.length / 2);
  let specCount = 0;

  for (let idx = 0; idx < activeIndices.length; idx += stride) {
    const f = activeIndices[idx];
    const st = f * hop;
    re.fill(0);
    im.fill(0);
    for (let i = 0; i < winLen; i++) re[i] = mono[st + i] * hann[i];
    fft(re, im);

    const bandVec = new Float64Array(nBands);
    let geomLogSum = 0.0;
    let arithSum = 0.0;
    for (let b = 0; b < nBands; b++) {
      const k0 = bandEdges[b];
      const k1 = Math.max(k0 + 1, bandEdges[b + 1]);
      let pSum = 0.0;
      for (let k = k0; k < k1; k++) pSum += re[k] * re[k] + im[k] * im[k];
      const pMean = pSum / (k1 - k0) + 1e-12;
      bandVec[b] = Math.log10(pMean + 1e-10) + 10.0; // positive log magnitude
      geomLogSum += Math.log(pMean);
      arithSum += pMean;
    }
    const flatness = Math.exp(geomLogSum / nBands) / (arithSum / nBands + 1e-12);
    flatSum += flatness;
    specCount += 1;

    if (idx < halfCut) {
      for (let b = 0; b < nBands; b++) firstHalfSpec[b] += bandVec[b];
      nH1 += 1;
    } else {
      for (let b = 0; b < nBands; b++) secondHalfSpec[b] += bandVec[b];
      nH2 += 1;
    }
    const q = Math.min(3, Math.floor((idx * 4) / Math.max(1, activeIndices.length)));
    for (let b = 0; b < nBands; b++) qSpecs[q][b] += bandVec[b];
    qCounts[q] += 1;
  }

  let stabilityScore = 0.0;
  let meanFlatness = specCount > 0 ? flatSum / specCount : 1.0;

  if (nH1 > 0 && nH2 > 0) {
    // Center spectral tilt profiles (remove mean loudness offset so timbre/voice color is compared)
    const center = (arr, cnt) => {
      const out = new Float64Array(nBands);
      let m = 0.0;
      for (let b = 0; b < nBands; b++) {
        out[b] = arr[b] / cnt;
        m += out[b];
      }
      m /= nBands;
      for (let b = 0; b < nBands; b++) out[b] -= m;
      return out;
    };
    const h1 = center(firstHalfSpec, nH1);
    const h2 = center(secondHalfSpec, nH2);
    const halfSpecCos = Math.max(0.0, vecCosine(h1, h2));

    // Also evaluate pairwise consistency across 4 quarters to catch mid-clip speaker switches / bursts
    let qMinCos = halfSpecCos;
    const validQ = [];
    for (let q = 0; q < 4; q++) {
      if (qCounts[q] >= 2) validQ.push(center(qSpecs[q], qCounts[q]));
    }
    if (validQ.length >= 3) {
      let qSum = 0.0;
      let qPairs = 0;
      for (let i = 0; i < validQ.length; i++) {
        for (let j = i + 1; j < validQ.length; j++) {
          const c = Math.max(0.0, vecCosine(validQ[i], validQ[j]));
          qSum += c;
          qPairs += 1;
          if (c < qMinCos) qMinCos = c;
        }
      }
      const qMean = qPairs > 0 ? qSum / qPairs : halfSpecCos;
      stabilityScore = 0.55 * halfSpecCos + 0.45 * qMean;
    } else {
      stabilityScore = halfSpecCos;
    }

    // Penalize broadband white/pink noise (high spectral flatness > 0.45)
    if (meanFlatness > 0.45) {
      const penalty = Math.min(0.45, (meanFlatness - 0.45) * 1.1);
      stabilityScore = Math.max(0.0, stabilityScore - penalty);
    }
  }

  let halfCosine = null;
  if (
    options.halfEmbeddings &&
    options.halfEmbeddings.length === 2 &&
    options.halfEmbeddings[0] &&
    options.halfEmbeddings[1]
  ) {
    halfCosine = +vecCosine(options.halfEmbeddings[0], options.halfEmbeddings[1]).toFixed(3);
  }

  // 4. Structured decision rules (ordered cleanly so quiet clip -> TOO_QUIET, short clip -> TOO_SHORT)
  const badges = [];
  let status = "pass";
  let message = [totalSec < 6 ? "qaGoodShort" : "qaGood"];

  if (totalSec < 1.2) {
    badges.push("TOO_SHORT");
    status = "fail";
    message = ["qaShort", totalSec.toFixed(1)];
  } else if (rmsDb < -42.0 && peak < 0.025) {
    badges.push("TOO_QUIET");
    status = "fail";
    message = ["qaQuiet", rmsDb.toFixed(1)];
  } else if (activeSec < 1.0) {
    badges.push("TOO_SHORT");
    status = "fail";
    message = ["qaLittleSpeech", activeSec.toFixed(1)];
  } else if (activeRmsDb < -36.0) {
    badges.push("TOO_QUIET");
    status = "fail";
    message = ["qaQuiet", activeRmsDb.toFixed(1)];
  }

  if (peak >= 0.985 && clipRatio >= 0.003) {
    badges.push("CLIPPING");
    if (status === "pass") {
      status = clipRatio >= 0.02 ? "fail" : "warn";
      message = ["qaClipping", (clipRatio * 100).toFixed(1)];
    }
  }

  const lowSnr = snrDb < 8.0 && meanFlatness > 0.25;
  const veryHighNoise = meanFlatness > 0.55;
  const lowStability = stabilityScore < 0.72;
  const lowHalfEmb = halfCosine !== null && halfCosine < 0.65;

  if (status !== "fail" && (lowSnr || veryHighNoise || lowStability || lowHalfEmb)) {
    badges.push("HIGH_NOISE_OR_OVERLAP");
    if (status === "pass") {
      status = (halfCosine !== null && halfCosine < 0.50) || veryHighNoise ? "fail" : "warn";
      message = lowHalfEmb ? ["qaTwoVoices"] : lowStability ? ["qaUnstable"] : ["qaNoisy", snrDb.toFixed(1)];
    }
  }

  const primaryBadge = badges.length > 0 ? badges[0] : "GOOD";
  if (badges.length === 0) badges.push("GOOD");

  return {
    status,
    badge: primaryBadge,
    badges,
    message,
    metrics: {
      totalSec: +totalSec.toFixed(2),
      activeSec: +activeSec.toFixed(2),
      rmsDb: +rmsDb.toFixed(1),
      activeRmsDb: +activeRmsDb.toFixed(1),
      noiseFloorDb: +noiseFloorDb.toFixed(1),
      snrDb: +snrDb.toFixed(1),
      peak: +peak.toFixed(3),
      clipPct: +(clipRatio * 100).toFixed(2),
      stabilityScore: +stabilityScore.toFixed(3),
      spectralFlatness: +meanFlatness.toFixed(3),
      halfCosine,
    },
  };
}
