/**
 * HarmoChrono-TSE Causal Real-Time Browser Runtime (Phase P3 — Voice Lock).
 *
 * Matches `train/hc11/track_c_tse.py` (`HarmoChronoTSE` + `CamppSpeakerEncoder`):
 *   - Sample rate: 16 kHz default (N_FFT=640, Hop=160, 30 bands, Lookahead=2 -> 50.0 ms Step-1 / 120.0 ms Block-8)
 *     and auto-supports 48 kHz (N_FFT=2048, Hop=480, 46 bands) from ONNX metadata/shapes.
 *   - Conditioning contract:
 *       * 192-dim L2-normalized speaker embedding (`e_spk`), strictly volatile RAM-only by default.
 *       * `mode_sign` in { +1.0 (Keep), -1.0 (Mute), 0.0 (Neutral SE) }.
 *       * Supports BOTH split precomputed conditioning (`condSession` -> gamma/beta/q_spk/q_bias)
 *         AND inline conditioning (`e_spk` + `mode` / `mode_sign` inputs on the streaming ONNX graph).
 *   - Streaming execution:
 *       * Supports Step-1 ring-buffer ONNX (`step10ms`) AND Block-B causal state-carry ONNX (`stepBlock`)
 *         with zero-copy GPU-resident state (`preferredOutputLocation: "gpu-buffer"`) on WebGPU.
 *   - Honest TSAD head semantics (Plan v2 Section 2.6):
 *       * Keep (+1.0):   "Target Speaker Active"
 *       * Mute (-1.0):   "Output Voice Activity" (non-target speaker activity)
 *       * Neutral (0.0): "Output Voice Activity" (mixed speech activity)
 */

import { audioMetadata, createFFT, detectWebGPUCapabilities } from "./harmochrono_web.js";

export const TSE_EMB_DIM = 192;
export const TSE_MODE_KEEP = 1.0;
export const TSE_MODE_MUTE = -1.0;
export const TSE_MODE_NEUTRAL = 0.0;
export const SAME_VOICE = 0.35;

/**
 * Honest UI label for the TSAD output head per Plan v2 Section 2.6.
 */
export function getTsadDisplayLabel(modeSign) {
  return Number(modeSign) > 0.5 ? "Target Speaker Active" : "Output Voice Activity";
}

export function normalizeModeSign(modeSign) {
  const v = Number(modeSign);
  if (v > 0.5) return TSE_MODE_KEEP;
  if (v < -0.5) return TSE_MODE_MUTE;
  return TSE_MODE_NEUTRAL;
}

/**
 * L2-normalize a 192-dim speaker embedding (matching `track_c_tse.py:142`).
 */
export function l2NormalizeEmbedding(vec) {
  const out = new Float32Array(TSE_EMB_DIM);
  if (!vec || vec.length === 0) return out;
  const n = Math.min(TSE_EMB_DIM, vec.length);
  let sumSq = 0.0;
  for (let i = 0; i < n; i++) {
    const v = Number.isFinite(vec[i]) ? vec[i] : 0.0;
    out[i] = v;
    sumSq += v * v;
  }
  const norm = Math.sqrt(sumSq) + 1e-8;
  for (let i = 0; i < n; i++) out[i] /= norm;
  return out;
}

export function cosineSimilarity(a, b) {
  if (!a || !b || a.length !== b.length || a.length === 0) return 0.0;
  let dot = 0.0;
  let na = 0.0;
  let nb = 0.0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  return dot / (Math.sqrt(na * nb) + 1e-8);
}

// --- Pure-JS Kaldi 80-Mel Fbank + CMN (for CAM++ 16 kHz speaker encoder) ---

function _fft512Radix2() {
  const n = 512;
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

let _kaldiCache = null;

function _getKaldiTables() {
  if (_kaldiCache) return _kaldiCache;
  const sr = 16000;
  const winLen = 400; // 25 ms
  const nFft = 512;
  const nBins = nFft / 2 + 1; // 257
  const numMels = 80;
  const lowFreq = 20.0;
  const highFreq = sr / 2.0; // 8000 Hz (Kaldi default high_freq=0 -> Nyquist)

  // Povey window: hanning^0.85
  const povey = new Float64Array(winLen);
  for (let i = 0; i < winLen; i++) {
    const h = 0.5 - 0.5 * Math.cos((2.0 * Math.PI * i) / (winLen - 1));
    povey[i] = Math.pow(Math.max(0.0, h), 0.85);
  }

  const hzToMel = (f) => 1127.0 * Math.log(1.0 + f / 700.0);
  const melLow = hzToMel(lowFreq);
  const melHigh = hzToMel(highFreq);
  const melDelta = (melHigh - melLow) / (numMels + 1);
  const fftBinWidth = sr / nFft;

  const filterBank = [];
  for (let m = 0; m < numMels; m++) {
    const leftMel = melLow + m * melDelta;
    const centerMel = melLow + (m + 1) * melDelta;
    const rightMel = melLow + (m + 2) * melDelta;
    const weights = [];
    for (let k = 0; k < nBins; k++) {
      const mel = hzToMel(k * fftBinWidth);
      const up = (mel - leftMel) / (centerMel - leftMel);
      const dn = (rightMel - mel) / (rightMel - centerMel);
      const w = Math.max(0.0, Math.min(up, dn));
      if (w > 0.0) weights.push([k, w]);
    }
    filterBank.push(weights);
  }

  _kaldiCache = { povey, filterBank, fft512: _fft512Radix2(), winLen, hop: 160, nFft, nBins, numMels };
  return _kaldiCache;
}

/**
 * Compute Kaldi 80-Mel Fbank + per-utterance Cepstral Mean Normalization (CMN) on 16 kHz mono audio,
 * matching `torchaudio.compliance.kaldi.fbank(..., num_mel_bins=80, frame_length=25.0, frame_shift=10.0, sample_frequency=16000.0, dither=0.0)`.
 */
export function computeKaldiFbank80(wav16k) {
  const { povey, filterBank, fft512, winLen, hop, nFft, nBins, numMels } = _getKaldiTables();
  let x = wav16k;
  if (x.length < 4000) {
    const padded = new Float32Array(4000);
    padded.set(x);
    x = padded;
  }
  const numFrames = Math.max(1, Math.floor((x.length - winLen) / hop) + 1);
  const feats = new Float32Array(numFrames * numMels);
  const re = new Float64Array(nFft);
  const im = new Float64Array(nFft);
  const powSpec = new Float64Array(nBins);
  const frameBuf = new Float64Array(winLen);
  const mean = new Float64Array(numMels);
  const eps = 1.1920928955078125e-7; // float32 eps

  for (let f = 0; f < numFrames; f++) {
    const start = f * hop;
    let dc = 0.0;
    for (let i = 0; i < winLen; i++) {
      const s = start + i < x.length ? x[start + i] : 0.0;
      frameBuf[i] = s;
      dc += s;
    }
    dc /= winLen;
    for (let i = 0; i < winLen; i++) frameBuf[i] -= dc;

    // Pre-emphasis 0.97 + Povey window
    re.fill(0);
    im.fill(0);
    re[0] = (frameBuf[0] - 0.97 * frameBuf[0]) * povey[0];
    for (let i = 1; i < winLen; i++) {
      re[i] = (frameBuf[i] - 0.97 * frameBuf[i - 1]) * povey[i];
    }

    fft512(re, im);
    for (let k = 0; k < nBins; k++) {
      powSpec[k] = re[k] * re[k] + im[k] * im[k];
    }

    const rowOff = f * numMels;
    for (let m = 0; m < numMels; m++) {
      const weights = filterBank[m];
      let e = 0.0;
      for (let j = 0; j < weights.length; j++) {
        e += powSpec[weights[j][0]] * weights[j][1];
      }
      const logE = Math.log(e > eps ? e : eps);
      feats[rowOff + m] = logE;
      mean[m] += logE;
    }
  }

  for (let m = 0; m < numMels; m++) mean[m] /= numFrames;
  for (let f = 0; f < numFrames; f++) {
    const rowOff = f * numMels;
    for (let m = 0; m < numMels; m++) feats[rowOff + m] -= mean[m];
  }

  return { features: feats, numFrames, numBins: numMels };
}

/** A copy without the 100 ms blocks that are 40 dB below the loud ones: a paused tab, or the time before somebody talks. */
function dropSilence(wav, size = 1600) {
  const power = [];
  for (let at = 0; at + size <= wav.length; at += size) {
    power.push(wav.subarray(at, at + size).reduce((sum, v) => sum + v * v, 0));
  }
  const loud = [...power].sort((a, b) => a - b)[Math.floor(0.9 * (power.length - 1))];
  const kept = power.flatMap((p, i) => (p > loud * 1e-4 ? [i] : []));
  if (!kept.length) return wav.slice();
  const out = new Float32Array(kept.length * size);
  kept.forEach((i, k) => out.set(wav.subarray(i * size, (i + 1) * size), k * size));
  return out;
}

/**
 * Optional browser wrapper for 3D-Speaker CAM++ 16 kHz speaker encoder ONNX.
 */
export class CamppEncoderWeb {
  constructor(session, ort) {
    this.sess = session;
    this.ort = ort;
    this.inName = session.inputNames[0];
    this.outName = session.outputNames[0];
  }

  static async create(ort, modelSource, { provider = "wasm" } = {}) {
    const sess = await ort.InferenceSession.create(modelSource, {
      executionProviders: [provider],
      graphOptimizationLevel: "all",
    });
    return new CamppEncoderWeb(sess, ort);
  }

  async encode16k(wav16k) {
    const { features, numFrames, numBins } = computeKaldiFbank80(wav16k);
    const tensor = new this.ort.Tensor("float32", features, [1, numFrames, numBins]);
    const res = await this.sess.run({ [this.inName]: tensor });
    const outT = res[this.outName];
    const raw = typeof outT.getData === "function" ? await outT.getData() : outT.data;
    const emb = l2NormalizeEmbedding(raw);
    if (outT && typeof outT.dispose === "function") outT.dispose();
    return emb;
  }

  /**
   * Voiceprint of a sample of about ten seconds, and how alike its two least alike three-second windows sound.
   *
   * The sample is embedded in one piece after silence is cut out, so a short interjection hardly moves it. Below
   * SAME_VOICE there is probably a second voice in it. With 16 readers no clean sample came out lower; four seconds of
   * somebody else were noticed every time, two seconds in the middle 12 times.
   */
  async encodeVoiceSample16k(wav16k) {
    const wav = dropSilence(wav16k);
    const embedding = await this.encode16k(wav);
    const windows = [];
    for (let at = 0; at + 48000 <= wav.length; at += 16000) windows.push(await this.encode16k(wav.subarray(at, at + 48000)));
    let likeness = 1;
    windows.forEach((a, i) => {
      for (const b of windows.slice(i + 1)) likeness = Math.min(likeness, cosineSimilarity(a, b));
    });
    for (const w of [wav, ...windows]) w.fill(0);
    return { embedding, likeness };
  }

  async encodeSplitHalves16k(wav16k) {
    const half = Math.floor(wav16k.length / 2);
    if (half < 4000) return null;
    const e1 = await this.encode16k(wav16k.subarray(0, half));
    const e2 = await this.encode16k(wav16k.subarray(half));
    return [e1, e2];
  }

  async close() {
    await this.sess?.release?.();
  }
}

// --- Core Causal Streaming TSE Runtime ---

function periodicHann(n) {
  const w = new Float32Array(n);
  for (let i = 0; i < n; i++) w[i] = 0.5 - 0.5 * Math.cos((2.0 * Math.PI * i) / n);
  return w;
}

function exactOlaInvEnv(win, hop) {
  const nFft = win.length;
  const env = new Float64Array(hop);
  for (let k = 0; k < Math.ceil(nFft / hop); k++) {
    const s = k * hop;
    const e = Math.min(nFft, s + hop);
    for (let i = 0; i < e - s; i++) env[i] += win[s + i] * win[s + i];
  }
  const inv = new Float32Array(hop);
  for (let i = 0; i < hop; i++) inv[i] = 1.0 / Math.max(env[i], 1e-12);
  return inv;
}

function numel(shape) {
  return shape.reduce((a, b) => a * b, 1);
}

function sigmoid(x) {
  if (x >= 0) {
    const z = Math.exp(-x);
    return 1.0 / (1.0 + z);
  }
  const z = Math.exp(x);
  return z / (1.0 + z);
}

export class TSEWeb {
  constructor(session, ort, { condSession = null, meta = {}, lookaheadFrames = 2 } = {}) {
    this.sess = session;
    this.condSess = condSession;
    this.ort = ort;
    this.wet = 1.0;

    // Volatile RAM-only voiceprint & mode state
    this._embedding = new Float32Array(TSE_EMB_DIM);
    this._modeBuf = new Float32Array([TSE_MODE_KEEP]);
    this.modeSign = TSE_MODE_KEEP;
    this.enrolled = false;
    this.lastTsadProb = 0.0;
    this.lastTsadActive = false;

    const metaByName = {};
    const rawMeta = session.inputMetadata;
    if (Array.isArray(rawMeta)) {
      for (let i = 0; i < rawMeta.length; i++) {
        const m = rawMeta[i];
        if (m && m.name) metaByName[m.name] = m;
      }
    } else if (rawMeta && typeof rawMeta === "object") {
      Object.assign(metaByName, rawMeta);
    }

    const getShape = (name, fallback) => {
      const m = metaByName[name];
      const dims = m && (Array.isArray(m.shape) ? m.shape : Array.isArray(m.dims) ? m.dims : null);
      if (dims && dims.length > 0 && dims.every((d) => typeof d === "number" && d > 0)) return dims;
      return fallback;
    };

    const names = session.inputNames;
    const inSet = new Set(names);
    this.outNames = session.outputNames;
    const outSet = new Set(this.outNames);

    this.isBlockStateCarry = outSet.has("out_conv_0") && outSet.has("out_k_cache_0");
    this.nLayers = names.filter((n) => n.startsWith("ssm_")).length;
    this.nAttn = names.filter((n) => n.startsWith("k_cache_")).length;

    const xShape = getShape("x_in_ri", [1, this.isBlockStateCarry ? 8 : 1, 321, 2]);
    this.blockF = xShape[1] || 1;
    this.nBins = xShape[2] || 321;
    const inferredRate = this.nBins === 1025 ? 48000 : 16000;
    this.sr = Number(meta.sample_rate || inferredRate);
    this.sampleRate = this.sr;
    this.nFFT = this.sr === 48000 ? 2048 : 640;
    this.hop = this.sr / 100;
    this.nBands = this.sr === 48000 ? 46 : 30;
    this.padLeft = this.nFFT - this.hop;
    this.lookahead = Number(meta.lookahead_frames ?? lookaheadFrames);
    this.algorithmicDelaySamples = this.padLeft + (this.lookahead + this.blockF - 1) * this.hop;
    this.algorithmicDelayMs = (1000.0 * this.algorithmicDelaySamples) / this.sr;

    // Detect conditioning input convention on streaming graph
    this.modeInputName = inSet.has("mode_sign") ? "mode_sign" : inSet.has("mode") ? "mode" : null;
    this.embInputName = inSet.has("e_spk") ? "e_spk" : inSet.has("spk_emb") ? "spk_emb" : null;
    this.usesPrecomputedCond =
      inSet.has("gamma") && inSet.has("beta") && inSet.has("q_spk") && inSet.has("q_bias");

    // Detect TSAD output name
    this.tsadOutName =
      this.outNames.find((n) => /tsad/i.test(n)) ||
      null;
    this.tsadIsProb = this.tsadOutName ? /prob/i.test(this.tsadOutName) && !/logit/i.test(this.tsadOutName) : false;

    const K = this.nBands;
    const isPro = this.nLayers === 8;
    const C = isPro ? 480 : 384;
    const N = isPro ? 8 : 4;
    const Hkv = 2;
    const hd = isPro ? 48 : 40;
    const ws = isPro ? [64, 160, 256] : [48, 192];

    this.convShape = getShape("conv_0", [K, C, 3]);
    this.ssmShape = getShape("ssm_0", [K, C, N]);
    this.kShapes = [];
    this.vShapes = [];
    this.valShapes = [];
    this.wPasts = [];
    for (let j = 0; j < this.nAttn; j++) {
      const wPast = (ws[j] || 64) - 1;
      const ks = getShape(`k_cache_${j}`, [K, Hkv, wPast, hd]);
      this.kShapes.push(ks);
      this.vShapes.push(getShape(`v_cache_${j}`, ks));
      this.valShapes.push(getShape(`kv_valid_${j}`, [1, 1, 1, ks[2]]));
      this.wPasts.push(ks[2]);
    }
    this.halfHd = getShape("rope_cos", [this.blockF, hd / 2])[1];
    this.invFreq = new Float64Array(this.halfHd);
    for (let i = 0; i < this.halfHd; i++) this.invFreq[i] = Math.pow(10000.0, -i / this.halfHd);

    this._fft = createFFT(this.nFFT);
    this.win = periodicHann(this.nFFT);
    this.invEnv = exactOlaInvEnv(this.win, this.hop);

    const B = this.blockF;
    this._fftRe = new Float64Array(this.nFFT);
    this._fftIm = new Float64Array(this.nFFT);
    this._zeroX = new Float32Array(this.nBins * 2);
    this._xInBuf = new Float32Array(B * this.nBins * 2);
    this._xApplyBuf = new Float32Array(B * this.nBins * 2);
    this._rcBuf = new Float32Array(B * this.halfHd);
    this._rsBuf = new Float32Array(B * this.halfHd);
    this._rawAligned = new Float32Array(this.hop);
    this._rawAlignedBlock = new Float32Array(B * this.hop);
    this._emitFlags = new Uint8Array(B);
    this._zeroHop = new Float32Array(this.hop);

    this.cHist = new Float32Array(this.padLeft);
    this.olaDelta = new Float32Array(this.nFFT);
    this.rawFifo = new Float32Array(this.padLeft + (1 + this.lookahead) * this.hop);

    this.convs = Array.from({ length: this.nLayers }, () => new Float32Array(numel(this.convShape)));
    this.ssms = Array.from({ length: this.nLayers }, () => new Float32Array(numel(this.ssmShape)));
    this.ks = this.kShapes.map((s) => new Float32Array(numel(s)));
    this.vs = this.vShapes.map((s) => new Float32Array(numel(s)));
    this.vals = this.valShapes.map((s) => new Float32Array(numel(s)));
    this.slots = new Int32Array(this.nAttn);

    this._zeroStateTensors = {};
    this._statePairs = [];
    this._ownedGpuStates = [];
    this._condTensors = {};

    const T = ort.Tensor;
    this._feeds = {
      x_in_ri: new T("float32", this._xInBuf, [1, B, this.nBins, 2]),
      x_apply_ri: new T("float32", this._xApplyBuf, [1, B, this.nBins, 2]),
      rope_cos: new T("float32", this._rcBuf, [B, this.halfHd]),
      rope_sin: new T("float32", this._rsBuf, [B, this.halfHd]),
    };

    if (this.embInputName) {
      this._feeds[this.embInputName] = new T("float32", this._embedding, [1, TSE_EMB_DIM]);
    }
    if (this.modeInputName) {
      const mShape = getShape(this.modeInputName, [1]);
      this._feeds[this.modeInputName] = new T("float32", this._modeBuf, mShape);
    }
    if (this.usesPrecomputedCond) {
      for (const cname of ["gamma", "beta", "q_spk", "q_bias"]) {
        const cShape = getShape(cname, [1, this.nLayers, 1, 1, isPro ? 384 : 320]);
        const zeros = new Float32Array(numel(cShape));
        const ct = new T("float32", zeros, cShape);
        this._condTensors[cname] = ct;
        this._feeds[cname] = ct;
      }
    }

    for (let i = 0; i < this.nLayers; i++) {
      const ct = new T("float32", this.convs[i], this.convShape);
      const st = new T("float32", this.ssms[i], this.ssmShape);
      this._zeroStateTensors[`conv_${i}`] = ct;
      this._zeroStateTensors[`ssm_${i}`] = st;
      this._feeds[`conv_${i}`] = ct;
      this._feeds[`ssm_${i}`] = st;
      if (this.isBlockStateCarry) {
        this._statePairs.push({ inName: `conv_${i}`, outName: `out_conv_${i}` });
        this._statePairs.push({ inName: `ssm_${i}`, outName: `out_ssm_${i}` });
      }
    }
    for (let j = 0; j < this.nAttn; j++) {
      const kt = new T("float32", this.ks[j], this.kShapes[j]);
      const vt = new T("float32", this.vs[j], this.vShapes[j]);
      const valT = new T("float32", this.vals[j], this.valShapes[j]);
      this._zeroStateTensors[`k_cache_${j}`] = kt;
      this._zeroStateTensors[`v_cache_${j}`] = vt;
      this._zeroStateTensors[`kv_valid_${j}`] = valT;
      this._feeds[`k_cache_${j}`] = kt;
      this._feeds[`v_cache_${j}`] = vt;
      this._feeds[`kv_valid_${j}`] = valT;
      if (this.isBlockStateCarry) {
        this._statePairs.push({ inName: `k_cache_${j}`, outName: `out_k_cache_${j}` });
        this._statePairs.push({ inName: `v_cache_${j}`, outName: `out_v_cache_${j}` });
        this._statePairs.push({ inName: `kv_valid_${j}`, outName: `out_kv_valid_${j}` });
      }
    }

    this.activeProvider = "unknown";
    this.gpuResidentState = false;
    this.xFifo = [];
    this.framePos = 0;
  }

  get tsadLabel() {
    return getTsadDisplayLabel(this.modeSign);
  }

  static async create(
    ort,
    modelSource,
    { condSource = null, lookaheadFrames = 2, provider = "webgpu", wasmThreads = 4, gpuBufferOutputs = true } = {}
  ) {
    const caps = await detectWebGPUCapabilities();
    const actualProvider = provider === "webgpu" && caps.webgpu ? "webgpu" : "wasm";
    if (ort.env?.wasm) {
      ort.env.wasm.simd = true;
      ort.env.wasm.numThreads = wasmThreads;
    }
    const bytes = modelSource instanceof ArrayBuffer ? new Uint8Array(modelSource) : modelSource;
    const meta = bytes instanceof Uint8Array ? audioMetadata(bytes) : {};

    let condSession = null;
    if (condSource) {
      condSession = await ort.InferenceSession.create(condSource, {
        executionProviders: ["wasm"],
        graphOptimizationLevel: "all",
      });
    }

    const build = async (useGpuBuf) => {
      const opts = {
        executionProviders: [actualProvider],
        graphOptimizationLevel: "all",
      };
      if (actualProvider === "webgpu" && useGpuBuf) {
        opts.preferredOutputLocation = "gpu-buffer";
      }
      const sess = await ort.InferenceSession.create(bytes, opts);
      const inst = new TSEWeb(sess, ort, { condSession, meta, lookaheadFrames });
      inst.activeProvider = actualProvider;
      inst.gpuResidentState = actualProvider === "webgpu" && useGpuBuf && inst.isBlockStateCarry;
      const z = new Float32Array(inst.blockF * inst.hop);
      if (inst.isBlockStateCarry) {
        await inst.stepBlock(z);
        await inst.stepBlock(z);
      } else {
        await inst.step10ms(z);
        await inst.step10ms(z);
      }
      inst.reset();
      return inst;
    };

    if (actualProvider === "webgpu" && gpuBufferOutputs) {
      try {
        return await build(true);
      } catch (_) {
        return await build(false);
      }
    }
    return await build(false);
  }

  async _refreshConditioning() {
    if (!this.usesPrecomputedCond || !this.condSess) return;
    const eUse = this.modeSign === TSE_MODE_NEUTRAL ? new Float32Array(TSE_EMB_DIM) : this._embedding;
    const cInNames = this.condSess.inputNames;
    const feeds = {};
    const embKey = cInNames.find((n) => /emb|e_spk/i.test(n)) || cInNames[0];
    const modeKey = cInNames.find((n) => /mode/i.test(n)) || cInNames[1];
    feeds[embKey] = new this.ort.Tensor("float32", eUse, [1, TSE_EMB_DIM]);
    if (modeKey) feeds[modeKey] = new this.ort.Tensor("float32", this._modeBuf, [1]);
    const res = await this.condSess.run(feeds);
    for (const cname of ["gamma", "beta", "q_spk", "q_bias"]) {
      if (res[cname]) {
        const old = this._condTensors[cname];
        this._condTensors[cname] = res[cname];
        this._feeds[cname] = res[cname];
        if (old && old !== res[cname] && typeof old.dispose === "function") old.dispose();
      }
    }
  }

  /**
   * Store L2-normalized 192-dim speaker embedding strictly in volatile RAM and update conditioning.
   */
  async setVoiceprint(embedding192, modeSign = this.modeSign) {
    const norm = l2NormalizeEmbedding(embedding192);
    this._embedding.set(norm);
    this.enrolled = true;
    this.modeSign = normalizeModeSign(modeSign);
    this._modeBuf[0] = this.modeSign;
    await this._refreshConditioning();
  }

  async setModeSign(modeSign) {
    this.modeSign = normalizeModeSign(modeSign);
    this._modeBuf[0] = this.modeSign;
    if (this.embInputName && this.modeSign === TSE_MODE_NEUTRAL) {
      // Neutral SE contract (`track_c_tse.py:736`): zero embedding with mode=0.0
      this._feeds[this.embInputName] = new this.ort.Tensor("float32", new Float32Array(TSE_EMB_DIM), [1, TSE_EMB_DIM]);
    } else if (this.embInputName) {
      this._feeds[this.embInputName] = new this.ort.Tensor("float32", this._embedding, [1, TSE_EMB_DIM]);
    }
    await this._refreshConditioning();
  }

  /**
   * Immediately zero volatile RAM speaker embedding & reset recurrent states.
   */
  clearVoiceprint() {
    this._embedding.fill(0);
    this.enrolled = false;
    this.lastTsadProb = 0.0;
    this.lastTsadActive = false;
    for (const cname of Object.keys(this._condTensors)) {
      const t = this._condTensors[cname];
      if (t?.data && t.data.fill) t.data.fill(0);
    }
    this.reset();
  }

  _disposeGpuStates() {
    if (this._ownedGpuStates && this._ownedGpuStates.length > 0) {
      for (let i = 0; i < this._ownedGpuStates.length; i++) {
        const t = this._ownedGpuStates[i];
        if (t && typeof t.dispose === "function") t.dispose();
      }
      this._ownedGpuStates = [];
    }
  }

  async close() {
    this.clearVoiceprint();
    this._disposeGpuStates();
    await this.sess?.release?.();
    await this.condSess?.release?.();
  }

  reset() {
    this._disposeGpuStates();
    this.cHist.fill(0);
    this.olaDelta.fill(0);
    this.rawFifo.fill(0);
    for (let i = 0; i < this.nLayers; i++) {
      this.convs[i].fill(0);
      this.ssms[i].fill(0);
      this._feeds[`conv_${i}`] = this._zeroStateTensors[`conv_${i}`];
      this._feeds[`ssm_${i}`] = this._zeroStateTensors[`ssm_${i}`];
    }
    for (let j = 0; j < this.nAttn; j++) {
      this.ks[j].fill(0);
      this.vs[j].fill(0);
      this.vals[j].fill(0);
      this._feeds[`k_cache_${j}`] = this._zeroStateTensors[`k_cache_${j}`];
      this._feeds[`v_cache_${j}`] = this._zeroStateTensors[`v_cache_${j}`];
      this._feeds[`kv_valid_${j}`] = this._zeroStateTensors[`kv_valid_${j}`];
    }
    this.slots.fill(0);
    this.xFifo = [];
    this.framePos = 0;
    this.lastTsadProb = 0.0;
    this.lastTsadActive = false;
  }

  _parseTsad(tsadData, count) {
    if (!tsadData || tsadData.length === 0) return { prob: 0.0, probs: new Float32Array(count) };
    const probs = new Float32Array(count);
    let sum = 0.0;
    let n = 0;
    for (let f = 0; f < count; f++) {
      const raw = tsadData[Math.min(f, tsadData.length - 1)];
      const p = this.tsadIsProb ? Math.max(0.0, Math.min(1.0, raw)) : sigmoid(raw);
      probs[f] = p;
      sum += p;
      n += 1;
    }
    return { prob: n > 0 ? sum / n : 0.0, probs };
  }

  async stepBlock(blockSamples) {
    if (!this.isBlockStateCarry || blockSamples.length !== this.blockF * this.hop) {
      throw new Error("Expected one complete native-rate TSE block");
    }
    const { nFFT: N_FFT, nBins: N_BINS, hop: HOP, padLeft: PAD_LEFT, blockF: B } = this;
    const binStride = N_BINS * 2;
    const twoPi = 2.0 * Math.PI;

    for (let f = 0; f < B; f++) {
      const hopStart = f * HOP;
      for (let i = 0; i < PAD_LEFT; i++) {
        this._fftRe[i] = this.cHist[i] * this.win[i];
        this._fftIm[i] = 0.0;
      }
      for (let i = 0; i < HOP; i++) {
        const s = blockSamples[hopStart + i];
        this._fftRe[PAD_LEFT + i] = s * this.win[PAD_LEFT + i];
        this._fftIm[PAD_LEFT + i] = 0.0;
      }
      this.cHist.copyWithin(0, HOP);
      for (let i = 0; i < HOP; i++) this.cHist[PAD_LEFT - HOP + i] = blockSamples[hopStart + i];
      this._fft(this._fftRe, this._fftIm, false);

      const xOff = f * binStride;
      const xCopy = new Float32Array(binStride);
      for (let b = 0; b < N_BINS; b++) {
        const re = this._fftRe[b];
        const im = this._fftIm[b];
        this._xInBuf[xOff + 2 * b] = re;
        this._xInBuf[xOff + 2 * b + 1] = im;
        xCopy[2 * b] = re;
        xCopy[2 * b + 1] = im;
      }

      this.rawFifo.copyWithin(0, HOP);
      for (let i = 0; i < HOP; i++) this.rawFifo[this.rawFifo.length - HOP + i] = blockSamples[hopStart + i];
      this._rawAlignedBlock.set(this.rawFifo.subarray(0, HOP), hopStart);

      const rOff = f * this.halfHd;
      for (let i = 0; i < this.halfHd; i++) {
        const ang = (this.framePos * this.invFreq[i]) % twoPi;
        this._rcBuf[rOff + i] = Math.cos(ang);
        this._rsBuf[rOff + i] = Math.sin(ang);
      }
      this.framePos += 1;

      this.xFifo.push(xCopy);
      if (this.xFifo.length <= this.lookahead) {
        this._xApplyBuf.fill(0.0, xOff, xOff + binStride);
        this._emitFlags[f] = 0;
      } else {
        this._xApplyBuf.set(this.xFifo.shift(), xOff);
        this._emitFlags[f] = 1;
      }
    }

    const res = await this.sess.run(this._feeds);

    const prevOwned = this._ownedGpuStates;
    const nextOwned = [];
    for (let k = 0; k < this._statePairs.length; k++) {
      const pair = this._statePairs[k];
      const t = res[pair.outName];
      this._feeds[pair.inName] = t;
      nextOwned.push(t);
    }
    this._ownedGpuStates = nextOwned;
    for (let k = 0; k < prevOwned.length; k++) {
      const pt = prevOwned[k];
      if (pt && typeof pt.dispose === "function") pt.dispose();
    }

    const deltaTensor = res[this.outNames[0]];
    const deltaData = typeof deltaTensor.getData === "function" ? await deltaTensor.getData() : deltaTensor.data;

    let tsadProb = 0.0;
    let tsadProbs = new Float32Array(B);
    if (this.tsadOutName && res[this.tsadOutName]) {
      const tsadT = res[this.tsadOutName];
      const tsadRaw = typeof tsadT.getData === "function" ? await tsadT.getData() : tsadT.data;
      const parsed = this._parseTsad(tsadRaw, B);
      tsadProb = parsed.prob;
      tsadProbs = parsed.probs;
      if (typeof tsadT.dispose === "function") tsadT.dispose();
    }
    this.lastTsadProb = tsadProb;
    this.lastTsadActive = tsadProb >= 0.5;

    const out = new Float32Array(B * HOP);
    for (let f = 0; f < B; f++) {
      if (!this._emitFlags[f]) continue;
      const dOff = f * binStride;
      this._fftRe[0] = deltaData[dOff];
      this._fftIm[0] = 0.0;
      this._fftRe[N_FFT / 2] = deltaData[dOff + (N_BINS - 1) * 2];
      this._fftIm[N_FFT / 2] = 0.0;
      for (let b = 1; b < N_FFT / 2; b++) {
        const dr = deltaData[dOff + 2 * b];
        const di = deltaData[dOff + 2 * b + 1];
        this._fftRe[b] = dr;
        this._fftIm[b] = di;
        this._fftRe[N_FFT - b] = dr;
        this._fftIm[N_FFT - b] = -di;
      }
      this._fft(this._fftRe, this._fftIm, true);
      for (let i = 0; i < N_FFT; i++) this.olaDelta[i] += this._fftRe[i] * this.win[i];
      const hopStart = f * HOP;
      for (let i = 0; i < HOP; i++) {
        const v = this._rawAlignedBlock[hopStart + i] + this.wet * this.olaDelta[i] * this.invEnv[i];
        out[hopStart + i] = Number.isFinite(v) ? (v > 1.0 ? 1.0 : v < -1.0 ? -1.0 : v) : 0.0;
      }
      this.olaDelta.copyWithin(0, HOP);
      this.olaDelta.fill(0.0, N_FFT - HOP);
    }

    if (deltaTensor && typeof deltaTensor.dispose === "function") deltaTensor.dispose();
    return { audio: out, tsadProb, tsadActive: this.lastTsadActive, tsadProbs };
  }

  async step10ms(frame) {
    if (this.isBlockStateCarry || frame.length > this.hop) {
      throw new Error("Expected a 10 ms TSE hop for Step-1 model");
    }
    const { nFFT: N_FFT, nBins: N_BINS, hop: HOP, padLeft: PAD_LEFT } = this;
    for (let i = 0; i < PAD_LEFT; i++) {
      this._fftRe[i] = this.cHist[i] * this.win[i];
      this._fftIm[i] = 0.0;
    }
    for (let i = 0; i < HOP; i++) {
      const s = i < frame.length ? frame[i] : 0.0;
      this._fftRe[PAD_LEFT + i] = s * this.win[PAD_LEFT + i];
      this._fftIm[PAD_LEFT + i] = 0.0;
    }
    this.cHist.copyWithin(0, HOP);
    for (let i = 0; i < HOP; i++) this.cHist[PAD_LEFT - HOP + i] = i < frame.length ? frame[i] : 0.0;
    this._fft(this._fftRe, this._fftIm, false);

    const xCopy = new Float32Array(N_BINS * 2);
    for (let b = 0; b < N_BINS; b++) {
      const re = this._fftRe[b];
      const im = this._fftIm[b];
      this._xInBuf[2 * b] = re;
      this._xInBuf[2 * b + 1] = im;
      xCopy[2 * b] = re;
      xCopy[2 * b + 1] = im;
    }

    this.rawFifo.copyWithin(0, HOP);
    for (let i = 0; i < HOP; i++) this.rawFifo[this.rawFifo.length - HOP + i] = i < frame.length ? frame[i] : 0.0;
    this._rawAligned.set(this.rawFifo.subarray(0, HOP));

    const twoPi = 2.0 * Math.PI;
    for (let i = 0; i < this.halfHd; i++) {
      const ang = (this.framePos * this.invFreq[i]) % twoPi;
      this._rcBuf[i] = Math.cos(ang);
      this._rsBuf[i] = Math.sin(ang);
    }
    this.framePos += 1;

    this.xFifo.push(xCopy);
    let emit = false;
    if (this.xFifo.length <= this.lookahead) {
      this._xApplyBuf.set(this._zeroX);
    } else {
      this._xApplyBuf.set(this.xFifo.shift());
      emit = true;
    }

    const res = await this.sess.run(this._feeds);
    const deltaData = res[this.outNames[0]].data;

    let tsadProb = 0.0;
    let stateOffset = 1;
    if (this.tsadOutName && res[this.tsadOutName]) {
      const parsed = this._parseTsad(res[this.tsadOutName].data, 1);
      tsadProb = parsed.prob;
      if (this.outNames[1] === this.tsadOutName) stateOffset = 2;
    }
    this.lastTsadProb = tsadProb;
    this.lastTsadActive = tsadProb >= 0.5;

    const [K, C, cpad] = this.convShape;
    for (let i = 0; i < this.nLayers; i++) {
      const uCur = res[this.outNames[stateOffset + i]].data;
      const cv = this.convs[i];
      for (let kc = 0; kc < K * C; kc++) {
        const base = kc * cpad;
        for (let p = 0; p < cpad - 1; p++) cv[base + p] = cv[base + p + 1];
        cv[base + cpad - 1] = uCur[kc];
      }
      this.ssms[i].set(res[this.outNames[stateOffset + this.nLayers + i]].data);
    }

    const kvBase = stateOffset + 2 * this.nLayers;
    for (let j = 0; j < this.nAttn; j++) {
      const kCur = res[this.outNames[kvBase + 2 * j]].data;
      const vCur = res[this.outNames[kvBase + 2 * j + 1]].data;
      const [Kj, Hkv, Wp, hd] = this.kShapes[j];
      const sj = this.slots[j];
      const kb = this.ks[j];
      const vb = this.vs[j];
      for (let kh = 0; kh < Kj * Hkv; kh++) {
        const dstOff = (kh * Wp + sj) * hd;
        const srcOff = kh * hd;
        for (let d = 0; d < hd; d++) {
          kb[dstOff + d] = kCur[srcOff + d];
          vb[dstOff + d] = vCur[srcOff + d];
        }
      }
      this.vals[j][sj] = 1.0;
      this.slots[j] = (sj + 1) % Wp;
    }

    if (emit) {
      this._fftRe[0] = deltaData[0];
      this._fftIm[0] = 0.0;
      this._fftRe[N_FFT / 2] = deltaData[(N_BINS - 1) * 2];
      this._fftIm[N_FFT / 2] = 0.0;
      for (let b = 1; b < N_FFT / 2; b++) {
        const dr = deltaData[2 * b];
        const di = deltaData[2 * b + 1];
        this._fftRe[b] = dr;
        this._fftIm[b] = di;
        this._fftRe[N_FFT - b] = dr;
        this._fftIm[N_FFT - b] = -di;
      }
    }

    for (let i = 0; i < this.outNames.length; i++) {
      const t = res[this.outNames[i]];
      if (t && typeof t.dispose === "function") t.dispose();
    }

    if (!emit) return { audio: this._zeroHop, tsadProb, tsadActive: this.lastTsadActive, emit: false };

    this._fft(this._fftRe, this._fftIm, true);
    for (let i = 0; i < N_FFT; i++) this.olaDelta[i] += this._fftRe[i] * this.win[i];
    const out = new Float32Array(HOP);
    for (let i = 0; i < HOP; i++) {
      const v = this._rawAligned[i] + this.wet * this.olaDelta[i] * this.invEnv[i];
      out[i] = Number.isFinite(v) ? (v > 1.0 ? 1.0 : v < -1.0 ? -1.0 : v) : 0.0;
    }
    this.olaDelta.copyWithin(0, HOP);
    this.olaDelta.fill(0.0, N_FFT - HOP);
    return { audio: out, tsadProb, tsadActive: this.lastTsadActive, emit: true };
  }
}
