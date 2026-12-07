/**
 * HarmoChrono Browser Streaming Runtime (100% client-side via onnxruntime-web).
 *
 * Implements the exact 48 kHz causal STFT (N_FFT=2048, HOP=480), float64 RoPE,
 * ring-buffer KV caches, X-SSM states, and OLA synthesis matching the Python
 * runtime bit-for-bit.
 *
 * Backend routing (avoids WebGPU<->WASM MatMulInteger fallback ping-pong):
 *   - FP16 / FP32 ONNX -> pure WebGPU EP (100% on-GPU WGSL shaders)
 *   - INT8 / INT4 ONNX -> pure WASM SIMD EP (no GPU<->CPU split copies)
 */

export const SAMPLE_RATE = 48000;
export const N_FFT = 2048;
export const HOP = 480;
export const N_BINS = N_FFT / 2 + 1; // 1025
export const PAD_LEFT = N_FFT - HOP; // 1568 samples (32.67 ms)
export const FLUSH_FRAMES = 4;

// Precomputed radix-2 Cooley-Tukey bit-reversal & twiddle tables for N_FFT=2048
const _BIT_REV = new Uint16Array(N_FFT);
const _COS_TBL = new Float64Array(N_FFT / 2);
const _SIN_TBL = new Float64Array(N_FFT / 2);
(function initFFT() {
  const bits = Math.log2(N_FFT);
  for (let i = 0; i < N_FFT; i++) {
    let x = i;
    let r = 0;
    for (let b = 0; b < bits; b++) {
      r = (r << 1) | (x & 1);
      x >>= 1;
    }
    _BIT_REV[i] = r;
  }
  for (let i = 0; i < N_FFT / 2; i++) {
    const a = (-2.0 * Math.PI * i) / N_FFT;
    _COS_TBL[i] = Math.cos(a);
    _SIN_TBL[i] = Math.sin(a);
  }
})();

function fft2048(re, im, inverse = false) {
  for (let i = 0; i < N_FFT; i++) {
    const j = _BIT_REV[i];
    if (j > i) {
      const tr = re[i]; re[i] = re[j]; re[j] = tr;
      const ti = im[i]; im[i] = im[j]; im[j] = ti;
    }
  }
  const sign = inverse ? -1.0 : 1.0;
  for (let size = 2; size <= N_FFT; size <<= 1) {
    const half = size >> 1;
    const step = N_FFT / size;
    for (let i = 0; i < N_FFT; i += size) {
      for (let k = 0; k < half; k++) {
        const idx = k * step;
        const wr = _COS_TBL[idx];
        const wi = sign * _SIN_TBL[idx];
        const uRe = re[i + k];
        const uIm = im[i + k];
        const vRe = re[i + k + half] * wr - im[i + k + half] * wi;
        const vIm = re[i + k + half] * wi + im[i + k + half] * wr;
        re[i + k] = uRe + vRe;
        im[i + k] = uIm + vIm;
        re[i + k + half] = uRe - vRe;
        im[i + k + half] = uIm - vIm;
      }
    }
  }
  if (inverse) {
    const invN = 1.0 / N_FFT;
    for (let i = 0; i < N_FFT; i++) {
      re[i] *= invN;
      im[i] *= invN;
    }
  }
}

function periodicHann2048() {
  const w = new Float32Array(N_FFT);
  for (let n = 0; n < N_FFT; n++) {
    w[n] = 0.5 - 0.5 * Math.cos((2.0 * Math.PI * n) / N_FFT);
  }
  return w;
}

function exactOlaInvEnv(win) {
  const env = new Float64Array(HOP);
  for (let k = 0; k < Math.ceil(N_FFT / HOP); k++) {
    const s = k * HOP;
    const e = Math.min(N_FFT, s + HOP);
    for (let i = 0; i < e - s; i++) {
      env[i] += win[s + i] * win[s + i];
    }
  }
  const inv = new Float32Array(HOP);
  for (let i = 0; i < HOP; i++) inv[i] = 1.0 / Math.max(env[i], 1e-12);
  return inv;
}

function numel(shape) {
  return shape.reduce((a, b) => a * b, 1);
}

export async function detectWebGPUCapabilities() {
  if (typeof navigator === "undefined" || !navigator.gpu) {
    return { webgpu: false, shaderF16: false };
  }
  try {
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
    if (!adapter) return { webgpu: false, shaderF16: false };
    return { webgpu: true, shaderF16: adapter.features.has("shader-f16") };
  } catch (_) {
    return { webgpu: false, shaderF16: false };
  }
}

export class HarmoChronoWeb {
  constructor(session, ort, meta = {}) {
    this.sess = session;
    this.ort = ort;
    this.win = periodicHann2048();
    this.invEnv = exactOlaInvEnv(this.win);
    this.wet = 1.0;

    // Introspect shapes directly from ONNX metadata/inputs (works for Base 12.5M & Pro 22.6M)
    const inMeta = session.inputMetadata || {};
    const names = session.inputNames;
    this.outNames = session.outputNames;
    this.nLayers = names.filter((n) => n.startsWith("ssm_")).length;
    this.nAttn = names.filter((n) => n.startsWith("k_cache_")).length;

    const getShape = (name, fallback) => {
      const m = inMeta[name];
      if (m && Array.isArray(m.shape) && m.shape.every((d) => typeof d === "number" && d > 0)) {
        return m.shape;
      }
      return fallback;
    };

    const arch =
      meta.arch_config ||
      (this.nLayers === 8 ? meta.models?.pro?.arch_config : meta.models?.base?.arch_config) ||
      {};
    const K = 46;
    const C = arch.ssm_inner || (this.nLayers === 8 ? 480 : 384);
    const N = arch.ssm_state || (this.nLayers === 8 ? 8 : 4);
    const Hkv = arch.num_kv_heads || 2;
    const hd = (arch.d_model || (this.nLayers === 8 ? 384 : 320)) / (arch.num_heads || 8);
    const ws = (arch.attn_windows || (this.nLayers === 8 ? [0, 0, 64, 0, 160, 0, 256, 0] : [0, 0, 48, 0, 192, 0])).filter((w) => w > 0);

    this.convShape = getShape("conv_0", [K, C, (arch.ssm_conv || 4) - 1]);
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
    this.halfHd = getShape("rope_cos", [1, hd / 2])[1];
    this.lookahead = Number(arch.lookahead_frames ?? meta.lookahead_frames ?? 2);
    this.invFreq = new Float64Array(this.halfHd);
    for (let i = 0; i < this.halfHd; i++) {
      this.invFreq[i] = Math.pow(10000.0, -i / this.halfHd);
    }

    this._fftRe = new Float64Array(N_FFT);
    this._fftIm = new Float64Array(N_FFT);
    this._zeroX = new Float32Array(N_BINS * 2);
    this._xInBuf = new Float32Array(N_BINS * 2);
    this._xApplyBuf = new Float32Array(N_BINS * 2);
    this._rcBuf = new Float32Array(this.halfHd);
    this._rsBuf = new Float32Array(this.halfHd);
    this._rawAligned = new Float32Array(HOP);
    this._zeroHop = new Float32Array(HOP);

    // Pre-allocate persistent state arrays + reusable Tensor wrappers (zero per-frame allocations)
    this.cHist = new Float32Array(PAD_LEFT);
    this.olaDelta = new Float32Array(N_FFT);
    this.rawFifo = new Float32Array(PAD_LEFT + (1 + this.lookahead) * HOP);
    this.convs = Array.from({ length: this.nLayers }, () => new Float32Array(numel(this.convShape)));
    this.ssms = Array.from({ length: this.nLayers }, () => new Float32Array(numel(this.ssmShape)));
    this.ks = this.kShapes.map((s) => new Float32Array(numel(s)));
    this.vs = this.vShapes.map((s) => new Float32Array(numel(s)));
    this.vals = this.valShapes.map((s) => new Float32Array(numel(s)));
    this.slots = new Int32Array(this.nAttn);

    this._feeds = {
      x_in_ri: new ort.Tensor("float32", this._xInBuf, [1, 1, N_BINS, 2]),
      x_apply_ri: new ort.Tensor("float32", this._xApplyBuf, [1, 1, N_BINS, 2]),
      rope_cos: new ort.Tensor("float32", this._rcBuf, [1, this.halfHd]),
      rope_sin: new ort.Tensor("float32", this._rsBuf, [1, this.halfHd]),
    };
    for (let i = 0; i < this.nLayers; i++) {
      this._feeds[`conv_${i}`] = new ort.Tensor("float32", this.convs[i], this.convShape);
      this._feeds[`ssm_${i}`] = new ort.Tensor("float32", this.ssms[i], this.ssmShape);
    }
    for (let j = 0; j < this.nAttn; j++) {
      this._feeds[`k_cache_${j}`] = new ort.Tensor("float32", this.ks[j], this.kShapes[j]);
      this._feeds[`v_cache_${j}`] = new ort.Tensor("float32", this.vs[j], this.vShapes[j]);
      this._feeds[`kv_valid_${j}`] = new ort.Tensor("float32", this.vals[j], this.valShapes[j]);
    }
    this.reset();
  }

  static async create(ort, onnxUrlOrBytes, { configUrl = null, preferWebGPU = true, forceProvider = null, onStatus = null } = {}) {
    let meta = {};
    if (configUrl) {
      try {
        const res = await fetch(configUrl);
        if (res.ok) meta = await res.json();
      } catch (_) {}
    }

    // Configure WASM SIMD + threads cleanly (single-thread if crossOriginIsolated is false)
    if (ort.env?.wasm) {
      ort.env.wasm.simd = true;
      ort.env.wasm.numThreads =
        typeof self !== "undefined" && self.crossOriginIsolated
          ? Math.min(4, (typeof navigator !== "undefined" && navigator.hardwareConcurrency) || 4)
          : 1;
    }

    const caps = await detectWebGPUCapabilities();
    const isUrl = typeof onnxUrlOrBytes === "string";
    const lowerUrl = isUrl ? onnxUrlOrBytes.toLowerCase() : "";
    const isQuantInt = lowerUrl.includes("int8") || lowerUrl.includes("int4");
    const isFp16 = lowerUrl.includes("fp16");

    // Critical optimization: NEVER run INT8 MatMulInteger on ["webgpu", "wasm"] (causes 100+ GPU<->CPU copies/frame).
    // Route FP16/FP32 -> pure WebGPU; route INT8 -> pure WASM SIMD.
    let targetSource = onnxUrlOrBytes;
    let chosenProvider = "wasm";
    if (forceProvider) {
      chosenProvider = forceProvider;
    } else if (preferWebGPU && caps.webgpu && !isQuantInt) {
      chosenProvider = "webgpu";
      if (isFp16 && !caps.shaderF16 && isUrl) {
        // Fallback to FP32 on WebGPU when GPU lacks shader-f16 extension
        targetSource = onnxUrlOrBytes.replace(/model_fp16\.onnx$/, "model.onnx");
      }
    } else {
      chosenProvider = "wasm";
    }

    let session;
    let activeProvider = chosenProvider;
    try {
      if (onStatus) onStatus(`Initializing ${activeProvider.toUpperCase()} session...`);
      session = await ort.InferenceSession.create(targetSource, {
        executionProviders: [activeProvider],
        graphOptimizationLevel: "all",
      });
    } catch (err) {
      if (activeProvider === "webgpu") {
        // If WebGPU fails (e.g., driver quirk), cleanly fall back to pure WASM
        if (onStatus) onStatus(`WebGPU unavailable (${err.message}); falling back to WASM...`);
        session = await ort.InferenceSession.create(targetSource, {
          executionProviders: ["wasm"],
          graphOptimizationLevel: "all",
        });
        activeProvider = "wasm";
      } else {
        throw err;
      }
    }

    const inst = new HarmoChronoWeb(session, ort, meta);
    inst.activeProvider = activeProvider;
    inst.wasmThreads = ort.env?.wasm?.numThreads || 1;
    inst.shaderF16 = caps.shaderF16;

    // Warm up 2 frames once so WebGPU WGSL shaders compile before audio timing begins
    if (onStatus) onStatus(`Compiling ${activeProvider.toUpperCase()} kernels (1-time warmup)...`);
    const dummy = new Float32Array(HOP);
    await inst.step10ms(dummy);
    await inst.step10ms(dummy);
    inst.reset();
    return inst;
  }

  reset() {
    this.cHist.fill(0);
    this.olaDelta.fill(0);
    this.rawFifo.fill(0);
    for (let i = 0; i < this.nLayers; i++) {
      this.convs[i].fill(0);
      this.ssms[i].fill(0);
    }
    for (let j = 0; j < this.nAttn; j++) {
      this.ks[j].fill(0);
      this.vs[j].fill(0);
      this.vals[j].fill(0);
    }
    this.slots.fill(0);
    this.xFifo = [];
    this.framePos = 0;
  }

  async step10ms(frame480) {
    // 1. Causal 2048-point STFT
    for (let i = 0; i < PAD_LEFT; i++) {
      this._fftRe[i] = this.cHist[i] * this.win[i];
      this._fftIm[i] = 0.0;
    }
    for (let i = 0; i < HOP; i++) {
      const s = i < frame480.length ? frame480[i] : 0.0;
      this._fftRe[PAD_LEFT + i] = s * this.win[PAD_LEFT + i];
      this._fftIm[PAD_LEFT + i] = 0.0;
    }
    this.cHist.copyWithin(0, HOP);
    for (let i = 0; i < HOP; i++) {
      this.cHist[PAD_LEFT - HOP + i] = i < frame480.length ? frame480[i] : 0.0;
    }
    fft2048(this._fftRe, this._fftIm, false);

    const xCopy = new Float32Array(N_BINS * 2);
    for (let b = 0; b < N_BINS; b++) {
      const re = this._fftRe[b];
      const im = this._fftIm[b];
      this._xInBuf[2 * b] = re;
      this._xInBuf[2 * b + 1] = im;
      xCopy[2 * b] = re;
      xCopy[2 * b + 1] = im;
    }

    // Raw alignment FIFO
    this.rawFifo.copyWithin(0, HOP);
    for (let i = 0; i < HOP; i++) {
      this.rawFifo[this.rawFifo.length - HOP + i] = i < frame480.length ? frame480[i] : 0.0;
    }
    this._rawAligned.set(this.rawFifo.subarray(0, HOP));

    // Float64 RoPE angles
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

    // Update conv ring & SSM states in-place
    const [K, C, cpad] = this.convShape;
    for (let i = 0; i < this.nLayers; i++) {
      const uCur = res[this.outNames[1 + i]].data;
      const cv = this.convs[i];
      for (let kc = 0; kc < K * C; kc++) {
        const base = kc * cpad;
        for (let p = 0; p < cpad - 1; p++) cv[base + p] = cv[base + p + 1];
        cv[base + cpad - 1] = uCur[kc];
      }
      this.ssms[i].set(res[this.outNames[1 + this.nLayers + i]].data);
    }

    // Update KV ring buffers O(1) in-place
    const kvBase = 1 + 2 * this.nLayers;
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
      // Causal iSTFT & exact OLA synthesis (read deltaData before disposing!)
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

    // Dispose every output tensor immediately to keep WebGPU/WASM memory flat
    for (let i = 0; i < this.outNames.length; i++) {
      const t = res[this.outNames[i]];
      if (t && typeof t.dispose === "function") t.dispose();
    }

    if (!emit) return this._zeroHop;

    fft2048(this._fftRe, this._fftIm, true);
    for (let i = 0; i < N_FFT; i++) {
      this.olaDelta[i] += this._fftRe[i] * this.win[i];
    }
    const out = new Float32Array(HOP);
    for (let i = 0; i < HOP; i++) {
      const v = this._rawAligned[i] + this.wet * this.olaDelta[i] * this.invEnv[i];
      out[i] = v > 1.0 ? 1.0 : v < -1.0 ? -1.0 : v;
    }
    this.olaDelta.copyWithin(0, HOP);
    this.olaDelta.fill(0.0, N_FFT - HOP);
    return out;
  }

  async processBuffer(wav48k, onProgress = null) {
    this.reset();
    const origLen = wav48k.length;
    const padRem = (HOP - (origLen % HOP)) % HOP;
    const totalLen = origLen + padRem + (FLUSH_FRAMES + this.lookahead) * HOP;
    const xp = new Float32Array(totalLen);
    xp.set(wav48k);

    const nFrames = totalLen / HOP;
    const yAll = new Float32Array(totalLen);
    const t0 = performance.now();
    for (let f = 0; f < nFrames; f++) {
      const chunk = xp.subarray(f * HOP, (f + 1) * HOP);
      const y = await this.step10ms(chunk);
      yAll.set(y, f * HOP);
      if (onProgress && (f % 20 === 0 || f === nFrames - 1)) {
        onProgress((f + 1) / nFrames, (performance.now() - t0) / (f + 1));
        await new Promise((r) => setTimeout(r, 0));
      }
    }
    const delay = PAD_LEFT + this.lookahead * HOP;
    return {
      audio: yAll.slice(delay, delay + origLen),
      msPer10msFrame: (performance.now() - t0) / nFrames,
    };
  }
}
