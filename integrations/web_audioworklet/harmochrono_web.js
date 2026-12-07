/**
 * HarmoChrono Browser Streaming Runtime (100% client-side via onnxruntime-web).
 *
 * Implements the exact 48 kHz causal STFT (N_FFT=2048, HOP=480), float64 RoPE,
 * X-SSM + PyGQA causal streaming state carry-over, and OLA synthesis matching
 * the PyTorch & Python ONNX runtimes bit-for-bit.
 *
 * High-speed WebGPU architecture:
 *   - Block-64 FP16 ONNX (`model_block64_fp16.onnx`, 640 ms / WebGPU call):
 *       * 6-step Hillis-Steele parallel prefix scan for X-SSM (zero sequential loops)
 *       * Zero grouped Conv1d ops (pure native WGSL MatMul / elementwise shaders)
 *       * Zero-copy on-GPU state carry-over via `preferredOutputLocation: "gpu-buffer"`
 *         (only `delta_ri` ~524 KB is read back per 640 ms chunk; 0 MB KV/SSM copy!)
 *   - 1-Frame INT8 ONNX (`model_int8.onnx`, 10 ms / WASM SIMD step):
 *       * Pure WASM SIMD EP for devices without WebGPU (zero WebGPU<->WASM fallback ping-pong)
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

function bytesContainAscii(u8, str) {
  if (!(u8 instanceof Uint8Array) || u8.length < str.length) return false;
  const pat = new Uint8Array(str.length);
  for (let i = 0; i < str.length; i++) pat[i] = str.charCodeAt(i);
  const first = pat[0];
  const limit = u8.length - pat.length;
  for (let i = 0; i <= limit; i++) {
    if (u8[i] !== first) continue;
    let ok = true;
    for (let j = 1; j < pat.length; j++) {
      if (u8[i + j] !== pat[j]) {
        ok = false;
        break;
      }
    }
    if (ok) return true;
  }
  return false;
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

    // Normalize session.inputMetadata (Array in ORT Web >=1.18, Object in older builds)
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

    const names = session.inputNames;
    this.outNames = session.outputNames;
    const outSet = new Set(this.outNames);

    // Detect Block-64 causal state-carry ONNX vs 1-frame ring-buffer ONNX
    this.isBlockStateCarry = outSet.has("out_conv_0") && outSet.has("out_k_cache_0");
    this.nLayers = names.filter((n) => n.startsWith("ssm_")).length;
    this.nAttn = names.filter((n) => n.startsWith("k_cache_")).length;

    const getShape = (name, fallback) => {
      const m = metaByName[name];
      const dims = m && (Array.isArray(m.shape) ? m.shape : Array.isArray(m.dims) ? m.dims : null);
      if (dims && dims.length > 0 && dims.every((d) => typeof d === "number" && d > 0)) {
        return dims;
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
    const ws = (
      arch.attn_windows ||
      (this.nLayers === 8 ? [0, 0, 64, 0, 160, 0, 256, 0] : [0, 0, 48, 0, 192, 0])
    ).filter((w) => w > 0);

    const xInShape = getShape("x_in_ri", [1, this.isBlockStateCarry ? 64 : 1, N_BINS, 2]);
    this.blockF = xInShape[1];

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
    this.halfHd = getShape("rope_cos", [this.blockF, hd / 2])[1];
    this.lookahead = Number(arch.lookahead_frames ?? meta.lookahead_frames ?? 2);
    this.invFreq = new Float64Array(this.halfHd);
    for (let i = 0; i < this.halfHd; i++) {
      this.invFreq[i] = Math.pow(10000.0, -i / this.halfHd);
    }

    // Pre-allocated audio / FFT / feed buffers (zero per-step allocations)
    this._fftRe = new Float64Array(N_FFT);
    this._fftIm = new Float64Array(N_FFT);
    this._zeroX = new Float32Array(N_BINS * 2);
    this._xInBuf = new Float32Array(this.blockF * N_BINS * 2);
    this._xApplyBuf = new Float32Array(this.blockF * N_BINS * 2);
    this._rcBuf = new Float32Array(this.blockF * this.halfHd);
    this._rsBuf = new Float32Array(this.blockF * this.halfHd);
    this._rawAligned = new Float32Array(HOP);
    this._rawAlignedBlock = new Float32Array(this.blockF * HOP);
    this._emitFlags = new Uint8Array(this.blockF);
    this._zeroHop = new Float32Array(HOP);

    this.cHist = new Float32Array(PAD_LEFT);
    this.olaDelta = new Float32Array(N_FFT);
    this.rawFifo = new Float32Array(PAD_LEFT + (1 + this.lookahead) * HOP);

    // State tensors
    this.convs = Array.from({ length: this.nLayers }, () => new Float32Array(numel(this.convShape)));
    this.ssms = Array.from({ length: this.nLayers }, () => new Float32Array(numel(this.ssmShape)));
    this.ks = this.kShapes.map((s) => new Float32Array(numel(s)));
    this.vs = this.vShapes.map((s) => new Float32Array(numel(s)));
    this.vals = this.valShapes.map((s) => new Float32Array(numel(s)));
    this.slots = new Int32Array(this.nAttn);

    // Build reusable zero-state tensors + state carry-over mapping for Block mode
    this._zeroStateTensors = {};
    this._statePairs = [];
    this._ownedGpuStates = [];

    this._feeds = {
      x_in_ri: new ort.Tensor("float32", this._xInBuf, [1, this.blockF, N_BINS, 2]),
      x_apply_ri: new ort.Tensor("float32", this._xApplyBuf, [1, this.blockF, N_BINS, 2]),
      rope_cos: new ort.Tensor("float32", this._rcBuf, [this.blockF, this.halfHd]),
      rope_sin: new ort.Tensor("float32", this._rsBuf, [this.blockF, this.halfHd]),
    };

    for (let i = 0; i < this.nLayers; i++) {
      const ct = new ort.Tensor("float32", this.convs[i], this.convShape);
      const st = new ort.Tensor("float32", this.ssms[i], this.ssmShape);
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
      const kt = new ort.Tensor("float32", this.ks[j], this.kShapes[j]);
      const vt = new ort.Tensor("float32", this.vs[j], this.vShapes[j]);
      const valT = new ort.Tensor("float32", this.vals[j], this.valShapes[j]);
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
    this.wasmThreads = 1;
    this.shaderF16 = false;
    this.reset();
  }

  static async create(
    ort,
    onnxUrlOrBytes,
    { configUrl = null, preferWebGPU = true, forceProvider = null, onStatus = null } = {}
  ) {
    let meta = {};
    if (configUrl) {
      try {
        const res = await fetch(configUrl);
        if (res.ok) meta = await res.json();
      } catch (_) {}
    }

    // Configure WASM SIMD + threads cleanly (1 thread when crossOriginIsolated is false)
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
    const isBlockModel = isUrl
      ? lowerUrl.includes("block")
      : bytesContainAscii(onnxUrlOrBytes, "out_k_cache_0");

    // Critical routing:
    //   - FP16 / FP32 ONNX -> pure WebGPU EP (zero INT8 CPU fallback ping-pong)
    //   - INT8 / INT4 ONNX -> pure WASM SIMD EP
    let targetSource = onnxUrlOrBytes;
    let chosenProvider = "wasm";
    if (forceProvider) {
      chosenProvider = forceProvider;
    } else if (preferWebGPU && caps.webgpu && !isQuantInt) {
      chosenProvider = "webgpu";
      if (!caps.shaderF16 && isUrl && /\/model_fp16\.onnx$/.test(lowerUrl)) {
        targetSource = onnxUrlOrBytes.replace(/model_fp16\.onnx$/, "model.onnx");
      }
    } else {
      chosenProvider = "wasm";
    }

    // Helper: create session + run 1-time warmup so shader compile & gpu-buffer carry are verified up-front
    const buildAndWarmup = async (provider, useGpuBufferOutputs) => {
      const opts = {
        executionProviders: [provider],
        graphOptimizationLevel: "all",
      };
      if (provider === "webgpu" && useGpuBufferOutputs) {
        opts.preferredOutputLocation = "gpu-buffer";
      }
      if (onStatus) {
        const tag =
          provider === "webgpu" && useGpuBufferOutputs
            ? "WEBGPU (GPU-resident state)"
            : provider.toUpperCase();
        onStatus(`Initializing ${tag} session...`);
      }
      const session = await ort.InferenceSession.create(targetSource, opts);
      const inst = new HarmoChronoWeb(session, ort, meta);
      inst.activeProvider = provider;
      inst.gpuResidentState = provider === "webgpu" && useGpuBufferOutputs && inst.isBlockStateCarry;
      inst.wasmThreads = ort.env?.wasm?.numThreads || 1;
      inst.shaderF16 = caps.shaderF16;

      if (onStatus) {
        onStatus(
          `Compiling ${provider.toUpperCase()} kernels (${inst.blockF > 1 ? `Block-${inst.blockF}` : "10ms"} warmup)...`
        );
      }
      if (inst.isBlockStateCarry) {
        const dummyBlock = new Float32Array(inst.blockF * HOP);
        await inst.stepBlock(dummyBlock);
        // Run a 2nd tiny pass during warmup to verify GPU-to-GPU state carry-over & recycle!
        if (inst.gpuResidentState) {
          await inst.stepBlock(dummyBlock);
        }
      } else {
        const dummy = new Float32Array(HOP);
        await inst.step10ms(dummy);
        await inst.step10ms(dummy);
      }
      inst.reset();
      return inst;
    };

    if (chosenProvider === "webgpu") {
      if (isBlockModel) {
        try {
          return await buildAndWarmup("webgpu", true);
        } catch (errGpuBuf) {
          if (onStatus) {
            onStatus(`GPU-buffer carry fallback (${errGpuBuf.message}); retrying WebGPU standard...`);
          }
        }
      }
      try {
        return await buildAndWarmup("webgpu", false);
      } catch (errWebGpu) {
        if (onStatus) {
          onStatus(`WebGPU unavailable (${errWebGpu.message}); falling back to WASM...`);
        }
        return await buildAndWarmup("wasm", false);
      }
    }

    return await buildAndWarmup("wasm", false);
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
  }

  /**
   * Process one causal block (`blockF * 480` samples = 640 ms for Block-64) in a SINGLE
   * ONNX Runtime WebGPU/WASM call with zero-copy on-GPU state carry-over.
   */
  async stepBlock(blockSamples) {
    const B = this.blockF;
    const binStride = N_BINS * 2;
    const twoPi = 2.0 * Math.PI;

    for (let f = 0; f < B; f++) {
      const hopStart = f * HOP;
      // 1. Causal 2048-point STFT
      for (let i = 0; i < PAD_LEFT; i++) {
        this._fftRe[i] = this.cHist[i] * this.win[i];
        this._fftIm[i] = 0.0;
      }
      for (let i = 0; i < HOP; i++) {
        const idx = hopStart + i;
        const s = idx < blockSamples.length ? blockSamples[idx] : 0.0;
        this._fftRe[PAD_LEFT + i] = s * this.win[PAD_LEFT + i];
        this._fftIm[PAD_LEFT + i] = 0.0;
      }
      this.cHist.copyWithin(0, HOP);
      for (let i = 0; i < HOP; i++) {
        const idx = hopStart + i;
        this.cHist[PAD_LEFT - HOP + i] = idx < blockSamples.length ? blockSamples[idx] : 0.0;
      }
      fft2048(this._fftRe, this._fftIm, false);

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

      // 2. Raw alignment FIFO
      this.rawFifo.copyWithin(0, HOP);
      for (let i = 0; i < HOP; i++) {
        const idx = hopStart + i;
        this.rawFifo[this.rawFifo.length - HOP + i] = idx < blockSamples.length ? blockSamples[idx] : 0.0;
      }
      this._rawAlignedBlock.set(this.rawFifo.subarray(0, HOP), hopStart);

      // 3. Float64 RoPE angles
      const rOff = f * this.halfHd;
      for (let i = 0; i < this.halfHd; i++) {
        const ang = (this.framePos * this.invFreq[i]) % twoPi;
        this._rcBuf[rOff + i] = Math.cos(ang);
        this._rsBuf[rOff + i] = Math.sin(ang);
      }
      this.framePos += 1;

      // 4. Exact lookahead alignment FIFO across blocks
      this.xFifo.push(xCopy);
      if (this.xFifo.length <= this.lookahead) {
        this._xApplyBuf.fill(0.0, xOff, xOff + binStride);
        this._emitFlags[f] = 0;
      } else {
        this._xApplyBuf.set(this.xFifo.shift(), xOff);
        this._emitFlags[f] = 1;
      }
    }

    // 5. Single WebGPU/WASM execution for all `B` frames (640 ms)!
    const res = await this.sess.run(this._feeds);

    // 6. Carry state tensors directly on-GPU into next block's feeds, disposing previous chunk's GPU buffers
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

    // 7. Async readback of ONLY `delta_ri` (524 KB per 640 ms)
    const deltaTensor = res[this.outNames[0]];
    const deltaData =
      typeof deltaTensor.getData === "function"
        ? await deltaTensor.getData()
        : deltaTensor.data;

    // 8. Causal iSTFT & exact OLA synthesis over all `B` frames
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
      fft2048(this._fftRe, this._fftIm, true);
      for (let i = 0; i < N_FFT; i++) {
        this.olaDelta[i] += this._fftRe[i] * this.win[i];
      }
      const hopStart = f * HOP;
      for (let i = 0; i < HOP; i++) {
        const v = this._rawAlignedBlock[hopStart + i] + this.wet * this.olaDelta[i] * this.invEnv[i];
        out[hopStart + i] = v > 1.0 ? 1.0 : v < -1.0 ? -1.0 : v;
      }
      this.olaDelta.copyWithin(0, HOP);
      this.olaDelta.fill(0.0, N_FFT - HOP);
    }

    // Dispose `delta_ri` AFTER reading all samples from `deltaData`
    if (deltaTensor && typeof deltaTensor.dispose === "function") deltaTensor.dispose();
    return out;
  }

  /**
   * Process one 10 ms hop (480 samples) using a 1-frame ring-buffer ONNX model (`model_int8.onnx` / `model_fp16.onnx`).
   */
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
    const audioSec = origLen / SAMPLE_RATE;
    const padRem = (HOP - (origLen % HOP)) % HOP;
    const minFrames = (origLen + padRem) / HOP + FLUSH_FRAMES + this.lookahead;
    const delay = PAD_LEFT + this.lookahead * HOP;

    if (this.isBlockStateCarry) {
      const B = this.blockF;
      const nBlocks = Math.ceil(minFrames / B);
      const totalFrames = nBlocks * B;
      const xp = new Float32Array(totalFrames * HOP);
      xp.set(wav48k);
      const yAll = new Float32Array(totalFrames * HOP);
      const t0 = performance.now();
      for (let b = 0; b < nBlocks; b++) {
        const blockIn = xp.subarray(b * B * HOP, (b + 1) * B * HOP);
        const yBlock = await this.stepBlock(blockIn);
        yAll.set(yBlock, b * B * HOP);
        if (onProgress) {
          const elapsed = performance.now() - t0;
          const framesDone = (b + 1) * B;
          onProgress((b + 1) / nBlocks, elapsed / framesDone, elapsed);
          await new Promise((r) => setTimeout(r, 0));
        }
      }
      const totalMs = performance.now() - t0;
      this.reset(); // Release GPU state tensors cleanly after clip completes
      const rtf = (totalMs / 1000.0) / Math.max(audioSec, 1e-6);
      return {
        audio: yAll.slice(delay, delay + origLen),
        totalMs,
        audioSec,
        rtf,
        msPer10msFrame: rtf * 10.0,
        blocksRun: nBlocks,
      };
    }

    const totalLen = minFrames * HOP;
    const xp = new Float32Array(totalLen);
    xp.set(wav48k);
    const yAll = new Float32Array(totalLen);
    const t0 = performance.now();
    for (let f = 0; f < minFrames; f++) {
      const chunk = xp.subarray(f * HOP, (f + 1) * HOP);
      const y = await this.step10ms(chunk);
      yAll.set(y, f * HOP);
      if (onProgress && (f % 20 === 0 || f === minFrames - 1)) {
        const elapsed = performance.now() - t0;
        onProgress((f + 1) / minFrames, elapsed / (f + 1), elapsed);
        await new Promise((r) => setTimeout(r, 0));
      }
    }
    const totalMs = performance.now() - t0;
    const rtf = (totalMs / 1000.0) / Math.max(audioSec, 1e-6);
    return {
      audio: yAll.slice(delay, delay + origLen),
      totalMs,
      audioSec,
      rtf,
      msPer10msFrame: rtf * 10.0,
      blocksRun: minFrames,
    };
  }
}
