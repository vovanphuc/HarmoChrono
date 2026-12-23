/**
 * HarmoChrono Studio — Dedicated Inference Web Worker.
 *
 * Hosts local bundled `onnxruntime-web@1.22.0`, `HarmoChronoWeb` (Voice Clean),
 * `StereoSepWeb` (Stereo Mid/Side Music Sep), and `TSEWeb` (Phase P3 Voice Lock)
 * with zero-copy GPU-resident state.
 *
 * Communicates directly with `AudioWorkletProcessor` over a dedicated `MessagePort`
 * so real-time audio blocks NEVER hop through the UI thread or Service Worker.
 * Local files run through the same loaded model, one segment per message (see audio/offline_pass.js).
 */

import * as ort from "../vendor/ort/ort.webgpu.bundle.min.mjs";
import { HarmoChronoWeb, audioMetadata, detectWebGPUCapabilities } from "../audio/harmochrono_web.js";
import { StereoSepWeb } from "../audio/stereo_sep_web.js";
import {
  CamppEncoderWeb,
  TSEWeb,
  TSE_EMB_DIM,
  l2NormalizeEmbedding,
  normalizeModeSign,
  getTsadDisplayLabel,
} from "../audio/tse_web.js";
import { OfflinePass } from "../audio/offline_pass.js";
import { StatefulResampler } from "../audio/resampler.js";
import { getCachedModel } from "../models/model_manager.js";
import { isCurrentWeight } from "../models/model_registry.js";
import { userError } from "../models/user_error.js";

ort.env.wasm.wasmPaths = new URL("../vendor/ort/", import.meta.url).href;

let workletPort = null;
let activeStream = null;
let activeSpec = null; // { id, kind, sampleRate, nFft, hop, blockFrames, lookaheadFrames, algorithmicDelayMs, provider, precision }
let ctxRate = 48000;

// Volatile RAM-only TSE voiceprint state (never persisted)
let tseEmbedding = new Float32Array(TSE_EMB_DIM);
let tseEnrolled = false;
let tseModeSign = 1.0;
let camppSession = null;

// Stateful resamplers (when ctxRate != modelRate)
let inResampL = null;
let inResampR = null;
let outResampAL = null;
let outResampAR = null;
let outResampBL = null;
let outResampBR = null;

// Model-rate staging FIFOs so arbitrary ctxRate (44.1k / 48k / 96k) always feeds exact B*hop chunks
let stageL = new Float32Array(0);
let stageR = new Float32Array(0);
let stageFill = 0;

// Async processing queue (bounded to max 2 pending blocks -> prevents unbounded memory/latency growth!)
const pendingQueue = [];
let processing = false;
// A control message may arrive while stepBlock awaits ONNX. Stop accepting
// blocks immediately, then defer mutation/disposal until the live call settles.
let liveJob = Promise.resolve();
let controlTail = Promise.resolve();
let controlsPending = 0;
const voiceControls = new Set(["encode_tse_clip", "set_tse_voiceprint", "set_tse_mode", "clear_tse_voiceprint"]);
const fileControls = new Set(["file_begin", "file_push", "file_cancel"]);
const exclusiveControls = new Set(["reset", "unload", "load_model", "micro_bench", ...fileControls]);

// The local file being processed. It shares the recurrent state of the loaded model with live audio,
// so live blocks are ignored while it is set, and any other control message ends it.
let filePass = null;

// Rolling telemetry (last 30 blocks)
const recentMs = [];
let overloadStreak = 0;
let blocksProcessed = 0;
let droppedBlocks = 0;
let totalServiceMs = 0;
let monoScratch = new Float32Array(0);
// Bounded histogram of live service times per hop, in 0.05 ms buckets.
// No offline renders or warm-up frames contribute to these statistics.
const serviceBins = new Uint32Array(2001);
function livePercentile(q) {
  let rank = Math.ceil(blocksProcessed * q);
  for (let i = 0; i < serviceBins.length; i++) {
    rank -= serviceBins[i];
    if (rank <= 0) return i / 20;
  }
  return 0;
}
function clearLiveStats() {
  recentMs.length = 0;
  overloadStreak = blocksProcessed = droppedBlocks = totalServiceMs = 0;
  serviceBins.fill(0);
}
let lastStatsAt = 0;

function percentile(arr, p) {
  if (!arr.length) return 0;
  const s = arr.slice().sort((a, b) => a - b);
  return s[Math.min(s.length - 1, Math.floor((p / 100) * s.length))];
}

function setupResamplers(inputRate, modelRate, blockSamplesModel) {
  ctxRate = inputRate;
  inResampL = new StatefulResampler(inputRate, modelRate);
  inResampR = new StatefulResampler(inputRate, modelRate);
  outResampAL = new StatefulResampler(modelRate, inputRate);
  outResampAR = new StatefulResampler(modelRate, inputRate);
  outResampBL = new StatefulResampler(modelRate, inputRate);
  outResampBR = new StatefulResampler(modelRate, inputRate);
  stageL = new Float32Array(blockSamplesModel * 4);
  stageR = new Float32Array(blockSamplesModel * 4);
  stageFill = 0;
}

// Extension workers can expose shared WASM memory even without COOP.
function availableWasmThreads() {
  try {
    if (typeof SharedArrayBuffer === "undefined" ||
        !(new WebAssembly.Memory({initial:1, maximum:1, shared:true}).buffer instanceof SharedArrayBuffer)) return 1;
    const cores = navigator.hardwareConcurrency || 1;
    return Math.max(1, Math.min(12, Math.floor(cores / 2)));
  } catch {
    return 1;
  }
}

function computeRecommendations(info) {
  if (!info.webgpu) {
    return {
      tier: "cpu_only",
      precision: "fp32",
      voiceCleanModelId: "se_base_16k_b8",
      musicSepModelId: "sep_base_48k_b8",
      voiceLockModelId: "tse_base_16k_b8",
      summary: "CPU playback depends on your device. Start with Base 16 kHz and check Performance for underruns.",
    };
  }
  if (info.shaderF16) {
    return {
      tier: "webgpu_fp16",
      precision: "fp16",
      voiceCleanModelId: "se_base_16k_b8",
      musicSepModelId: "sep_base_48k_b8",
      voiceLockModelId: "tse_base_16k_b8",
      summary: "WebGPU + shader-f16 detected — optimal FP16 GPU-resident state (23–28 MB models, lowest latency).",
    };
  }
  return {
    tier: "webgpu_fp32",
    precision: "fp32",
    voiceCleanModelId: "se_base_16k_b8",
    musicSepModelId: "sep_base_48k_b8",
    voiceLockModelId: "tse_base_16k_b8",
    summary: "WebGPU FP32 detected. Use the benchmark to check your device.",
  };
}

async function probeDevice() {
  const caps = await detectWebGPUCapabilities();
  let adapterInfo = null;
  if (caps.webgpu) {
    try {
      const ad = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
      if (ad?.info) {
        adapterInfo = {
          vendor: ad.info.vendor || "",
          architecture: ad.info.architecture || "",
          device: ad.info.device || "",
          description: ad.info.description || "",
        };
      }
    } catch (_) {}
  }
  const base = {
    webgpu: caps.webgpu,
    shaderF16: caps.shaderF16,
    adapterInfo,
    hardwareConcurrency: navigator.hardwareConcurrency || 1,
    crossOriginIsolated: self.crossOriginIsolated === true,
    sharedArrayBuffer: typeof SharedArrayBuffer !== "undefined",
  };
  return { ...base, recommended: computeRecommendations(base) };
}

async function loadModel({ modelId, spec, bytes = null, precisionOverride = null, inputRate = 48000 }) {
  pendingQueue.length = 0;
  if (activeStream) {
    try {
      await activeStream.close();
    } catch (_) {}
    activeStream = null;
    activeSpec = null;
  }

  let modelBytes = bytes;
  let precision = precisionOverride || "fp32";
  if (!modelBytes) {
    const cached = await getCachedModel(modelId);
    if (!isCurrentWeight(cached) || !cached.bytes) {
      throw userError("errorNotDownloaded");
    }
    modelBytes = new Uint8Array(cached.bytes);
    precision = cached.precision || "fp32";
  } else if (!(modelBytes instanceof Uint8Array)) {
    modelBytes = new Uint8Array(modelBytes);
  }

  const caps = await detectWebGPUCapabilities();
  const useWebGPU = caps.webgpu && spec.provider !== "wasm";
  if (useWebGPU && precision === "fp16" && !caps.shaderF16) {
    throw userError("errorNoFp16");
  }

  const provider = useWebGPU ? "webgpu" : "wasm";
  const wasmThreads = availableWasmThreads();
  if (ort.env?.wasm) {
    ort.env.wasm.simd = true;
    ort.env.wasm.numThreads = wasmThreads;
  }

  const t0 = performance.now();
  let stream;
  if (spec.kind === "se") {
    const graphMeta = audioMetadata(modelBytes);
    const fallback = {
      sample_rate: spec.sampleRate,
      n_fft: spec.nFft,
      hop_length: spec.hop,
      n_bands: spec.nBands,
      lookahead_frames: spec.lookaheadFrames,
      block_frames: spec.blockFrames,
    };
    const merged = graphMeta && graphMeta.sample_rate ? graphMeta : fallback;
    const opts = {
      executionProviders: [provider],
      graphOptimizationLevel: "all",
    };
    if (provider === "webgpu") opts.preferredOutputLocation = "gpu-buffer";
    const sess = await ort.InferenceSession.create(modelBytes, opts);
    stream = new HarmoChronoWeb(sess, ort, merged, merged);
    stream.activeProvider = provider;
    stream.gpuResidentState = provider === "webgpu" && stream.isBlockStateCarry;
    const z = new Float32Array(stream.blockF * stream.hop);
    if (stream.isBlockStateCarry) {
      await stream.stepBlock(z);
      await stream.stepBlock(z);
    } else {
      await stream.step10ms(z);
      await stream.step10ms(z);
    }
    stream.reset();
  } else if (spec.kind === "tse") {
    stream = await TSEWeb.create(ort, modelBytes, {
      lookaheadFrames: spec.lookaheadFrames,
      provider,
      wasmThreads,
      gpuBufferOutputs: provider === "webgpu",
    });
    if (tseEnrolled) {
      await stream.setVoiceprint(tseEmbedding, tseModeSign);
    } else {
      await stream.setModeSign(tseModeSign);
    }
  } else {
    stream = await StereoSepWeb.create(ort, modelBytes, {
      lookaheadFrames: spec.lookaheadFrames,
      provider,
      wasmThreads,
      gpuBufferOutputs: provider === "webgpu",
    });
  }
  const loadMs = +(performance.now() - t0).toFixed(0);

  const actualBlockF = stream.blockF || spec.blockFrames || 1;
  const actualRate = stream.sr || stream.sampleRate || spec.sampleRate;
  const actualHop = stream.hop || actualRate / 100;
  const actualNFft = stream.nFFT || spec.nFft;
  const actualLa = stream.lookahead ?? spec.lookaheadFrames;
  const algoDelayMs = +(((actualNFft - actualHop + (actualLa + actualBlockF - 1) * actualHop) * 1000) / actualRate).toFixed(2);

  activeStream = stream;
  activeSpec = {
    id: modelId,
    kind: spec.kind,
    sampleRate: actualRate,
    nFft: actualNFft,
    hop: actualHop,
    blockFrames: actualBlockF,
    blockSamplesModel: actualBlockF * actualHop,
    blockBudgetMs: actualBlockF * 10.0,
    lookaheadFrames: actualLa,
    algorithmicDelayMs: algoDelayMs,
    provider,
    precision,
    gpuResidentState: !!stream.gpuResidentState,
    wasmThreads,
    loadMs,
  };
  setupResamplers(inputRate, actualRate, activeSpec.blockSamplesModel);
  monoScratch = new Float32Array(activeSpec.blockSamplesModel);
  clearLiveStats();
  return activeSpec;
}

async function runMicroBenchmark(nBlocks = 14) {
  if (!activeStream || !activeSpec) throw userError("benchFirst");
  const B = activeSpec.blockFrames;
  const H = activeSpec.hop;
  const budgetMs = activeSpec.blockBudgetMs;
  const isBlk = activeStream.isBlockStateCarry;

  const mono = new Float32Array(B * H);
  const left = new Float32Array(B * H);
  const right = new Float32Array(B * H);
  for (let i = 0; i < mono.length; i++) {
    mono[i] = 0.1 * Math.sin(2 * Math.PI * 440 * (i / activeSpec.sampleRate));
    left[i] = mono[i];
    right[i] = 0.1 * Math.cos(2 * Math.PI * 660 * (i / activeSpec.sampleRate));
  }

  const runOne = async () => {
    if (activeSpec.kind === "se" || activeSpec.kind === "tse") {
      if (isBlk) await activeStream.stepBlock(mono);
      else await activeStream.step10ms(mono);
    } else {
      if (isBlk) await activeStream.stepBlock(left, right);
      else await activeStream.step10ms(left, right);
    }
  };

  for (let w = 0; w < 3; w++) await runOne();

  const times = [];
  const tWall0 = performance.now();
  for (let i = 0; i < nBlocks; i++) {
    const t0 = performance.now();
    await runOne();
    times.push(performance.now() - t0);
  }
  const wallMs = performance.now() - tWall0;
  activeStream.reset();

  const blkP50 = +percentile(times, 50).toFixed(2);
  const blkP95 = +percentile(times, 95).toFixed(2);
  const rtf = +(wallMs / (nBlocks * budgetMs)).toFixed(3);
  const tier =
    rtf <= 0.65 ? "STABLE" : rtf <= 0.80 ? "QUALIFIED" : rtf <= 0.95 ? "HEAVY" : "NOT_REALTIME";
  return {
    modelId: activeSpec.id,
    provider: activeSpec.provider,
    precision: activeSpec.precision,
    blockFrames: B,
    algorithmicDelayMs: activeSpec.algorithmicDelayMs,
    blockP50Ms: blkP50,
    blockP95Ms: blkP95,
    hopP50Ms: +(blkP50 / B).toFixed(2),
    rtf,
    tier,
  };
}

async function processQueue() {
  if (processing || controlsPending) return;
  processing = true;
  try {
    while (pendingQueue.length > 0 && activeStream && activeSpec && !controlsPending) {
      const item = pendingQueue.shift();
      if (item.sampleRate && item.sampleRate !== ctxRate) {
        setupResamplers(item.sampleRate, activeSpec.sampleRate, activeSpec.blockSamplesModel);
      }

      let inputStart = performance.now();
      const rL = inResampL.process(item.left);
      const rR = inResampR.process(item.right);
      const nNew = Math.min(rL.length, rR.length);
      if (stageFill + nNew > stageL.length) {
        const nextL = new Float32Array((stageFill + nNew) * 2);
        const nextR = new Float32Array((stageFill + nNew) * 2);
        nextL.set(stageL.subarray(0, stageFill));
        nextR.set(stageR.subarray(0, stageFill));
        stageL = nextL;
        stageR = nextR;
      }
      stageL.set(rL.subarray(0, nNew), stageFill);
      stageR.set(rR.subarray(0, nNew), stageFill);
      stageFill += nNew;

      const need = activeSpec.blockSamplesModel;
      while (stageFill >= need && activeStream && activeSpec && !controlsPending) {
        const blkL = stageL.subarray(0, need);
        const blkR = stageR.subarray(0, need);

        const t0 = inputStart;
        let outAL, outAR, outBL, outBR;
        let tsadProb = null;
        let tsadActive = null;

        if (activeSpec.kind === "se" || activeSpec.kind === "tse") {
          const mono = monoScratch;
          for (let i = 0; i < need; i++) mono[i] = 0.5 * (blkL[i] + blkR[i]);
          let proc;
          if (activeSpec.kind === "tse") {
            const r = activeStream.isBlockStateCarry
              ? await activeStream.stepBlock(mono)
              : await activeStream.step10ms(mono);
            proc = r.audio;
            tsadProb = r.tsadProb;
            tsadActive = r.tsadActive;
          } else {
            proc = activeStream.isBlockStateCarry
              ? await activeStream.stepBlock(mono)
              : await activeStream.step10ms(mono);
          }
          const orig = activeStream.isBlockStateCarry
            ? activeStream._rawAlignedBlock
            : activeStream._rawAligned;
          const upProc = new Float32Array(outResampAL.process(proc));
          const upOrig = new Float32Array(outResampBL.process(orig));
          outAL = upProc;
          outAR = upProc;
          outBL = upOrig;
          outBR = upOrig;
        } else {
          const res = activeStream.isBlockStateCarry
            ? await activeStream.stepBlock(blkL, blkR)
            : await activeStream.step10ms(blkL, blkR);
          outAL = new Float32Array(outResampAL.process(res.vocL));
          outAR = new Float32Array(outResampAR.process(res.vocR));
          outBL = new Float32Array(outResampBL.process(res.accL));
          outBR = new Float32Array(outResampBR.process(res.accR));
        }
        // A reset invalidates this result and the queued audio. Never commit a
        // stale block to the new worklet or subtract need from a cleared FIFO.
        if (controlsPending) return;
        const dtMs = performance.now() - t0;
        inputStart = performance.now();

        // Shift consumed input samples
        const rem = stageFill - need;
        if (rem > 0) {
          stageL.copyWithin(0, need, stageFill);
          stageR.copyWithin(0, need, stageFill);
        }
        stageFill = rem;

        if (workletPort) {
          workletPort.postMessage(
            { type: "block_out", inputFrame: item.inputFrame, aL: outAL, aR: outAR, bL: outBL, bR: outBR },
            outAL === outAR ? [outAL.buffer, outBL.buffer] : [outAL.buffer, outAR.buffer, outBL.buffer, outBR.buffer]
          );
        }

        recentMs.push(dtMs);
        if (recentMs.length > 30) recentMs.shift();
        blocksProcessed += 1;
        totalServiceMs += dtMs;
        serviceBins[Math.min(serviceBins.length - 1, Math.ceil(dtMs * 20 / activeSpec.blockFrames))]++;

        const rtfInstant = dtMs / activeSpec.blockBudgetMs;
        if (rtfInstant > 1.02) overloadStreak += 1;
        else overloadStreak = Math.max(0, overloadStreak - 1);

        const now = performance.now();
        if (now - lastStatsAt >= 200) {
          lastStatsAt = now;
          const blkP50 = percentile(recentMs, 50);
          const blkP95 = percentile(recentMs, 95);
          const meanBlk = recentMs.reduce((a, b) => a + b, 0) / Math.max(1, recentMs.length);
          const rtf = meanBlk / activeSpec.blockBudgetMs;
          self.postMessage({
            type: "worker_telemetry",
            modelId: activeSpec.id,
            provider: activeSpec.provider,
            precision: activeSpec.precision,
            gpuResidentState: activeSpec.gpuResidentState,
            algorithmicDelayMs: activeSpec.algorithmicDelayMs,
            blockFrames: activeSpec.blockFrames,
            blockP50Ms: +blkP50.toFixed(1),
            hopP50Ms: +(blkP50 / activeSpec.blockFrames).toFixed(2),
            hopP95Ms: +(blkP95 / activeSpec.blockFrames).toFixed(2),
            rtf: +rtf.toFixed(3),
            overloadWarning: rtf > 0.92,
            blocksProcessed, droppedBlocks,
            sessionRtf: +(totalServiceMs / (blocksProcessed * activeSpec.blockBudgetMs)).toFixed(4),
            sessionP95: livePercentile(0.95), sessionP99: livePercentile(0.99),
            tsadProb: tsadProb !== null ? +tsadProb.toFixed(3) : null,
            tsadActive,
            tsadLabel: activeSpec.kind === "tse" ? getTsadDisplayLabel(tseModeSign) : null,
          });
          if (overloadStreak >= 6 && rtf > 1.05) {
            self.postMessage({ type: "worker_overload", rtf: +rtf.toFixed(3) });
            overloadStreak = 0;
          }
        }
      }
    }
  } catch (err) {
    self.postMessage({ type: "worker_error", error: String(err?.message || err) });
  } finally {
    processing = false;
  }
}

self.onmessage = (ev) => {
  const msg = ev.data || {};
  const voiceControl = voiceControls.has(msg.type) && (activeSpec?.kind === "tse" || controlsPending > 0);
  if (!exclusiveControls.has(msg.type) && !voiceControl) return handleCommand(msg);

  controlsPending++;
  pendingQueue.length = 0;
  const run = async () => {
    try {
      await liveJob;
      stageFill = 0;
      if (!fileControls.has(msg.type)) filePass = null;
      await handleCommand(msg);
    } finally {
      controlsPending--;
    }
  };
  controlTail = controlTail.then(run, run);
  return controlTail;
};

async function handleCommand(msg) {
  const { reqId } = msg;
  try {
    switch (msg.type) {
      case "attach_worklet_port":
        if (workletPort) workletPort.onmessage = null;
        workletPort = msg.port;
        workletPort.onmessage = (e) => {
          const d = e.data;
          if (!d || d.type !== "block_in" || controlsPending || filePass) return;
          if (pendingQueue.length >= 2) { pendingQueue.shift(); droppedBlocks++; }
          pendingQueue.push(d);
          if (!processing) liveJob = processQueue();
        };
        if (reqId) self.postMessage({ type: "reply", reqId, ok: true });
        break;

      case "probe_device": {
        const info = await probeDevice();
        self.postMessage({ type: "reply", reqId, ok: true, data: info });
        break;
      }

      case "load_model": {
        const info = await loadModel(msg);
        self.postMessage({ type: "reply", reqId, ok: true, data: info });
        break;
      }

      case "micro_bench": {
        const res = await runMicroBenchmark(msg.nBlocks || 14);
        self.postMessage({ type: "reply", reqId, ok: true, data: res });
        break;
      }

      case "file_begin": {
        if (!activeStream || !activeSpec) throw userError("errorLoadFirst");
        filePass = new OfflinePass(activeStream, activeSpec, msg.sampleRate);
        const { kind, id: modelId, provider, precision, sampleRate } = activeSpec;
        self.postMessage({ type: "reply", reqId, ok: true, data: { kind, modelId, provider, precision, sampleRate } });
        break;
      }

      case "file_push": {
        if (!filePass) throw userError("errorInterrupted");
        const pass = filePass;
        let out;
        try {
          out = await pass.push(msg.left, msg.right || msg.left, msg.last);
        } catch (err) {
          filePass = null;
          activeStream.reset();
          throw err;
        }
        if (msg.last) {
          filePass = null;
          activeStream.reset();
        }
        self.postMessage(
          { type: "reply", reqId, ok: true, data: { ...out, stepMs: pass.stepMs, maxComplementErr: pass.maxComplementErr } },
          [...new Set([out.aL.buffer, out.aR.buffer, out.bL.buffer, out.bR.buffer])]
        );
        break;
      }

      case "file_cancel":
        filePass = null;
        if (activeStream) activeStream.reset();
        self.postMessage({ type: "reply", reqId, ok: true });
        break;

      case "encode_tse_clip": {
        const camRec = await getCachedModel("campp_192");
        if (!camRec || !camRec.bytes) {
          throw userError("errorNoEncoder");
        }
        if (!camppSession) {
          camppSession = await CamppEncoderWeb.create(ort, camRec.bytes, { provider: "wasm" });
        }
        const inL = msg.left instanceof Float32Array ? msg.left : new Float32Array(msg.left || []);
        const inR = msg.right instanceof Float32Array ? msg.right : inL;
        const nIn = inL.length;
        const mono = new Float32Array(nIn);
        for (let i = 0; i < nIn; i++) mono[i] = 0.5 * (inL[i] + (inR[i] ?? inL[i]));
        const srIn = Number(msg.sampleRate) || 16000;
        let mono16 = mono;
        if (srIn !== 16000) {
          const rs = new StatefulResampler(srIn, 16000);
          mono16 = rs.process(mono);
        }
        const { embedding, likeness } = await camppSession.encodeVoiceSample16k(mono16);
        mono.fill(0);
        if (mono16 !== mono) mono16.fill(0);
        tseEmbedding.set(embedding);
        embedding.fill(0);
        tseEnrolled = true;
        if (typeof msg.modeSign === "number") tseModeSign = normalizeModeSign(msg.modeSign);
        if (activeStream && activeSpec?.kind === "tse") {
          await activeStream.setVoiceprint(tseEmbedding, tseModeSign);
        }
        if (reqId) {
          self.postMessage({
            type: "reply",
            reqId,
            ok: true,
            data: { enrolled: true, usedCampp: true, likeness, modeSign: tseModeSign, tsadLabel: getTsadDisplayLabel(tseModeSign) },
          });
        }
        break;
      }

      case "set_tse_voiceprint": {
        const norm = l2NormalizeEmbedding(msg.embedding);
        tseEmbedding.set(norm);
        tseEnrolled = true;
        if (typeof msg.modeSign === "number") tseModeSign = normalizeModeSign(msg.modeSign);
        if (activeStream && activeSpec?.kind === "tse") {
          await activeStream.setVoiceprint(tseEmbedding, tseModeSign);
        }
        if (reqId) {
          self.postMessage({
            type: "reply",
            reqId,
            ok: true,
            data: { enrolled: true, modeSign: tseModeSign, tsadLabel: getTsadDisplayLabel(tseModeSign) },
          });
        }
        break;
      }

      case "set_tse_mode": {
        tseModeSign = normalizeModeSign(msg.modeSign);
        if (activeStream && activeSpec?.kind === "tse") {
          await activeStream.setModeSign(tseModeSign);
        }
        if (reqId) {
          self.postMessage({
            type: "reply",
            reqId,
            ok: true,
            data: { modeSign: tseModeSign, tsadLabel: getTsadDisplayLabel(tseModeSign) },
          });
        }
        break;
      }

      case "clear_tse_voiceprint": {
        tseEmbedding.fill(0);
        tseEnrolled = false;
        if (activeStream && activeSpec?.kind === "tse") {
          activeStream.clearVoiceprint();
        }
        if (reqId) self.postMessage({ type: "reply", reqId, ok: true, data: { enrolled: false } });
        break;
      }

      case "reset":
        clearLiveStats();
        if (activeStream) activeStream.reset();
        if (inResampL) {
          inResampL.reset();
          inResampR.reset();
          outResampAL.reset();
          outResampAR.reset();
          outResampBL.reset();
          outResampBR.reset();
        }
        if (reqId) self.postMessage({ type: "reply", reqId, ok: true });
        break;

      case "unload":
        pendingQueue.length = 0;
        tseEmbedding.fill(0);
        tseEnrolled = false;
        if (activeStream) {
          await activeStream.close();
          activeStream = null;
          activeSpec = null;
        }
        if (reqId) self.postMessage({ type: "reply", reqId, ok: true });
        break;
    }
  } catch (err) {
    if (reqId) {
      self.postMessage({ type: "reply", reqId, ok: false, error: String(err?.message || err) });
    } else {
      self.postMessage({ type: "worker_error", error: String(err?.message || err) });
    }
  }
}
