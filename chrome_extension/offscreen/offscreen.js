/**
 * HarmoChrono Studio — MV3 Offscreen Document Audio Engine.
 *
 * Owns:
 *   - tabCapture MediaStream (`chromeMediaSource: "tab"`)
 *   - Web Audio API graph: MediaStreamSource -> AudioWorkletNode -> Destination
 *   - Silent 0.0-gain keepalive oscillator while capturing to protect against MV3
 *     Offscreen `AUDIO_PLAYBACK` 30-second silence teardown during paused videos
 *   - Dedicated Inference Worker (`workers/inference_worker.js`) bridged directly to AudioWorklet via MessageChannel
 *   - Volatile RAM-only 5-second A/B Replay playback + Voice Lock enrollment (up to 10 s) with QA & Audition
 *   - Local file jobs, received in segments (strictly for user-selected local files)
 *   - Automatic Fail-Safe Passthrough + sleep/resume AudioContext recovery
 */

import { getModelEntry } from "../models/model_registry.js";
import { userError } from "../models/user_error.js";
import { evaluateEnrollmentClip } from "../audio/enrollment_qa.js";
import { VOICE_SAMPLE_SECONDS } from "../audio/ring_buffer.js";
import { SAME_VOICE, TSE_EMB_DIM, getTsadDisplayLabel, normalizeModeSign } from "../audio/tse_web.js";
import { packPcm16Base64, unpackPcm16Base64 } from "../audio/wav_encoder.js";

let worker = null;
let reqCounter = 1;
const pendingReqs = new Map();
const pendingEnrollSnaps = new Map();

let audioCtx = null;
let mediaStream = null;
let sourceNode = null;
let workletNode = null;
let replaySource = null;

// MV3 AUDIO_PLAYBACK 30s silence teardown guard (strictly 0.0 gain, active ONLY while capturing)
let keepaliveOsc = null;
let keepaliveGain = null;
let keepaliveTimer = null;

// One local file at a time, sent by the side panel in segments. Live audio is bypassed until it ends.
// If the side panel closes mid-file no more segments arrive, so the job ends after FILE_IDLE_MS.
const FILE_IDLE_MS = 20000;
let fileJob = null; // { timer, ctx }

// Volatile RAM-only Voice Lock enrollment clip (never persisted to disk/storage; zeroed on clear/stop)
let volatileEnrollClip = null; // { left: Float32Array, right: Float32Array, sampleRate: number, source: string }

// The live model could not keep up in Karaoke, and Karaoke Lite was not used yet.
let karaokeOverloaded = false;

const engineState = {
  capturing: false,
  tabId: null,
  tabTitle: "",
  tabUrl: "",
  enabled: false,
  mode: "voice_clean",
  modelId: "se_base_16k_b8",
  modelLoaded: null,
  loadingModel: false,
  wet: 1.0,
  vocalGain: 0.0,
  musicGain: 1.0,
  sepPreset: "karaoke",
  karaokeLiteAvailable: false,
  karaokeFallback: false,
  compareOriginal: false,
  replaying: null, // null | "proc" | "orig" | "enroll"
  failSafe: false,
  lastError: null,
  lastResetAt: 0,
  deviceInfo: null,
  tse: {
    modeSign: 1.0,
    tsadLabel: "Target Speaker Active",
    clipReady: false,
    clipSource: "",
    clipSeconds: 0,
    qa: null,
    enrolled: false,
    tsadProb: 0,
    tsadActive: false,
    modelLoaded: false,
  },
  telemetry: {
    algorithmicDelayMs: 0,
    hopP50Ms: 0,
    hopP95Ms: 0,
    blockP50Ms: 0,
    bufferMs: 0,
    rtf: 0,
    underruns: 0,
    rmsIn: 0,
    rmsOut: 0,
    peakIn: 0,
    peakOut: 0,
    limDb: 0,
    provider: "-",
    precision: "-",
    gpuResidentState: false,
    overloadWarning: false,
  },
};

function broadcastState() {
  chrome.runtime.sendMessage({ type: "engine_state", state: engineState }).catch(() => {});
}

function wipeVolatileEnrollClip() {
  if (volatileEnrollClip) {
    if (volatileEnrollClip.left?.fill) volatileEnrollClip.left.fill(0);
    if (volatileEnrollClip.right?.fill) volatileEnrollClip.right.fill(0);
    volatileEnrollClip = null;
  }
  engineState.tse.clipReady = false;
  engineState.tse.clipSource = "";
  engineState.tse.clipSeconds = 0;
  engineState.tse.qa = null;
  engineState.tse.enrolled = false;
  engineState.tse.tsadProb = 0;
  engineState.tse.tsadActive = false;
}

function startKeepalive(ctx) {
  stopKeepalive();
  try {
    keepaliveOsc = ctx.createOscillator();
    keepaliveOsc.type = "sine";
    keepaliveOsc.frequency.value = 20; // sub-audible
    keepaliveGain = ctx.createGain();
    keepaliveGain.gain.value = 0.0; // strictly silent 0.0 gain
    keepaliveOsc.connect(keepaliveGain);
    keepaliveGain.connect(ctx.destination);
    keepaliveOsc.start();
  } catch (_) {}

  keepaliveTimer = setInterval(() => {
    if (!engineState.capturing || !audioCtx) return;
    if (audioCtx.state === "suspended") {
      audioCtx.resume().catch(() => {});
    }
    if (mediaStream) {
      const tracks = mediaStream.getAudioTracks();
      if (tracks.length === 0 || tracks.every((t) => t.readyState === "ended")) {
        stopCapture().then(() => broadcastState());
      }
    }
  }, 10000);
}

function stopKeepalive() {
  if (keepaliveTimer) {
    clearInterval(keepaliveTimer);
    keepaliveTimer = null;
  }
  if (keepaliveOsc) {
    try {
      keepaliveOsc.stop();
      keepaliveOsc.disconnect();
    } catch (_) {}
    keepaliveOsc = null;
  }
  if (keepaliveGain) {
    try {
      keepaliveGain.disconnect();
    } catch (_) {}
    keepaliveGain = null;
  }
}

function liveKaraoke() {
  return engineState.capturing && engineState.enabled &&
    engineState.modelLoaded?.kind === "sep" && engineState.mode === "music_sep" &&
    engineState.sepPreset === "karaoke" && engineState.vocalGain === 0 && engineState.musicGain === 1;
}

function bypassLive(error, offerLite = false) {
  karaokeOverloaded = offerLite;
  engineState.karaokeLiteAvailable = offerLite;
  engineState.karaokeFallback = false;
  engineState.compareOriginal = false;
  engineState.failSafe = true;
  engineState.lastError = error.message;
  workletNode?.port.postMessage({ type: "fail_safe" });
  broadcastState();
}

function endBypass() {
  if (engineState.failSafe) {
    // The worklet has a flag of its own. Its meters only count while both agree.
    workletNode?.port.postMessage({ type: "configure" });
    clearLiveTelemetry();
  }
  karaokeOverloaded = false;
  engineState.karaokeLiteAvailable = false;
  engineState.failSafe = false;
  engineState.lastError = null;
}

function clearLiveTelemetry() {
  Object.assign(engineState.telemetry, {
    bufferMs: 0, rtf: 0, hopP50Ms: 0, hopP95Ms: 0, blockP50Ms: 0, sessionP95: 0, sessionP99: 0,
    sessionRtf: 0, blocksProcessed: 0, droppedBlocks: 0, pathMs: null, underruns: 0, overloadWarning: false,
  });
}

function ensureWorker() {
  if (worker) return worker;
  worker = new Worker(chrome.runtime.getURL("workers/inference_worker.js"), { type: "module" });
  worker.onmessage = (ev) => {
    const msg = ev.data || {};
    if (msg.type === "reply" && pendingReqs.has(msg.reqId)) {
      const { resolve, reject } = pendingReqs.get(msg.reqId);
      pendingReqs.delete(msg.reqId);
      if (msg.ok) resolve(msg.data);
      else reject(new Error(msg.error || "Worker error"));
      return;
    }
    if (msg.type === "worker_telemetry") {
      if (engineState.karaokeFallback || engineState.failSafe) return;
      Object.assign(engineState.telemetry, {
        algorithmicDelayMs: msg.algorithmicDelayMs,
        hopP50Ms: msg.hopP50Ms,
        hopP95Ms: msg.hopP95Ms,
        blocksProcessed: msg.blocksProcessed,
        droppedBlocks: msg.droppedBlocks,
        sessionRtf: msg.sessionRtf, sessionP95: msg.sessionP95, sessionP99: msg.sessionP99,
        blockP50Ms: msg.blockP50Ms,
        rtf: msg.rtf,
        provider: msg.provider,
        precision: msg.precision,
        gpuResidentState: msg.gpuResidentState,
        overloadWarning: msg.overloadWarning,
      });
      if (typeof msg.tsadProb === "number") {
        engineState.tse.tsadProb = msg.tsadProb;
        engineState.tse.tsadActive = !!msg.tsadActive;
        if (msg.tsadLabel) engineState.tse.tsadLabel = msg.tsadLabel;
      }
      broadcastState();
      return;
    }
    if (msg.type === "worker_overload") {
      if (!engineState.capturing || !engineState.enabled || engineState.failSafe ||
          engineState.karaokeFallback || fileJob) return;
      const offerLite = liveKaraoke();
      bypassLive(userError("errorOverloaded", msg.rtf), offerLite);
      // Invalidate pending blocks before either a retry or an explicit switch to Lite.
      if (offerLite) workerRpc({ type: "reset" }).catch(() => {});
      return;
    }
    if (msg.type === "worker_error") {
      bypassLive(userError("errorInference", msg.error));
    }
  };
  worker.onerror = (err) => {
    bypassLive(userError("errorWorker", err.message || "unknown"));
    worker = null;
  };
  return worker;
}

function workerRpc(payload, transfer = []) {
  const w = ensureWorker();
  const reqId = reqCounter++;
  return new Promise((resolve, reject) => {
    pendingReqs.set(reqId, { resolve, reject });
    w.postMessage({ ...payload, reqId }, transfer);
  });
}

async function attachBridgeChannel() {
  if (!workletNode) return;
  const ch = new MessageChannel();
  await workerRpc({ type: "attach_worklet_port", port: ch.port1 }, [ch.port1]);
  workletNode.port.postMessage({ type: "attach_worker_port", port: ch.port2 }, [ch.port2]);
}

async function startCapture({ streamId, tabId, tabTitle = "", tabUrl = "" }) {
  // A reference chosen before the first capture belongs to the new session.
  // Only tear down a previous session when there actually is one.
  if (mediaStream || audioCtx || engineState.capturing) await stopCapture();
  else if (engineState.replaying) stopReplayPlayback();
  engineState.lastError = null;
  engineState.failSafe = false;

  mediaStream = await navigator.mediaDevices.getUserMedia({
    audio: {
      mandatory: {
        chromeMediaSource: "tab",
        chromeMediaSourceId: streamId,
      },
    },
    video: false,
  });

  // Prefer 48 kHz native AudioContext; StatefulResampler handles 44.1kHz automatically if OS forces it.
  audioCtx = new AudioContext({ sampleRate: 48000, latencyHint: "interactive" });
  if (audioCtx.state === "suspended") await audioCtx.resume();
  audioCtx.onstatechange = () => {
    if (audioCtx && audioCtx.state === "suspended" && engineState.capturing) {
      audioCtx.resume().catch(() => {});
    }
  };

  await audioCtx.audioWorklet.addModule(chrome.runtime.getURL("audio/worklet_processor.js"));

  const blockMs = engineState.modelLoaded ? engineState.modelLoaded.blockFrames * 10 : 80;
  const blockSamples = Math.round((blockMs * audioCtx.sampleRate) / 1000);
  const prebufferSamples = Math.round((20 * audioCtx.sampleRate) / 1000);

  sourceNode = audioCtx.createMediaStreamSource(mediaStream);
  workletNode = new AudioWorkletNode(audioCtx, "harmochrono-studio-processor", {
    numberOfInputs: 1,
    numberOfOutputs: 1,
    outputChannelCount: [2],
    processorOptions: { blockSamples, prebufferSamples },
  });

  workletNode.port.onmessage = (ev) => {
    const d = ev.data || {};
    if (d.type === "telemetry") {
      // A meter update queued before a control change cannot undo that change.
      if (d.failSafe !== engineState.failSafe || d.karaokeFallback !== engineState.karaokeFallback) return;
      engineState.telemetry.rmsIn = d.rmsIn;
      engineState.telemetry.rmsOut = d.rmsOut;
      engineState.telemetry.peakIn = d.peakIn ?? d.rmsIn;
      engineState.telemetry.peakOut = d.peakOut ?? d.rmsOut;
      engineState.telemetry.bufferMs = d.bufferMs;
      const model = engineState.modelLoaded;
      // Frame-clock estimate only. The model label already counts (B-1) hops
      // of packet collection. Exclude that term to avoid counting it twice.
      engineState.telemetry.pathMs = model && Number.isFinite(d.pipelineMs)
        ? Math.round(d.pipelineMs + model.algorithmicDelayMs - (model.blockFrames - 1)*10) : null;
      engineState.telemetry.underruns = d.underruns;
      engineState.telemetry.limDb = d.limDb;
      broadcastState();
    } else if (d.type === "replay_snapshot") {
      playAudioSnapshot(d.which, d.sampleRate, d.left, d.right);
    } else if (d.type === "enroll_snapshot" && d.reqId && pendingEnrollSnaps.has(d.reqId)) {
      const { resolve } = pendingEnrollSnaps.get(d.reqId);
      pendingEnrollSnaps.delete(d.reqId);
      resolve(d);
    }
  };

  sourceNode.connect(workletNode);
  workletNode.connect(audioCtx.destination);
  startKeepalive(audioCtx);

  await attachBridgeChannel();
  engineState.capturing = true;
  engineState.tabId = tabId;
  engineState.tabTitle = tabTitle || "";
  engineState.tabUrl = tabUrl || "";

  pushWorkletParams();

  for (const track of mediaStream.getAudioTracks()) {
    track.onended = () => {
      stopCapture().then(() => broadcastState());
    };
  }
  broadcastState();
}

async function stopCapture() {
  stopReplayPlayback();
  stopKeepalive();
  wipeVolatileEnrollClip();

  if (workletNode) {
    try {
      workletNode.port.postMessage({ type: "clear_replay" });
      workletNode.disconnect();
    } catch (_) {}
    workletNode = null;
  }
  if (sourceNode) {
    try {
      sourceNode.disconnect();
    } catch (_) {}
    sourceNode = null;
  }
  if (mediaStream) {
    for (const t of mediaStream.getTracks()) t.stop();
    mediaStream = null;
  }
  if (audioCtx) {
    try {
      await audioCtx.close();
    } catch (_) {}
    audioCtx = null;
  }
  if (worker) {
    try {
      await workerRpc({ type: "clear_tse_voiceprint" });
      await workerRpc({ type: "reset" });
    } catch (_) {}
  }
  engineState.compareOriginal = false;
  engineState.capturing = false;
  engineState.tabId = null;
  engineState.tabTitle = "";
  engineState.tabUrl = "";
  engineState.enabled = false;
  engineState.replaying = null;
  engineState.telemetry.rmsIn = 0;
  engineState.telemetry.rmsOut = 0;
  engineState.telemetry.peakIn = 0;
  engineState.telemetry.peakOut = 0;
  engineState.failSafe = false;
  engineState.lastError = null;
  karaokeOverloaded = false;
  engineState.karaokeLiteAvailable = false;
  engineState.karaokeFallback = false;
  clearLiveTelemetry();
  broadcastState();
}

function pushWorkletParams(extra = {}) {
  // Keep and Mute must never process a stream with an absent or stale reference.
  if (engineState.modelLoaded?.kind === "tse" && engineState.tse.modeSign !== 0 && !engineState.tse.enrolled) {
    engineState.enabled = false;
  }
  const karaoke = liveKaraoke();
  engineState.karaokeLiteAvailable = karaokeOverloaded && karaoke;
  if (!karaoke) engineState.karaokeFallback = false;
  if (!workletNode) return;
  workletNode.port.postMessage({
    type: "params",
    karaokeFallback: engineState.karaokeFallback,
    enabled: engineState.enabled && !!engineState.modelLoaded,
    mode: engineState.mode,
    wet: engineState.wet,
    vocalGain: engineState.vocalGain,
    musicGain: engineState.musicGain,
    compareOriginal: engineState.compareOriginal,
    replayPaused: engineState.replaying !== null,
    sandboxBusy: fileJob !== null,
    ...extra,
  });
}

function beginFileJob() {
  endFileJob();
  fileJob = { timer: null, ctx: null };
  // A silent file job can outlast Chrome's 30 second limit for offscreen documents that play no audio.
  if (!audioCtx) {
    fileJob.ctx = new AudioContext();
    startKeepalive(fileJob.ctx);
  }
  pushWorkletParams();
}

function endFileJob() {
  if (!fileJob) return;
  const { timer, ctx } = fileJob;
  fileJob = null;
  clearTimeout(timer);
  if (ctx) {
    if (!engineState.capturing) stopKeepalive();
    ctx.close().catch(() => {});
  }
  pushWorkletParams();
}

function abandonFileJob() {
  endFileJob();
  if (worker) workerRpc({ type: "file_cancel" }).catch(() => {});
}

async function loadModelInEngine(modelId) {
  const entry = getModelEntry(modelId);
  if (!entry) throw new Error(`Unknown model ID: ${modelId}`);
  engineState.loadingModel = true;
  engineState.enabled = false;
  engineState.compareOriginal = false;
  pushWorkletParams();
  clearLiveTelemetry();
  endBypass();
  broadcastState();
  try {
    const inputRate = audioCtx ? audioCtx.sampleRate : 48000;
    const loaded = await workerRpc({ type: "load_model", modelId, spec: entry, inputRate });
    engineState.modelId = modelId;
    engineState.mode = entry.mode;
    engineState.modelLoaded = loaded;
    engineState.tse.modelLoaded = entry.kind === "tse";
    engineState.telemetry.algorithmicDelayMs = loaded.algorithmicDelayMs;
    engineState.telemetry.provider = loaded.provider;
    engineState.telemetry.precision = loaded.precision;
    engineState.telemetry.gpuResidentState = loaded.gpuResidentState;

    if (workletNode && audioCtx) {
      const blockSamples = Math.round((loaded.blockFrames * 10 * audioCtx.sampleRate) / 1000);
      const prebufferSamples = Math.round((20 * audioCtx.sampleRate) / 1000);
      workletNode.port.postMessage({
        type: "configure",
        blockSamples,
        prebufferSamples,
        mode: entry.mode,
      });
      await attachBridgeChannel();
      pushWorkletParams();
    }
    return loaded;
  } catch (err) {
    engineState.modelLoaded = null;
    engineState.tse.modelLoaded = false;
    engineState.lastError = String(err?.message || err);
    throw err;
  } finally {
    engineState.loadingModel = false;
    broadcastState();
  }
}

function stopReplayPlayback() {
  if (replaySource) {
    try {
      replaySource.stop();
      replaySource.disconnect();
    } catch (_) {}
    replaySource = null;
  }
  engineState.replaying = null;
  pushWorkletParams();
  broadcastState();
}

async function playAudioSnapshot(which, sampleRate, left, right) {
  if (!left || left.length === 0) return;
  let tempCtx = null;
  let targetCtx = audioCtx;
  if (!targetCtx) {
    tempCtx = new AudioContext({ sampleRate: sampleRate || 48000 });
    targetCtx = tempCtx;
  }
  if (targetCtx.state === "suspended") await targetCtx.resume().catch(() => {});

  stopReplayPlayback();
  const buf = targetCtx.createBuffer(2, left.length, sampleRate);
  buf.getChannelData(0).set(left);
  buf.getChannelData(1).set(right || left);
  const src = targetCtx.createBufferSource();
  src.buffer = buf;
  src.connect(targetCtx.destination);
  engineState.replaying = which;
  pushWorkletParams();
  broadcastState();
  src.onended = () => {
    if (replaySource === src) {
      replaySource = null;
      engineState.replaying = null;
      pushWorkletParams();
      broadcastState();
    }
    if (tempCtx) tempCtx.close().catch(() => {});
  };
  replaySource = src;
  src.start();
}

async function grabEnrollSnapshot() {
  if (!workletNode) throw userError("errorCaptureFirst");
  const reqId = `enr_${reqCounter++}`;
  const snap = await new Promise((resolve, reject) => {
    const timer = setTimeout(() => {
      pendingEnrollSnaps.delete(reqId);
      reject(userError("errorSampleTimeout"));
    }, 3000);
    pendingEnrollSnaps.set(reqId, {
      resolve: (d) => {
        clearTimeout(timer);
        resolve(d);
      },
    });
    workletNode.port.postMessage({
      type: "snapshot_replay",
      which: "orig",
      purpose: "enroll",
      seconds: VOICE_SAMPLE_SECONDS,
      reqId,
    });
  });

  if (!snap.left || snap.left.length === 0) {
    throw userError("errorNothingRecorded");
  }
  return setEnrollClip(snap.left, snap.right, snap.sampleRate, "");
}

async function setEnrollClip(left, right, sampleRate, sourceLabel) {
  if (engineState.replaying === "enroll") stopReplayPlayback();
  if (engineState.tse.enrolled) {
    engineState.tse.enrolled = false;
    pushWorkletParams();
    await workerRpc({ type: "clear_tse_voiceprint" });
  }
  if (volatileEnrollClip) {
    if (volatileEnrollClip.left?.fill) volatileEnrollClip.left.fill(0);
    if (volatileEnrollClip.right?.fill) volatileEnrollClip.right.fill(0);
  }
  const fL = left instanceof Float32Array ? left : new Float32Array(left);
  const fR = right ? (right instanceof Float32Array ? right : new Float32Array(right)) : new Float32Array(fL);
  const qa = evaluateEnrollmentClip({ left: fL, right: fR }, sampleRate);
  volatileEnrollClip = { left: fL, right: fR, sampleRate, source: sourceLabel };

  engineState.tse.clipReady = true;
  engineState.tse.clipSource = sourceLabel;
  engineState.tse.clipSeconds = +(fL.length / Math.max(1, sampleRate)).toFixed(2);
  engineState.tse.qa = qa;
  engineState.tse.enrolled = false;
  broadcastState();
  return qa;
}

/**
 * Derive a lightweight deterministic spectral summary vector (192-dim) strictly in volatile RAM
 * when CAM++ ONNX is not loaded yet; replaced by true CAM++ embedding once CAM++ ONNX is cached.
 */
function buildFallbackVolatileEmbedding(left, right) {
  const emb = new Float32Array(TSE_EMB_DIM);
  const n = left.length;
  if (n === 0) return emb;
  const stride = Math.max(1, Math.floor(n / TSE_EMB_DIM));
  for (let i = 0; i < TSE_EMB_DIM; i++) {
    let acc = 0;
    const st = (i * stride) % n;
    const end = Math.min(n, st + stride);
    for (let j = st; j < end; j++) {
      const m = 0.5 * (left[j] + (right ? right[j] : left[j]));
      acc += m * Math.cos(((i + 1) * (j - st) * Math.PI) / Math.max(1, end - st));
    }
    emb[i] = acc / Math.max(1, end - st);
  }
  return emb;
}

async function resetStreamState({ clearReplay = false } = {}) {
  if (worker) {
    try {
      await workerRpc({ type: "reset" });
    } catch (_) {}
  }
  if (workletNode) {
    workletNode.port.postMessage({ type: "reset", clearReplay });
  }
  clearLiveTelemetry();
  engineState.lastResetAt = Date.now();
  broadcastState();
}

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  if (!msg || msg.target !== "offscreen") return false;
  (async () => {
    try {
      switch (msg.type) {
        case "get_state":
          if (!engineState.deviceInfo) {
            engineState.deviceInfo = await workerRpc({ type: "probe_device" });
          }
          sendResponse({ ok: true, state: engineState });
          break;

        case "probe_device":
          engineState.deviceInfo = await workerRpc({ type: "probe_device" });
          broadcastState();
          sendResponse({ ok: true, data: engineState.deviceInfo, state: engineState });
          break;

        case "start_capture":
          try {
            await startCapture(msg);
          } catch (err) {
            if (mediaStream || audioCtx) await stopCapture();
            throw err;
          }
          sendResponse({ ok: true, state: engineState });
          break;

        case "stop_capture":
          await stopCapture();
          sendResponse({ ok: true, state: engineState });
          break;

        case "update_tab_meta":
          if (engineState.capturing && (!msg.tabId || msg.tabId === engineState.tabId)) {
            if (msg.tabTitle) engineState.tabTitle = msg.tabTitle;
            if (msg.tabUrl) engineState.tabUrl = msg.tabUrl;
            broadcastState();
          }
          sendResponse({ ok: true });
          break;

        case "tab_navigated":
          if (engineState.capturing && (!msg.tabId || msg.tabId === engineState.tabId)) {
            if (msg.tabTitle) engineState.tabTitle = msg.tabTitle;
            if (msg.tabUrl) engineState.tabUrl = msg.tabUrl;
            await resetStreamState({ clearReplay: true });
          }
          sendResponse({ ok: true, state: engineState });
          break;

        case "load_model": {
          const loaded = await loadModelInEngine(msg.modelId);
          sendResponse({ ok: true, data: loaded, state: engineState });
          break;
        }

        case "micro_bench": {
          const res = await workerRpc({ type: "micro_bench", nBlocks: msg.nBlocks || 14 });
          sendResponse({ ok: true, data: res });
          break;
        }

        case "try_karaoke_lite":
          // Ignore a stale click if the capture, mix or error changed since the offer.
          if (engineState.karaokeLiteAvailable && engineState.failSafe && liveKaraoke() &&
              !fileJob && !engineState.replaying) {
            karaokeOverloaded = false;
            engineState.karaokeLiteAvailable = false;
            engineState.karaokeFallback = true;
            engineState.failSafe = false;
            engineState.lastError = null;
            clearLiveTelemetry();
            pushWorkletParams();
            broadcastState();
          }
          sendResponse({ ok: true, state: engineState });
          break;

        case "set_params":
          if (typeof msg.enabled === "boolean") engineState.enabled = msg.enabled;
          if (typeof msg.mode === "string") engineState.mode = msg.mode;
          if (typeof msg.modelId === "string") engineState.modelId = msg.modelId;
          if (typeof msg.wet === "number") engineState.wet = msg.wet;
          if (typeof msg.vocalGain === "number") engineState.vocalGain = msg.vocalGain;
          if (typeof msg.musicGain === "number") engineState.musicGain = msg.musicGain;
          if (typeof msg.sepPreset === "string") engineState.sepPreset = msg.sepPreset;
          if (typeof msg.compareOriginal === "boolean") engineState.compareOriginal = msg.compareOriginal;
          if (msg.resetFailSafe) endBypass();
          pushWorkletParams();
          broadcastState();
          sendResponse({ ok: true, state: engineState });
          break;

        case "replay_last":
          if (!workletNode) throw userError("errorNotCapturing");
          workletNode.port.postMessage({ type: "snapshot_replay", which: msg.which || "proc", seconds: 5.0 });
          sendResponse({ ok: true });
          break;

        case "back_to_live":
          stopReplayPlayback();
          sendResponse({ ok: true, state: engineState });
          break;

        case "reset_stream":
          await resetStreamState({ clearReplay: !!msg.clearReplay });
          sendResponse({ ok: true, state: engineState });
          break;

        // --- Phase P3 Voice Lock Enrollment & Control ---
        case "tse_grab_sample": {
          const qa = await grabEnrollSnapshot();
          sendResponse({ ok: true, qa, state: engineState });
          break;
        }

        case "tse_set_clip": {
          const left = msg.left_b64 ? unpackPcm16Base64(msg.left_b64) : new Float32Array(msg.left || []);
          const right = msg.right_b64
            ? unpackPcm16Base64(msg.right_b64)
            : msg.right
              ? new Float32Array(msg.right)
              : new Float32Array(left);
          const qa = await setEnrollClip(left, right, msg.sampleRate || 16000, msg.source || "");
          sendResponse({ ok: true, qa, state: engineState });
          break;
        }

        case "tse_audition_clip": {
          if (!volatileEnrollClip) throw userError("errorNoSample");
          await playAudioSnapshot("enroll", volatileEnrollClip.sampleRate, volatileEnrollClip.left, volatileEnrollClip.right);
          sendResponse({ ok: true, state: engineState });
          break;
        }

        case "tse_lock_voice": {
          if (!volatileEnrollClip) throw userError("errorNoSample");
          if (engineState.tse.qa?.status === "fail") {
            throw userError("errorSampleRejected");
          }
          const modeSign = normalizeModeSign(msg.modeSign ?? engineState.tse.modeSign);
          const reference = volatileEnrollClip;
          const clipL = new Float32Array(volatileEnrollClip.left);
          const clipR = new Float32Array(volatileEnrollClip.right);
          const r = await workerRpc(
            {
              type: "encode_tse_clip",
              left: clipL,
              right: clipR,
              sampleRate: volatileEnrollClip.sampleRate,
              modeSign,
            },
            [clipL.buffer, clipR.buffer]
          );
          if (reference !== volatileEnrollClip) {
            await workerRpc({ type: "clear_tse_voiceprint" });
            throw userError("errorSampleChanged");
          }
          engineState.tse.modeSign = r.modeSign;
          engineState.tse.tsadLabel = r.tsadLabel;
          engineState.tse.enrolled = true;
          if (r.likeness < SAME_VOICE) {
            engineState.tse.qa = {
              ...engineState.tse.qa,
              status: "warn",
              badge: "TWO_VOICES",
              badges: ["TWO_VOICES"],
              message: ["qaTwoVoices"],
            };
          }
          broadcastState();
          sendResponse({ ok: true, state: engineState });
          break;
        }

        case "tse_set_mode": {
          const modeSign = normalizeModeSign(msg.modeSign);
          engineState.tse.modeSign = modeSign;
          engineState.tse.tsadLabel = getTsadDisplayLabel(modeSign);
          pushWorkletParams();
          await workerRpc({ type: "set_tse_mode", modeSign });
          broadcastState();
          sendResponse({ ok: true, state: engineState });
          break;
        }

        case "tse_clear_voiceprint": {
          stopReplayPlayback();
          wipeVolatileEnrollClip();
          pushWorkletParams();
          if (worker) await workerRpc({ type: "clear_tse_voiceprint" });
          broadcastState();
          sendResponse({ ok: true, state: engineState });
          break;
        }

        // --- Local files chosen by the user, one segment per message ---
        case "file_begin": {
          if (!engineState.modelLoaded) throw userError("errorLoadFirst");
          beginFileJob();
          try {
            const data = await workerRpc({ type: "file_begin", sampleRate: msg.sampleRate });
            fileJob.timer = setTimeout(abandonFileJob, FILE_IDLE_MS);
            sendResponse({ ok: true, data });
          } catch (err) {
            endFileJob();
            throw err;
          }
          break;
        }

        case "file_push": {
          if (!fileJob) throw userError("errorInterrupted");
          const job = fileJob;
          clearTimeout(job.timer);
          try {
            const left = unpackPcm16Base64(msg.left_b64);
            const right = msg.right_b64 ? unpackPcm16Base64(msg.right_b64) : null;
            const out = await workerRpc(
              { type: "file_push", left, right, last: msg.last },
              right ? [left.buffer, right.buffer] : [left.buffer]
            );
            if (msg.last) endFileJob();
            else if (fileJob === job) job.timer = setTimeout(abandonFileJob, FILE_IDLE_MS);
            sendResponse({
              ok: true,
              data: {
                stepMs: out.stepMs,
                maxComplementErr: out.maxComplementErr,
                aL_b64: packPcm16Base64(out.aL),
                aR_b64: out.aR === out.aL ? null : packPcm16Base64(out.aR),
                bL_b64: packPcm16Base64(out.bL),
                bR_b64: out.bR === out.bL ? null : packPcm16Base64(out.bR),
              },
            });
          } catch (err) {
            if (fileJob === job) endFileJob();
            throw err;
          }
          break;
        }

        case "file_cancel": {
          if (fileJob) abandonFileJob();
          sendResponse({ ok: true });
          break;
        }

        default:
          sendResponse({ ok: false, error: `Unknown offscreen cmd: ${msg.type}` });
      }
    } catch (err) {
      sendResponse({ ok: false, error: String(err?.message || err) });
    }
  })();
  return true;
});
