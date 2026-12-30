/**
 * HarmoChrono Studio — Side Panel UI Controller (Phases P1–P4).
 *
 * Features:
 *   - 60fps Dual Waveform Canvas Visualizer (IN lavender vs OUT mint from scalar Worklet telemetry)
 *   - Full state hydration on reopen (`tabTitle`, preset, sliders, TSE state, telemetry)
 *   - First-Run Auto Device Optimization card with 1-click "Apply Recommended"
 *   - Phase P3 Voice Lock UI (Grab last 10s, open a clip, Enrollment QA badge, Audition, Keep/Mute/Neutral, honest TSAD LED)
 *   - Local Audio Sandbox Tester (drop/select user's own .wav/.mp3 -> process with exact loaded WebGPU engine -> live A/B -> WAV export)
 *   - 1-Click Local Dev Model Server sync + manual Reset State icon button
 */

import { CAMPP_SPEAKER_ENCODER, MODEL_CATALOG, getModelEntry, getModelsByMode, isCurrentWeight } from "../models/model_registry.js";
import {
  clearAllCachedModels,
  deleteCachedModel,
  downloadAndCacheModel,
  listCachedModels,
  putCachedModel,
} from "../models/model_manager.js";
import { encodeWavPcm16, packPcm16Base64, unpackPcm16Base64 } from "../audio/wav_encoder.js";
import { evaluateEnrollmentClip } from "../audio/enrollment_qa.js";
import { VOICE_SAMPLE_SECONDS } from "../audio/ring_buffer.js";
import { explain, fillPage, tr } from "./text.js";

fillPage();

const $ = (id) => document.getElementById(id);
const HAS_CHROME_RUNTIME = typeof globalThis.chrome !== "undefined" && !!globalThis.chrome.runtime?.sendMessage;
const OPT_STORAGE_KEY = "hc_device_opt_done_v1";
const desktopLinux = navigator.userAgentData?.platform === "Linux" ||
  (!navigator.userAgentData && /Linux/.test(navigator.userAgent) && !/Android/.test(navigator.userAgent));

const ui = {
  optCard: $("opt-card"),
  optTierBadge: $("opt-tier-badge"),
  optHwPills: $("opt-hw-pills"),
  optSummary: $("opt-summary"),
  optRecs: $("opt-recs"),
  btnApplyOpt: $("btn-apply-opt"),
  btnDismissOpt: $("btn-dismiss-opt"),

  consoleCard: $("console-card"),
  captureBadge: $("capture-badge"),
  tabTitle: $("tab-title"),
  btnPower: $("btn-power"),
  powerLabel: document.querySelector(".power-label"),
  btnCapture: $("btn-capture"),
  btnStop: $("btn-stop"),
  waveCanvas: $("wave-canvas"),
  lblDbIn: $("lbl-db-in"),
  lblDbOut: $("lbl-db-out"),
  meterIn: $("meter-in"),
  meterOut: $("meter-out"),
  alertBox: $("alert-box"),
  liteOffer: $("karaoke-lite-offer"),
  btnTryLite: $("btn-try-karaoke-lite"),

  modeTabs: Array.from(document.querySelectorAll(".mode-tab")),
  panelVoiceClean: $("panel-voice-clean"),
  panelMusicSep: $("panel-music-sep"),
  panelVoiceLock: $("panel-voice-lock"),
  panelSandbox: $("panel-sandbox"),

  selSeModel: $("sel-se-model"),
  rngWet: $("rng-wet"),
  valWet: $("val-wet"),
  btnLoadSe: $("btn-load-se"),
  seCacheBadge: $("se-cache-badge"),

  presetBtns: Array.from(document.querySelectorAll(".preset-btn")),
  rngVocals: $("rng-vocals"),
  valVocals: $("val-vocals"),
  rngMusic: $("rng-music"),
  valMusic: $("val-music"),
  btnLoadSep: $("btn-load-sep"),
  sepCacheBadge: $("sep-cache-badge"),

  // Voice Lock P3
  tseModelBadge: $("tse-model-badge"),
  tseStatusNote: $("tse-status-note"),
  btnTseGrab: $("btn-tse-grab"),
  btnTseUpload: $("btn-tse-upload"),
  fileTseClip: $("file-tse-clip"),
  tseQaBox: $("tse-qa-box"),
  tseClipSrc: $("tse-clip-src"),
  tseQaBadge: $("tse-qa-badge"),
  tseQaMsg: $("tse-qa-msg"),
  tseQaMetrics: $("tse-qa-metrics"),
  btnTseAudition: $("btn-tse-audition"),
  btnTseLock: $("btn-tse-lock"),
  btnTseClear: $("btn-tse-clear"),
  tseModeBtns: Array.from(document.querySelectorAll(".seg-btn[data-tse-mode]")),
  tseTsadLed: $("tse-tsad-led"),
  tseTsadLabel: $("tse-tsad-label"),
  tseTsadPct: $("tse-tsad-pct"),
  tseTsadBar: $("tse-tsad-bar"),
  btnLoadTse: $("btn-load-tse"),
  tseCacheBadge: $("tse-cache-badge"),

  // Local Audio Sandbox
  sandboxDrop: $("sandbox-drop"),
  sandboxFileName: $("sandbox-file-name"),
  sandboxFileMeta: $("sandbox-file-meta"),
  fileSandbox: $("file-sandbox"),
  btnSandboxRun: $("btn-sandbox-run"),
  sandboxStatus: $("sandbox-status"),
  sandboxPlayer: $("sandbox-player"),
  sandboxAbBtns: $("sandbox-ab-btns"),
  btnSandboxPlay: $("btn-sandbox-play"),
  sandboxProgFill: $("sandbox-prog-fill"),
  sandboxTime: $("sandbox-time"),
  sandboxExportBtns: $("sandbox-export-btns"),

  btnCompare: $("btn-compare"),
  btnReplayProc: $("btn-replay-proc"),
  btnReplayOrig: $("btn-replay-orig"),
  btnBackLive: $("btn-back-live"),

  telBackend: $("tel-backend"),
  btnResetState: $("btn-reset-state"),
  telDelay: $("tel-delay"),
  telInfer: $("tel-infer"),
  telBuf: $("tel-buf"),
  telRtf: $("tel-rtf"),
  telUnder: $("tel-under"),
  telLim: $("tel-lim"),

  btnDrawer: $("btn-drawer"),
  btnCloseDrawer: $("btn-close-drawer"),
  drawer: $("drawer"),
  deviceSummary: $("device-summary"),
  btnMicroBench: $("btn-micro-bench"),
  btnShowOpt: $("btn-show-opt"),
  btnClearVoiceDrawer: $("btn-clear-voice-drawer"),
  btnClearCache: $("btn-clear-cache"),
  benchOutput: $("bench-output"),
  inpDevUrl: $("inp-dev-url"),
  btnDevSync: $("btn-dev-sync"),
  devSyncStatus: $("dev-sync-status"),
  modelList: $("model-list"),
  fileImport: $("file-import"),
};

let currentState = null;
let cachedMap = new Map();
let pendingImportModelId = null;
let currentMode = "voice_clean";
let initialHydrated = false;
let optDismissed = false;
let pendingModel = null;
let sandboxBusy = false;
let engineNotice = "";
const labModel = $("lab-model");
const toolNames = { voice_clean: tr("voiceClean"), music_sep: tr("musicSplitter"), voice_lock: tr("voiceLock") };

// Static cover art only. Activity in the live graph always comes from the worklet.
for (let i = 0; i < 28; i++) {
  const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
  const y = 22 + i * 1.65;
  path.setAttribute("d", `M-4 ${y} C75 ${y + 76 - i * 5} 104 ${-60 + i * 6} 178 ${56 - i} S278 ${145 - i * 7} 364 ${y - 5}`);
  path.setAttribute("stroke", i < 14 ? "#cfbaff" : "#88efd0");
  $("engraving").append(path);
}

function paintRange(el) {
  const progress = (Number(el.value) - Number(el.min)) / (Number(el.max) - Number(el.min));
  el.style.setProperty("--fill", progress * 100 + "%");
}
for (const el of document.querySelectorAll('input[type="range"]')) {
  el.addEventListener("input", () => paintRange(el));
  paintRange(el);
}

// Local preview fallback state when opened outside chrome.runtime (e.g. automated UI check)
let localTseClip = null;
let localTseQa = null;
let localTseMode = 1.0;

// Local Sandbox state
let fileCancelled = false;
let sandboxInput = null; // { name, sampleRate, channels, duration, truncated, buffer }
let sandboxResult = null; // { kind, modelId, sampleRate, a, b }. a and b are AudioBuffers: processed or vocals, original or accompaniment
let sandboxAudioCtx = null;
let sandboxSrcA = null;
let sandboxSrcB = null;
let sandboxGainA = null;
let sandboxGainB = null;
let sandboxPlaying = false;
let sandboxPlayStart = 0;
let sandboxListenMode = "clean"; // clean | original | karaoke | acapella | mix
let sandboxProgRaf = 0;
let sandboxPosition = 0;
let sandboxRevision = 0;
let decodeRevision = 0;
const labVocals = $("lab-vocals");
const labMusic = $("lab-music");

// --- 60fps Dual Waveform Visualizer (Zero extra audio buffer copies!) ---
const WAVE_HISTORY = 128;
const waveInHist = new Float32Array(WAVE_HISTORY);
const waveOutHist = new Float32Array(WAVE_HISTORY);
let waveTargetIn = 0;
let waveTargetOut = 0;
let waveSmoothIn = 0;
let waveSmoothOut = 0;
let waveLastPush = 0;
let waveRafId = 0;

function rmsToNorm(rms) {
  if (!rms || rms < 1e-5) return 0;
  const db = 20 * Math.log10(rms);
  return Math.max(0, Math.min(1, (db + 55) / 55));
}

function rmsToDbLabel(rms) {
  if (!rms || rms < 1e-5) return "-∞";
  const db = 20 * Math.log10(rms);
  return `${Math.max(-60, db).toFixed(0)} dB`;
}

function drawWaveform(ts) {
  const canvas = ui.waveCanvas;
  if (!canvas) return;
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  const cssW = Math.max(200, Math.round(rect.width || 360));
  const cssH = Math.max(50, Math.round(rect.height || 68));
  if (canvas.width !== Math.round(cssW * dpr) || canvas.height !== Math.round(cssH * dpr)) {
    canvas.width = Math.round(cssW * dpr);
    canvas.height = Math.round(cssH * dpr);
  }
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  // Smooth interpolation at 60fps toward latest scalar telemetry
  const alpha = 0.28;
  waveSmoothIn += (waveTargetIn - waveSmoothIn) * alpha;
  waveSmoothOut += (waveTargetOut - waveSmoothOut) * alpha;
  if (!currentState?.capturing) {
    waveTargetIn *= 0.85;
    waveTargetOut *= 0.85;
  }

  // Advance scrolling envelope ring ~30 cols/sec so 128 cols ~ 4.2s visible window
  if (ts - waveLastPush >= 33) {
    waveLastPush = ts;
    waveInHist.copyWithin(0, 1);
    waveOutHist.copyWithin(0, 1);
    waveInHist[WAVE_HISTORY - 1] = waveSmoothIn;
    waveOutHist[WAVE_HISTORY - 1] = waveSmoothOut;
  }

  ctx.save();
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, cssW, cssH);

  // Studio recessed backdrop + subtle reference lines
  ctx.fillStyle = "#0a1114";
  ctx.fillRect(0, 0, cssW, cssH);
  const midY = cssH * 0.5;
  ctx.strokeStyle = "rgba(255, 255, 255, 0.06)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, Math.round(cssH * 0.25) + 0.5);
  ctx.lineTo(cssW, Math.round(cssH * 0.25) + 0.5);
  ctx.moveTo(0, Math.round(cssH * 0.75) + 0.5);
  ctx.lineTo(cssW, Math.round(cssH * 0.75) + 0.5);
  ctx.stroke();

  ctx.strokeStyle = "rgba(255, 255, 255, 0.11)";
  ctx.beginPath();
  ctx.moveTo(0, Math.round(midY) + 0.5);
  ctx.lineTo(cssW, Math.round(midY) + 0.5);
  ctx.stroke();

  const drawRibbon = (hist, strokeColor, fillColor) => {
    const maxAmp = midY - 4;
    const stepX = cssW / (WAVE_HISTORY - 1);
    ctx.beginPath();
    for (let i = 0; i < WAVE_HISTORY; i++) {
      const x = i * stepX;
      const y = midY - hist[i] * maxAmp;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    for (let i = WAVE_HISTORY - 1; i >= 0; i--) {
      const x = i * stepX;
      const y = midY + hist[i] * maxAmp;
      ctx.lineTo(x, y);
    }
    ctx.closePath();
    ctx.fillStyle = fillColor;
    ctx.fill();

    // Top and bottom envelope contour strokes
    ctx.strokeStyle = strokeColor;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    for (let i = 0; i < WAVE_HISTORY; i++) {
      const x = i * stepX;
      const y = midY - hist[i] * maxAmp;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
    ctx.beginPath();
    for (let i = 0; i < WAVE_HISTORY; i++) {
      const x = i * stepX;
      const y = midY + hist[i] * maxAmp;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  };

  // IN = lavender (#c9b9ff), OUT = mint (#80efd0)
  drawRibbon(waveInHist, "rgba(201, 185, 255, 0.85)", "rgba(201, 185, 255, 0.16)");
  drawRibbon(waveOutHist, "rgba(128, 239, 208, 0.95)", "rgba(128, 239, 208, 0.22)");
  ctx.restore();

  // Keep running at 60fps while capturing or decaying back to flatline
  let maxEnergy = waveSmoothIn + waveSmoothOut;
  for (let i = 0; i < WAVE_HISTORY; i += 8) maxEnergy += waveInHist[i] + waveOutHist[i];
  if (currentState?.capturing || maxEnergy > 0.005) {
    waveRafId = requestAnimationFrame(drawWaveform);
  } else {
    waveRafId = 0;
  }
}

function kickWaveformLoop() {
  if (!waveRafId) {
    waveRafId = requestAnimationFrame(drawWaveform);
  }
}

// --- Extension IPC Helpers ---
async function bgRpc(msg) {
  if (!HAS_CHROME_RUNTIME) return { ok: false, error: "Preview mode (extension runtime unavailable)" };
  try {
    return await chrome.runtime.sendMessage({ ...msg, target: "background" });
  } catch (err) {
    showAlert(err.message);
    return { ok: false, error: err.message };
  }
}

async function offscreenRpc(payload) {
  return await bgRpc({ type: "forward_offscreen", payload });
}

async function storageGet(key) {
  try {
    if (globalThis.chrome?.storage?.local) {
      const res = await chrome.storage.local.get(key);
      return res?.[key];
    }
    return localStorage.getItem(key);
  } catch (_) {
    return null;
  }
}

async function storageSet(key, val) {
  try {
    if (globalThis.chrome?.storage?.local) {
      await chrome.storage.local.set({ [key]: val });
    } else {
      localStorage.setItem(key, String(val));
    }
  } catch (_) {}
}

function showAlert(text) {
  for (const box of [ui.alertBox, $("drawer-alert")]) {
    box.textContent = text || "";
    box.classList.toggle("hidden", !text);
  }
}

function populateSePresets() {
  const seModels = getModelsByMode("voice_clean");
  ui.selSeModel.innerHTML = "";
  for (const m of MODEL_CATALOG) {
    const option = new Option(m.shortName, m.id);
    if (m.recommended && m.kind === "se") option.selected = true;
    labModel.append(option);
  }
  for (const m of seModels) {
    const opt = document.createElement("option");
    opt.value = m.id;
    opt.textContent = `${m.shortName} (${m.algorithmicDelayMs}ms)`;
    if (m.recommended) opt.selected = true;
    ui.selSeModel.appendChild(opt);
  }
}

async function refreshCacheList() {
  const items = await listCachedModels();
  cachedMap = new Map(items.filter(isCurrentWeight).map((it) => [it.id, it]));
  renderModelDrawer();
  renderCacheBadges();
}

function needsVoice(entry) {
  const tse = currentState?.tse;
  return entry?.kind === "tse" && tse?.modeSign !== 0 && !tse?.enrolled;
}

function renderCacheBadges() {
  const loaded = currentState?.modelLoaded?.id;
  const busy = !!pendingModel || !!currentState?.loadingModel || sandboxBusy;
  const entries = [
    [ui.selSeModel.value, ui.seCacheBadge, ui.btnLoadSe],
    ["sep_base_48k_b8", ui.sepCacheBadge, ui.btnLoadSep],
    ["tse_base_16k_b8", ui.tseCacheBadge, ui.btnLoadTse],
  ];
  for (const [id, badge, btn] of entries) {
    const entry = getModelEntry(id);
    if (!entry) continue;
    const active = loaded === id;
    const needsEncoder = entry.requiresSpeakerEncoder && !cachedMap.has(CAMPP_SPEAKER_ENCODER.id);
    const cached = cachedMap.has(id) && !needsEncoder;
    const size = (cachedMap.has(id) ? 0 : entry.approxSizeMb[currentState?.deviceInfo?.shaderF16 ? "fp16" : "fp32"]) +
      (needsEncoder ? CAMPP_SPEAKER_ENCODER.approxSizeMb : 0);
    const canEnable = !needsVoice(entry) && currentState?.capturing && (!currentState.enabled || currentState.failSafe);
    badge.textContent = active ? tr("loaded") : cached ? tr("onDevice") : tr("aboutMb", Math.ceil(size));
    badge.className = "badge" + (active || cached ? " ok" : "");
    const name = active && currentState.karaokeFallback ? tr("karaokeLite") : toolNames[entry.mode];
    btn.textContent = pendingModel === id ? tr("preparing") : active ? tr(canEnable ? "turnOnTool" : "toolReady", name)
      : tr(cached ? "loadTool" : "downloadTool", name);
    btn.disabled = busy || (active && !canEnable);
  }
  ui.tseModelBadge.textContent = currentState?.tse?.enrolled ? tr("voiceLocked") : "16 kHz";
  ui.selSeModel.disabled = busy;
  labModel.disabled = busy;
  ui.btnSandboxRun.disabled = sandboxBusy ? fileCancelled : !sandboxInput || busy;
  ui.btnSandboxRun.textContent = tr(sandboxBusy ? (fileCancelled ? "cancelling" : "cancel") :
    (labModel.value === loaded || cachedMap.has(labModel.value)) ? "processFile" : "downloadAndProcess");
  ui.btnTseGrab.disabled = !currentState?.capturing || sandboxBusy;
  ui.tseModeBtns.forEach(btn => { btn.disabled = sandboxBusy; });
  ui.btnTseUpload.disabled = sandboxBusy;
  ui.btnTseGrab.title = tr(currentState?.capturing ? "grabReady" : "grabFirst");
  ui.btnPower.disabled = busy || !currentState?.capturing || !loaded || needsVoice(getModelEntry(loaded));
  ui.btnTryLite.disabled = busy || !!currentState?.replaying;
  if (currentState?.capturing && needsVoice(getModelEntry(loaded))) {
    $("quick-tip").textContent = tr("tipNeedsVoice");
  }
  for (const btn of ui.modelList.querySelectorAll("button")) btn.disabled = busy;
}

function renderModelDrawer() {
  ui.modelList.innerHTML = "";
  for (const m of MODEL_CATALOG) {
    const cached = cachedMap.get(m.id);
    const loaded = currentState?.modelLoaded?.id === m.id;
    const hasRemote = !!(m.remoteUrls?.fp16 || m.remoteUrls?.fp32);
    const item = document.createElement("div");
    item.className = "model-item";
    const sizeText = cached
      ? `${(cached.sizeBytes / 1048576).toFixed(1)} MB · ${cached.precision.toUpperCase()} · sha256:${cached.sha256.slice(0, 8)}`
      : `HF v1.2 · FP16 ${m.approxSizeMb.fp16} MB / FP32 ${m.approxSizeMb.fp32} MB`;
    const rtfText = "WebGPU";
    const badgeCls = loaded || cached ? "ok" : "warn";
    const badgeLbl = tr(loaded ? "loaded" : cached ? "cached" : "available");

    item.innerHTML = `
      <div class="model-item-top">
        <span class="model-item-name">${m.name}</span>
        <span class="badge ${badgeCls}">${badgeLbl}</span>
      </div>
      <div class="model-item-meta mono">${tr("delayMs", m.algorithmicDelayMs)} · ${rtfText} · ${sizeText}</div>
      <div class="model-item-btns">
        ${!cached && hasRemote ? `<button class="btn-chip" data-act="download" data-id="${m.id}">${tr("download")}</button>` : ""}
        ${cached ? `<button class="btn-chip" data-act="activate" data-id="${m.id}">${tr("load")}</button>` : ""}
        <button class="btn-chip" data-act="import" data-id="${m.id}">${tr("importOnnx")}</button>
        ${cached ? `<button class="btn-chip" data-act="delete" data-id="${m.id}">${tr("remove")}</button>` : ""}
      </div>
    `;
    ui.modelList.appendChild(item);
  }
}

function renderOptimizerCard(info, forceShow = false) {
  if (!info) return;
  if (!forceShow && optDismissed) return;
  ui.optCard.classList.remove("hidden");

  const rec = info.recommended || {
    tier: info.webgpu ? (info.shaderF16 ? "webgpu_fp16" : "webgpu_fp32") : "cpu_only",
    precision: info.shaderF16 ? "fp16" : "fp32",
    voiceCleanModelId: "se_base_16k_b8",
    musicSepModelId: "sep_base_48k_b8",
  };

  ui.optTierBadge.textContent =
    rec.tier === "webgpu_fp16" ? "WEBGPU FP16" : rec.tier === "webgpu_fp32" ? "WEBGPU FP32" : tr("cpuOnly");
  ui.optTierBadge.className = "badge " + (info.webgpu ? "ok" : "warn");

  const yes = (v) => tr(v ? "yes" : "no");
  const pills = [
    { txt: `WebGPU: ${yes(info.webgpu)}`, cls: info.webgpu ? "hi" : "warn" },
    { txt: `shader-f16: ${yes(info.shaderF16)}`, cls: info.shaderF16 ? "hi" : "" },
    { txt: `CPU: ${info.hardwareConcurrency}T`, cls: "" },
    { txt: `SAB: ${yes(info.sharedArrayBuffer)}`, cls: info.sharedArrayBuffer ? "hi" : "" },
  ];
  ui.optHwPills.innerHTML = pills.map((p) => `<span class="hw-pill ${p.cls}">${p.txt}</span>`).join("");
  ui.optSummary.textContent = tr(info.webgpu ? "webgpuReady" : "webgpuMissing");
  ui.optRecs.textContent = tr("suggested", rec.precision.toUpperCase());
}

function renderDeviceInfo(info) {
  if (!info) return;
  const gpuLabel = info.webgpu
    ? `${info.adapterInfo?.vendor || "GPU"} (${info.adapterInfo?.architecture || "WebGPU"})${info.shaderF16 ? " · FP16" : " · FP32"}`
    : tr("webgpuFallback");
  ui.deviceSummary.textContent =
    tr("deviceFigures", gpuLabel, info.hardwareConcurrency, tr(info.sharedArrayBuffer ? "yes" : "no"));
  renderOptimizerCard(info, false);
}

/** The light only claims to see the chosen person while that person is kept. */
const lightLabel = (modeSign) => tr(modeSign > 0.5 ? "targetActive" : "voiceActivity");

function renderTseState(tse) {
  if (!tse) return;
  const modeSign = typeof tse.modeSign === "number" ? tse.modeSign : localTseMode;
  for (const btn of ui.tseModeBtns) {
    const active = Number(btn.dataset.tseMode) === modeSign;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-checked", String(active));
  }

  // Honest TSAD LED label per Plan v2 Section 2.6
  ui.tseTsadLabel.textContent = lightLabel(modeSign);
  const pct = Math.round(Math.max(0, Math.min(1, tse.tsadProb || 0)) * 100);
  ui.tseTsadPct.textContent = `${pct}%`;
  ui.tseTsadBar.style.width = `${pct}%`;
  ui.tseTsadLed.classList.toggle("active", !!tse.tsadActive || pct >= 50);

  const qa = tse.qa || localTseQa;
  if (qa) {
    ui.tseQaBox.classList.remove("hidden", "pass", "warn", "fail");
    ui.tseQaBox.classList.add(qa.status);
    ui.tseClipSrc.textContent = `${tse.clipSource || tr("clipFromTab")} (${tse.clipSeconds || qa.metrics.totalSec}s)`;
    ui.tseQaBadge.textContent = tr("badge_" + qa.badge);
    ui.tseQaBadge.className = "badge " + (qa.status === "pass" ? "ok" : qa.status === "warn" ? "warn" : "bad");
    ui.tseQaMsg.textContent = tr(...qa.message);
    const m = qa.metrics;
    ui.tseQaMetrics.textContent = tr("sampleFigures", m.activeSec, m.totalSec, m.rmsDb, m.snrDb, m.stabilityScore);
  } else {
    ui.tseQaBox.classList.add("hidden");
  }

  const clipReady = !!tse.clipReady || !!localTseClip;
  const canLock = clipReady && qa && qa.status !== "fail" && modeSign !== 0;
  ui.btnTseAudition.disabled = !clipReady;
  ui.btnTseLock.disabled = !canLock || tse.enrolled || !!pendingModel || sandboxBusy;
  ui.btnTseLock.textContent = tr(tse.enrolled ? "locked" : "lockVoice");
  ui.btnTseClear.disabled = !clipReady && !tse.enrolled;
}

function renderState(st) {
  if (!st) return;
  const previous = currentState;
  if (sandboxResult?.kind === "tse" && previous?.tse &&
      (previous.tse.modeSign !== st.tse.modeSign || previous.tse.enrolled !== st.tse.enrolled)) {
    invalidateFileResult();
    previewInput();
    ui.sandboxStatus.textContent = tr("voiceChanged");
  }
  currentState = st;
  document.body.classList.toggle("live", st.capturing);
  ui.consoleCard.classList.toggle("capturing", st.capturing);
  if (previous?.capturing && !st.capturing) {
    releaseCompare();
    waveInHist.fill(0);
    waveOutHist.fill(0);
    waveSmoothIn = waveSmoothOut = 0;
  }

  // Hydrate persisted tabTitle, sliders, mode, and preset when Side Panel reopens!
  ui.tabTitle.textContent = st.capturing ? st.tabTitle || tr("currentTab") : tr("tabAudio");
  ui.tabTitle.title = ui.tabTitle.textContent;
  if (!initialHydrated) {
    initialHydrated = true;
    if (st.mode && ["voice_clean", "music_sep", "voice_lock"].includes(st.mode)) {
      setModeTab(st.mode);
    }
    if (st.modelId && getModelEntry(st.modelId)?.mode === "voice_clean") {
      ui.selSeModel.value = st.modelId;
    }
  }
  if (document.activeElement !== ui.rngWet && typeof st.wet === "number") {
    const wp = Math.round(st.wet * 100);
    ui.rngWet.value = String(wp);
    ui.valWet.textContent = `${wp}%`;
  }
  if (document.activeElement !== ui.rngVocals && typeof st.vocalGain === "number") {
    const vp = Math.round(st.vocalGain * 100);
    ui.rngVocals.value = String(vp);
    ui.valVocals.textContent = `${vp}%`;
  }
  if (document.activeElement !== ui.rngMusic && typeof st.musicGain === "number") {
    const mp = Math.round(st.musicGain * 100);
    ui.rngMusic.value = String(mp);
    ui.valMusic.textContent = `${mp}%`;
  }
  [ui.rngWet, ui.rngVocals, ui.rngMusic].forEach(paintRange);
  if (st.sepPreset) {
    ui.presetBtns.forEach((b) => b.classList.toggle("active", b.dataset.preset === st.sepPreset));
  }

  if (initialHydrated && !previous && st.compareOriginal) {
    offscreenRpc({ type: "set_params", compareOriginal: false });
  }
  const isOn = st.capturing && st.enabled && !!st.modelLoaded && !st.failSafe;
  ui.consoleCard.classList.toggle("on", isOn);
  ui.btnPower.setAttribute("aria-checked", String(isOn));
  ui.powerLabel.textContent = tr(st.loadingModel ? "loadShort" : isOn ? "on" : "off");

  ui.btnCapture.classList.toggle("hidden", st.capturing);
  ui.btnStop.classList.toggle("hidden", !st.capturing);
  ui.liteOffer.hidden = !st.karaokeLiteAvailable;
  const activeTool = st.karaokeFallback ? tr("karaokeLite") : toolNames[getModelEntry(st.modelLoaded?.id)?.mode] || tr("audio");
  ui.captureBadge.textContent = st.replaying ? tr("replayOf", tr({ proc: "processed", orig: "original", enroll: "speakerSample" }[st.replaying]))
    : !st.capturing ? tr("readyToCapture") : isOn && !sandboxBusy ? tr("liveTool", activeTool) : tr("liveOriginal");
  $("quick-tip").textContent = tr(!st.capturing ? "tipCapture" : st.failSafe ? "tipFailSafe" : !st.modelLoaded ? "tipLoadModel"
    : st.karaokeFallback ? "karaokeLiteRetry" : isOn ? "tipSwitchOff" : "tipSwitchOn", activeTool);
  ui.btnReplayOrig.setAttribute("aria-pressed", String(st.replaying === "orig"));
  ui.btnReplayProc.setAttribute("aria-pressed", String(st.replaying === "proc"));
  if (!isOn || st.replaying) releaseCompare();
  ui.btnCompare.disabled = !isOn || !!st.replaying;
  ui.btnReplayProc.disabled = !st.capturing;
  ui.btnReplayOrig.disabled = !st.capturing;
  ui.btnBackLive.classList.toggle("hidden", !st.replaying);

  // Meters & 60fps Dual Waveform Visualizer targets (zero audio buffer copies)
  const t = st.telemetry;
  const inNorm = rmsToNorm(Math.max(t.rmsIn || 0, (t.peakIn || 0) * 0.65));
  const outNorm = rmsToNorm(Math.max(t.rmsOut || 0, (t.peakOut || 0) * 0.65));
  waveTargetIn = inNorm;
  waveTargetOut = outNorm;
  ui.lblDbIn.textContent = rmsToDbLabel(t.rmsIn);
  ui.lblDbOut.textContent = rmsToDbLabel(t.rmsOut);
  ui.meterIn.style.width = `${(inNorm * 100).toFixed(1)}%`;
  ui.meterOut.style.width = `${(outNorm * 100).toFixed(1)}%`;
  kickWaveformLoop();

  // Honest Separated Telemetry (Plan v2 P0.1)
  ui.telBackend.textContent =
    t.provider !== "-"
      ? `${t.provider.toUpperCase()} ${t.precision.toUpperCase()}${t.gpuResidentState ? " · GPU-State" : ""}`
      : "-";
  ui.telDelay.textContent = t.algorithmicDelayMs ? `${t.algorithmicDelayMs.toFixed(1)} ms` : "-";
  ui.telInfer.textContent = t.hopP50Ms ? `${t.hopP50Ms.toFixed(2)} ms` : "-";
  ui.telBuf.textContent = st.capturing ? `${t.bufferMs.toFixed(1)} ms` : "-";
  ui.telUnder.textContent = String(t.underruns || 0);
  if (t.provider === "wasm" && st.modelLoaded?.wasmThreads) {
    ui.telBackend.textContent += " · " + st.modelLoaded.wasmThreads + "T";
  }
  $("tel-path").textContent = isOn && t.pathMs ? "~" + t.pathMs + " ms" : "–";
  $("tel-tail").textContent = t.sessionP99 ? t.sessionP99.toFixed(2) + " ms" : "–";
  $("tel-drops").textContent = String(t.droppedBlocks || 0);
  ui.telLim.textContent = `${(t.limDb || 0).toFixed(1)} dB`;

  ui.telRtf.textContent = t.rtf ? `${t.rtf.toFixed(2)}x` : "-";
  ui.telRtf.className =
    "tel-v mono " + (!t.rtf ? "" : t.rtf <= 0.65 ? "good" : t.rtf <= 0.85 ? "warn" : "bad");

  if (st.karaokeFallback) {
    ui.telBackend.textContent = tr("karaokeLite");
    ui.telDelay.textContent = "–";
  }
  const warning = explain(st.lastError) || (t.overloadWarning ? tr("highLoad") : "");
  const cpu = (st.modelLoaded?.provider || t.provider) === "wasm";
  const needsGpuHelp = desktopLinux && (st.modelLoaded ? cpu : st.deviceInfo?.webgpu === false);
  $("gpu-help").hidden = !needsGpuHelp;
  $("open-gpu-help").hidden = !(needsGpuHelp && cpu &&
    (t.overloadWarning || st.lastError?.includes("errorOverloaded")));
  if (warning !== engineNotice && !pendingModel) {
    if (warning || ui.alertBox.textContent === engineNotice) showAlert(warning);
    engineNotice = warning;
  }
  if (previous?.deviceInfo?.webgpu !== st.deviceInfo?.webgpu || !previous) renderDeviceInfo(st.deviceInfo);
  if (previous?.modelLoaded?.id !== st.modelLoaded?.id) {
    renderModelDrawer();
    if (st.modelLoaded?.id && !sandboxInput) labModel.value = st.modelLoaded.id;
  }
  renderTseState(st.tse);
  renderCacheBadges();
}

function setModeTab(mode) {
  if (mode !== currentMode) {
    releaseCompare();
    if (currentMode === "sandbox") stopSandboxPlayback(false);
    if (!pendingModel && !engineNotice) showAlert("");
    if (currentState?.replaying) offscreenRpc({ type: "back_to_live" });
  }
  document.body.classList.toggle("files", mode === "sandbox");
  currentMode = mode;
  for (const btn of ui.modeTabs) {
    const active = btn.dataset.mode === mode;
    btn.tabIndex = active ? 0 : -1;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", String(active));
  }
  ui.panelVoiceClean.classList.toggle("hidden", mode !== "voice_clean");
  ui.panelMusicSep.classList.toggle("hidden", mode !== "music_sep");
  ui.panelVoiceLock.classList.toggle("hidden", mode !== "voice_lock");
  ui.panelSandbox.classList.toggle("hidden", mode !== "sandbox");
}

async function downloadCatalogModel(modelId) {
  const entry = getModelEntry(modelId);
  if (!entry) throw new Error(`Unknown model: ${modelId}`);
  const preferFp16 = !!currentState?.deviceInfo?.shaderF16;
  const prec = preferFp16 && entry.remoteUrls?.fp16 ? "fp16" : entry.remoteUrls?.fp32 ? "fp32" : "fp16";
  const url = entry.remoteUrls?.[prec];
  const expectedSha256 = entry.sha256?.[prec] || null;
  if (!url) throw new Error(`No remote Hugging Face URL configured for ${modelId}`);

  if (!cachedMap.has(modelId)) {
    showAlert(tr("downloading", `${entry.shortName} (${prec.toUpperCase()})`));
    await downloadAndCacheModel(modelId, url, {
      expectedSha256,
      precision: prec,
      onProgress: ({ loaded, total, pct }) => {
        const mb = (loaded / 1048576).toFixed(1);
        const totMb = total > 0 ? ` / ${(total / 1048576).toFixed(1)} MB` : " MB";
        showAlert(tr("downloadingShare", `${entry.shortName} (${prec.toUpperCase()})`, pct, mb + totMb));
      },
    });
  }

  if (entry.requiresSpeakerEncoder && !cachedMap.has(CAMPP_SPEAKER_ENCODER.id)) {
    showAlert(tr("downloading", CAMPP_SPEAKER_ENCODER.name));
    await downloadAndCacheModel(CAMPP_SPEAKER_ENCODER.id, CAMPP_SPEAKER_ENCODER.url, {
      expectedSha256: CAMPP_SPEAKER_ENCODER.sha256,
      precision: "fp32",
      onProgress: ({ loaded, total, pct }) => {
        const mb = (loaded / 1048576).toFixed(1);
        const totMb = total > 0 ? ` / ${(total / 1048576).toFixed(1)} MB` : " MB";
        showAlert(tr("downloadingShare", "CAM++", pct, mb + totMb));
      },
    });
  }

  await refreshCacheList();
  showAlert("");
}

async function activateModel(modelId, forFile = false) {
  const entry = getModelEntry(modelId);
  if (!entry || pendingModel || (sandboxBusy && !forFile)) return false;
  pendingModel = modelId;
  renderCacheBadges();
  try {
    const needsEncoder = entry.requiresSpeakerEncoder && !cachedMap.has(CAMPP_SPEAKER_ENCODER.id);
    if (currentState?.modelLoaded?.id !== modelId || needsEncoder) {
      if (!cachedMap.has(modelId) || needsEncoder) {
        if (!entry.remoteUrls?.fp16 && !entry.remoteUrls?.fp32) {
          pendingImportModelId = modelId;
          ui.fileImport.click();
          return false;
        }
        await downloadCatalogModel(modelId);
      }
      showAlert(tr("loadingModel", entry.shortName));
      const loaded = await offscreenRpc({ type: "load_model", modelId });
      if (!loaded?.ok) throw Error(loaded?.error || tr("couldNotLoad"));
      renderState(loaded.state);
    }
    const enabled = !forFile && !!currentState?.capturing &&
      (entry.kind !== "tse" || currentState.tse?.enrolled || currentState.tse?.modeSign === 0);
    const resp = await offscreenRpc({ type: "set_params", mode: entry.mode, enabled, resetFailSafe: true });
    if (!resp?.ok) throw Error(resp?.error || tr("couldNotSet"));
    if (entry.kind === "se") ui.selSeModel.value = modelId;
    renderState(resp.state);
    showAlert("");
    return true;
  } catch (err) {
    showAlert(tr("couldNotPrepare", entry.shortName, explain(err)));
    return false;
  } finally {
    pendingModel = null;
    renderCacheBadges();
    if (currentState?.tse) renderTseState(currentState.tse);
  }
}

// --- Local file helpers ---
const MAX_FILE_SECONDS = 600; // about 700 MB of memory for a stereo song with both stems
const MAX_DECODE_SECONDS = 1800;
const MAX_FILE_BYTES = 2 ** 30; // a video has to fit in memory before Chrome can take the sound out of it
const SEGMENT_SECONDS = 5; // short enough for steady progress and a quick Cancel

function clock(seconds) {
  const s = Math.floor(seconds);
  return Math.floor(s / 60) + ":" + String(s % 60).padStart(2, "0");
}

/** Length of a sound or video file without decoding it, or NaN when Chrome cannot tell. */
function readDuration(file) {
  return new Promise((resolve) => {
    const probe = new Audio();
    const url = URL.createObjectURL(file);
    const done = (value) => {
      clearTimeout(timer);
      probe.onloadedmetadata = probe.ondurationchange = probe.onerror = null;
      probe.removeAttribute("src");
      URL.revokeObjectURL(url);
      resolve(value);
    };
    const timer = setTimeout(() => done(NaN), 10000);
    probe.preload = "metadata";
    probe.onloadedmetadata = () => {
      if (Number.isFinite(probe.duration)) return done(probe.duration);
      // Recordings made in a browser do not state their length. Jumping past the end makes Chrome find it.
      probe.ondurationchange = () => { if (Number.isFinite(probe.duration)) done(probe.duration); };
      probe.currentTime = 1e9;
    };
    probe.onerror = () => done(NaN);
    probe.src = url;
  });
}

async function decodeAudioFile(file, maxSeconds) {
  const arr = await file.arrayBuffer();
  const ctx = new AudioContext();
  try {
    const decoded = await ctx.decodeAudioData(arr);
    const { sampleRate, numberOfChannels: channels } = decoded;
    const length = Math.min(decoded.length, Math.round(maxSeconds * sampleRate));
    const truncated = decoded.length > length;
    let buffer = decoded;
    if (truncated || channels > 2) {
      buffer = new AudioBuffer({ length, numberOfChannels: Math.min(2, channels), sampleRate });
      for (let c = 0; c < buffer.numberOfChannels; c++) {
        buffer.copyToChannel(decoded.getChannelData(c).subarray(0, length), c);
      }
    }
    const left = buffer.getChannelData(0);
    return {
      name: file.name,
      sampleRate,
      channels,
      duration: +(length / sampleRate).toFixed(2),
      truncated,
      buffer,
      left,
      right: buffer.numberOfChannels > 1 ? buffer.getChannelData(1) : left,
    };
  } finally {
    await ctx.close().catch(() => {});
  }
}

// Chrome limits each message to 64 MiB, so the file goes out in short segments.
// The model keeps its state between them, so the joins are seamless. Returns null when cancelled.
async function processFile(input, onProgress) {
  const call = async (payload) => {
    const resp = await offscreenRpc(payload);
    if (!resp?.ok) throw new Error(resp?.error || tr("processingFailed"));
    return resp.data;
  };
  const left = input.buffer.getChannelData(0);
  const right = input.buffer.numberOfChannels > 1 ? input.buffer.getChannelData(1) : null;
  const info = await call({ type: "file_begin", sampleRate: input.sampleRate });
  const stereo = info.kind === "sep";
  const options = {
    length: Math.round((left.length * info.sampleRate) / input.sampleRate),
    numberOfChannels: stereo ? 2 : 1,
    sampleRate: info.sampleRate,
  };
  const a = new AudioBuffer(options);
  const b = new AudioBuffer(options);
  const segment = Math.round(SEGMENT_SECONDS * input.sampleRate);
  let written = 0;
  let stats = null;
  for (let from = 0; from < left.length; from += segment) {
    if (fileCancelled) {
      await call({ type: "file_cancel" });
      return null;
    }
    const to = Math.min(left.length, from + segment);
    stats = await call({
      type: "file_push",
      left_b64: packPcm16Base64(left.subarray(from, to)),
      right_b64: right && packPcm16Base64(right.subarray(from, to)),
      last: to === left.length,
    });
    const aL = unpackPcm16Base64(stats.aL_b64);
    a.copyToChannel(aL, 0, written);
    b.copyToChannel(unpackPcm16Base64(stats.bL_b64), 0, written);
    if (stereo) {
      a.copyToChannel(unpackPcm16Base64(stats.aR_b64), 1, written);
      b.copyToChannel(unpackPcm16Base64(stats.bR_b64), 1, written);
    }
    written += aL.length;
    onProgress(to / input.sampleRate);
  }
  return { ...info, a, b, stepMs: stats.stepMs, maxComplementErr: stats.maxComplementErr };
}

function updatePosition(seconds) {
  sandboxPosition = seconds;
  ui.sandboxProgFill.value = seconds;
  paintRange(ui.sandboxProgFill);
  ui.sandboxTime.textContent = clock(seconds);
}

function stopSandboxPlayback(reset = true) {
  sandboxRevision++;
  if (reset) updatePosition(0);
  if (sandboxProgRaf) {
    cancelAnimationFrame(sandboxProgRaf);
    sandboxProgRaf = 0;
  }
  for (const s of [sandboxSrcA, sandboxSrcB]) {
    if (s) {
      try {
        s.onended = null;
        s.stop();
        s.disconnect();
      } catch (_) {}
    }
  }
  sandboxSrcA = null;
  sandboxSrcB = null;
  sandboxGainA = null;
  sandboxGainB = null;
  sandboxPlaying = false;
  ui.btnSandboxPlay.textContent = tr("play");
}

function updateSandboxGains(initial = false) {
  if (!sandboxGainA || !sandboxGainB || !sandboxResult) return;
  const now = sandboxAudioCtx ? sandboxAudioCtx.currentTime : 0;
  let gA = 1.0;
  let gB = 0.0;
  if (sandboxResult.kind === "sep") {
    if (sandboxListenMode === "karaoke") {
      gA = 0.0;
      gB = 1.0;
    } else if (sandboxListenMode === "acapella") {
      gA = 1.0;
      gB = 0.0;
    } else if (sandboxListenMode === "mix") {
      gA = Number(labVocals.value) / 100;
      gB = Number(labMusic.value) / 100;
    } else {
      // original = vocals + accomp
      gA = 1.0;
      gB = 1.0;
    }
  } else {
    if (sandboxListenMode === "original") {
      gA = 0.0;
      gB = 1.0;
    } else {
      gA = 1.0;
      gB = 0.0;
    }
  }
  if (initial) {
    sandboxGainA.gain.value = gA;
    sandboxGainB.gain.value = gB;
  } else {
    sandboxGainA.gain.setTargetAtTime(gA, now, 0.008);
    sandboxGainB.gain.setTargetAtTime(gB, now, 0.008);
  }
}

async function startSandboxPlayback() {
  if (!sandboxResult) return;
  stopSandboxPlayback(false);
  const revision = sandboxRevision;
  if (!sandboxAudioCtx || sandboxAudioCtx.state === "closed") {
    sandboxAudioCtx = new AudioContext({ sampleRate: sandboxResult.sampleRate });
  }
  if (sandboxAudioCtx.state === "suspended") await sandboxAudioCtx.resume();

  if (revision !== sandboxRevision || currentMode !== "sandbox") return;
  sandboxSrcA = sandboxAudioCtx.createBufferSource();
  sandboxSrcB = sandboxAudioCtx.createBufferSource();
  sandboxSrcA.buffer = sandboxResult.a;
  sandboxSrcB.buffer = sandboxResult.b;

  sandboxGainA = sandboxAudioCtx.createGain();
  sandboxGainB = sandboxAudioCtx.createGain();
  sandboxSrcA.connect(sandboxGainA).connect(sandboxAudioCtx.destination);
  sandboxSrcB.connect(sandboxGainB).connect(sandboxAudioCtx.destination);

  updateSandboxGains(true);

  const dur = sandboxResult.a.duration;
  const offset = sandboxPosition < dur ? sandboxPosition : 0;
  const when = sandboxAudioCtx.currentTime;
  sandboxPlayStart = when - offset;
  sandboxPlaying = true;
  ui.btnSandboxPlay.textContent = tr("pause");

  sandboxSrcA.onended = () => {
    if (sandboxPlaying) stopSandboxPlayback();
  };
  sandboxSrcA.start(when, offset);
  sandboxSrcB.start(when, offset);

  const tick = () => {
    if (!sandboxPlaying || !sandboxAudioCtx) return;
    const elapsed = Math.min(dur, Math.max(0, sandboxAudioCtx.currentTime - sandboxPlayStart));
    updatePosition(elapsed);
    sandboxProgRaf = requestAnimationFrame(tick);
  };
  sandboxProgRaf = requestAnimationFrame(tick);
}

function downloadWavFile(left, right, sampleRate, fileName) {
  const wavBuf = encodeWavPcm16(left, right, sampleRate);
  const blob = new Blob([wavBuf], { type: "audio/wav" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = fileName;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}

function renderSandboxControls() {
  if (!sandboxResult) {
    ui.sandboxPlayer.classList.add("hidden");
    return;
  }
  ui.sandboxPlayer.classList.remove("hidden");
  const isSep = sandboxResult.kind === "sep";
  drawFileWave();
  $("lab-mixer").hidden = !isSep;
  ui.sandboxProgFill.max = String(sandboxResult.a.duration);
  if (sandboxResult.kind === "preview") {
    ui.sandboxAbBtns.replaceChildren();
    ui.sandboxExportBtns.replaceChildren();
    return;
  }
  const modes = isSep
    ? [
        { id: "karaoke", label: tr("karaoke") },
        { id: "acapella", label: tr("vocals") },
        { id: "mix", label: tr("mix") },
        { id: "original", label: tr("original") },
      ]
    : [
        { id: "clean", label: tr("processed") },
        { id: "original", label: tr("original") },
      ];
  if (!modes.some((m) => m.id === sandboxListenMode)) sandboxListenMode = modes[0].id;

  ui.sandboxAbBtns.innerHTML = modes
    .map(
      (m) =>
        `<button class="btn-chip ${m.id === sandboxListenMode ? "active-chip" : ""}" aria-pressed="${m.id === sandboxListenMode}" data-sb-mode="${m.id}">${m.label}</button>`
    )
    .join("");

  ui.sandboxExportBtns.innerHTML = isSep
    ? `<button class="btn-chip accent" data-sb-exp="mix">${tr("saveMix")}</button>
       <button class="btn-chip" data-sb-exp="vocals">${tr("saveVocals")}</button>
       <button class="btn-chip" data-sb-exp="accomp">${tr("saveMusic")}</button>`
    : `<button class="btn-chip accent" data-sb-exp="clean">${tr("saveWav")}</button>`;
}

// --- Event Wiring ---
ui.modeTabs.forEach((btn, index) => {
  btn.addEventListener("click", () => setModeTab(btn.dataset.mode));
  btn.addEventListener("keydown", (e) => {
    const n = ui.modeTabs.length;
    const dest = { ArrowRight:(index+1)%n, ArrowLeft:(index+n-1)%n, Home:0, End:n-1 }[e.key];
    if (dest === undefined) return;
    e.preventDefault();
    ui.modeTabs[dest].focus();
    ui.modeTabs[dest].click();
  });
});

ui.btnApplyOpt.addEventListener("click", async () => {
  optDismissed = true;
  await storageSet(OPT_STORAGE_KEY, "1");
  ui.optCard.classList.add("hidden");
  const rec = currentState?.deviceInfo?.recommended;
  if (rec?.voiceCleanModelId) {
    ui.selSeModel.value = rec.voiceCleanModelId;
    renderCacheBadges();
    setModeTab("voice_clean");
    ui.drawer.close();
  }
});

ui.btnDismissOpt.addEventListener("click", async () => {
  optDismissed = true;
  await storageSet(OPT_STORAGE_KEY, "1");
  ui.optCard.classList.add("hidden");
});

ui.btnShowOpt.addEventListener("click", () => {
  optDismissed = false;
  if (currentState?.deviceInfo) renderOptimizerCard(currentState.deviceInfo, true);
  ui.optCard.scrollIntoView({block:"nearest"});
});

ui.btnCapture.addEventListener("click", async () => {
  showAlert("");
  releaseCompare();
  ui.btnCapture.disabled = true;
  const resp = await bgRpc({ type: "capture_active_tab" });
  ui.btnCapture.disabled = false;
  if (!resp?.ok) {
    showAlert(resp?.error?.includes("has not been invoked")
      ? tr("clickToolbar")
      : explain(resp?.error) || tr("couldNotCapture"));
    return;
  }
  if (resp.tabTitle) ui.tabTitle.textContent = resp.tabTitle;
  renderState(resp.state);
});

ui.btnStop.addEventListener("click", async () => {
  releaseCompare();
  const resp = await bgRpc({ type: "stop_capture" });
  showAlert(resp?.ok ? "" : explain(resp?.error) || tr("couldNotStop"));
  if (resp?.state) renderState(resp.state);
});

ui.btnTryLite.addEventListener("click", async () => {
  const resp = await offscreenRpc({ type: "try_karaoke_lite" });
  if (resp?.state) renderState(resp.state);
  else if (resp?.error) showAlert(explain(resp.error));
});

ui.btnPower.addEventListener("click", async () => {
  if (!currentState) return;
  const next = currentState.failSafe || !currentState.enabled;
  const resp = await offscreenRpc({ type: "set_params", enabled: next, resetFailSafe: true });
  if (resp?.state) renderState(resp.state);
});

ui.selSeModel.addEventListener("change", () => renderCacheBadges());

ui.rngWet.addEventListener("input", () => {
  const v = Number(ui.rngWet.value);
  ui.valWet.textContent = `${v}%`;
  offscreenRpc({ type: "set_params", wet: v / 100 });
});

ui.btnLoadSe.addEventListener("click", () => activateModel(ui.selSeModel.value));
ui.btnLoadSep.addEventListener("click", () => activateModel("sep_base_48k_b8"));
ui.btnLoadTse.addEventListener("click", () => activateModel("tse_base_16k_b8"));

const SEP_PRESETS = {
  karaoke: { vocals: 0, music: 100 },
  acapella: { vocals: 100, music: 0 },
  dialogue: { vocals: 135, music: 40 },
  balanced: { vocals: 100, music: 100 },
};

function applySepSliders(vPct, mPct, presetName = "custom") {
  ui.rngVocals.value = String(vPct);
  ui.rngMusic.value = String(mPct);
  ui.valVocals.textContent = `${vPct}%`;
  ui.valMusic.textContent = `${mPct}%`;
  [ui.rngVocals, ui.rngMusic].forEach(paintRange);
  offscreenRpc({
    type: "set_params",
    sepPreset: presetName,
    vocalGain: vPct / 100,
    musicGain: mPct / 100,
  });
  if (sandboxPlaying && sandboxResult?.kind === "sep" && sandboxListenMode === "mix") {
    updateSandboxGains();
  }
}

ui.presetBtns.forEach((btn) => {
  btn.addEventListener("click", () => {
    ui.presetBtns.forEach((b) => b.classList.toggle("active", b === btn));
    const p = SEP_PRESETS[btn.dataset.preset];
    if (p) applySepSliders(p.vocals, p.music, btn.dataset.preset);
  });
});

ui.rngVocals.addEventListener("input", () => {
  ui.presetBtns.forEach((b) => b.classList.remove("active"));
  applySepSliders(Number(ui.rngVocals.value), Number(ui.rngMusic.value), "custom");
});

ui.rngMusic.addEventListener("input", () => {
  ui.presetBtns.forEach((b) => b.classList.remove("active"));
  applySepSliders(Number(ui.rngVocals.value), Number(ui.rngMusic.value), "custom");
});

// --- Phase P3 Voice Lock Enrollment & Controls ---
ui.btnTseGrab.addEventListener("click", async () => {
  showAlert("");
  const resp = await offscreenRpc({ type: "tse_grab_sample" });
  if (!resp?.ok) {
    showAlert(explain(resp?.error) || tr("couldNotSample"));
    return;
  }
  renderState(resp.state);
});

ui.btnTseUpload.addEventListener("click", () => ui.fileTseClip.click());

ui.fileTseClip.addEventListener("change", async () => {
  const file = ui.fileTseClip.files?.[0];
  ui.fileTseClip.value = "";
  if (!file) return;
  try {
    showAlert("");
    const dec = await decodeAudioFile(file, VOICE_SAMPLE_SECONDS);
    // Run local QA immediately & forward to offscreen volatile RAM

    if (HAS_CHROME_RUNTIME) {
      const resp = await offscreenRpc({
        type: "tse_set_clip",
        sampleRate: dec.sampleRate,
        source: file.name,
        left_b64: packPcm16Base64(dec.left),
        right_b64: packPcm16Base64(dec.right),
      });
      if (!resp?.ok) throw Error(resp?.error || tr("couldNotUseSample"));
      renderState(resp.state);
      return;
    }
    localTseClip = dec;
    localTseQa = evaluateEnrollmentClip({ left: dec.left, right: dec.right }, dec.sampleRate);
    renderTseState({
      modeSign: localTseMode,
      clipReady: true,
      clipSource: file.name,
      clipSeconds: dec.duration,
      qa: localTseQa,
      enrolled: false,
      tsadProb: 0,
      tsadActive: false,
    });
  } catch (err) {
    showAlert(tr("couldNotOpenSample", explain(err)));
  }
});

ui.btnTseAudition.addEventListener("click", async () => {
  if (HAS_CHROME_RUNTIME) {
    const resp = await offscreenRpc({ type: "tse_audition_clip" });
    if (!resp?.ok) showAlert(explain(resp?.error) || tr("couldNotListen"));
    else if (resp.state) renderState(resp.state);
  } else if (localTseClip) {
    const ctx = new AudioContext({ sampleRate: localTseClip.sampleRate });
    const buf = ctx.createBuffer(2, localTseClip.left.length, localTseClip.sampleRate);
    buf.getChannelData(0).set(localTseClip.left);
    buf.getChannelData(1).set(localTseClip.right);
    const src = ctx.createBufferSource();
    src.buffer = buf;
    src.connect(ctx.destination);
    src.onended = () => ctx.close().catch(() => {});
    src.start();
  }
});

ui.btnTseLock.addEventListener("click", async () => {
  showAlert("");
  if (HAS_CHROME_RUNTIME) {
    if (!currentState?.tse?.modelLoaded && !await activateModel("tse_base_16k_b8")) return;
    ui.btnTseLock.disabled = true;
    ui.btnTseLock.textContent = tr("locking");
    const resp = await offscreenRpc({ type: "tse_lock_voice", modeSign: currentState?.tse?.modeSign ?? localTseMode });
    if (!resp?.ok) {
      renderTseState(currentState?.tse);
      showAlert(explain(resp?.error) || tr("couldNotLock"));
      return;
    }
    renderState(resp.state);
    if (resp.state.capturing && !resp.state.enabled) {
      await offscreenRpc({ type: "set_params", enabled: true, resetFailSafe: true });
    }
  }
});

async function clearVoiceprintAction() {
  if (localTseClip) {
    localTseClip.left.fill(0);
    localTseClip.right.fill(0);
    localTseClip = null;
  }
  localTseQa = null;
  if (HAS_CHROME_RUNTIME) {
    const resp = await offscreenRpc({ type: "tse_clear_voiceprint" });
    if (resp?.state) renderState(resp.state);
  } else {
    renderTseState({ modeSign: localTseMode, clipReady: false, qa: null, enrolled: false, tsadProb: 0, tsadActive: false });
  }
}

ui.btnTseClear.addEventListener("click", clearVoiceprintAction);
ui.btnClearVoiceDrawer.addEventListener("click", async () => {
  await clearVoiceprintAction();
  showAlert(tr("voiceCleared"));
});

ui.tseModeBtns.forEach((btn) => {
  btn.addEventListener("click", async () => {
    const modeSign = Number(btn.dataset.tseMode);
    localTseMode = modeSign;
    ui.tseTsadLabel.textContent = lightLabel(modeSign);
    if (HAS_CHROME_RUNTIME) {
      const resp = await offscreenRpc({ type: "tse_set_mode", modeSign });
      if (resp?.state) renderState(resp.state);
    } else {
      renderTseState({
        ...(currentState?.tse || {}),
        modeSign,
      });
    }
  });
});

// --- Local Audio Sandbox Tester ---
function drawFileWave() {
  const canvas = $("lab-wave");
  const ctx = canvas.getContext("2d");
  const {width, height} = canvas;
  ctx.clearRect(0, 0, width, height);
  const raw = sandboxListenMode === "original";
  const { a: bufA, b: bufB, kind } = sandboxResult;
  const aL = bufA.getChannelData(0);
  const bL = bufB.getChannelData(0);
  const levels = new Float32Array(width / 6);
  let a = raw ? 0 : 1, b = raw ? 1 : 0;
  if (kind === "sep") {
    a = sandboxListenMode === "mix" ? Number(labVocals.value)/100 : Number(sandboxListenMode !== "karaoke");
    b = sandboxListenMode === "mix" ? Number(labMusic.value)/100 : Number(sandboxListenMode !== "acapella");
  }
  let peak = .01;
  // Sample long files sparsely. The mixer redraws this on every slider move.
  const stride = Math.max(1, Math.floor(aL.length / levels.length / 2000));
  for (let i=0; i<levels.length; i++) {
    const end = Math.floor((i+1)*aL.length/levels.length);
    for (let j=Math.floor(i*aL.length/levels.length); j<end; j+=stride) {
      levels[i] = Math.max(levels[i], Math.abs(a*aL[j]+b*bL[j]));
    }
    peak = Math.max(peak, levels[i]);
  }
  ctx.fillStyle = raw ? "#cfbaff" : "#88efd0";
  levels.forEach((value, i) => {
    const h = Math.max(2, Math.pow(value/peak, .75)*(height-24));
    ctx.fillRect(i*6+1, (height-h)/2, 4, h);
  });
}

function previewInput() {
  if (!sandboxInput) return;
  const { buffer, sampleRate } = sandboxInput;
  sandboxListenMode = "original";
  sandboxResult = {kind:"preview", sampleRate, a:buffer, b:buffer};
  renderSandboxControls();
}

function invalidateFileResult() {
  stopSandboxPlayback();
  sandboxResult = null;
  ui.sandboxPlayer.classList.add("hidden");
}

labModel.addEventListener("change", () => {
  invalidateFileResult();
  previewInput();
  ui.sandboxStatus.textContent = "";
  renderCacheBadges();
});

function refuseFile(...message) {
  ui.sandboxFileName.textContent = tr("chooseAnother");
  ui.sandboxFileMeta.textContent = tr("fileTypes");
  ui.sandboxStatus.textContent = tr(...message);
}

async function handleSandboxFile(file) {
  if (!file || sandboxBusy) return;
  const revision = ++decodeRevision;
  invalidateFileResult();
  sandboxInput = null;
  renderCacheBadges();
  ui.sandboxStatus.classList.remove("hidden");
  ui.sandboxStatus.textContent = tr("openingFile");
  if (file.size > MAX_FILE_BYTES) return refuseFile("fileTooBig", MAX_FILE_BYTES / 2 ** 30);
  try {
    const seconds = await readDuration(file);
    if (revision !== decodeRevision) return;
    if (seconds > MAX_DECODE_SECONDS) return refuseFile("fileTooLong", Math.round(seconds / 60), MAX_DECODE_SECONDS / 60);
    const dec = await decodeAudioFile(file, MAX_FILE_SECONDS);
    if (revision !== decodeRevision) return;
    sandboxInput = dec;
    previewInput();
    ui.sandboxFileName.textContent = dec.name;
    ui.sandboxFileMeta.textContent = `${clock(dec.duration)} · ${dec.sampleRate / 1000} kHz · ${dec.channels}ch${dec.truncated ? ` (${tr("firstMinutes", MAX_FILE_SECONDS / 60)})` : ""}`;
    ui.sandboxStatus.textContent = "";
  } catch {
    if (revision !== decodeRevision) return;
    refuseFile(file.type.startsWith("video/") ? "videoSilent" : "fileUnreadable");
  }
  renderCacheBadges();
}

ui.sandboxDrop.addEventListener("click", () => ui.fileSandbox.click());
ui.sandboxDrop.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    ui.fileSandbox.click();
  }
});
ui.sandboxDrop.addEventListener("dragover", (e) => {
  e.preventDefault();
  ui.sandboxDrop.classList.add("dragover");
});
ui.sandboxDrop.addEventListener("dragleave", () => ui.sandboxDrop.classList.remove("dragover"));
ui.sandboxDrop.addEventListener("drop", (e) => {
  e.preventDefault();
  ui.sandboxDrop.classList.remove("dragover");
  const file = e.dataTransfer?.files?.[0];
  if (file) handleSandboxFile(file);
});
ui.fileSandbox.addEventListener("change", () => {
  const file = ui.fileSandbox.files?.[0];
  ui.fileSandbox.value = "";
  if (file) handleSandboxFile(file);
});

ui.btnSandboxRun.addEventListener("click", async () => {
  if (sandboxBusy) {
    fileCancelled = true;
    renderCacheBadges();
    return;
  }
  if (!sandboxInput) return;
  const id = labModel.value;
  if (currentState?.capturing && currentState.modelLoaded?.id !== id) {
    showAlert(tr("stopBeforeSwitch"));
    return;
  }
  if (getModelEntry(id)?.kind === "tse" && currentState?.tse?.modeSign !== 0 && !currentState?.tse?.enrolled) {
    showAlert(tr("sampleFirst"));
    return;
  }
  sandboxBusy = true;
  fileCancelled = false;
  showAlert("");
  invalidateFileResult();
  renderCacheBadges();
  ui.sandboxStatus.classList.remove("hidden");
  ui.sandboxStatus.textContent = tr("preparingModel");
  try {
    if (currentState?.modelLoaded?.id !== id && !await activateModel(id, true)) {
      ui.sandboxStatus.textContent = tr("modelUnavailable");
      return;
    }
    const total = clock(sandboxInput.duration);
    const showProgress = (seconds) => {
      ui.sandboxStatus.textContent = tr("processedOf", clock(seconds), total);
    };
    showProgress(0);
    const d = fileCancelled ? null : await processFile(sandboxInput, showProgress);
    if (!d) {
      ui.sandboxStatus.textContent = tr("cancelled");
      return;
    }
    if (d.modelId !== id) throw Error(tr("modelChanged"));
    sandboxResult = { kind: d.kind, modelId: d.modelId, sampleRate: d.sampleRate, a: d.a, b: d.b };
    sandboxListenMode = d.kind === "sep" ? "karaoke" : "clean";
    const seconds = d.stepMs / 1000;
    const compNote = d.kind === "sep" ? ` · compErr ${d.maxComplementErr.toExponential(1)}` : "";
    ui.sandboxStatus.textContent = tr("doneIn", clock(d.a.duration), seconds.toFixed(1), (seconds / d.a.duration).toFixed(3),
      `${d.provider.toUpperCase()} ${d.precision.toUpperCase()}${compNote}`);
    renderSandboxControls();
  } catch (err) {
    ui.sandboxStatus.textContent = tr("errorLine", explain(err));
  } finally {
    if (!sandboxResult) previewInput();
    sandboxBusy = false;
    renderCacheBadges();
  }
});

ui.sandboxAbBtns.addEventListener("click", (e) => {
  const btn = e.target.closest("button[data-sb-mode]");
  if (!btn) return;
  setFileMix(btn.dataset.sbMode);
});

function setFileMix(mode) {
  sandboxListenMode = mode;
  drawFileWave();
  for (const btn of ui.sandboxAbBtns.children) {
    const selected = btn.dataset.sbMode === mode;
    btn.classList.toggle("active-chip", selected);
    btn.setAttribute("aria-pressed", String(selected));
  }
  updateSandboxGains();
}
for (const slider of [labVocals, labMusic]) {
  slider.addEventListener("input", () => {
    slider.parentElement.querySelector("output").textContent = slider.value + "%";
    setFileMix("mix");
  });
}
ui.btnSandboxPlay.addEventListener("click", () => {
  if (sandboxPlaying) stopSandboxPlayback(false);
  else startSandboxPlayback().catch(err => showAlert(err.message));
});
ui.sandboxProgFill.addEventListener("input", () => {
  updatePosition(Number(ui.sandboxProgFill.value));
  if (sandboxPlaying) startSandboxPlayback().catch(err => showAlert(err.message));
});

ui.sandboxExportBtns.addEventListener("click", (e) => {
  const btn = e.target.closest("button[data-sb-exp]");
  if (!btn || !sandboxResult || sandboxResult.kind === "preview" || !sandboxInput) return;
  const stem = sandboxInput.name.replace(/\.[^.]+$/, "");
  const exp = btn.dataset.sbExp;
  const { a, b, sampleRate } = sandboxResult;
  const save = (buffer, suffix) => {
    const left = buffer.getChannelData(0);
    const right = buffer.numberOfChannels > 1 ? buffer.getChannelData(1) : left;
    downloadWavFile(left, right, sampleRate, `${stem}_${suffix}.wav`);
  };
  if (exp === "clean") save(a, "harmochrono_clean");
  else if (exp === "vocals") save(a, "vocals");
  else if (exp === "accomp") save(b, "accompaniment");
  else if (exp === "mix") {
    const vg = Number(labVocals.value) / 100;
    const mg = Number(labMusic.value) / 100;
    const mix = new AudioBuffer({ length: a.length, numberOfChannels: 2, sampleRate });
    for (let c = 0; c < 2; c++) {
      const voc = a.getChannelData(c);
      const acc = b.getChannelData(c);
      const out = mix.getChannelData(c);
      for (let i = 0; i < out.length; i++) out[i] = Math.max(-0.995, Math.min(0.995, vg * voc[i] + mg * acc[i]));
    }
    save(mix, "harmochrono_mix");
  }
});

// --- Hold to Compare (mouse + touch + Spacebar) ---
function setCompare(holding) {
  ui.btnCompare.classList.toggle("holding", holding);
  ui.btnCompare.textContent = tr(holding ? "playingOriginal" : "holdOriginal");
  offscreenRpc({ type: "set_params", compareOriginal: holding });
}

function releaseCompare() {
  if (ui.btnCompare.classList.contains("holding")) setCompare(false);
}
ui.btnCompare.addEventListener("pointerdown", e => {
  if (e.button !== 0 || ui.btnCompare.disabled) return;
  ui.btnCompare.setPointerCapture(e.pointerId);
  setCompare(true);
});
for (const event of ["pointerup", "pointercancel", "lostpointercapture", "blur"]) {
  ui.btnCompare.addEventListener(event, releaseCompare);
}
window.addEventListener("blur", releaseCompare);
window.addEventListener("pagehide", releaseCompare);
document.addEventListener("visibilitychange", () => {
  if (document.hidden) releaseCompare();
});
window.addEventListener("keydown", (e) => {
  if (ui.drawer.open || currentMode === "sandbox" || ui.btnCompare.disabled) return;
  if ((e.code === "Space" || (e.key === "Enter" && e.target === ui.btnCompare)) &&
      (e.target === document.body || e.target === ui.btnCompare)) {
    e.preventDefault();
    if (!e.repeat) setCompare(true);
  }
});
window.addEventListener("keyup", (e) => {
  if (e.code === "Space" || e.key === "Enter") releaseCompare();
});

// 5-Second Volatile Replay
ui.btnReplayProc.addEventListener("click", () => offscreenRpc({ type: "replay_last", which: "proc" }));
ui.btnReplayOrig.addEventListener("click", () => offscreenRpc({ type: "replay_last", which: "orig" }));
ui.btnBackLive.addEventListener("click", () => offscreenRpc({ type: "back_to_live" }));

// Manual Reset State icon button in Telemetry bar
ui.btnResetState.addEventListener("click", async () => {
  ui.btnResetState.classList.add("spin");
  setTimeout(() => ui.btnResetState.classList.remove("spin"), 500);
  await offscreenRpc({ type: "reset_stream", clearReplay: false });
});

// Model Drawer, 1-Click Local Dev Server Sync & Manual ONNX Import
ui.btnDrawer.addEventListener("click", () => {
  releaseCompare();
  ui.drawer.showModal();
  ui.drawer.scrollTop = 0;
});
ui.btnCloseDrawer.addEventListener("click", () => ui.drawer.close());

function openGpuHelp() {
  const help = $("gpu-help");
  if (help.hidden) return;
  if (!ui.drawer.open) ui.btnDrawer.click();
  help.open = true;
  help.querySelector("summary").focus({ preventScroll: true });
  help.scrollIntoView({ block: "center" });
}
$("open-gpu-help").addEventListener("click", openGpuHelp);
$("copy-gpu-command").addEventListener("click", async ({ currentTarget: button }) => {
  const code = $("gpu-command");
  try {
    await navigator.clipboard.writeText(code.textContent);
    button.textContent = tr("copied");
  } catch {
    window.getSelection().selectAllChildren(code);
    button.textContent = tr("pressCtrlC");
  }
  setTimeout(() => { button.textContent = tr("copyCommand"); }, 1800);
});

// Only show the local loopback dev-server loader in unpacked development builds (auto-hidden on Chrome Web Store).
const devServerDetails = $("dev-server-details");
if (devServerDetails && !globalThis.chrome?.runtime?.getManifest?.().update_url) {
  devServerDetails.hidden = false;
}

ui.btnDevSync.addEventListener("click", async () => {
  const baseUrl = ui.inpDevUrl.value.trim().replace(/\/+$/, "");
  if (!/^https?:\/\/(127\.0\.0\.1|localhost)(:\d+)?$/i.test(baseUrl)) {
    ui.devSyncStatus.textContent = "Dev URL must be a local loopback address (http://127.0.0.1:<port>).";
    return;
  }
  ui.btnDevSync.disabled = true;
  ui.devSyncStatus.textContent = `Connecting to ${baseUrl}/manifest.json...`;
  try {
    const res = await fetch(`${baseUrl}/manifest.json`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const manifest = await res.json();
    const preferFp16 = !!currentState?.deviceInfo?.shaderF16;
    const models = manifest.models || [];
    if (models.length === 0) throw new Error("No qualified models returned by local dev server.");

    let synced = 0;
    for (const item of models) {
      const variant = (preferFp16 && item.variants.fp16) || item.variants.fp32 || item.variants.fp16;
      if (!variant) continue;
      const prec = preferFp16 && item.variants.fp16 ? "fp16" : item.variants.fp32 ? "fp32" : "fp16";
      ui.devSyncStatus.textContent = `Downloading ${item.id} (${prec.toUpperCase()})...`;
      await downloadAndCacheModel(item.id, `${baseUrl}${variant.url}`, {
        expectedSha256: variant.sha256 || null,
        precision: prec,
        onProgress: ({ pct }) => {
          ui.devSyncStatus.textContent = `Syncing ${item.id} (${prec.toUpperCase()}): ${pct}%`;
        },
      });
      synced += 1;
    }
    await refreshCacheList();
    ui.devSyncStatus.textContent = `Synced ${synced} models into IndexedDB with SHA-256 verification!`;
  } catch (err) {
    ui.devSyncStatus.textContent = `Dev sync failed: ${err.message || err}. Start scripts/dev_model_server.mjs first.`;
  } finally {
    ui.btnDevSync.disabled = false;
  }
});

ui.modelList.addEventListener("click", async (e) => {
  const btn = e.target.closest("button[data-act]");
  if (!btn) return;
  const act = btn.dataset.act;
  const id = btn.dataset.id;
  if (act === "download") {
    await activateModel(id);
  } else if (act === "import") {
    pendingImportModelId = id;
    ui.fileImport.click();
  } else if (act === "activate") {
    await activateModel(id);
  } else if (act === "delete") {
    await deleteCachedModel(id);
    await refreshCacheList();
  }
});

ui.fileImport.addEventListener("change", async () => {
  const file = ui.fileImport.files?.[0];
  ui.fileImport.value = "";
  if (!file || !pendingImportModelId) return;
  const targetId = pendingImportModelId;
  pendingImportModelId = null;
  try {
    showAlert(tr("importing", file.name, (file.size / 1048576).toFixed(1)));
    const buf = await file.arrayBuffer();
    const precision = /fp16/i.test(file.name) ? "fp16" : /int8/i.test(file.name) ? "int8" : "fp32";
    await putCachedModel(targetId, buf, { fileName: file.name, precision });
    await refreshCacheList();
    showAlert("");
    await activateModel(targetId);
  } catch (err) {
    showAlert(tr("importFailed", explain(err)));
  }
});

ui.btnMicroBench.addEventListener("click", async () => {
  if (!currentState?.modelLoaded) {
    showAlert(tr("benchFirst"));
    return;
  }
  ui.benchOutput.classList.remove("hidden");
  ui.benchOutput.textContent = tr("benchRunning");
  const resp = await offscreenRpc({ type: "micro_bench", nBlocks: 14 });
  if (!resp?.ok) {
    ui.benchOutput.textContent = tr("benchError", explain(resp?.error));
    return;
  }
  const d = resp.data;
  // Not translated: people paste these lines into bug reports.
  ui.benchOutput.textContent =
    `Model:    ${d.modelId} (${d.provider.toUpperCase()} ${d.precision.toUpperCase()})\n` +
    `Delay:    ${d.algorithmicDelayMs} ms (Block-${d.blockFrames})\n` +
    `Infer:    ${d.hopP50Ms} ms/10ms (block p50 ${d.blockP50Ms} ms · p95 ${d.blockP95Ms} ms)\n` +
    `RTF:      ${d.rtf}x  [${d.tier}]`;
  if (ui.drawer.open && d.provider === "wasm" && d.tier === "NOT_REALTIME") openGpuHelp();
});

ui.btnClearCache.addEventListener("click", async () => {
  await clearAllCachedModels();
  await refreshCacheList();
  showAlert(tr("cacheCleared"));
});

if (HAS_CHROME_RUNTIME && chrome.runtime.onMessage) {
  chrome.runtime.onMessage.addListener((msg) => {
    if (msg?.type === "engine_state" && msg.state) {
      renderState(msg.state);
    }
  });
}

// Initialize Side Panel
(async () => {
  populateSePresets();
  setModeTab("voice_clean");
  optDismissed = (await storageGet(OPT_STORAGE_KEY)) === "1";
  await refreshCacheList();
  kickWaveformLoop();
  if (HAS_CHROME_RUNTIME) {
    try {
      const resp = await offscreenRpc({ type: "get_state" });
      if (resp?.ok && resp.state) renderState(resp.state);
    } catch (err) {
      showAlert(tr("startNote", explain(err)));
    }
  } else {
    // Graceful standalone UI check mode (no console error when opened directly in E2E)
    renderTseState({ modeSign: 1.0, tsadProb: 0, tsadActive: false });
  }
})();
