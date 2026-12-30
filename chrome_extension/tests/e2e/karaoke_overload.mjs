// Use the real offscreen controller and audio worklet. No tab, model or audio device required.
import assert from "node:assert/strict";

let onMessage, processor, worker, node;
let sent = 0, resets = 0, offline = false;
globalThis.chrome = { runtime: {
  getURL: path => path,
  onMessage: { addListener(fn) { onMessage = fn; } },
  sendMessage: async () => {},
} };
globalThis.Worker = class {
  constructor() { worker = this; }
  postMessage({ type, reqId, spec }) {
    if (type === "reset") resets++;
    const ok = !(offline && type === "load_model");
    this.onmessage({ data: { type: "reply", reqId, ok, data: spec, error: "offline" } });
  }
};
globalThis.MessageChannel = class {
  port1 = {};
  port2 = { postMessage() { sent++; } };
};
globalThis.navigator ??= {};
Object.defineProperty(navigator, "mediaDevices", { value: {
  getUserMedia: async () => ({ getAudioTracks: () => [], getTracks: () => [] }),
} });
globalThis.sampleRate = 48000;
globalThis.currentFrame = 0;
globalThis.AudioContext = class {
  sampleRate = 48000;
  audioWorklet = { addModule: async () => {} };
  createMediaStreamSource() { return { connect() {}, disconnect() {} }; }
  async close() {}
};
globalThis.AudioWorkletProcessor = class {
  port = { postMessage() {} };
};
globalThis.registerProcessor = (_, ctor) => { processor = ctor; };
globalThis.AudioWorkletNode = class {
  constructor(ctx, name, options) {
    node = new processor(options);
    this.port = { postMessage: data => node.port.onmessage({ data }) };
    node.port.postMessage = data => this.port.onmessage({ data });
  }
  connect() {}
  disconnect() {}
};
await import("../../audio/worklet_processor.js");
await import("../../offscreen/offscreen.js");

async function send(type, fields = {}) {
  const reply = await new Promise(resolve => onMessage({ target: "offscreen", type, ...fields }, {}, resolve));
  assert.equal(reply.ok, true, reply.error);
  return reply.state;
}
const params = fields => send("set_params", fields);
const overload = () => worker.onmessage({ data: { type: "worker_overload", rtf: 1.982 } });
const tryLite = () => send("try_karaoke_lite");
const left = new Float32Array(128), right = new Float32Array(128);
const outL = new Float32Array(128), outR = new Float32Array(128);
function render(count) {
  for (let q = 0; q < count; q++) {
    for (let i = 0; i < left.length; i++) {
      const t = (currentFrame + i) / sampleRate;
      const mid = 0.5 * Math.cos(2 * Math.PI * 1000 * t);
      const side = 0.05 * Math.sin(2 * Math.PI * 440 * t);
      left[i] = mid + side;
      right[i] = mid - side;
    }
    node.process([[left, right]], [[outL, outR]]);
    globalThis.currentFrame += left.length;
  }
}

// The largest step in the dry stereo signal is 0.069. Include the boundary
// between quanta, and exercise the switch near a peak of the center signal.
function checkTransition(name) {
  let maxStep = 0;
  for (let q = 0; q < 15; q++) {
    let l = outL.at(-1), r = outR.at(-1);
    render(1);
    for (let i = 0; i < left.length; i++) {
      maxStep = Math.max(maxStep, Math.abs(outL[i] - l), Math.abs(outR[i] - r));
      l = outL[i];
      r = outR[i];
    }
  }
  console.log(name, "max step", maxStep.toFixed(4));
  assert(maxStep < 0.075, name);
}

// Compare one full second after the fade, excluding startup and model delay.
function energy({ left, right }, sign) {
  let sum = 0;
  for (let i = 0; i < left.length; i++) sum += (left[i] + sign * right[i]) ** 2;
  return sum;
}

await send("start_capture", { tabId: 1 });
try {
  await send("load_model", { modelId: "sep_base_48k_b8" });
  await params({ enabled: true, sepPreset: "karaoke", vocalGain: 0, musicGain: 1 });
  assert.equal((await tryLite()).karaokeFallback, false, "requires a live Karaoke overload");
  render(30);
  assert.equal(sent, 1);
  // Prime the ring, then starve it so the worklet has real underruns to clear.
  const block = { type: "block_out", aL: left, aR: right, bL: left, bR: right };
  node.workerPort.onmessage({ data: block });
  render(21);
  assert(node.totalUnderruns > 0);
  overload();
  overload();
  render(24);
  const bypass = await send("get_state");
  assert.equal(bypass.failSafe, true);
  assert.equal(bypass.karaokeLiteAvailable, true);
  assert.equal(bypass.karaokeFallback, false);
  assert.deepEqual(outL, left);
  assert.deepEqual(outR, right);
  assert.equal((await tryLite()).karaokeLiteAvailable, false);
  node.port.postMessage({ type: "telemetry", failSafe: true, karaokeFallback: false, underruns: 199 });
  const state = await send("get_state");
  assert.equal(state.failSafe, false, "a queued meter update cannot restore bypass");
  assert.equal(state.telemetry.underruns, 0);
  checkTransition("enter Lite");
  render(375 * 10);
  const original = node.replay.snapshot("orig", 1);
  const processed = node.replay.snapshot("proc", 1);
  const gainDb = sign => 10 * Math.log10(energy(processed, sign) / energy(original, sign));
  const midDb = gainDb(1), sideDb = gainDb(-1);
  console.log(`After overload at 48 kHz: center ${midDb.toFixed(1)} dB, side ${sideDb.toFixed(1)} dB`);
  assert.equal(state.failSafe, false);
  assert.equal(state.enabled, true);
  assert.equal(state.karaokeFallback, true);
  assert.equal(resets, 1);
  assert.equal(sent, 1, "no further inference while overloaded");
  assert.equal(node.totalUnderruns, 0);
  assert.equal((await send("get_state")).telemetry.underruns, 0);
  assert(Number.isFinite(midDb) && midDb < -12, "reduce the center tone without cancelling mono");
  assert(Math.abs(sideDb) < 0.01, "preserve the stereo difference");

  // A late block from the model must not enter the playback ring.
  node.workerPort.onmessage({ data: block });
  assert.equal(node.ringA.available, 0);
  assert.deepEqual(node.replay.snapshot("orig", 128 / sampleRate).left, left);
  assert.deepEqual(node.replay.snapshot("proc", 128 / sampleRate).left, outL);
  await params({ compareOriginal: true });
  checkTransition("hold Compare");
  assert.deepEqual(outL, left);
  assert.deepEqual(outR, right);
  await params({ compareOriginal: false });
  checkTransition("release Compare");
  assert.notDeepEqual(outL, left);
  await send("file_begin", { sampleRate });
  checkTransition("file bypass");
  assert.deepEqual(outL, left);
  await send("file_cancel");
  checkTransition("return to Lite");
  assert.equal((await send("get_state")).karaokeFallback, true);
  assert.notDeepEqual(outL, left);
  await params({ enabled: false });
  checkTransition("power off");
  assert.deepEqual(outL, left);
  assert.equal(sent, 1);
  overload();
  assert.equal((await params({})).enabled, false, "late overload cannot undo manual off");
  assert.equal((await params({ enabled: true, resetFailSafe: true })).karaokeFallback, false);
  render(30);
  assert.equal(sent, 2, "power cycle retries the model");
  assert.equal((await send("get_state")).telemetry.underruns, 0);

  overload();
  assert.equal((await tryLite()).karaokeFallback, true);
  render(15);
  await params({ sepPreset: "acapella", vocalGain: 1, musicGain: 0 });
  checkTransition("change preset");
  render(15);
  assert.equal(sent, 3);
  overload();
  assert.equal((await params({})).failSafe, true, "other presets still bypass");
  assert.equal((await tryLite()).karaokeFallback, false);
  await params({ sepPreset: "karaoke", vocalGain: 0, musicGain: 1, enabled: true, resetFailSafe: true });
  await send("file_begin", { sampleRate });
  overload();
  assert.equal((await tryLite()).karaokeFallback, false, "file jobs never use the fallback");
  await send("file_cancel");
  overload();
  await send("file_begin", { sampleRate });
  assert.equal((await tryLite()).karaokeFallback, false, "a pending offer cannot start during Files");
  await send("file_cancel");
  await params({ sepPreset: "custom", vocalGain: 0.2 });
  assert.equal((await tryLite()).karaokeFallback, false, "stale click after changing mix");
  await send("load_model", { modelId: "se_base_16k_b8" });
  await params({ enabled: true, resetFailSafe: true });
  overload();
  assert.equal((await params({})).failSafe, true, "Voice Clean still bypasses");
  assert.equal((await tryLite()).karaokeFallback, false);

  await send("load_model", { modelId: "sep_base_48k_b8" });
  await params({ enabled: true, sepPreset: "karaoke", vocalGain: 0, resetFailSafe: true });
  overload();
  worker.onmessage({ data: { type: "worker_error", error: "inference failed" } });
  assert.equal((await params({})).failSafe, true, "real errors still bypass");
  assert.equal((await tryLite()).karaokeFallback, false, "an inference error cancels the offer");
  await params({ sepPreset: "acapella", vocalGain: 1, musicGain: 0 });
  assert.equal((await params({ sepPreset: "karaoke", vocalGain: 0, musicGain: 1 })).karaokeLiteAvailable, false,
    "Karaoke cannot bring back an offer that an error cancelled");
  await params({ enabled: true, resetFailSafe: true });
  overload();
  assert.equal((await params({ sepPreset: "acapella", vocalGain: 1, musicGain: 0 })).karaokeLiteAvailable, false);
  assert.equal((await params({ sepPreset: "karaoke", vocalGain: 0, musicGain: 1 })).karaokeLiteAvailable, true,
    "the offer returns with the Karaoke preset");
  assert.equal((await tryLite()).karaokeFallback, true);
  render(15);
  assert.equal((await params({ vocalGain: 0.3 })).karaokeFallback, false, "adjusting the mix exits Lite");
  checkTransition("change mix");
  assert.equal((await params({ vocalGain: 0 })).karaokeLiteAvailable, false, "an offer counts once");
  overload();
  assert.equal((await send("get_state")).karaokeLiteAvailable, true);

  // The original audio plays on while another model loads, so its meters must keep moving.
  offline = true;
  await assert.rejects(send("load_model", { modelId: "se_base_16k_b8" }), /offline/);
  offline = false;
  const { telemetry } = await send("get_state");
  telemetry.rmsIn = -1;
  render(30);
  assert(telemetry.rmsIn > 0, "meters run after a failed load");
  assert.deepEqual(outL, left);
  assert.equal((await params({ sepPreset: "karaoke", vocalGain: 0, musicGain: 1 })).karaokeLiteAvailable, false,
    "loading a model ends the offer");
} finally {
  await send("stop_capture");
}
assert.equal((await tryLite()).karaokeFallback, false, "an offer expires with the tab capture");
console.log("PASS live Karaoke overload, compare, power cycle, preset change and fail-safe");
