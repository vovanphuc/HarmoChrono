// Use the real offscreen controller and audio worklet. No tab, model or audio device required.
import assert from "node:assert/strict";

let onMessage, processor, worker, node;
let sent = 0, resets = 0;
globalThis.chrome = { runtime: {
  getURL: path => path,
  onMessage: { addListener(fn) { onMessage = fn; } },
  sendMessage: async () => {},
} };
globalThis.Worker = class {
  constructor() { worker = this; }
  postMessage({ type, reqId, spec }) {
    if (type === "reset") resets++;
    this.onmessage({ data: { type: "reply", reqId, ok: true, data: spec } });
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
const left = new Float32Array(128), right = new Float32Array(128);
const outL = new Float32Array(128), outR = new Float32Array(128);
function render(count) {
  for (let q = 0; q < count; q++) {
    for (let i = 0; i < left.length; i++) {
      const t = (currentFrame + i) / sampleRate;
      const mid = 0.25 * Math.sin(2 * Math.PI * 1000 * t);
      const side = 0.05 * Math.sin(2 * Math.PI * 440 * t);
      left[i] = mid + side;
      right[i] = mid - side;
    }
    node.process([[left, right]], [[outL, outR]]);
    globalThis.currentFrame += left.length;
  }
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
  render(30);
  assert.equal(sent, 1);
  overload();
  overload();
  const state = await params({});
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
  assert(Number.isFinite(midDb) && midDb < -12, "reduce the center tone without cancelling mono");
  assert(Math.abs(sideDb) < 0.01, "preserve the stereo difference");

  // A late block from the model must not enter the playback ring.
  node.workerPort.onmessage({ data: { type: "block_out", aL: left, aR: right, bL: left, bR: right } });
  assert.equal(node.ringA.available, 0);
  assert.deepEqual(node.replay.snapshot("orig", 128 / sampleRate).left, left);
  assert.deepEqual(node.replay.snapshot("proc", 128 / sampleRate).left, outL);
  await params({ compareOriginal: true });
  render(1);
  assert.deepEqual(outL, left);
  assert.deepEqual(outR, right);
  await params({ compareOriginal: false, enabled: false });
  render(30);
  assert.deepEqual(outL, left);
  assert.equal(sent, 1);
  overload();
  assert.equal((await params({})).enabled, false, "late overload cannot undo manual off");
  assert.equal((await params({ enabled: true, resetFailSafe: true })).karaokeFallback, false);
  render(30);
  assert.equal(sent, 2, "power cycle retries the model");

  overload();
  await params({ sepPreset: "acapella", vocalGain: 1, musicGain: 0 });
  render(30);
  assert.equal(sent, 3);
  overload();
  assert.equal((await params({})).failSafe, true, "other presets still bypass");
  await params({ sepPreset: "karaoke", vocalGain: 0, musicGain: 1, enabled: true, resetFailSafe: true });
  await send("file_begin", { sampleRate });
  overload();
  assert.equal((await params({})).karaokeFallback, false, "file jobs never use the fallback");
  await send("file_cancel");
  await send("load_model", { modelId: "se_base_16k_b8" });
  await params({ enabled: true, resetFailSafe: true });
  overload();
  assert.equal((await params({})).failSafe, true, "Voice Clean still bypasses");

  await send("load_model", { modelId: "sep_base_48k_b8" });
  await params({ enabled: true, resetFailSafe: true });
  worker.onmessage({ data: { type: "worker_error", error: "inference failed" } });
  assert.equal((await params({})).failSafe, true, "real errors still bypass");
} finally {
  await send("stop_capture");
}
console.log("PASS live Karaoke overload, compare, power cycle, preset change and fail-safe");
