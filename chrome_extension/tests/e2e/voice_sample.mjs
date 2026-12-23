// CPU-only checks of the Voice Lock sample: ten seconds are kept, and a second voice in them does not spoil the voiceprint.
// No weights needed. A stand-in encoder turns the loudness of two test tones into a "voiceprint".
import assert from "node:assert/strict";
import { VOICE_SAMPLE_SECONDS, VolatileReplayBuffer } from "../../audio/ring_buffer.js";
import { evaluateEnrollmentClip } from "../../audio/enrollment_qa.js";
import { CamppEncoderWeb, SAME_VOICE, TSE_EMB_DIM, cosineSimilarity, l2NormalizeEmbedding } from "../../audio/tse_web.js";

const RATE = 16000;
const tone = (hz, seconds) => Float32Array.from({ length: seconds * RATE }, (_, i) => 0.2 * Math.sin((2 * Math.PI * hz * i) / RATE));
const join = (...parts) => {
  const out = new Float32Array(parts.reduce((n, p) => n + p.length, 0));
  let at = 0;
  for (const p of parts) { out.set(p, at); at += p.length; }
  return out;
};
const [anna, ben] = [200, 330];

const encoder = Object.create(CamppEncoderWeb.prototype);
let calls = 0;
encoder.encode16k = async (wav) => {
  calls += 1;
  const out = new Float32Array(TSE_EMB_DIM);
  [anna, ben].forEach((hz, k) => {
    let [re, im] = [0, 0];
    wav.forEach((v, i) => {
      re += v * Math.cos((2 * Math.PI * hz * i) / RATE);
      im += v * Math.sin((2 * Math.PI * hz * i) / RATE);
    });
    out[k] = Math.hypot(re, im);
  });
  return l2NormalizeEmbedding(out);
};
const print = await encoder.encode16k(tone(anna, 3));

let r = await encoder.encodeVoiceSample16k(tone(anna, 10));
assert(r.likeness > 0.999);
assert(cosineSimilarity(r.embedding, print) > 0.999);

for (const [name, wav] of Object.entries({
  "somebody else first": join(tone(ben, 4), tone(anna, 6)),
  "somebody else last": join(tone(anna, 7), tone(ben, 3)),
})) {
  r = await encoder.encodeVoiceSample16k(wav);
  assert(r.likeness < SAME_VOICE, name + " is noticed");
  const own = cosineSimilarity(r.embedding, print);
  assert(own > cosineSimilarity(r.embedding, await encoder.encode16k(tone(ben, 3))), name + " does not take over");
}

const late = join(new Float32Array(6 * RATE), tone(anna, 4));
calls = 0;
r = await encoder.encodeVoiceSample16k(late);
assert(r.likeness > 0.999 && cosineSimilarity(r.embedding, print) > 0.999, "silence before the voice");
assert.equal(calls, 3, "one voiceprint and two windows: the silence is gone");
assert(late.at(-5) !== 0, "the caller's audio is left alone");

r = await encoder.encodeVoiceSample16k(tone(anna, 2));
assert.equal(r.likeness, 1, "a short clip has nothing to compare");

const buffer = new VolatileReplayBuffer(48000);
const chunk = new Float32Array(48000);
for (let s = 0; s < 14; s++) buffer.append(chunk.fill(s / 100), chunk, chunk, chunk);
const snap = buffer.snapshot("orig", VOICE_SAMPLE_SECONDS);
assert.equal(snap.left.length, 10 * 48000);
assert(Math.abs(snap.left[0] - 0.04) < 1e-6 && Math.abs(snap.left.at(-1) - 0.13) < 1e-6, "the last ten seconds, in order");
assert.equal(buffer.snapshot("orig").left.length, 5 * 48000, "the A/B replay stays at five seconds");

const short = evaluateEnrollmentClip(new Float32Array(1000), RATE);
assert.equal(short.status, "fail");
assert.deepEqual(short.message, ["qaShort", "0.1"]);
console.log("PASS voice sample: ten seconds, second voice, silence, short clip");
