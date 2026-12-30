#!/usr/bin/env node
/**
 * Opens the side panel of the unpacked extension in Google Chrome in every language of _locales and uses it: text, answers of the
 * audio engine, errors, and sound, video, silent and overlong files. No model is downloaded and no GPU is needed.
 *
 * Usage: node tests/e2e/extension_panel.mjs [--shots folder]
 */
import assert from "node:assert/strict";
import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import { parseArgs } from "node:util";
import { encodeWavPcm16 } from "../../audio/wav_encoder.js";
import { sleep, startChrome } from "./extension_browser.mjs";

const { values: args } = parseArgs({ options: { shots: { type: "string" } } });
const locales = new URL("../../_locales/", import.meta.url);
const read = (language) => JSON.parse(fs.readFileSync(new URL(`${language}/messages.json`, locales), "utf8"));
const english = read("en");
const languages = fs.readdirSync(locales).sort();

// Every language has the same messages with the same values in them.
for (const language of languages) {
  const messages = read(language);
  assert.deepEqual(Object.keys(messages).sort(), Object.keys(english).sort(), language + " has other messages than en");
  const values = (m) => [...new Set(m.message.match(/\$[1-9]/g))].sort().join();
  for (const key in english) assert.equal(values(messages[key]), values(english[key]), `${language} ${key}: other values than in en`);
}

/** Runs in the panel. Records a short clip the way a browser does, or makes a long silent WAV. */
async function media(kind) {
  if (kind === "long") {
    const size = 8000 * 60 * 31;
    const head = new DataView(new ArrayBuffer(44));
    const word = (at, text) => [...text].forEach((c, i) => head.setUint8(at + i, c.charCodeAt(0)));
    word(0, "RIFF"); head.setUint32(4, 36 + size, true); word(8, "WAVEfmt "); head.setUint32(16, 16, true);
    head.setUint16(20, 1, true); head.setUint16(22, 1, true); head.setUint32(24, 8000, true); head.setUint32(28, 8000, true);
    head.setUint16(32, 1, true); head.setUint16(34, 8, true); word(36, "data"); head.setUint32(40, size, true);
    return new File([head, new Uint8Array(size).fill(128)], "long.wav", { type: "audio/wav" });
  }
  if (kind === "broken") return new File(["no sound in here"], "broken.mp3", { type: "audio/mpeg" });
  const canvas = Object.assign(document.createElement("canvas"), { width: 160, height: 90 });
  const paint = setInterval(() => canvas.getContext("2d").fillRect(Math.random() * 160, 0, 9, 90), 40);
  const stream = canvas.captureStream(25);
  const audio = new AudioContext();
  if (kind !== "silent") {
    const tone = audio.createOscillator();
    const out = audio.createMediaStreamDestination();
    tone.connect(out);
    tone.start();
    stream.addTrack(out.stream.getAudioTracks()[0]);
  }
  const type = kind === "mp4" ? "video/mp4" : "video/webm";
  if (!MediaRecorder.isTypeSupported(type)) return null;
  const recorder = new MediaRecorder(stream, { mimeType: type });
  const parts = [];
  recorder.ondataavailable = (e) => parts.push(e.data);
  recorder.start();
  await new Promise((r) => setTimeout(r, 1500));
  await new Promise((r) => { recorder.onstop = r; recorder.stop(); });
  clearInterval(paint);
  await audio.close();
  return new File(parts, kind + (kind === "mp4" ? ".mp4" : ".webm"), { type });
}

/** A page that plays something like a voice: a buzz with formants that comes and goes four times a second. */
async function buzzing() {
  const rate = 16000;
  const x = Float32Array.from({ length: 4 * rate }, (_, i) => {
    let v = 0;
    for (let h = 1; h < 30; h++) v += Math.sin((2 * Math.PI * 140 * h * i) / rate) * (Math.exp(-(((140 * h - 600) / 300) ** 2)) + 0.4 * Math.exp(-(((140 * h - 1700) / 400) ** 2)));
    return 0.08 * v * Math.max(0, Math.sin((2 * Math.PI * 2 * i) / rate));
  });
  const wav = Buffer.from(encodeWavPcm16(x, x, rate));
  const server = http.createServer((request, reply) => {
    const sound = request.url === "/voice.wav";
    reply.setHeader("content-type", sound ? "audio/wav" : "text/html");
    reply.end(sound ? wav : "<title>Voice</title><audio src=/voice.wav autoplay loop></audio>");
  });
  await new Promise((done) => server.listen(0, "127.0.0.1", done));
  return server;
}

async function check(language) {
  const text = (key, ...values) => read(language)[key].message.replace(/\$([1-9])/g, (_, n) => values[n - 1]);
  const browser = await startChrome({ language });
  try {
    const { run, until, problems, sessionId } = await browser.openPanel();
    const shown = (id) => run(`document.getElementById("${id}").textContent`);
    await browser.cdp("Emulation.setDeviceMetricsOverride", { width: 360, height: 1100, deviceScaleFactor: 1, mobile: false }, sessionId);
    const shoot = async (name) => {
      if (!args.shots) return;
      const { data } = await browser.cdp("Page.captureScreenshot", { format: "png" }, sessionId);
      fs.mkdirSync(args.shots, { recursive: true });
      fs.writeFileSync(path.join(args.shots, `${language}_${name}.png`), Buffer.from(data, "base64"));
    };
    assert.equal(await run("document.documentElement.lang"), language, "Chrome did not start in this language");
    assert.equal(await shown("capture-badge"), text("readyToCapture"));

    // Nothing is left without text, and nothing is too wide for a narrow panel.
    for (const mode of ["voice_clean", "music_sep", "voice_lock", "sandbox"]) {
      await run(`document.querySelector('.mode-tab[data-mode="${mode}"]').click()`);
      await sleep(150);
      await shoot(mode);
      const bad = await run(`[...document.querySelectorAll("[data-text], button, .badge, .mode-tab, .tel-k")]
        .filter((el) => el.offsetParent)
        .filter((el) => !(el.textContent.trim() || el.title || el.ariaLabel) || /\\$[1-9]/.test(el.textContent) || el.scrollWidth > el.clientWidth + 1 && getComputedStyle(el).display !== "inline")
        .map((el) => (el.id || el.className) + ": " + el.textContent.trim().slice(0, 40)).join(" | ")`);
      assert.equal(bad, "", `${mode}: empty or too wide`);
    }
    assert(await run("document.documentElement.scrollWidth <= innerWidth"), "the panel scrolls sideways");

    // The first answer of the audio engine draws the whole panel.
    await run(`document.querySelector('.mode-tab[data-mode="voice_lock"]').click(); document.querySelector('[data-tse-mode="-1"]').click()`);
    await until(`document.querySelector('[data-tse-mode="-1"]').ariaChecked === "true"`, 15, "the audio engine");
    assert.equal(await shown("tse-tsad-label"), text("voiceActivity"));
    await run(`document.querySelector('[data-tse-mode="1"]').click()`);
    await until(`document.getElementById("tse-tsad-label").textContent === ${JSON.stringify(text("targetActive"))}`, 5, "Keep");

    // An error of the audio engine arrives in the user's language: there is no tab to take a sample from yet.
    await run(`{ const grab = document.getElementById("btn-tse-grab"); grab.disabled = false; grab.click(); }`);
    await until(`!!document.getElementById("alert-box").textContent`, 15, "the error of a sample without a tab");
    assert.equal(await shown("alert-box"), text("errorCaptureFirst"));

    await run(`document.querySelector('.mode-tab[data-mode="sandbox"]').click()`);
    const open = async (kind) => {
      const made = await run(`(async () => {
        const file = await (${media})("${kind}");
        if (!file) return false;
        const box = new DataTransfer();
        box.items.add(file);
        const input = document.getElementById("file-sandbox");
        input.files = box.files;
        input.dispatchEvent(new Event("change"));
        return true;
      })()`);
      if (!made) return null;
      await until(`document.getElementById("sandbox-status").textContent !== ${JSON.stringify(text("openingFile"))}`, 30, kind);
      return { name: await shown("sandbox-file-name"), meta: await shown("sandbox-file-meta"), status: await shown("sandbox-status") };
    };
    const webm = await open("webm");
    assert.equal(webm.status, "", webm.status);
    assert.match(webm.meta, /^0:0[12] · /);
    await shoot("video");
    const mp4 = await open("mp4");
    if (mp4) assert.match(mp4.meta, /^0:0[12] · /, mp4.status);
    assert.equal((await open("silent")).status, text("videoSilent"));
    assert.equal((await open("broken")).status, text("fileUnreadable"));
    const long = await open("long");
    assert.equal(long.status, text("fileTooLong", 31, 30));
    assert.equal(long.name, text("chooseAnother"));

    await run(`document.getElementById("btn-drawer").click()`);
    await sleep(300);
    await shoot("settings");
    assert.equal(await run(`document.querySelectorAll(".model-item").length > 3`), true);
    await run(`document.getElementById("btn-close-drawer").click()`);

    // The voice sample is the last ten seconds of a tab that plays. The panel stays open in a background tab.
    const server = await buzzing();
    await browser.openPage(`http://127.0.0.1:${server.address().port}/`);
    await sleep(1000);
    await run(`document.querySelector('.mode-tab[data-mode="voice_lock"]').click(); document.getElementById("btn-capture").click()`);
    await until(`document.getElementById("capture-badge").textContent === ${JSON.stringify(text("liveOriginal"))}`, 15, "the capture of a tab");
    await sleep(11000);
    await run(`document.getElementById("btn-tse-grab").click()`);
    await until(`document.getElementById("tse-clip-src").textContent !== ""`, 5, "the voice sample");
    assert.equal(await shown("tse-clip-src"), `${text("clipFromTab")} (10s)`);
    assert.equal(await shown("tse-qa-badge"), text("badge_GOOD"), await shown("tse-qa-msg"));
    await run(`document.getElementById("btn-stop").click()`);
    await until(`document.getElementById("capture-badge").textContent === ${JSON.stringify(text("readyToCapture"))}`, 10, "the end of the capture");
    server.close();

    // Send the two live states from another extension page without downloading a model.
    // The badge must identify Lite even when the transient alert and Performance are hidden.
    const sender = await browser.openPanel();
    const publish = (state) => sender.run(`(async () => {
      const { state } = await chrome.runtime.sendMessage({ target: "offscreen", type: "get_state" });
      Object.assign(state, { capturing: true, enabled: true, mode: "music_sep",
        modelLoaded: { id: "sep_base_48k_b8", kind: "sep" } }, ${JSON.stringify(state)});
      await chrome.runtime.sendMessage({ type: "engine_state", state });
    })()`);
    await publish({ failSafe: true, karaokeLiteAvailable: true });
    await until('document.getElementById("btn-try-karaoke-lite").offsetWidth > 0', 5, "the Lite offer");
    assert.equal(await shown("btn-try-karaoke-lite"), text("tryKaraokeLite"));
    assert.equal(await shown("capture-badge"), text("liveOriginal"));
    await publish({ karaokeFallback: true });
    await until('document.getElementById("karaoke-lite-offer").hidden', 5, "the active filter");
    assert.equal(await shown("capture-badge"), text("liveTool", text("karaokeLite")));
    assert.equal(await shown("tel-backend"), text("karaokeLite"));
    assert.equal(await shown("quick-tip"), text("karaokeLiteRetry"));
    assert.equal(await shown("alert-box"), "");
    assert(await run("document.documentElement.scrollWidth <= innerWidth"));
    assert.deepEqual(problems, [], "errors in the page");
    console.log(`PASS side panel in ${language}: text, engine, errors, WebM${mp4 ? ", MP4" : ""}, silent, broken and long files, voice sample from a tab`);
  } finally {
    await browser.close();
  }
}

for (const language of languages) await check(language);
process.exit();
