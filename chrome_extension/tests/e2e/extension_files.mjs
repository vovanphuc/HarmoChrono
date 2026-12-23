#!/usr/bin/env node
/**
 * Loads the unpacked extension in Google Chrome and processes a long local file through the side panel,
 * the service worker, the offscreen document and the inference worker. Downloads the model from Hugging Face.
 *
 * Usage: node tests/e2e/extension_files.mjs [--seconds 95] [--model sep_base_48k_b8] [--file song.mp3]
 * Needs Google Chrome 137 or later (extensions are loaded over the DevTools pipe) and a GPU for useful speed.
 */
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { parseArgs } from "node:util";
import { encodeWavPcm16 } from "../../audio/wav_encoder.js";
import { sleep, startChrome } from "./extension_browser.mjs";

const { values: args } = parseArgs({
  options: {
    seconds: { type: "string", default: "95" },
    model: { type: "string", default: "sep_base_48k_b8" },
    file: { type: "string" },
  },
});
const browser = await startChrome();
const { cdp, tmp } = browser;
const clip = args.file ? path.resolve(args.file) : path.join(tmp, "chords.wav");
if (!args.file) {
  const rate = 44100;
  const n = Math.round(Number(args.seconds) * rate);
  const left = new Float32Array(n);
  const right = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const t = i / rate;
    const voice = 0.2 * Math.sin(2 * Math.PI * (220 + 12 * Math.sin(2 * Math.PI * 5 * t)) * t) * Math.max(0, Math.sin(2 * Math.PI * 0.4 * t));
    left[i] = voice + 0.15 * Math.sin(2 * Math.PI * 110 * t);
    right[i] = voice + 0.15 * Math.sin(2 * Math.PI * 165 * t);
  }
  fs.writeFileSync(clip, Buffer.from(encodeWavPcm16(left, right, rate)));
}

async function openPanel() {
  const { targetId, sessionId, run, until } = await browser.openPanel();
  const open = async () => {
    await run(`document.querySelector('.mode-tab[data-mode="sandbox"]').click();
      { const m = document.getElementById('lab-model'); m.value = ${JSON.stringify(args.model)}; m.dispatchEvent(new Event('change')); }`);
    const { root: doc } = await cdp("DOM.getDocument", {}, sessionId);
    const { nodeId } = await cdp("DOM.querySelector", { nodeId: doc.nodeId, selector: "#file-sandbox" }, sessionId);
    await cdp("DOM.setFileInputFiles", { files: [clip], nodeId }, sessionId);
    await until("!document.getElementById('btn-sandbox-run').disabled", 60, "the file to open");
  };
  const click = () => run("document.getElementById('btn-sandbox-run').click()");
  const status = () => run("document.getElementById('sandbox-status').textContent");
  return { targetId, run, until, open, click, status };
}

let failed = true;
try {
  let panel = await openPanel();
  await panel.open();
  console.log("file:", await panel.run("document.getElementById('sandbox-file-meta').textContent"));

  await panel.click();
  await panel.until("/^Processed/.test(document.getElementById('sandbox-status').textContent)", 300, "the model download");
  const t0 = Date.now();
  let last = "";
  while (true) {
    const text = await panel.status();
    if (text !== last && Date.now() - t0 > 0) console.log(`  ${((Date.now() - t0) / 1000).toFixed(0).padStart(3)}s  ${last = text}`);
    if (/^Done/.test(text)) break;
    assert(!/^(Error|Model|Cancelled)/.test(text), text);
    await sleep(5000);
  }
  const wall = (Date.now() - t0) / 1000;
  const wave = await panel.run("getComputedStyle(document.getElementById('sandbox-player')).display !== 'none' && document.querySelectorAll('[data-sb-exp]').length");
  assert(wave >= 1, "No export buttons after processing");
  if (wall < 32) console.warn("  Finished in under 32 s, so the 30 s offscreen limit was not exercised. Use a longer --seconds.");

  await panel.click();
  await panel.until("/^Processed/.test(document.getElementById('sandbox-status').textContent)", 60, "the second run");
  await sleep(1500);
  await panel.click();
  await panel.until("document.getElementById('sandbox-status').textContent === 'Cancelled.'", 30, "Cancel");
  console.log("  cancel works");

  // Close the panel mid-file, then use a fresh panel. The abandoned job must not block it.
  await panel.click();
  await panel.until("/^Processed 0:[0-9]*[1-9]/.test(document.getElementById('sandbox-status').textContent)", 60, "the third run");
  await cdp("Target.closeTarget", { targetId: panel.targetId });
  panel = await openPanel();
  await panel.open();
  await panel.click();
  await panel.until("/^Processed 0:[0-9]*[1-9]/.test(document.getElementById('sandbox-status').textContent)", 60, "a run after closing the panel");
  await panel.click();
  await panel.until("document.getElementById('sandbox-status').textContent === 'Cancelled.'", 30, "the final cancel");
  console.log("  reopening after closing mid-file works");
  console.log(`PASS extension local files (${wall.toFixed(0)} s of processing)`);
  failed = false;
} finally {
  await browser.close();
  if (failed) process.exitCode = 1;
}
process.exit();
