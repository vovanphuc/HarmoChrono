/**
 * Starts Google Chrome 137 or later with the unpacked extension and opens its side panel as a page.
 * Extensions can only be loaded over the DevTools pipe in branded Chrome.
 */
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { spawn } from "node:child_process";
import { createHash } from "node:crypto";
import { fileURLToPath } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
// Chrome names an unpacked extension after its folder. Naming it in advance lets it capture a tab without a click on its icon.
const id = createHash("sha256").update(root).digest("hex").slice(0, 32).replace(/./g, (c) => String.fromCharCode(97 + parseInt(c, 16)));
export const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

export async function startChrome({ language = "en" } = {}) {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "hc_ext_"));
  const chrome = spawn("google-chrome", [
    "--headless=new", "--no-sandbox", "--no-first-run", "--disable-dev-shm-usage",
    "--remote-debugging-pipe", "--enable-unsafe-extension-debugging",
    "--enable-unsafe-webgpu", "--enable-features=Vulkan", "--use-angle=vulkan", "--ignore-gpu-blocklist",
    `--allowlisted-extension-id=${id}`, "--autoplay-policy=no-user-gesture-required",
    `--lang=${language}`, `--user-data-dir=${path.join(tmp, "profile")}`, "about:blank",
  ], { stdio: ["ignore", "ignore", "ignore", "pipe", "pipe"], env: { ...process.env, LANGUAGE: language } });

  let nextId = 0;
  const waiting = new Map();
  const listeners = [];
  let buffered = "";
  chrome.stdio[4].on("data", (chunk) => {
    buffered += chunk;
    let end;
    while ((end = buffered.indexOf("\0")) >= 0) {
      const msg = JSON.parse(buffered.slice(0, end));
      buffered = buffered.slice(end + 1);
      if (!msg.id) for (const listen of listeners) listen(msg);
      const w = waiting.get(msg.id);
      if (!w) continue;
      waiting.delete(msg.id);
      if (msg.error) w.reject(new Error(`${w.method}: ${msg.error.message}`));
      else w.resolve(msg.result);
    }
  });
  const cdp = (method, params = {}, sessionId) => new Promise((resolve, reject) => {
    const id = ++nextId;
    waiting.set(id, { resolve, reject, method });
    chrome.stdio[3].write(JSON.stringify({ id, method, params, sessionId }) + "\0");
  });
  const loaded = await cdp("Extensions.loadUnpacked", { path: root });
  if (loaded.id !== id) throw new Error(`The extension is called ${loaded.id}, not ${id}`);

  /** The side panel in a tab of its own. `problems` collects uncaught errors and console.error of the page. */
  async function openPanel() {
    const { targetId } = await cdp("Target.createTarget", { url: "about:blank" });
    const { sessionId } = await cdp("Target.attachToTarget", { targetId, flatten: true });
    const problems = [];
    listeners.push(({ method, params, sessionId: from }) => {
      if (from !== sessionId) return;
      if (method === "Runtime.exceptionThrown") problems.push(params.exceptionDetails.exception?.description || params.exceptionDetails.text);
      if (method === "Runtime.consoleAPICalled" && params.type === "error") problems.push(params.args.map((a) => a.value ?? a.description).join(" "));
    });
    const run = async (expression) => {
      const r = await cdp("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true }, sessionId);
      if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description || r.exceptionDetails.text);
      return r.result.value;
    };
    const until = async (expression, seconds, what) => {
      for (const end = Date.now() + seconds * 1000; Date.now() < end; await sleep(200)) {
        if (await run(expression)) return;
      }
      throw new Error(`Timed out waiting for ${what}: ${await run("document.getElementById('sandbox-status')?.textContent")} ${problems.join(" | ")}`);
    };
    await cdp("Runtime.enable", {}, sessionId);
    await cdp("Page.navigate", { url: `chrome-extension://${id}/sidepanel/sidepanel.html` }, sessionId);
    await until("document.readyState === 'complete' && !!document.getElementById('lab-model')?.options.length", 20, "the side panel");
    await sleep(1500);
    return { targetId, sessionId, run, until, problems };
  }

  /** Another page in the active tab, for the extension to capture. */
  async function openPage(url) {
    const { targetId } = await cdp("Target.createTarget", { url: "about:blank" });
    const { sessionId } = await cdp("Target.attachToTarget", { targetId, flatten: true });
    await cdp("Target.activateTarget", { targetId });
    await cdp("Page.navigate", { url }, sessionId);
  }

  async function close() {
    chrome.kill("SIGKILL");
    await sleep(500);
    fs.rmSync(tmp, { recursive: true, force: true });
  }
  return { cdp, openPanel, openPage, close, tmp };
}
