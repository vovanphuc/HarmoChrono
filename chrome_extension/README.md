# HarmoChrono Studio v1.2.2 for Chrome

> Clean voices. Isolate speakers. Separate music. All in real time, right in your browser.

[![Chrome Web Store](https://img.shields.io/badge/Chrome%20Web%20Store-Install%20HarmoChrono%20Studio-4285F4?logo=googlechrome&logoColor=white)](https://chromewebstore.google.com/detail/harmochrono-studio/dilhgkbapjljgpadfolobihahlikcnih)

100% on-device Chrome Manifest V3 extension powered by bundled `onnxruntime-web@1.22.0` (WebGPU zero-copy GPU-resident state + WASM SIMD) and `AudioWorklet`. Zero audio bytes or voiceprints ever leave your browser. See [PRIVACY.md](./PRIVACY.md).

Voice Clean also offers Pro 48 kHz B8. Base 16 kHz remains the default for live capture. Check the device benchmark before using Pro on a call. Updated FP16 graphs download on the next load of each affected preset.

## Install from Chrome Web Store (Recommended)

Install directly with one click from the **[Chrome Web Store](https://chromewebstore.google.com/detail/harmochrono-studio/dilhgkbapjljgpadfolobihahlikcnih)** — no Node.js or manual build required.

1. Click **Add to Chrome** on the [HarmoChrono Studio listing](https://chromewebstore.google.com/detail/harmochrono-studio/dilhgkbapjljgpadfolobihahlikcnih).
2. Pin **HarmoChrono Studio** in the Chrome toolbar and click its icon on any playing tab to open the Side Panel.
3. Click **Capture current tab**, choose **Clean**, **Split**, or **Lock**, and download the selected model once (cached locally afterwards).

## Install from source (Development)

From the repository root, install the pinned dependencies and copy the browser runtime into the extension. This requires Node.js and npm.

```bash
cd chrome_extension
npm ci
npm run sync-ort
```

If you already have the packaged ZIP, extract it and use the extracted folder in step 3. The original Studio v1.1.0 package uses [the earlier HarmoChrono v1.2 weights](https://huggingface.co/VoVanPhuc/HarmoChrono/tree/7e4eb9ac9a3d1306b8dbe00a8eda789929dd2e9b). The source checkout now pins the [updated Voice Lock weights](https://huggingface.co/VoVanPhuc/HarmoChrono/tree/56cf885996d29225df2b32ec8c1c0933cf729915/tse_16k). Reload the unpacked extension to use the new download checksums.

1. Open `chrome://extensions` in Google Chrome.
2. Enable **Developer mode** (top right).
3. Click **Load unpacked** and select the `chrome_extension` folder containing `manifest.json`.
4. Pin **HarmoChrono Studio** in the toolbar and click its icon to open the Side Panel.
5. Play audio in a regular tab. Click the toolbar icon on that tab, then choose **Capture current tab** in Studio.
6. Choose **Clean**, **Split** or **Lock** and download the selected model. Subsequent loads use the local cache. The switch in the console controls processing on the captured tab. **Stop capture** ends the session.
7. In **Lock**, choose a speaker sample, listen back and select **Lock voice**. **Clean all** works without a voice sample. In **Files**, open your own audio to preview it, then choose a model and process up to 10 minutes locally. The button turns into **Cancel** while a file is running. Only file results can be exported.

The gear opens Settings for model management, device recommendations and benchmarks. For unpacked development, run `node scripts/dev_model_server.mjs` and select **Settings → Development server → Sync All**. Individual models can also be imported in Settings. In `.bench_models/`, name custom files `<model-id>--<filename>` (for example `pro_48k_b8--model_wgpu_b8_fp32.onnx`). An unprefixed filename is only accepted if its digest matches the catalog entry.

## Implemented Architecture (Phases P0 + P1 + P2 + P3 + P4)

- **Zero-Fallback Pure-WebGPU Graphs** (`tests/p0_bench/P0_BENCHMARK_REPORT.md`): Eliminated `Softplus` & `Conv1d` CPU-fallback stalls (11× WebGPU speedup) and verified 60-second sustained real-time Chrome 144 soak (`RTF 0.48x–0.77x`).
- **60fps Dual Waveform Visualizer & Studio UX** (`sidepanel/`):
  - Live IN (lavender) vs OUT (mint) scrolling envelope canvas driven purely by Worklet scalar telemetry (zero extra audio copies).
  - Full state hydration across Side Panel close/reopen (`tabTitle`, active preset, sliders, Voice Lock status, telemetry).
  - **Device recommendations in Settings**: probes WebGPU, `shader-f16`, CPU threads, and SAB with 1-click recommended setup.
  - **Local Audio Sandbox ("Local Lab")**: drop/select your own `.wav`/`.mp3` or the sound of an `.mp4`/`.mov`/`.webm`, process through the exact loaded HarmoChrono WebGPU engine, live A/B monitor, and export WAV (strictly local files only — never tabCapture ripping).
- **Phase P3 Voice Lock Runtime & Enrollment QA** (`audio/tse_web.js`, `audio/enrollment_qa.js`):
  - 16 kHz causal TSE runtime (`mode_sign`: `+1.0` Keep / `-1.0` Mute / `0.0` Neutral, 192-dim L2-normalized embedding, pure-JS Kaldi 80-Mel Fbank for CAM++, Step-1 & Block-B WebGPU state-carry, volatile RAM-only voiceprint with 1-click zeroing).
  - Enrollment QA checks speech duration, RMS/SNR floor, clipping, and multi-window spectral stability (`GOOD`, `TOO_QUIET`, `TOO_SHORT`, `CLIPPING`, `HIGH_NOISE_OR_OVERLAP`), with an audition preview before locking, a notice when the sample seems to hold two voices, and honest TSAD LED (`Target Speaker Active` in Keep; `Output Voice Activity` in Mute/Neutral).
- **Hardened MV3 Lifecycle & Offscreen Keepalive** (`background/service_worker.js`, `offscreen/offscreen.js`):
  - Silent `0.0`-gain keepalive oscillator while capturing prevents MV3 `AUDIO_PLAYBACK` 30-second teardown during paused videos.
  - Session-persisted tab tracking survives Service Worker suspend; automatic recurrent state reset on tab URL navigation + manual **Reset State** button in Telemetry bar.

## Live Karaoke on slower devices

If Music Splitter cannot keep up with a captured tab, Studio restores the original audio. With the **Karaoke** preset selected, you can then choose **Try Karaoke Lite**. Each overload requires a new choice.

The **Live · Karaoke Lite** badge means a local filter is reducing sound shared by both stereo channels in the vocal range. It can also soften centered instruments and cannot separate vocals in mono. Use **Hold to hear original** to compare.

Turn processing off and back on to retry the full model. Changing the preset or adjusting the mix also returns to the model. **Files** always uses the model. Live audio returns to Lite when file processing finishes.

## Reading live performance

Open the panel with the toolbar action on the tab you want to process. Chromium needs that invocation to grant temporary access. The extension retains COEP and omits COOP because the latter prevented the offscreen document from redeeming the service worker’s capture ID in the tested Chrome 149 configuration.

The CPU backend checks for shared WebAssembly memory. Where available it requests half the reported logical cores, capped at 12. Otherwise it requests one thread. A model is downloaded on demand. The cache lists metadata separately from its ONNX payload, and loading a cached model still takes time to create and warm up the runtime session.

- **RTF** compares worker time with audio duration over the last 30 blocks. Below 1 means processing keeps up on average. Aim for 0.80 or less with no underruns or queue drops.
- **P99 / hop** reports the 99th percentile of worker service time divided by the number of 10 ms hops per block since the last reset. It excludes download, compilation and warm-up.
- **Est. path** combines the worklet clock difference at first processed playback with the STFT and lookahead delay. It includes block collection and the playout buffer. It excludes Chrome capture, resampling filter delay and audio hardware latency. Do not add the model and buffer labels to that estimate.
- For speech with video, try Base 16 kHz B4 first if your device can sustain it. B8 has more processing headroom and a longer delay. Benchmark a model while capture is stopped to avoid disturbing its recurrent state.

## Chrome on Ubuntu runs on CPU

If **Performance → Engine** shows `WASM FP32` and you see `Device overloaded` or a `NOT_REALTIME` benchmark, the CPU is running too slowly for live processing.

Check **WebGPU** and **Vulkan** under Graphics Feature Status in `chrome://gpu`. Chrome can show `WebGPU: Hardware accelerated` while Studio cannot obtain a GPU adapter. If Vulkan is disabled, try enabling Vulkan and selecting it as the ANGLE backend for one launch.

Save your work and any audio you want to keep. Quit Chrome completely, including background processes, then run this in Terminal.

```bash
google-chrome --enable-features=Vulkan --use-angle=vulkan
```

Reopen Studio, load the same model and run **Settings → Device → Benchmark** with capture stopped. Confirm that the model line shows `WEBGPU FP32` or `WEBGPU FP16`. An RTF below 1 means processing is faster than playback on average. Launch Chrome normally to revert.

## Build and verify

The packaging command uses `zip` and Python 3. The full browser suite also requires Chrome and local test weights under `.bench_models/`. `npm test` needs neither, `npm run test:panel` needs Chrome only.

```bash
npm test                 # Local files, stream reset, Karaoke Lite, worklet timing and voice samples in Node.js
npm run test:panel       # Opens the side panel in Chrome in every language: text, errors, sound and video files
npm run test:e2e         # Automated real Chrome 144 E2E test (DSP + QA + IDB + Voice Clean + Stereo Sep + Side Panel UI)
npm run test:extension   # Loads the unpacked extension and processes a long file. Downloads one model
npm run pack:cws         # Build & policy-verify Chrome Web Store ZIP (dist/harmochrono-studio-v1.2.2.zip)
```

## Translate the side panel

Copy `_locales/en/messages.json` to `_locales/<language>/messages.json` and translate each `message`. Leave `$1`, `$2` and so on where they belong in the sentence. The descriptions say what the values are and where a text appears. Chrome picks the language on its own and falls back to English. Then run `npm run test:panel -- --shots shots`: it checks that nothing is missing or too wide for a narrow panel, and saves a picture of every tab.

In the code, text comes from `tr("key", ...values)` in `sidepanel/text.js`, or from `data-text`, `data-title` and `data-label` in `sidepanel.html`. Errors that start outside the panel use `userError("key")`.
