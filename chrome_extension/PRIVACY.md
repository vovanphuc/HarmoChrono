# HarmoChrono Studio — Privacy Policy

**Last Updated:** 2026-12-15

**Scope:** HarmoChrono Studio Chrome Extension (Manifest V3)

HarmoChrono Studio is designed around **strict privacy-by-design**: real-time speech enhancement, stereo music separation, and target speaker extraction run **100% locally on your device** inside Google Chrome using bundled WebGPU and WebAssembly runtimes.

---

## 1. Zero Audio or Voiceprint Upload (`0 bytes`)

- **No tab audio, microphone audio, local audio files, or speaker voiceprints ever leave your browser.**
- HarmoChrono Studio operates with **no analytics, no telemetry beacons, no tracking cookies, and no cloud inference servers**.
- All audio processing executes locally inside Chrome's `AudioWorklet` and dedicated `Web Worker` using the bundled `onnxruntime-web` engine.

---

## 2. Strict Separation: Model Weights Cache vs. User Data

HarmoChrono Studio cleanly separates static neural network model weights from user audio and voiceprint data:

| Data Category | Storage Location | Contents | Retention & Deletion |
|---|---|---|---|
| **Model Weights Cache** | Browser `IndexedDB` (`HarmoChronoStudioCache`) | Static `.onnx` neural network weights downloaded or imported by you, verified via SHA-256 checksums. Contains **zero** personal data or audio recordings. | Stored locally to avoid re-downloading. Deleted anytime via **Settings → Clear Weights Cache**. |
| **10-Second Replay Buffer** | Volatile RAM only (`Float32Array`) | The last 10 seconds of original and processed tab audio, for the 5-second A/B replay and the Voice Lock sample. Active only while you explicitly capture a tab. | **Never written to disk or IndexedDB.** Automatically zeroed and freed when capture stops, tab navigates, or tab closes. |
| **Voice Lock Embeddings (Voiceprints)** | Volatile RAM only (`Float32Array(192)`) | 192-dimensional speaker embedding and the voice sample of up to 10 seconds it was made from, used by Voice Lock (TSE). | **Never persisted to disk by default.** Automatically zeroed when capture stops, or instantly wiped via **1-click "Clear Voiceprint"**. |
| **UI Preferences** | `chrome.storage.local` / `chrome.storage.session` | Non-personal flags (such as whether the first-run Device Optimizer banner was dismissed, and active captured tab ID for lifecycle cleanup). | Deleted automatically if you uninstall the extension or clear extension storage. |

---

## 3. Tab Audio vs. Local Audio Sandbox

- **Live Tab Capture (`chrome.tabCapture`)** is used exclusively for **real-time local playback enhancement** (Voice Clean, Live Karaoke / Music Sep, Voice Lock) while you listen. HarmoChrono Studio **does not** record, rip, or export captured tab streams (such as YouTube or streaming services).
- **Local Audio Sandbox ("Local Lab")** operates exclusively on **local audio files** (`.wav`, `.mp3`, etc.) that you explicitly drop or select from your own computer. Any WAV file exported from Local Lab is encoded locally in browser RAM directly from your own local file.

---

## 4. Chrome Extension Permissions Explained

HarmoChrono Studio requests only the minimum permissions required for real-time on-device audio processing:

- **`sidePanel`**: Displays the HarmoChrono Studio control console alongside your active tab.
- **`tabCapture`** & **`activeTab`**: Captures audio from the specific browser tab you choose when you click **Capture Current Tab**, strictly on explicit user gesture.
- **`offscreen`**: Hosts the local Web Audio API (`AudioWorklet`) and WebGPU/WASM `Inference Worker` so audio stays uninterrupted when you close or reopen the Side Panel.
- **`storage`**: Remembers lightweight UI flags (e.g., first-run device optimizer status and captured tab lifecycle tracking across Service Worker sleep).
- **`host_permissions` (`https://huggingface.co/VoVanPhuc/HarmoChrono/*`, `https://*.hf.co/*`)**: Used solely when you explicitly choose to download version-pinned, SHA-256-verified HarmoChrono `.onnx` model weights from the HarmoChrono Hugging Face repository (and its LFS/Xet CDN redirects). No user data or audio is ever transmitted in those requests.

---

## 5. User Control & 1-Click Data Deletion

At any time, you can:
1. Click **Stop Capture** to immediately stop audio capture and wipe volatile replay and voiceprint RAM buffers.
2. Click **Clear Voiceprint** (in the Voice Lock tab or Settings Drawer) to immediately zero any in-RAM speaker clip and 192-dim embedding without deleting your cached model weights.
3. Click **Clear Weights Cache** (in the Settings Drawer) to delete all cached `.onnx` weights from `IndexedDB`.

---

## 6. Contact & Transparency

HarmoChrono Studio ships with zero remote executable code (zero external JS/WASM CDNs). All bundled runtimes (`onnxruntime-web`, MIT License) and source files can be inspected directly inside the extension package.
