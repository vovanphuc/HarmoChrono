---
title: HarmoChrono Real-Time Voice Isolator (WebGPU / WASM)
emoji: 🎙️
colorFrom: green
colorTo: blue
sdk: static
pinned: false
license: apache-2.0
suggested_hardware: cpu-basic
---

# HarmoChrono Browser Studio (`sdk: static`)

100% client-side 48 kHz causal Voice Isolator powered by **ONNX Runtime Web (WebGPU Block-64 FP16 / WASM INT8)**.
Uses a 6-step Hillis-Steele parallel prefix scan (`640 ms` causal block per WebGPU call) with zero grouped Conv ops and zero-copy GPU-resident KV/SSM state (`preferredOutputLocation: "gpu-buffer"`).
Zero server inference costs, zero GPU queue, full user privacy.

## Run Locally

```bash
python3 -m http.server 8080 --directory integrations/web_audioworklet
# Open http://localhost:8080 and load your local .onnx file or HF URL!
```

## Deploy to Hugging Face Spaces

1. Create a new Space on Hugging Face with **SDK: Static**.
2. Upload `index.html`, `harmochrono_web.js`, `presets/`, and this `README.md`.
3. Point the model URLs in `index.html` to `VoVanPhuc/HarmoChrono` (or your fork).
