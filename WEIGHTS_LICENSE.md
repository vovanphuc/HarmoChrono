# Model Weights & Dataset Licensing Notice

We believe in transparent, verifiable open-source licensing:

1. **Source Code, Architecture, ONNX Exporter, Inference Runtime, Integrations & Web Demo (`harmochrono/` & `integrations/`):**
   Licensed under **Apache License 2.0** ([LICENSE](./LICENSE)). Free for commercial and non-commercial use.

2. **HarmoChrono v2 weights ([`VoVanPhuc/HarmoChrono-v2`](https://huggingface.co/VoVanPhuc/HarmoChrono-v2)):**
   Licensed under **Apache License 2.0** for personal and commercial use, including the ONNX and Core ML conversions. They were trained from scratch.

3. **Earlier weights ([`VoVanPhuc/HarmoChrono`](https://huggingface.co/VoVanPhuc/HarmoChrono)):**
   Licensed under **CC-BY-NC-SA-4.0** (Research / Non-Commercial / ShareAlike) because the training mixture includes non-commercial and share-alike public audio corpora (`EARS` — `CC-BY-NC-4.0`, `ESC-50` — `CC-BY-NC-3.0`, `DEMAND` — `CC-BY-SA-3.0`) alongside permissive corpora.

4. **Third-Party Credits & Attributions for the earlier weights:**
   - **Original Implementation:** All `HarmoChrono` network modules, inference runtime, and quantized ONNX exports are original implementations.
   - **Public Datasets:** Microsoft DNS5 Challenge (`CC-BY-4.0` / public), LibriSpeech (`CC-BY-4.0`), OpenSLR RIRS_NOISES (`Apache-2.0`), MUSAN (`CC-BY-4.0`), DEMAND (`CC-BY-SA-3.0`), EARS (`CC-BY-NC-4.0`), ESC-50 (`CC-BY-NC-3.0`).
   - **Perceptual Loss Backbone (Training Only):** `microsoft/wavlm-base-plus` (`MIT` / `Apache-2.0`).

5. **Speaker encoder (`speakers/campp_192.onnx` in both repositories):** 3D-Speaker CAM++, **Apache License 2.0**.
