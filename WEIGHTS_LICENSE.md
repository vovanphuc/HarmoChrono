# Model Weights & Dataset Licensing Notice

We believe in transparent, verifiable open-source licensing:

1. **Source Code, Architecture, ONNX Exporter, Inference Runtime, Integrations & Web Demo (`harmochrono/` & `integrations/`):**
   Licensed under **Apache License 2.0** ([LICENSE](./LICENSE)). Free for commercial and non-commercial use.

2. **Pre-trained Research Checkpoints (`HarmoChrono-Base` & `HarmoChrono-Pro`):**
   Licensed under **CC-BY-NC-SA-4.0** (Research / Non-Commercial / ShareAlike) because the training mixture includes non-commercial and share-alike public audio corpora (`EARS` — `CC-BY-NC-4.0`, `ESC-50` — `CC-BY-NC-3.0`, `DEMAND` — `CC-BY-SA-3.0`) alongside permissive corpora.

3. **Third-Party Credits & Attributions:**
   - **Original Implementation:** All `HarmoChrono` network modules, inference runtime, and quantized ONNX exports are original implementations.
   - **Public Datasets:** Microsoft DNS5 Challenge (`CC-BY-4.0` / public), LibriSpeech (`CC-BY-4.0`), OpenSLR RIRS_NOISES (`Apache-2.0`), MUSAN (`CC-BY-4.0`), DEMAND (`CC-BY-SA-3.0`), EARS (`CC-BY-NC-4.0`), ESC-50 (`CC-BY-NC-3.0`).
   - **Perceptual Loss Backbone (Training Only):** `microsoft/wavlm-base-plus` (`MIT` / `Apache-2.0`).

> **Need Commercial Apache-2.0 Weights?**
> The entire PyTorch architecture (`harmochrono/modeling_torch.py`), ONNX exporter, and streaming runtime are **Apache-2.0** — you can train commercial-clean weights from scratch on purely permissive datasets (`DNS5 + LibriSpeech + RIRS_NOISES + MUSAN + synthetic RIRs`).
