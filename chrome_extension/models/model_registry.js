/**
 * Versioned Model Catalog for HarmoChrono Studio (v1.2.1).
 *
 * All remote weights are pinned to immutable Hugging Face commit revision + SHA-256
 * on `VoVanPhuc/HarmoChrono` (snapshot `56cf885996d29225df2b32ec8c1c0933cf729915`).
 *
 * Algorithmic delay uses the exact causal formula:
 *   (N_FFT - Hop + (Lookahead + BlockFrames - 1) * Hop) / SampleRate
 */

export const HF_REPO = "VoVanPhuc/HarmoChrono";
export const HF_REVISION = "56cf885996d29225df2b32ec8c1c0933cf729915";
export const HF_BASE = `https://huggingface.co/${HF_REPO}/resolve/${HF_REVISION}`;

export const CAMPP_SPEAKER_ENCODER = {
  id: "campp_192",
  name: "3D-Speaker CAM++ 16k Encoder (Apache-2.0)",
  url: `${HF_BASE}/speakers/campp_192.onnx`,
  sha256: "53cab20ba8f2eb2f6e2d89ecc18e88ef3222169b61b4419cbc13666744a4574b",
  approxSizeMb: 27.0,
  fileName: "campp_192.onnx",
};

export const MODEL_CATALOG = [
  {
    id: "se_base_16k_b4",
    mode: "voice_clean",
    name: "Voice Clean 16k (Low-Latency B4)",
    shortName: "Base 16k · B4",
    kind: "se",
    sampleRate: 16000,
    nFft: 640,
    hop: 160,
    nBands: 30,
    lookaheadFrames: 2,
    blockFrames: 4,
    algorithmicDelayMs: 80.0,
    provider: "webgpu",
    precision: { fp16: "model_wgpu_b4_fp16.onnx", fp32: "model_wgpu_b4_fp32.onnx" },
    approxSizeMb: { fp16: 23.1, fp32: 44.3 },
    status: "public_released",
    p0Measured: { rtf: 0.691, p95Ms: 8.19, p99Ms: 8.48, device: "Chrome 144 WebGPU FP32 60s soak (RTX 3060)" },
    remoteUrls: {
      fp16: `${HF_BASE}/base_16k/model_wgpu_b4_fp16.onnx`,
      fp32: `${HF_BASE}/base_16k/model_wgpu_b4_fp32.onnx`,
    },
    sha256: {
      fp16: "e1383eb899c4dafbaf34567171934e5ac1b7ef8c9d554105500bde61b7e8c68a",
      fp32: "d71d901dfc1505bedad963767b4cf2cc738a0cd6dc6473c60812f31724111330",
    },
  },
  {
    id: "se_base_16k_b8",
    mode: "voice_clean",
    name: "Voice Clean 16k (Ultra-Stable B8)",
    shortName: "Base 16k · B8",
    kind: "se",
    sampleRate: 16000,
    nFft: 640,
    hop: 160,
    nBands: 30,
    lookaheadFrames: 2,
    blockFrames: 8,
    algorithmicDelayMs: 120.0,
    provider: "webgpu",
    precision: { fp16: "model_wgpu_b8_fp16.onnx", fp32: "model_wgpu_b8_fp32.onnx" },
    approxSizeMb: { fp16: 23.2, fp32: 44.4 },
    status: "public_released",
    recommended: true,
    p0Measured: { rtf: 0.484, p95Ms: 5.45, p99Ms: 5.64, device: "Chrome 144 WebGPU FP32 60s soak (RTX 3060)" },
    remoteUrls: {
      fp16: `${HF_BASE}/base_16k/model_wgpu_b8_fp16.onnx`,
      fp32: `${HF_BASE}/base_16k/model_wgpu_b8_fp32.onnx`,
    },
    sha256: {
      fp16: "2aeffef39ceea122be700ecce953677b4d038d9d5d832f0286cc1e0797df57e6",
      fp32: "6459ee8a359a790ff330e6144ce90dd16bd8b4031832005e421bea9b8f1016e2",
    },
  },
  {
    id: "se_base_48k_b8",
    mode: "voice_clean",
    name: "Heavy SE 48k Studio (B8)",
    shortName: "SE Base 48k · B8",
    kind: "se",
    sampleRate: 48000,
    nFft: 2048,
    hop: 480,
    nBands: 46,
    lookaheadFrames: 2,
    blockFrames: 8,
    algorithmicDelayMs: 122.67,
    provider: "webgpu",
    precision: { fp16: "model_wgpu_b8_fp16.onnx", fp32: "model_wgpu_b8_fp32.onnx" },
    approxSizeMb: { fp16: 25.6, fp32: 48.5 },
    status: "public_released",
    p0Measured: { rtf: 0.651, p95Ms: 7.15, p99Ms: 7.68, device: "Chrome 144 WebGPU FP32 60s soak (RTX 3060)" },
    remoteUrls: {
      fp16: `${HF_BASE}/se_base_48k/model_wgpu_b8_fp16.onnx`,
      fp32: `${HF_BASE}/se_base_48k/model_wgpu_b8_fp32.onnx`,
    },
    sha256: {
      fp16: "b6b27fbbe4c9bfcc2aedcfa0840cfe9fc9007b0e9bd1117ba65338f15ef5b6f0",
      fp32: "a6177cc68a33163807e4ead3868f423fa536c9874589fee989aef69845f836bc",
    },
  },
  {
    id: "pro_48k_b8",
    mode: "voice_clean",
    name: "Voice Clean Pro 48k (B8)",
    shortName: "Pro 48k · B8",
    kind: "se",
    sampleRate: 48000,
    nFft: 2048,
    hop: 480,
    nBands: 46,
    lookaheadFrames: 2,
    blockFrames: 8,
    algorithmicDelayMs: 122.67,
    provider: "webgpu",
    precision: { fp16: "model_wgpu_b8_fp16.onnx", fp32: "model_wgpu_b8_fp32.onnx" },
    approxSizeMb: { fp16: 45.6, fp32: 87.5 },
    status: "public_released",
    remoteUrls: {
      fp16: `${HF_BASE}/pro/model_wgpu_b8_fp16.onnx`,
      fp32: `${HF_BASE}/pro/model_wgpu_b8_fp32.onnx`,
    },
    sha256: {
      fp16: "d7f2f0aa062ad6802c687727340268ade3922a3974b50ae55319165aad77f2d9",
      fp32: "2594f6c3b5b4c98d822bf8ff2f5fdfb1653b2e1065e54639fc6ca07e79e609b8",
    },
  },
  {
    id: "sep_base_48k_b8",
    mode: "music_sep",
    name: "Music Sep 48k Stereo (Live Karaoke · B8)",
    shortName: "Sep Base 48k · B8",
    kind: "sep",
    sampleRate: 48000,
    nFft: 2048,
    hop: 480,
    nBands: 46,
    lookaheadFrames: 2,
    blockFrames: 8,
    algorithmicDelayMs: 122.67,
    provider: "webgpu",
    precision: { fp16: "model_wgpu_b8_fp16.onnx", fp32: "model_wgpu_b8_fp32.onnx" },
    approxSizeMb: { fp16: 27.9, fp32: 55.1 },
    status: "public_released",
    recommended: true,
    p0Measured: { rtf: 0.766, p95Ms: 8.22, p99Ms: 9.36, device: "Chrome 144 WebGPU FP32 60s soak (RTX 3060)" },
    remoteUrls: {
      fp16: `${HF_BASE}/sep_base_48k/model_wgpu_b8_fp16.onnx`,
      fp32: `${HF_BASE}/sep_base_48k/model_wgpu_b8_fp32.onnx`,
    },
    sha256: {
      fp16: "1eb3a1f21b803b8e6d76f9d6a3c671047397e1f890007bb00ba69a7b7582b49c",
      fp32: "fe3d8f9eaead47fc47e2f7af4ddc03564390646b2b4273e13fb9e2a14295b84f",
    },
  },
  {
    id: "tse_base_16k_b8",
    mode: "voice_lock",
    name: "Voice Lock 16k TSE (Keep / Mute · B8 + CAM++)",
    shortName: "TSE 16k · B8",
    kind: "tse",
    sampleRate: 16000,
    nFft: 640,
    hop: 160,
    nBands: 30,
    lookaheadFrames: 2,
    blockFrames: 8,
    algorithmicDelayMs: 120.0,
    provider: "webgpu",
    precision: { fp16: "model_wgpu_b8_fp16.onnx", fp32: "model_wgpu_b8_fp32.onnx" },
    approxSizeMb: { fp16: 30.7, fp32: 53.2 },
    status: "public_released",
    recommended: true,
    requiresSpeakerEncoder: true,
    p0Measured: { rtf: 0.574, p50Ms: 5.70, device: "Chrome 144 WebGPU FP32 (RTX 3060)" },
    remoteUrls: {
      fp16: `${HF_BASE}/tse_16k/model_wgpu_b8_fp16.onnx`,
      fp32: `${HF_BASE}/tse_16k/model_wgpu_b8_fp32.onnx`,
    },
    sha256: {
      fp16: "ffcd8ef028d77708b111d0c157fe9205f657e1506e7a87741d6b093321c5e932",
      fp32: "b9d958517ab6005c19fc6b26b755e4de569ac67e8701701bbebf7267443b2400",
    },
  },
];

export function getModelEntry(id) {
  return MODEL_CATALOG.find((m) => m.id === id) || null;
}

export function getModelsByMode(mode) {
  return MODEL_CATALOG.filter((m) => m.mode === mode);
}

// Refresh only superseded public graphs. Leave user-imported ONNX files alone.
const obsoleteWeights = new Set([
  "c7a49b39de8b25a0193a432ee2053c17a51d86e2facb700da8b2f66d9c0f9216",
  "95d82bbe7a7873c8401ca01368db5c55aa74e11d63aa281406ce4fec50ceea8c",
  "3199d2652b08aa202f3ef00e62a9feabbd20730c88ed932cafdc466f5f85d850",
  "1a48e26a7400e13236ee0fbb4bbf31927a8dc01cf8c91e469c38b9edb8b3e824",
  "e38aa9825e4abf715f27b1df820f75267b546a9b976204d8eefbc95837c0337d",
  "e6c792cc9aa95f27ec7086ed36f89bafcb1858f6db1d60f45592839c3ce8d4ad",
  "2513f4d9632e7280de70257dc89d45403ba1fbc61e5f47dc0323feb3fdb0012f",
]);

export function isCurrentWeight(record) {
  return record != null && !obsoleteWeights.has(record.sha256);
}
