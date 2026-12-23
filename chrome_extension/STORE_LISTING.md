# HarmoChrono Studio — Chrome Web Store Submission Sheet

> Ready-to-paste copy and checklist for the Chrome Web Store Developer Dashboard (**Package:** `dist/harmochrono-studio-v1.2.1.zip`).
>
> **Important pre-submit check:** Push the latest `chrome_extension/PRIVACY.md` to GitHub `main` **before** clicking *Submit for review*, so the public Privacy Policy URL matches the narrowed `host_permissions` in `manifest.json`.

---

## 1. Upload Package

- **ZIP file:** `chrome_extension/dist/harmochrono-studio-v1.2.1.zip` (`~5.10 MB`, Manifest V3, all `onnxruntime-web` JS/WASM/Worker files bundled locally)

---

## 2. Store Listing Tab

The title and summary come from `_locales/<language>/messages.json`. Chrome shows the version for the visitor's language. Paste the detailed description for each language in the dashboard.

### English

**Title** (49 of 75 characters)
```text
HarmoChrono Studio: Vocal Remover & Noise Remover
```

**Summary** (130 of 132 characters)
```text
Remove vocals or background music, clean noisy audio, or keep one voice. Works in any tab and on your files. Free, on your device.
```

**Detailed description**
```text
Take the vocals out of a song, take the music out of a video, clean up a noisy recording, or keep just one person's voice. HarmoChrono Studio works on the sound of any tab while you listen, and on your own audio and video files. Everything runs on your computer. Nothing is uploaded and there is no account.

WHAT YOU CAN DO

• Vocal remover and karaoke. Turn the singer down and sing along, solo the vocals, or set both levels yourself.
• Background music remover. Keep the voices and drop the music in videos, lectures and podcasts.
• Noise remover. Reduce traffic, fans, barking, chatter and room echo so speech is easier to follow.
• Voice Lock. Give it about 10 seconds of one person's voice, then keep only that person or mute only that person, even when people talk over each other.
• Your own files. Open a song, a recording or a video of up to 10 minutes, compare before and after, and save the sound as WAV files.

BEFORE YOU INSTALL

• Live processing needs a graphics card that Chrome can use through WebGPU. Settings > Device > Benchmark tells you whether your computer keeps up. Files also work on slower computers, they just take longer.
• Each tool downloads its model once, about 25 to 90 MB, and keeps it on your computer.
• It changes what you hear. It does not change what others on a call hear from your microphone.

PRIVACY

• No audio, voice samples or usage data leave your computer.
• Sound captured from a tab is played back to you and never saved. Only files you open yourself can be exported.

Free and open source. Code: Apache 2.0. Model weights: CC BY-NC-SA 4.0, for non-commercial use.
```

### Tiếng Việt

**Title** (51 of 75 characters)
```text
HarmoChrono Studio: Tách lời bài hát & Lọc tiếng ồn
```

**Summary** (127 of 132 characters)
```text
Tách lời, bỏ nhạc nền, lọc tiếng ồn hoặc chỉ giữ một giọng nói. Dùng cho mọi tab và file của bạn. Miễn phí, chạy ngay trên máy.
```

**Detailed description**
```text
Tách lời khỏi bài hát, bỏ nhạc nền khỏi video, làm sạch bản thu bị ồn, hoặc chỉ giữ giọng của một người. HarmoChrono Studio xử lý âm thanh của tab bất kỳ ngay khi bạn đang nghe, và cả file âm thanh, video của bạn. Mọi thứ chạy trên máy bạn, không tải gì lên mạng, không cần tài khoản.

BẠN LÀM ĐƯỢC GÌ

• Tách lời và hát karaoke. Tắt giọng ca sĩ để hát theo, chỉ nghe lời, hoặc tự chỉnh hai mức âm lượng.
• Bỏ nhạc nền. Giữ lại lời nói trong video, bài giảng và podcast.
• Lọc tiếng ồn. Giảm tiếng xe, quạt, chó sủa, tiếng nói chuyện xung quanh và tiếng vang để nghe lời nói rõ hơn.
• Khóa giọng. Đưa khoảng 10 giây giọng của một người, rồi chỉ giữ hoặc chỉ tắt đúng giọng người đó, kể cả khi nhiều người nói cùng lúc.
• File của bạn. Mở bài hát, bản thu hoặc video dài tới 10 phút, nghe so sánh trước và sau, rồi lưu phần tiếng thành file WAV.

TRƯỚC KHI CÀI

• Xử lý trực tiếp cần card đồ họa mà Chrome dùng được qua WebGPU. Vào Cài đặt > Thiết bị > Đo tốc độ để biết máy bạn có theo kịp không. Máy yếu vẫn xử lý được file, chỉ lâu hơn.
• Mỗi công cụ tải model một lần, khoảng 25 đến 90 MB, và lưu trên máy bạn.
• Tiện ích thay đổi âm thanh bạn nghe. Nó không thay đổi âm thanh người khác nghe từ micro của bạn.

QUYỀN RIÊNG TƯ

• Âm thanh, giọng mẫu và dữ liệu sử dụng không rời khỏi máy bạn.
• Âm thanh từ tab chỉ phát lại cho bạn nghe và không được lưu. Chỉ file bạn tự mở mới xuất ra được.

Miễn phí, mã nguồn mở. Mã nguồn: Apache 2.0. Trọng số model: CC BY-NC-SA 4.0, dùng phi thương mại.
```

### Category & Language
- **Category:** `Tools`
- **Languages:** `English`, `Vietnamese`

### Graphic Assets *(all verified 24-bit RGB PNG, zero alpha)*
| Asset Slot | Required Size | Local File |
|---|---|---|
| Store Icon | `128×128` | `chrome_extension/assets/icons/icon128.png` |
| Screenshot 1 (Voice Clean) | `1280×800` | `chrome_extension/store_assets/01_voice_clean_1280x800.png` |
| Screenshot 2 (Music Splitter) | `1280×800` | `chrome_extension/store_assets/02_music_splitter_1280x800.png` |
| Screenshot 3 (Voice Lock) | `1280×800` | `chrome_extension/store_assets/03_voice_lock_1280x800.png` |
| Screenshot 4 (Local Lab) | `1280×800` | `chrome_extension/store_assets/04_local_files_1280x800.png` |
| Small Promo Tile | `440×280` | `chrome_extension/store_assets/promo_tile_440x280.png` |
| Marquee Promo Tile | `1400×560` | `chrome_extension/store_assets/marquee_1400x560.png` |

### Additional Fields
- **Homepage URL:** `https://github.com/vovanphuc/HarmoChrono`
- **Support URL:** `https://github.com/vovanphuc/HarmoChrono/issues`

---

## 3. Privacy Practices Tab

### Single Purpose Description
```text
Real-time, 100% on-device audio enhancement, vocal/music separation, and target speaker isolation for the user's active browser tab and local audio files.
```

### Permission Justifications

#### `sidePanel`
```text
Displays the HarmoChrono Studio audio control console (Voice Clean, Music Splitter, Voice Lock, Local Lab, live waveform meters, and settings) alongside the user's active tab without injecting UI overlays into web pages.
```

#### `tabCapture`
```text
Captures the live audio stream of the user's active tab strictly after an explicit user click on "Capture current tab" so the extension can run real-time on-device speech denoising, stereo vocal/music separation, or target speaker isolation and play the processed audio back to the user. Captured tab audio is never recorded, saved, exported, or uploaded.
```

#### `activeTab`
```text
Grants temporary access to identify and capture audio only from the currently active tab explicitly chosen by the user when invoking the extension, and to automatically stop capture and wipe volatile RAM buffers when that tab closes or navigates.
```

#### `offscreen`
```text
Creates a single offscreen document (with reasons USER_MEDIA, AUDIO_PLAYBACK and WORKERS) to host the Web Audio API AudioWorklet pipeline and dedicated WebGPU/WASM inference Web Worker so processed tab audio continues playing cleanly even if the user closes or collapses the Side Panel.
```

#### `storage`
```text
Stores lightweight non-personal UI preferences in chrome.storage.local (such as whether the first-run device recommendation card was dismissed) and ephemeral session state in chrome.storage.session (the active captured tab ID for clean lifecycle teardown if the Service Worker suspends). No audio, browsing history, or personal data is stored.
```

#### Host Permissions (`https://huggingface.co/VoVanPhuc/HarmoChrono/*`, `https://*.hf.co/*`)
```text
Used exclusively when the user explicitly clicks to download version-pinned, static .onnx neural network weight files from the official VoVanPhuc/HarmoChrono Hugging Face repository (which issues 302 redirects to *.hf.co LFS/Xet CDN hosts). Every downloaded weight file is verified against a hardcoded SHA-256 digest before being cached in local IndexedDB. No user data, cookies, or audio are transmitted in these requests, and no content scripts are injected into any host.
```

### Remote Code
- **Are you using remote code?** Select: **`No, I am not using Remote code`**
- *(If a justification box appears)*:
```text
All executable JavaScript, Web Worker, AudioWorklet, and WebAssembly binaries (including onnxruntime-web) are bundled directly inside the extension ZIP under vendor/ort/. External fetches to Hugging Face retrieve strictly static binary tensor weights (.onnx) verified by hardcoded SHA-256 hashes — never executable scripts or WebAssembly code.
```

### Data Usage Disclosures
- **Do you collect or transmit any of the following user data?** Leave **ALL** checkboxes **UNCHECKED** (zero data collected or transmitted).
- **Certifications:** Check **ALL 3** certification statements (data is not sold to third parties; not used/transferred for purposes unrelated to the single purpose; not used for creditworthiness or lending).

### Privacy Policy URL
```text
https://github.com/vovanphuc/HarmoChrono/blob/main/chrome_extension/PRIVACY.md
```

---

## 4. Reviewer Testing Instructions *(Paste into "Instructions for testing" if shown on the Package / Distribution tab)*

```text
No login, account, or API key is required. All processing runs 100% locally in Chrome.

1. Open any browser tab playing speech or music (for example, an HTML5 audio/video player or podcast page).
2. Click the HarmoChrono Studio toolbar icon to open the Chrome Side Panel.
3. Click "Capture current tab" and then click "Load / Activate Model" under Voice Clean (or Music Splitter). The extension downloads the SHA-256-verified .onnx weights directly from Hugging Face into local IndexedDB and processes the live tab audio locally with real-time IN/OUT waveforms, Clean Strength / Vocals & Music sliders, Hold-to-Compare bypass, and a 5-second A/B replay from a 10-second volatile buffer.
4. Click "Stop capture" to restore normal tab audio playback and wipe all volatile RAM buffers.
5. (Optional) Open the "Files" (Local Lab) tab, open any local .wav, .mp3 or .mp4 of up to 10 minutes, click "Process file", compare Original vs. Processed, and test local WAV export. Note that WAV export is strictly scoped to user-provided local files; live tab audio cannot be recorded or exported.
```
