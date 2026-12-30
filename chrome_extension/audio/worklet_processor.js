/**
 * HarmoChrono Studio — Real-Time AudioWorkletProcessor.
 *
 * Runs on Chrome's real-time audio rendering thread:
 *   - Buffers incoming stereo tab audio into fixed Block-B chunks -> sends to Inference Worker via MessagePort.
 *   - Receives time-aligned stereo stems (`vocL, vocR, accL, accR` for Music Sep; or `procL, procR, origL, origR` for Voice Clean / Voice Lock).
 *   - Performs instant (2.6 ms) stem mixing, Wet/Dry blending, Hold-to-Compare A/B, and soft-knee peak limiting.
 *   - Keeps the last 10 seconds in a volatile buffer (RAM-only, zero persistence) for the 5-second A/B replay and the Voice Lock sample.
 *   - Emits lightweight scalar level telemetry (`rmsIn`, `rmsOut`, `peakIn`, `peakOut`) at ~20 Hz for 60fps canvas visualization (zero audio copies!).
 *   - Automatic click-free Fail-Safe Passthrough if worker stalls, crashes, or underruns.
 */

import { StereoPeakLimiter } from "./limiter.js";
import { StereoRingBuffer, VolatileReplayBuffer } from "./ring_buffer.js";

class HarmoChronoStudioProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const opts = options?.processorOptions || {};
    this.ctxRate = sampleRate;
    this.blockSamples = opts.blockSamples || Math.round((80 * sampleRate) / 1000); // default 80 ms (B=8 @ 48k)
    this.targetPrebufferSamples = opts.prebufferSamples || Math.round((20 * sampleRate) / 1000);

    // State controls (instant 2.6 ms response)
    this.enabled = false;
    this.compareOriginal = false;
    this.mode = "voice_clean"; // "voice_clean" | "music_sep" | "voice_lock"
    this.wet = 1.0;            // 0..1 (Voice Clean / Voice Lock)
    this.vocalGain = 1.0;      // 0..1.5 (Music Sep)
    this.musicGain = 1.0;      // 0..1.5 (Music Sep)
    this.karaokeFallback = false;
    this.liteAudible = false;
    this.bassCoeff = 1 - Math.exp(-2 * Math.PI * 140 / sampleRate);
    this.trebleCoeff = 1 - Math.exp(-2 * Math.PI * 7000 / sampleRate);
    this.centerBass = this.centerLowPass = 0;
    this.sandboxBusy = false;  // pauses live block pushes during offline local sandbox pass

    // Smooth crossfade ramp (0 = live passthrough, 1 = processed ring output)
    this.activeMix = 0.0;
    this.rampStep = 1.0 / Math.max(1, Math.round(0.012 * sampleRate)); // 12 ms click-free crossfade
    this.primed = false;
    this.leadIn = 0;
    this.firstInputFrame = null;
    this.pipelineMs = null;
    this.failSafeActive = false;
    this.consecutiveUnderruns = 0;
    this.totalUnderruns = 0;

    // Input accumulation buffer for block handoff
    this._allocInputBlock(this.blockSamples);

    // Output ring buffers (1.5 seconds capacity to guarantee bounded latency)
    const cap = Math.round(1.5 * sampleRate);
    this.ringA = new StereoRingBuffer(cap); // proc (Voice Clean/Lock) or vocals (Music Sep)
    this.ringB = new StereoRingBuffer(cap); // orig (Voice Clean/Lock) or accomp (Music Sep)

    // Pre-allocated 128-sample render-quantum scratch arrays (zero GC in process())
    this._qAL = new Float32Array(128);
    this._qAR = new Float32Array(128);
    this._qBL = new Float32Array(128);
    this._qBR = new Float32Array(128);
    this._qMixL = new Float32Array(128);
    this._qMixR = new Float32Array(128);
    this._qOrigL = new Float32Array(128);
    this._qOrigR = new Float32Array(128);

    this.limiter = new StereoPeakLimiter(sampleRate, { ceiling: 0.96, threshold: 0.82, releaseMs: 80.0 });
    this.replay = new VolatileReplayBuffer(sampleRate);
    this.replayPaused = false;

    // Worker MessagePort (direct Offscreen Worker <-> AudioWorklet bridge)
    this.workerPort = null;
    this.seq = 0;

    // Telemetry accumulators (emitted ~20 Hz — zero extra buffer copies)
    this._telFrames = 0;
    this._telEvery = Math.round(sampleRate / 20);
    this._inSq = 0;
    this._outSq = 0;
    this._peakIn = 0;
    this._peakOut = 0;
    this._minLimGain = 1.0;

    this.port.onmessage = (ev) => this._onControlMessage(ev.data);
  }

  _allocInputBlock(nSamples) {
    this.blockSamples = Math.max(128, Math.round(nSamples));
    this.inBufL = new Float32Array(this.blockSamples);
    this.inBufR = new Float32Array(this.blockSamples);
    this.inFill = 0;
  }

  _resetStreams() {
    this.ringA.reset();
    this.ringB.reset();
    // Keep the filter history until its last 12 ms have faded into the live input.
    if (!this.liteAudible) {
      this.activeMix = 0;
      this.limiter.reset();
      this.centerBass = this.centerLowPass = 0;
    }
    this.inFill = 0;
    this.primed = false;
    this.leadIn = 0;
    this.firstInputFrame = null;
    this.pipelineMs = null;
    this.consecutiveUnderruns = 0;
  }

  _onControlMessage(msg) {
    if (!msg || typeof msg !== "object") return;
    switch (msg.type) {
      case "attach_worker_port":
        if (this.workerPort) this.workerPort.onmessage = null;
        this.workerPort = msg.port;
        this.workerPort.onmessage = (e) => this._onWorkerMessage(e.data);
        break;
      case "configure":
        if (typeof msg.blockSamples === "number" && msg.blockSamples !== this.blockSamples) {
          this._allocInputBlock(msg.blockSamples);
        }
        if (typeof msg.prebufferSamples === "number") {
          this.targetPrebufferSamples = Math.max(0, msg.prebufferSamples);
        }
        if (msg.mode) this.mode = msg.mode;
        this.failSafeActive = false;
        this.totalUnderruns = 0;
        this._resetStreams();
        break;
      case "params":
        if (typeof msg.enabled === "boolean") {
          if (msg.enabled !== this.enabled) {
            this.enabled = msg.enabled;
            if (this.enabled) {
              this.failSafeActive = false;
              this._resetStreams();
            }
          }
        }
        if (typeof msg.karaokeFallback === "boolean" && msg.karaokeFallback !== this.karaokeFallback) {
          this.karaokeFallback = msg.karaokeFallback;
          if (this.karaokeFallback) this.failSafeActive = false;
          this.totalUnderruns = 0;
          this._resetStreams();
        }
        if (typeof msg.compareOriginal === "boolean") this.compareOriginal = msg.compareOriginal;
        if (typeof msg.mode === "string") this.mode = msg.mode;
        if (typeof msg.wet === "number") this.wet = Math.max(0, Math.min(1, msg.wet));
        if (typeof msg.vocalGain === "number") this.vocalGain = Math.max(0, Math.min(1.5, msg.vocalGain));
        if (typeof msg.musicGain === "number") this.musicGain = Math.max(0, Math.min(1.5, msg.musicGain));
        if (typeof msg.replayPaused === "boolean") this.replayPaused = msg.replayPaused;
        if (typeof msg.sandboxBusy === "boolean") {
          if (msg.sandboxBusy !== this.sandboxBusy) {
            this.sandboxBusy = msg.sandboxBusy;
            this._resetStreams();
          }
        }
        break;
      case "fail_safe":
        this.karaokeFallback = false;
        this.failSafeActive = true;
        this._resetStreams();
        break;
      case "clear_replay":
        this.replay.clear();
        break;
      case "snapshot_replay": {
        const snap = this.replay.snapshot(msg.which || "proc", msg.seconds || 5.0);
        this.port.postMessage(
          {
            type: msg.purpose === "enroll" ? "enroll_snapshot" : "replay_snapshot",
            which: msg.which || "proc",
            reqId: msg.reqId || null,
            sampleRate: snap.sampleRate,
            left: snap.left,
            right: snap.right,
          },
          [snap.left.buffer, snap.right.buffer]
        );
        break;
      }
      case "reset":
        this.liteAudible = false;
        this.totalUnderruns = 0;
        this._resetStreams();
        if (msg.clearReplay) this.replay.clear();
        break;
    }
  }

  _onWorkerMessage(msg) {
    if (!msg || msg.type !== "block_out") return;
    if (!this.enabled || this.failSafeActive || this.sandboxBusy || this.karaokeFallback) return;
    // Cap ring backlog strictly (max blockSamples + prebuffer + 120ms) so latency can NEVER grow unbounded!
    const maxAllowed = this.blockSamples + this.targetPrebufferSamples + Math.round(0.12 * this.ctxRate);
    if (this.ringA.available > maxAllowed) {
      const drop = this.ringA.available - (this.blockSamples + this.targetPrebufferSamples);
      if (drop > 0) {
        const dL = new Float32Array(drop);
        const dR = new Float32Array(drop);
        this.ringA.popInto(dL, dR, drop);
        this.ringB.popInto(dL, dR, drop);
      }
    }
    this.ringA.push(msg.aL, msg.aR, msg.aL.length);
    this.ringB.push(msg.bL, msg.bR, msg.bL.length);
    this.consecutiveUnderruns = 0;
    // A complete 80 ms block already exceeds a 20 ms threshold. Reserve
    // the jitter margin in playback time instead of consuming it immediately.
    if (!this.primed && !this.leadIn && this.ringA.available) {
      this.firstInputFrame = msg.inputFrame;
      this.leadIn = this.targetPrebufferSamples;
      this.primed = this.leadIn === 0;
    }
  }

  // Reduce the vocal band shared by both channels. Leave the stereo difference
  // and most of the bass intact, and retain some center so mono never cancels.
  _renderKaraoke(inL, inR, n) {
    for (let i = 0; i < n; i++) {
      const mid = (inL[i] + inR[i]) * 0.5;
      this.centerBass += this.bassCoeff * (mid - this.centerBass);
      this.centerLowPass += this.trebleCoeff * (mid - this.centerLowPass);
      const cut = 0.9 * (this.centerLowPass - this.centerBass);
      this._qMixL[i] = inL[i] - cut;
      this._qMixR[i] = inR[i] - cut;
    }
  }

  process(inputs, outputs) {
    const input = inputs[0];
    const output = outputs[0];
    if (!output || output.length === 0) return true;

    const outL = output[0];
    const outR = output[1] || output[0];
    const n = outL.length; // 128

    if (!input || input.length === 0 || !input[0]) {
      outL.fill(0);
      if (outR !== outL) outR.fill(0);
      return true;
    }
    const inL = input[0];
    const inR = input[1] || input[0];

    // 1. Feed worker when active and healthy
    const live = this.enabled && !this.failSafeActive && !this.sandboxBusy;
    if (live && !this.karaokeFallback && this.workerPort) {
      let off = 0;
      while (off < n) {
        const take = Math.min(n - off, this.blockSamples - this.inFill);
        this.inBufL.set(inL.subarray(off, off + take), this.inFill);
        this.inBufR.set(inR.subarray(off, off + take), this.inFill);
        this.inFill += take;
        off += take;
        if (this.inFill >= this.blockSamples) {
          const sendL = new Float32Array(this.inBufL);
          const sendR = new Float32Array(this.inBufR);
          this.workerPort.postMessage(
            { type: "block_in", seq: this.seq++, inputFrame: currentFrame + off - this.blockSamples, sampleRate: this.ctxRate, left: sendL, right: sendR },
            [sendL.buffer, sendR.buffer]
          );
          this.inFill = 0;
        }
      }
    }

    // 2. Render output: either processed ring output or click-free fail-safe passthrough
    if (this.leadIn > 0) {
      this.leadIn = Math.max(0, this.leadIn - n);
      if (!this.leadIn) this.primed = true;
    }
    let haveProcessed = false;
    const lite = live && this.karaokeFallback;
    const renderLite = lite || this.liteAudible;
    if (renderLite) {
      this._renderKaraoke(inL, inR, n);
      haveProcessed = true;
    } else if (live && this.primed) {
      if (this.ringA.available >= n && this.ringB.available >= n) {
        this.ringA.popInto(this._qAL, this._qAR, n);
        this.ringB.popInto(this._qBL, this._qBR, n);
        haveProcessed = true;
        if (Number.isFinite(this.firstInputFrame)) {
          this.pipelineMs = (currentFrame - this.firstInputFrame) * 1000 / this.ctxRate;
          this.firstInputFrame = null;
        }
        this.consecutiveUnderruns = 0;

        if (this.mode === "music_sep") {
          // ringA = vocals, ringB = accomp; exact original = vocals + accomp
          const vg = this.compareOriginal ? 1.0 : this.vocalGain;
          const mg = this.compareOriginal ? 1.0 : this.musicGain;
          for (let i = 0; i < n; i++) {
            const vL = this._qAL[i], vR = this._qAR[i];
            const aL = this._qBL[i], aR = this._qBR[i];
            this._qOrigL[i] = vL + aL;
            this._qOrigR[i] = vR + aR;
            this._qMixL[i] = vg * vL + mg * aL;
            this._qMixR[i] = vg * vR + mg * aR;
          }
        } else {
          // Voice Clean / Voice Lock: ringA = cleaned/extracted voice, ringB = exact delay-aligned original
          const w = this.compareOriginal ? 0.0 : this.wet;
          const d = 1.0 - w;
          for (let i = 0; i < n; i++) {
            const pL = this._qAL[i], pR = this._qAR[i];
            const oL = this._qBL[i], oR = this._qBR[i];
            this._qOrigL[i] = oL;
            this._qOrigR[i] = oR;
            this._qMixL[i] = w * pL + d * oL;
            this._qMixR[i] = w * pR + d * oR;
          }
        }
      } else {
        this.totalUnderruns += 1;
        this.consecutiveUnderruns += 1;
        if (this.consecutiveUnderruns > 40) {
          // Sustained stall (~100 ms empty): gracefully fail-safe back to passthrough
          this.primed = false;
        }
      }
    } else if (!this.replayPaused) {
      // Even in standby / bypass, keep the volatile buffer rolling so a voice sample can be taken anytime.
      this.replay.append(inL, inR, inL, inR, n);
    }

    if (haveProcessed) {
      const limGain = this.limiter.processInPlace(this._qMixL, this._qMixR);
      if (limGain < this._minLimGain) this._minLimGain = limGain;
      if (!renderLite && !this.replayPaused) {
        this.replay.append(this._qOrigL, this._qOrigR, this._qMixL, this._qMixR, n);
      }
    }

    // Smooth click-free crossfade between live passthrough and processed audio
    const targetMix = renderLite ? Number(lite && !this.compareOriginal) : Number(haveProcessed);
    let mix = this.activeMix;
    const step = this.rampStep;
    let inSq = 0;
    let outSq = 0;
    let peakIn = this._peakIn;
    let peakOut = this._peakOut;

    for (let i = 0; i < n; i++) {
      if (mix < targetMix) {
        mix += step;
        if (mix > targetMix) mix = targetMix;
      } else if (mix > targetMix) {
        mix -= step;
        if (mix < targetMix) mix = targetMix;
      }
      const pL = haveProcessed ? this._qMixL[i] : inL[i];
      const pR = haveProcessed ? this._qMixR[i] : inR[i];
      const yL = this.replayPaused ? 0.0 : (1.0 - mix) * inL[i] + mix * pL;
      const yR = this.replayPaused ? 0.0 : (1.0 - mix) * inR[i] + mix * pR;
      outL[i] = yL;
      if (outR !== outL) outR[i] = yR;

      const iAbs = Math.max(Math.abs(inL[i]), Math.abs(inR[i]));
      const oAbs = Math.max(Math.abs(yL), Math.abs(yR));
      if (iAbs > peakIn) peakIn = iAbs;
      if (oAbs > peakOut) peakOut = oAbs;

      inSq += 0.5 * (inL[i] * inL[i] + inR[i] * inR[i]);
      outSq += 0.5 * (yL * yL + yR * yR);
    }
    this.activeMix = mix;
    this.liteAudible = renderLite && mix > 0;
    if (renderLite && !this.replayPaused) {
      // Lite has no model delay. Record the actual ramp, including Compare.
      this.replay.append(inL, inR, outL, outR, n);
    }
    this._inSq += inSq;
    this._outSq += outSq;
    this._peakIn = peakIn;
    this._peakOut = peakOut;
    this._telFrames += n;

    if (this._telFrames >= this._telEvery) {
      const rmsIn = Math.sqrt(this._inSq / this._telFrames);
      const rmsOut = Math.sqrt(this._outSq / this._telFrames);
      const bufferMs = (1000.0 * this.ringA.available) / this.ctxRate;
      const limDb = this._minLimGain < 0.999 ? 20.0 * Math.log10(this._minLimGain) : 0.0;
      this.port.postMessage({
        type: "telemetry",
        rmsIn,
        rmsOut,
        peakIn: this._peakIn,
        peakOut: this._peakOut,
        pipelineMs: this.pipelineMs,
        bufferMs: +bufferMs.toFixed(1),
        underruns: this.totalUnderruns,
        failSafe: this.failSafeActive,
        karaokeFallback: this.karaokeFallback,
        primed: this.primed,
        limDb: +limDb.toFixed(1),
      });
      this._telFrames = 0;
      this._inSq = 0;
      this._outSq = 0;
      this._peakIn = 0;
      this._peakOut = 0;
      this._minLimGain = 1.0;
    }

    return true;
  }
}

registerProcessor("harmochrono-studio-processor", HarmoChronoStudioProcessor);
