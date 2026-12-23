/**
 * Lock-free ring buffers, exact delay-aligned stereo bypass FIFO,
 * and 5-second volatile replay buffer for HarmoChrono Studio.
 */

export class StereoRingBuffer {
  constructor(capacitySamples) {
    // Power-of-two capacity for fast bitmask wrap-around
    let cap = 1;
    while (cap < capacitySamples) cap <<= 1;
    this.capacity = cap;
    this.mask = cap - 1;
    this.left = new Float32Array(cap);
    this.right = new Float32Array(cap);
    this.readIdx = 0;
    this.writeIdx = 0;
    this.count = 0;
  }

  reset() {
    this.readIdx = 0;
    this.writeIdx = 0;
    this.count = 0;
    this.left.fill(0);
    this.right.fill(0);
  }

  get available() {
    return this.count;
  }

  get freeSpace() {
    return this.capacity - this.count;
  }

  push(srcL, srcR, length = srcL.length) {
    const n = Math.min(length, this.capacity);
    // If overflow, drop oldest samples to keep latency bounded (never unbounded backlog!)
    if (this.count + n > this.capacity) {
      const drop = this.count + n - this.capacity;
      this.readIdx = (this.readIdx + drop) & this.mask;
      this.count -= drop;
    }
    const mask = this.mask;
    const dstL = this.left;
    const dstR = this.right;
    let wi = this.writeIdx;
    for (let i = 0; i < n; i++) {
      dstL[wi] = srcL[i];
      dstR[wi] = srcR[i];
      wi = (wi + 1) & mask;
    }
    this.writeIdx = wi;
    this.count += n;
  }

  popInto(dstL, dstR, length = dstL.length) {
    const n = Math.min(length, this.count);
    const mask = this.mask;
    const srcL = this.left;
    const srcR = this.right;
    let ri = this.readIdx;
    for (let i = 0; i < n; i++) {
      dstL[i] = srcL[ri];
      dstR[i] = srcR[ri];
      ri = (ri + 1) & mask;
    }
    if (n < length) {
      dstL.fill(0.0, n, length);
      dstR.fill(0.0, n, length);
    }
    this.readIdx = ri;
    this.count -= n;
    return n;
  }
}

/**
 * Exact fixed-sample delay line for delay-aligned Wet/Dry & Hold-to-Compare bypass
 * (prevents comb-filtering / echo when mixing original vs processed audio).
 */
export class StereoDelayLine {
  constructor(delaySamples = 0) {
    this.setDelay(delaySamples);
  }

  setDelay(delaySamples) {
    const d = Math.max(0, Math.round(delaySamples));
    this.delaySamples = d;
    this.bufL = new Float32Array(Math.max(1, d));
    this.bufR = new Float32Array(Math.max(1, d));
    this.pos = 0;
  }

  reset() {
    this.bufL.fill(0);
    this.bufR.fill(0);
    this.pos = 0;
  }

  process(inL, inR, outL, outR, length = inL.length) {
    const d = this.delaySamples;
    if (d === 0) {
      outL.set(inL.subarray(0, length));
      outR.set(inR.subarray(0, length));
      return;
    }
    const bL = this.bufL;
    const bR = this.bufR;
    let p = this.pos;
    for (let i = 0; i < length; i++) {
      const dl = bL[p];
      const dr = bR[p];
      bL[p] = inL[i];
      bR[p] = inR[i];
      outL[i] = dl;
      outR[i] = dr;
      p += 1;
      if (p >= d) p = 0;
    }
    this.pos = p;
  }
}

/**
 * Volatile 5-second rolling A/B Replay Buffer (cleared on stop/tab-change; never persisted to disk).
 */
// Voice Lock takes its voice sample from this buffer, so the buffer has to hold a whole one.
export const VOICE_SAMPLE_SECONDS = 10;

export class VolatileReplayBuffer {
  constructor(sampleRate = 48000, seconds = VOICE_SAMPLE_SECONDS) {
    this.sampleRate = sampleRate;
    this.capacity = Math.round(sampleRate * seconds);
    this.origL = new Float32Array(this.capacity);
    this.origR = new Float32Array(this.capacity);
    this.procL = new Float32Array(this.capacity);
    this.procR = new Float32Array(this.capacity);
    this.writePos = 0;
    this.filled = 0;
  }

  clear() {
    this.origL.fill(0);
    this.origR.fill(0);
    this.procL.fill(0);
    this.procR.fill(0);
    this.writePos = 0;
    this.filled = 0;
  }

  append(origL, origR, procL, procR, length = origL.length) {
    const cap = this.capacity;
    let wp = this.writePos;
    for (let i = 0; i < length; i++) {
      this.origL[wp] = origL[i];
      this.origR[wp] = origR[i];
      this.procL[wp] = procL[i];
      this.procR[wp] = procR[i];
      wp += 1;
      if (wp >= cap) wp = 0;
    }
    this.writePos = wp;
    this.filled = Math.min(cap, this.filled + length);
  }

  /**
   * Snapshot chronological audio for the last `seconds` (up to filled length).
   */
  snapshot(which = "proc", maxSeconds = 5.0) {
    const n = Math.min(this.filled, Math.round(maxSeconds * this.sampleRate));
    const outL = new Float32Array(n);
    const outR = new Float32Array(n);
    if (n === 0) return { left: outL, right: outR, sampleRate: this.sampleRate };
    const srcL = which === "orig" ? this.origL : this.procL;
    const srcR = which === "orig" ? this.origR : this.procR;
    const cap = this.capacity;
    const start = (this.writePos - n + cap) % cap;
    const first = Math.min(n, cap - start);
    outL.set(srcL.subarray(start, start + first), 0);
    outR.set(srcR.subarray(start, start + first), 0);
    if (first < n) {
      outL.set(srcL.subarray(0, n - first), first);
      outR.set(srcR.subarray(0, n - first), first);
    }
    return { left: outL, right: outR, sampleRate: this.sampleRate };
  }
}
