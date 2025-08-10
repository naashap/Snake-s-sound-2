// audio.js — Real-time /s/ detector, tightened to avoid false 'correct' on interdental /s/.
// תמצית: חישוב אנרגיה בתחומי תדרים, צנטרואיד, ZCR, 'פיקיות' ורול-אוף 85%.
// /ס/ תקינה — אנרגיה דומיננטית ומרוכזת ב-5–8 קה״צ, רול-אוף גבוה, יחס גבוה בין גבוהים לאמצע.
// /ס/ בין-שינית — אנרגיה דומיננטית ב-2–5 קה״צ, רול-אוף נמוך יותר, יחס גבוה לטווח האמצעי.

export class AudioSDetector {
  constructor({ graceMs = 1000, onState }) {
    this.ctx = null;
    this.src = null;
    this.an = null;
    this.freq = null;   // dB
    this.time = null;   // waveform
    this.sampleRate = 48000;
    this.graceMs = graceMs;
    this.onState = onState || (()=>{});

    this.lastCorrectTs = 0;
    this.lastHeardTs = 0;
    this.state = 'idle';
    this.enabled = false;
    this._freqIdx = null;
  }

  async start() {
    if (!navigator.mediaDevices?.getUserMedia) {
      this._setState('mic-fail');
      throw new Error('getUserMedia לא זמין בדפדפן זה.');
    }
    try {
      this.ctx = new (window.AudioContext || window.webkitAudioContext)();
      await this.ctx.resume();
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: false,
          noiseSuppression: false,
          autoGainControl: false,
          channelCount: 1,
          latency: 0
        }
      });
      this.src = this.ctx.createMediaStreamSource(stream);

      this.an = this.ctx.createAnalyser();
      this.an.fftSize = 2048;
      this.an.smoothingTimeConstant = 0.10; // תגובה מהירה יותר
      this.sampleRate = this.ctx.sampleRate;

      this.freq = new Float32Array(this.an.frequencyBinCount); // dB
      this.time = new Float32Array(this.an.fftSize); // waveform

      this.src.connect(this.an);
      this._freqIdx = this._makeFreqIndexer();
      this.enabled = true;
      this._setState('silence');
    } catch (err) {
      console.error(err);
      this._setState('mic-fail');
      throw err;
    }
  }

  stop() {
    this.enabled = false;
    try { this.src?.disconnect(); } catch {}
    try { this.ctx?.close(); } catch {}
    this._setState('idle');
  }

  _makeFreqIndexer() {
    const nyquist = this.sampleRate / 2;
    const n = this.an.frequencyBinCount;
    const hzPerBin = nyquist / n;
    const toIdx = (hz) => Math.max(0, Math.min(n - 1, Math.round(hz / hzPerBin)));

    return {
      toIdx, n, hzPerBin, nyquist,
      bands: {
        low:   [toIdx(0),     toIdx(2000)],
        mid:   [toIdx(2000),  toIdx(5000)],
        high:  [toIdx(5000),  toIdx(8000)],
        full:  [toIdx(0),     toIdx(10000)]
      }
    };
  }

  _dbToLin(db) { return Math.pow(10, db / 10); }

  _bandMeanLinear(dbArr, i0, i1) {
    let sum = 0;
    for (let i = i0; i < i1; i++) {
      const db = Math.max(-120, dbArr[i]);
      sum += this._dbToLin(db);
    }
    return sum / Math.max(1, (i1 - i0));
  }

  _spectralCentroid(dbArr) {
    const { n, hzPerBin } = this._freqIdx;
    let num = 0, den = 0;
    for (let i = 0; i < n; i++) {
      const p = this._dbToLin(Math.max(-120, dbArr[i]));
      const f = i * hzPerBin;
      num += f * p;
      den += p;
    }
    return den > 0 ? num / den : 0;
  }

  _peakiness(dbArr, i0, i1) {
    let peakDb = -200;
    let sum = 0, count = 0;
    for (let i = i0; i < i1; i++) {
      const v = Math.max(-120, dbArr[i]);
      if (v > peakDb) peakDb = v;
      sum += this._dbToLin(v);
      count++;
    }
    const meanLin = sum / Math.max(1, count);
    const peakLin = this._dbToLin(peakDb);
    return meanLin > 0 ? (peakLin / meanLin) : 0;
  }

  _rmsDb(timeArr) {
    let sum = 0;
    for (let i = 0; i < timeArr.length; i++) sum += timeArr[i]*timeArr[i];
    const rms = Math.sqrt(sum / timeArr.length);
    return 20 * Math.log10(rms + 1e-12);
  }

  _zcr(timeArr) {
    let zc = 0, prev = timeArr[0];
    for (let i = 1; i < timeArr.length; i++) {
      const cur = timeArr[i];
      if ((prev >= 0 && cur < 0) || (prev < 0 && cur >= 0)) zc++;
      prev = cur;
    }
    return zc / timeArr.length;
  }

  _rolloff(dbArr, pct=0.85) {
    // תדר שמתחתיו מצטברת pct מהאנרגיה
    const { n, hzPerBin } = this._freqIdx;
    let total = 0;
    const lin = new Float32Array(n);
    for (let i=0;i<n;i++){ const v = Math.max(-120, dbArr[i]); const p = this._dbToLin(v); lin[i]=p; total += p; }
    let acc = 0;
    for (let i=0;i<n;i++){
      acc += lin[i];
      if (acc >= total * pct){
        return i * hzPerBin;
      }
    }
    return n * hzPerBin;
  }

  step(nowMs) {
    if (!this.enabled) return { state: 'idle', moving: false };
    this.an.getFloatFrequencyData(this.freq);
    this.an.getFloatTimeDomainData(this.time);

    const rmsDb = this._rmsDb(this.time);
    const zcr = this._zcr(this.time);
    const { bands } = this._freqIdx;

    const lowE  = this._bandMeanLinear(this.freq, bands.low[0], bands.low[1]);
    const midE  = this._bandMeanLinear(this.freq, bands.mid[0], bands.mid[1]);
    const highE = this._bandMeanLinear(this.freq, bands.high[0], bands.high[1]);
    const totalE = lowE + midE + highE + 1e-12;

    const centroid = this._spectralCentroid(this.freq);
    const rolloff85 = this._rolloff(this.freq, 0.85);
    const peakinessHigh = this._peakiness(this.freq, bands.high[0], bands.high[1]);

    const HI_SHARE = highE / totalE;
    const MID_SHARE = midE / totalE;
    const HI_MID_RATIO = highE / (midE + 1e-12);

    // ספים מחמירים יותר
    const SILENCE_DB = -55;
    const MIN_RMS = -45;
    const MIN_ZCR = 0.06;

    let cls = 'noise';
    if (rmsDb < SILENCE_DB) {
      cls = 'silence';
    } else {
      const isCorrectS =
        HI_SHARE > 0.62 &&
        HI_MID_RATIO > 1.8 &&
        centroid > 5500 &&
        rolloff85 > 6000 &&
        zcr > MIN_ZCR &&
        peakinessHigh > 3.0 &&
        rmsDb > MIN_RMS;

      const isInterdental =
        MID_SHARE > 0.45 &&
        HI_MID_RATIO < 1.2 &&
        centroid >= 2000 && centroid < 5000 &&
        rolloff85 < 5200 &&
        rmsDb > (MIN_RMS - 7);

      if (isCorrectS) cls = 'correct';
      else if (isInterdental) cls = 'interdental';
      else cls = 'noise';
    }

    if (cls !== 'silence') this.lastHeardTs = nowMs;
    if (cls === 'correct') this.lastCorrectTs = nowMs;

    const moving = (nowMs - this.lastCorrectTs) < this.graceMs;
    const displayState = moving ? 'correct' : cls;
    if (displayState !== this.state) this._setState(displayState);
    return { state: displayState, moving };
  }

  _setState(s){ this.state = s; this.onState?.(s); }
}
