// app.py의 load_audio → denoise → crackle_probs 과정을 그대로 옮긴 것
import { arraySplit, istft, melFilterbank, resamplePoly, roundHalfEven, stdUnbiased, stft } from "./dsp.js";

export const SR = 4000;
export const MAX_SECONDS = 60;
const WINDOW = 250, STEP = 125;

export class Analyzer {
  constructor(ort, config, denoiser, judges) {
    this.ort = ort;
    this.cfg = config;
    this.denoiser = denoiser;
    this.judges = judges;
    this.fb = melFilterbank(config.feature);
  }

  // ① 전처리: 모노(이미 처리됨), 4000Hz, 평균 제거, 최대 음량 0.99
  prepare(data, rate) {
    let a = resamplePoly(data, SR, rate, MAX_SECONDS * SR).map(Math.fround);
    if (a.length < 2 * SR) throw new Error("녹음이 너무 짧습니다. 2초 이상의 폐음을 올려주세요.");
    let mean = 0;
    for (const v of a) mean += v;
    mean = Math.fround(mean / a.length);
    let peak = 0;
    for (let i = 0; i < a.length; i++) { a[i] = Math.fround(a[i] - mean); peak = Math.max(peak, Math.abs(a[i])); }
    if (peak < 1e-4) throw new Error("소리가 거의 들어 있지 않습니다.");
    return a.map((v) => Math.fround((v / peak) * 0.99));
  }

  // ② 노이즈 제거: 20초 이하 조각마다 STFT → U-Net 마스크 → 역STFT
  async denoise(x, onProgress) {
    const { nfft, win, hop } = this.cfg.denoiser;
    const pieces = arraySplit(x, Math.ceil(x.length / (20 * SR)));
    const out = new Float64Array(x.length);
    let pos = 0;
    for (let p = 0; p < pieces.length; p++) {
      const piece = pieces[p];
      const scale = stdUnbiased(piece) + 1e-6;
      const S = stft(piece.map((v) => v / scale), nfft, hop, win, "constant");
      const T = S.frames, Tp = T + ((8 - (T % 8)) % 8);
      const h = new Float32Array(3 * 128 * Tp);
      for (let b = 0; b < 128; b++) {
        for (let t = 0; t < T; t++) {
          const re = S.re[b][t], im = S.im[b][t], i = b * Tp + t;
          h[i] = re;
          h[128 * Tp + i] = im;
          h[2 * 128 * Tp + i] = Math.log10(Math.hypot(re, im) + 1e-3);
        }
        for (let t = T; t < Tp; t++) h[2 * 128 * Tp + b * Tp + t] = -3;   // log10(0 + 1e-3)
      }
      const res = await this.denoiser.run({ spec: new this.ort.Tensor("float32", h, [1, 3, 128, Tp]) });
      const m = res.mask.data;
      const Zr = [], Zi = [];
      for (let b = 0; b < 129; b++) {
        const zr = new Float64Array(T), zi = new Float64Array(T);
        if (b < 128) {
          for (let t = 0; t < T; t++) {
            const g = 1 + m[b * Tp + t], q = m[128 * Tp + b * Tp + t];
            zr[t] = S.re[b][t] * g - S.im[b][t] * q;
            zi[t] = S.re[b][t] * q + S.im[b][t] * g;
          }
        }
        Zr.push(zr); Zi.push(zi);
      }
      const y = istft(Zr, Zi, nfft, hop, win, piece.length);
      for (let i = 0; i < y.length; i++) out[pos + i] = Math.fround(y[i] * scale);
      pos += piece.length;
      onProgress?.((p + 1) / pieces.length);
    }
    return out;
  }

  // 분류용 특징: 창 길이 3가지 멜 스펙트로그램, 주파수마다 중앙값을 빼서 청진기 음색 보정
  features(x) {
    const ft = this.cfg.feature;
    let peak = 0;
    for (const v of x) peak = Math.max(peak, Math.abs(v));
    const w = x.map((v) => Math.fround(roundHalfEven(Math.fround(v / (peak + 1e-9)) * 0.99 * 32767) / 32768));
    const chans = [];
    for (const win of ft.wins) {
      const S = stft(w, ft.n_fft, ft.hop, win, "constant");
      const T = S.frames, rows = [];
      const power = S.re.map((r, b) => r.map((v, t) => v * v + S.im[b][t] * S.im[b][t]));
      for (const fbRow of this.fb) {
        const db = new Float64Array(T);
        for (let t = 0; t < T; t++) {
          let s = 0;
          for (let k = 0; k < fbRow.length; k++) if (fbRow[k]) s += fbRow[k] * power[k][t];
          db[t] = 10 * Math.log10(s + 1e-10);
        }
        const sorted = Float64Array.from(db).sort();
        const med = sorted[Math.floor((T - 1) / 2)];   // torch.median은 짝수 개일 때 작은 쪽 값
        rows.push(db.map((v) => Math.min(6, Math.max(-3, (v - med) / 10))));
      }
      chans.push(rows);
    }
    return chans;   // [3][64][T]
  }

  // ③ 분류: 2.5초 구간을 1.25초씩 옮겨가며 수포음 확률 계산
  async crackleProbs(x, onProgress) {
    const ft = this.cfg.feature, FRAMES = (ft.seconds * ft.sr) / ft.hop;
    const feat = this.features(x), total = feat[0][0].length, win = Math.min(WINDOW, total);
    const starts = [];
    for (let s = 0; s <= Math.max(total - WINDOW, 0); s += STEP) starts.push(s);
    const z = new Float64Array(starts.length), BATCH = 8, per = 3 * 64 * FRAMES;
    for (let b0 = 0; b0 < starts.length; b0 += BATCH) {
      const group = starts.slice(b0, b0 + BATCH), data = new Float32Array(group.length * per);
      group.forEach((s, gi) => {
        for (let c = 0; c < 3; c++) for (let m = 0; m < 64; m++) {
          const row = feat[c][m], o = gi * per + (c * 64 + m) * FRAMES;
          for (let t = 0; t < FRAMES; t++) data[o + t] = row[s + (t % win)];
        }
      });
      const input = new this.ort.Tensor("float32", data, [group.length, 3, 64, FRAMES]);
      for (const j of this.judges) {
        const r = await j.run({ feat: input });
        r.logit.data.forEach((v, gi) => { z[b0 + gi] += v / this.judges.length; });
      }
      onProgress?.(Math.min(1, (b0 + group.length) / starts.length));
    }
    const [a, b] = this.cfg.calibration;
    const probs = Array.from(z, (v) => 1 / (1 + Math.exp(-(a * v + b))));
    const times = starts.map((s) => ((s + win / 2) * ft.hop) / SR);
    return { times, probs };
  }
}
