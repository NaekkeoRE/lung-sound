// 소리 처리 함수 모음. Python(app.py, scipy, torch)과 같은 결과가 나오도록 만들었다.

// ---------- wav 파일 읽기 (soundfile과 같은 방식으로 -1~1 범위로 바꿈) ----------
export function parseWav(buffer) {
  const v = new DataView(buffer);
  const tag = (o) => String.fromCharCode(v.getUint8(o), v.getUint8(o + 1), v.getUint8(o + 2), v.getUint8(o + 3));
  if (buffer.byteLength < 12 || tag(0) !== "RIFF" || tag(8) !== "WAVE") return null;
  let fmt = null, pos = 12;
  while (pos + 8 <= buffer.byteLength) {
    const id = tag(pos);
    let size = v.getUint32(pos + 4, true);
    const body = pos + 8;
    if (id === "fmt ") {
      let format = v.getUint16(body, true);
      if (format === 0xfffe && size >= 26) format = v.getUint16(body + 24, true);
      fmt = { format, channels: v.getUint16(body + 2, true), rate: v.getUint32(body + 4, true),
              block: v.getUint16(body + 12, true), bits: v.getUint16(body + 14, true) };
    } else if (id === "data") {
      if (!fmt) return null;
      size = Math.min(size, buffer.byteLength - body);
      const n = Math.floor(size / fmt.block);
      const { channels: ch, bits, format } = fmt;
      const bytes = bits / 8;
      let read;
      if (format === 1 && bits === 16) read = (o) => v.getInt16(o, true) / 32768;
      else if (format === 1 && bits === 24) read = (o) => ((v.getUint8(o) | (v.getUint8(o + 1) << 8) | (v.getInt8(o + 2) << 16))) / 8388608;
      else if (format === 1 && bits === 32) read = (o) => v.getInt32(o, true) / 2147483648;
      else if (format === 1 && bits === 8) read = (o) => (v.getUint8(o) - 128) / 128;
      else if (format === 3 && bits === 32) read = (o) => v.getFloat32(o, true);
      else if (format === 3 && bits === 64) read = (o) => v.getFloat64(o, true);
      else return null;
      const mono = new Float64Array(n);
      for (let i = 0; i < n; i++) {
        let s = 0;
        for (let c = 0; c < ch; c++) s += Math.fround(read(body + i * fmt.block + c * bytes));
        mono[i] = Math.fround(s / ch);
      }
      return { rate: fmt.rate, data: mono };
    }
    pos = body + size + (size % 2);
  }
  return null;
}

// ---------- scipy.signal.resample_poly 와 같은 샘플레이트 변환 ----------
function gcd(a, b) { while (b) [a, b] = [b, a % b]; return a; }

function besselI0(x) {
  let sum = 1, term = 1;
  for (let k = 1; k < 500; k++) {
    term *= (x / (2 * k)) * (x / (2 * k));
    sum += term;
    if (term < sum * 1e-17) break;
  }
  return sum;
}

function firwinKaiser(numtaps, cutoff, beta) {
  const alpha = (numtaps - 1) / 2, h = new Float64Array(numtaps);
  let total = 0;
  for (let n = 0; n < numtaps; n++) {
    const m = n - alpha, x = cutoff * m;
    const sinc = x === 0 ? 1 : Math.sin(Math.PI * x) / (Math.PI * x);
    const w = besselI0(beta * Math.sqrt(Math.max(0, 1 - ((n - alpha) / alpha) ** 2))) / besselI0(beta);
    h[n] = cutoff * sinc * w;
    total += h[n];
  }
  for (let n = 0; n < numtaps; n++) h[n] /= total;
  return h;
}

export function resamplePoly(x, up, down, maxOut = Infinity) {
  const g = gcd(up, down);
  up /= g; down /= g;
  if (up === 1 && down === 1) return Float64Array.from(x.subarray(0, Math.min(x.length, maxOut)));
  const nIn = x.length;
  const nOut = Math.ceil((nIn * up) / down);
  const maxRate = Math.max(up, down), halfLen = 10 * maxRate;
  const base = firwinKaiser(2 * halfLen + 1, 1 / maxRate, 5.0);
  const nPre = down - (halfLen % down);
  const preRemove = Math.floor((halfLen + nPre) / down);
  // 앞쪽 0 채우기를 반영한 필터 (뒤쪽 0은 결과에 영향 없음)
  const h = new Float64Array(nPre + base.length);
  for (let i = 0; i < base.length; i++) h[nPre + i] = Math.fround(Math.fround(base[i]) * up);
  const keep = Math.min(nOut, maxOut), y = new Float64Array(keep), L = h.length;
  for (let k = 0; k < keep; k++) {
    const t = (k + preRemove) * down;
    let i0 = Math.max(0, Math.ceil((t - L + 1) / up)), i1 = Math.min(nIn - 1, Math.floor(t / up));
    let s = 0;
    for (let i = i0; i <= i1; i++) s += h[t - i * up] * x[i];
    y[k] = s;
  }
  return y;
}

// ---------- FFT와 torch.stft / torch.istft ----------
const fftCache = new Map();
function fftTables(n) {
  if (!fftCache.has(n)) {
    const rev = new Uint32Array(n), bits = Math.log2(n);
    for (let i = 0; i < n; i++) { let r = 0; for (let b = 0; b < bits; b++) r |= ((i >> b) & 1) << (bits - 1 - b); rev[i] = r; }
    const cos = new Float64Array(n / 2), sin = new Float64Array(n / 2);
    for (let i = 0; i < n / 2; i++) { cos[i] = Math.cos((2 * Math.PI * i) / n); sin[i] = Math.sin((2 * Math.PI * i) / n); }
    fftCache.set(n, { rev, cos, sin });
  }
  return fftCache.get(n);
}

// 제자리 복소 FFT (inverse=true면 부호만 반대, 1/n은 호출하는 쪽에서)
function fft(re, im, inverse = false) {
  const n = re.length, { rev, cos, sin } = fftTables(n);
  for (let i = 0; i < n; i++) { const j = rev[i]; if (j > i) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; } }
  for (let size = 2; size <= n; size *= 2) {
    const half = size / 2, step = n / size;
    for (let s = 0; s < n; s += size) {
      for (let k = 0; k < half; k++) {
        const c = cos[k * step], si = inverse ? sin[k * step] : -sin[k * step];
        const a = s + k, b = a + half;
        const tr = re[b] * c - im[b] * si, ti = re[b] * si + im[b] * c;
        re[b] = re[a] - tr; im[b] = im[a] - ti; re[a] += tr; im[a] += ti;
      }
    }
  }
}

function paddedHann(win, nfft) {
  const w = new Float64Array(nfft), left = Math.floor((nfft - win) / 2);
  for (let i = 0; i < win; i++) w[left + i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / win);
  return w;
}

// torch.stft(x, nfft, hop, win, hann(win), center=True, pad_mode) → {re, im}: [bins][frames]
export function stft(x, nfft, hop, win, padMode = "constant") {
  const half = nfft / 2, n = x.length, frames = 1 + Math.floor(n / hop), bins = half + 1;
  const w = paddedHann(win, nfft);
  const at = (i) => {
    if (i >= 0 && i < n) return x[i];
    if (padMode !== "reflect") return 0;
    return i < 0 ? x[-i] : x[2 * (n - 1) - i];
  };
  const re = Array.from({ length: bins }, () => new Float64Array(frames));
  const im = Array.from({ length: bins }, () => new Float64Array(frames));
  const fr = new Float64Array(nfft), fi = new Float64Array(nfft);
  for (let t = 0; t < frames; t++) {
    const start = t * hop - half;
    for (let i = 0; i < nfft; i++) { fr[i] = w[i] ? at(start + i) * w[i] : 0; fi[i] = 0; }
    fft(fr, fi);
    for (let b = 0; b < bins; b++) { re[b][t] = fr[b]; im[b][t] = fi[b]; }
  }
  return { re, im, frames, bins };
}

// torch.istft(Z, nfft, hop, win, hann(win), center=True, length)
export function istft(re, im, nfft, hop, win, length) {
  const half = nfft / 2, bins = half + 1, frames = re[0].length, w = paddedHann(win, nfft);
  const total = nfft + hop * (frames - 1), out = new Float64Array(total), env = new Float64Array(total);
  const fr = new Float64Array(nfft), fi = new Float64Array(nfft);
  for (let t = 0; t < frames; t++) {
    for (let b = 0; b < bins; b++) { fr[b] = re[b][t]; fi[b] = b === 0 || b === half ? 0 : im[b][t]; }
    for (let b = 1; b < half; b++) { fr[nfft - b] = fr[b]; fi[nfft - b] = -fi[b]; }
    fft(fr, fi, true);
    const o = t * hop;
    for (let i = 0; i < nfft; i++) { out[o + i] += (fr[i] / nfft) * w[i]; env[o + i] += w[i] * w[i]; }
  }
  const y = new Float64Array(length);
  for (let i = 0; i < length; i++) {
    const j = half + i;
    y[i] = j < total && env[j] > 1e-11 ? out[j] / env[j] : 0;
  }
  return y;
}

// ---------- 멜 필터 (학습 노트북의 mel_filterbank와 같음) ----------
export function melFilterbank(c) {
  const toMel = (f) => 2595 * Math.log10(1 + f / 700), toHz = (m) => 700 * (10 ** (m / 2595) - 1);
  const lo = toMel(c.fmin), hi = toMel(c.fmax), pts = [];
  for (let i = 0; i < c.n_mels + 2; i++) pts.push(toHz(lo + ((hi - lo) * i) / (c.n_mels + 1)));
  const bins = c.n_fft / 2 + 1, fb = [];
  for (let m = 0; m < c.n_mels; m++) {
    const row = new Float64Array(bins);
    for (let k = 0; k < bins; k++) {
      const f = ((c.sr / 2) * k) / (bins - 1);
      row[k] = Math.max(0, Math.min((f - pts[m]) / (pts[m + 1] - pts[m]), (pts[m + 2] - f) / (pts[m + 2] - pts[m + 1])));
    }
    fb.push(row);
  }
  return fb;
}

// ---------- 기타 ----------
export function roundHalfEven(v) {
  const r = Math.round(v);
  return Math.abs(v % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r;
}

export function arraySplit(x, k) {
  const n = x.length, out = [], base = Math.floor(n / k), extra = n % k;
  let s = 0;
  for (let i = 0; i < k; i++) { const len = base + (i < extra ? 1 : 0); out.push(x.subarray(s, s + len)); s += len; }
  return out;
}

export function stdUnbiased(x) {
  let m = 0;
  for (const v of x) m += v;
  m /= x.length;
  let s = 0;
  for (const v of x) s += (v - m) ** 2;
  return Math.sqrt(s / (x.length - 1));
}

export function encodeWav(x, rate) {
  let peak = 0;
  for (const v of x) peak = Math.max(peak, Math.abs(v));
  const n = x.length, buf = new ArrayBuffer(44 + 2 * n), v = new DataView(buf);
  const str = (o, s) => { for (let i = 0; i < 4; i++) v.setUint8(o + i, s.charCodeAt(i)); };
  str(0, "RIFF"); v.setUint32(4, 36 + 2 * n, true); str(8, "WAVE"); str(12, "fmt ");
  v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true); v.setUint32(24, rate, true);
  v.setUint32(28, rate * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true); str(36, "data"); v.setUint32(40, 2 * n, true);
  for (let i = 0; i < n; i++) v.setInt16(44 + 2 * i, Math.round((x[i] / (peak || 1)) * 0.9 * 32767), true);
  return buf;
}
