import { encodeWav, parseWav, resamplePoly, stft } from "./dsp.js";

const $ = (id) => document.getElementById(id);
const SR = 4000;
// 녹음 단위 시험 결과로 정한 경계: 0.50 이상이면 수포음 없는 녹음의 5%만 해당, 0.25 미만이면 수포음 있는 녹음의 11%만 해당
const ZONE = { low: 0.25, high: 0.5 };
const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });

let ready = false, busy = false, chosen = null, last = null;

// ---------- 모델 불러오기 ----------
worker.postMessage({ type: "load" });
worker.onmessage = (e) => {
  const m = e.data;
  if (m.type === "load-progress") {
    $("model-bar").style.width = `${100 * m.value}%`;
    $("model-status").textContent = m.preparing ? "준비 중" : `불러오는 중 ${Math.round(100 * m.value)}%`;
  } else if (m.type === "ready") {
    ready = true;
    $("model-status").textContent = "준비 완료";
    $("model-status").className = "status ready";
    $("model-hint").textContent = "준비가 끝났습니다. 녹음 파일은 어디에도 올라가지 않고, 분석은 이 기기 안에서만 이루어집니다.";
    updateButton();
  } else if (m.type === "progress") onProgress(m.step, m.value);
  else if (m.type === "result") showResult(m);
  else if (m.type === "compare") showCompare(m.probs);
  else if (m.type === "error") onError(m);
};
worker.onerror = () => onError({ stage: "load", message: "이 브라우저에서는 AI를 실행할 수 없습니다. 최신 크롬, 엣지, 사파리로 열어주세요." });

function onError(m) {
  if (m.stage === "load") {
    $("model-status").textContent = "불러오기 실패";
    $("model-status").className = "status bad";
    $("model-hint").textContent = `${m.message} 페이지를 새로고침해 보세요.`;
    return;
  }
  busy = false;
  $("progress-card").classList.add("hidden");
  updateButton();
  setHint(m.message, true);
}

function setHint(text, bad = false) {
  $("run-hint").textContent = text;
  $("run-hint").style.color = bad ? "var(--alert)" : "";
}

function updateButton() {
  $("run").disabled = !ready || !chosen || busy;
  if (busy) return;
  if (!chosen) setHint(ready ? "파일을 고르면 분석할 수 있어요." : "모델을 불러오는 중입니다. 파일은 미리 골라둘 수 있어요.");
  else if (!ready) setHint("모델을 다 불러오면 분석할 수 있어요.");
  else setHint(`${chosen.name} · ${chosen.seconds.toFixed(1)}초`);
}

// ---------- 파일 고르기 ----------
async function decode(buffer) {
  const wav = parseWav(buffer);
  if (wav) return wav;
  // wav가 아니면 브라우저 기능으로 읽기 (48,000Hz로 바뀌어 들어옴)
  const ctx = new OfflineAudioContext(1, 1, 48000);
  const audio = await ctx.decodeAudioData(buffer.slice(0));
  const data = new Float64Array(audio.length);
  for (let c = 0; c < audio.numberOfChannels; c++) {
    const ch = audio.getChannelData(c);
    for (let i = 0; i < data.length; i++) data[i] += ch[i] / audio.numberOfChannels;
  }
  return { rate: audio.sampleRate, data };
}

async function choose(buffer, name) {
  if (busy) return;
  try {
    const { rate, data } = await decode(buffer);
    if (!data.length) throw new Error();
    chosen = { name, rate, data, seconds: data.length / rate };
    $("drop-main").textContent = name;
  } catch {
    chosen = null;
    $("drop-main").innerHTML = '여기를 눌러 파일 선택 <span class="muted">또는 끌어다 놓기</span>';
    updateButton();
    setHint("이 파일을 읽을 수 없습니다. wav 파일로 올려주세요.", true);
    return;
  }
  updateButton();
}

$("file").addEventListener("change", async (e) => {
  const f = e.target.files[0];
  if (!f) return;
  document.querySelectorAll(".chip").forEach((c) => c.classList.remove("on"));
  await choose(await f.arrayBuffer(), f.name);
});
const drop = $("drop");
drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
drop.addEventListener("dragleave", () => drop.classList.remove("over"));
drop.addEventListener("drop", async (e) => {
  e.preventDefault();
  drop.classList.remove("over");
  const f = e.dataTransfer.files[0];
  if (!f) return;
  document.querySelectorAll(".chip").forEach((c) => c.classList.remove("on"));
  await choose(await f.arrayBuffer(), f.name);
});
document.querySelectorAll(".chip").forEach((chip) => chip.addEventListener("click", async () => {
  if (busy) return;
  document.querySelectorAll(".chip").forEach((c) => c.classList.toggle("on", c === chip));
  try {
    const res = await fetch(chip.dataset.example);
    if (!res.ok) throw new Error();
    await choose(await res.arrayBuffer(), chip.dataset.name);
  } catch {
    setHint("예시 파일을 불러오지 못했습니다. 새로고침 후 다시 해보세요.", true);
  }
}));

// ---------- 분석 ----------
const WEIGHT = { prepare: [0, 0.05], denoise: [0.05, 0.3], classify: [0.35, 0.65] };

$("run").addEventListener("click", () => {
  if (!ready || !chosen || busy) return;
  busy = true;
  updateButton();
  setHint("분석 중입니다. 20초 녹음 기준 20초 안팎 걸리고, 폰에서는 더 걸릴 수 있어요.");
  $("result-card").classList.add("hidden");
  $("progress-card").classList.remove("hidden");
  document.querySelectorAll(".steps li").forEach((li) => { li.className = ""; li.querySelector("b").textContent = ""; });
  $("run-bar").style.width = "0";
  const data = chosen.data.slice();
  worker.postMessage({ type: "analyze", data, rate: chosen.rate }, [data.buffer]);
  $("progress-card").scrollIntoView({ behavior: "smooth", block: "nearest" });
});

function onProgress(step, value) {
  if (step === "compare") {
    $("compare-value").textContent = `계산 중 ${Math.round(100 * value)}%`;
    return;
  }
  const order = Object.keys(WEIGHT);
  document.querySelectorAll(".steps li").forEach((li) => {
    const k = order.indexOf(li.dataset.step), now = order.indexOf(step);
    li.className = k < now || (k === now && value >= 1) ? "done" : k === now ? "active" : "";
    if (k < now || (k === now && value >= 1)) li.querySelector("b").textContent = "완료";
    else if (k === now) li.querySelector("b").textContent = `${Math.round(100 * value)}%`;
  });
  const [start, size] = WEIGHT[step];
  $("run-bar").style.width = `${100 * (start + size * value)}%`;
}

const pct = (v) => `${Math.round(100 * v)}%`;

function showResult(r) {
  busy = false;
  updateButton();
  $("progress-card").classList.add("hidden");
  $("result-card").classList.remove("hidden");
  const p = r.probs.reduce((s, v) => s + v, 0) / r.probs.length;
  const zone = p >= ZONE.high ? "high" : p < ZONE.low ? "low" : "mid";
  const over = r.probs.filter((v) => v >= ZONE.high).length;
  last = { ...r, p, raw: null };
  window.lungResult = last;   // 확인용

  const look = {
    high: { cls: "alert", label: "높음", verdict: "수포음과 비슷한 소리 패턴이 강하게 감지되었습니다",
            advice: "기침, 가래, 숨참, 발열 같은 증상이 있거나 걱정된다면 병원에서 진료를 받아보세요. 다만 건강한 사람의 녹음도 이 구간으로 나온 적이 있어, 이 결과만으로 병이 있다고 판단할 수 없습니다." },
    mid: { cls: "", label: "판단 어려움", verdict: "이 모델로는 수포음이 있는지 없는지 판단하기 어렵습니다",
           advice: "시험에서 대부분의 녹음이 이 구간으로 나왔고, 수포음이 있는 녹음과 없는 녹음이 섞여 있었습니다. 증상이 있다면 결과와 상관없이 병원에서 진료를 받아보세요." },
    low: { cls: "ok", label: "낮음", verdict: "수포음과 비슷한 소리 패턴이 뚜렷하게 감지되지 않았습니다",
           advice: "다만 이 모델은 실제 수포음을 놓치기도 합니다. 증상이 있다면 결과와 상관없이 병원에서 진료를 받아보세요." },
  }[zone];
  $("big").className = `big ${look.cls}`;
  $("big").style.color = zone === "mid" ? "#8a6412" : "";
  $("big").innerHTML = `${look.label}<small>수포음 감지 점수 ${pct(p)}</small>`;
  $("verdict").textContent = look.verdict;
  $("detail").textContent = `${pct(ZONE.low)} 미만 낮음 · ${pct(ZONE.high)} 이상 높음 · 분석한 길이 ${(r.x.length / SR).toFixed(1)}초 · ` +
                            `2.5초 구간 ${r.probs.length}개 중 ${over}개가 ${pct(ZONE.high)} 이상`;
  $("advice").className = `advice ${look.cls}`;
  $("advice").style.background = zone === "mid" ? "#fff6e0" : "";
  $("advice").textContent = look.advice;
  $("chart-legend").innerHTML = `<span class="key-line"></span>2.5초 구간마다의 점수 <span class="key-dash"></span>낮음/높음 경계 (${pct(ZONE.low)}, ${pct(ZONE.high)})`;
  $("compare").innerHTML = `노이즈 제거를 하지 않았을 때의 점수: <b id="compare-value">계산 중</b>` +
    `<br><span class="muted">두 점수의 차이가 노이즈 제거가 판정에 준 영향입니다.</span>`;
  $("accuracy").textContent = "공개 데이터(ICBHI)의 처음 보는 환자 25명, 녹음 190개로 시험한 결과입니다. " +
    "'높음'으로 나온 15개 중 11개에 실제로 수포음이 있었고, '낮음'으로 나온 43개 중 32개에는 없었습니다. " +
    "나머지 132개(69%)는 '판단 어려움'이었습니다. 또 건강한 학생 4명을 다른 청진기로 직접 녹음한 30개 중 5개가 '높음'으로 나왔습니다. " +
    "정확도가 높지 않으니 참고용으로만 보세요.";

  for (const [id, x] of [["audio-before", r.x], ["audio-after", r.y]]) {
    const old = $(id).src;
    $(id).src = URL.createObjectURL(new Blob([encodeWav(resamplePoly(x, 16000, SR), 16000)], { type: "audio/wav" }));
    if (old) URL.revokeObjectURL(old);
  }
  last.specs = [r.x, r.y].map((x) => {
    const S = stft(x, 256, 40, 160, "reflect");
    return { db: S.re.map((row, b) => row.map((v, t) => 10 * Math.log10(v * v + S.im[b][t] ** 2 + 1e-10))), frames: S.frames };
  });
  draw();
  $("result-card").scrollIntoView({ behavior: "smooth", block: "start" });
}

function showCompare(raw) {
  if (!last) return;
  last.raw = raw.reduce((s, v) => s + v, 0) / raw.length;
  const diff = Math.round(100 * last.p) - Math.round(100 * last.raw);
  $("compare-value").textContent = `${pct(last.raw)} (노이즈 제거 후 ${pct(last.p)}, 차이 ${diff >= 0 ? "+" : ""}${diff}%p)`;
}

// ---------- 그림 그리기 ----------
const MARGIN = { left: 50, right: 12, top: 10, bottom: 26 };
const MAGMA = [[0, 0, 4], [28, 16, 68], [79, 18, 123], [129, 37, 129], [181, 54, 122], [229, 80, 100], [251, 135, 97], [254, 194, 135], [252, 253, 191]];

function magma(v) {
  const x = Math.min(1, Math.max(0, v)) * (MAGMA.length - 1), i = Math.min(MAGMA.length - 2, Math.floor(x)), f = x - i;
  return MAGMA[i].map((c, k) => c + (MAGMA[i + 1][k] - c) * f);
}

function setup(canvas) {
  const dpr = window.devicePixelRatio || 1, w = canvas.clientWidth, h = canvas.clientHeight;
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  ctx.font = "12px -apple-system, 'Malgun Gothic', sans-serif";
  return { ctx, w, h, pw: w - MARGIN.left - MARGIN.right, ph: h - MARGIN.top - MARGIN.bottom };
}

function timeAxis(ctx, pw, ph, seconds) {
  const step = [1, 2, 5, 10, 20].find((s) => seconds / s <= 8) || 30;
  ctx.fillStyle = "#5d6b7a";
  ctx.textAlign = "center";
  for (let t = 0; t <= seconds + 1e-9; t += step) {
    const x = MARGIN.left + (t / seconds) * pw;
    ctx.fillText(`${t}초`, x, MARGIN.top + ph + 17);
  }
}

function drawSpec(canvas, spec, top, title, seconds) {
  const { ctx, pw, ph } = setup(canvas);
  const img = new ImageData(spec.frames, 129);
  for (let b = 0; b < 129; b++) {
    for (let t = 0; t < spec.frames; t++) {
      const [r, g, bl] = magma((spec.db[b][t] - (top - 70)) / 70), i = 4 * ((128 - b) * spec.frames + t);
      img.data[i] = r; img.data[i + 1] = g; img.data[i + 2] = bl; img.data[i + 3] = 255;
    }
  }
  const off = document.createElement("canvas");
  off.width = spec.frames; off.height = 129;
  off.getContext("2d").putImageData(img, 0, 0);
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(off, MARGIN.left, MARGIN.top, pw, ph);
  ctx.fillStyle = "#5d6b7a";
  ctx.textAlign = "right";
  for (const f of [0, 1000, 2000]) ctx.fillText(`${f}Hz`, MARGIN.left - 6, MARGIN.top + ph * (1 - f / 2000) + (f === 2000 ? 9 : f === 0 ? 0 : 4));
  timeAxis(ctx, pw, ph, seconds);
  ctx.textAlign = "left";
  ctx.fillStyle = "rgba(0,0,0,.55)";
  const tw = ctx.measureText(title).width;
  ctx.fillRect(MARGIN.left + 6, MARGIN.top + 6, tw + 12, 20);
  ctx.fillStyle = "#fff";
  ctx.fillText(title, MARGIN.left + 12, MARGIN.top + 20);
}

function drawChart(canvas, times, probs, threshold, seconds) {
  const { ctx, pw, ph } = setup(canvas);
  const X = (t) => MARGIN.left + (t / seconds) * pw, Y = (v) => MARGIN.top + (1 - v) * ph;
  ctx.strokeStyle = "#e6eaee";
  ctx.fillStyle = "#5d6b7a";
  ctx.textAlign = "right";
  for (const v of [0, 0.25, 0.5, 0.75, 1]) {
    ctx.beginPath(); ctx.moveTo(MARGIN.left, Y(v)); ctx.lineTo(MARGIN.left + pw, Y(v)); ctx.stroke();
    ctx.fillText(`${100 * v}%`, MARGIN.left - 6, Y(v) + 4);
  }
  timeAxis(ctx, pw, ph, seconds);
  ctx.setLineDash([5, 4]);
  ctx.strokeStyle = "#8a96a3";
  for (const v of [ZONE.low, ZONE.high]) { ctx.beginPath(); ctx.moveTo(MARGIN.left, Y(v)); ctx.lineTo(MARGIN.left + pw, Y(v)); ctx.stroke(); }
  ctx.setLineDash([]);
  ctx.strokeStyle = "#b8322a";
  ctx.lineWidth = 2;
  ctx.beginPath();
  times.forEach((t, i) => (i ? ctx.lineTo(X(t), Y(probs[i])) : ctx.moveTo(X(t), Y(probs[i]))));
  ctx.stroke();
  ctx.fillStyle = "#b8322a";
  times.forEach((t, i) => { ctx.beginPath(); ctx.arc(X(t), Y(probs[i]), 3.5, 0, 2 * Math.PI); ctx.fill(); });
  ctx.lineWidth = 1;
}

function draw() {
  if (!last || $("result-card").classList.contains("hidden")) return;
  const seconds = last.x.length / SR;
  const top = Math.max(...last.specs.map((s) => Math.max(...s.db.map((row) => Math.max(...row)))));
  drawSpec($("spec-before"), last.specs[0], top, "원래 녹음", seconds);
  drawSpec($("spec-after"), last.specs[1], top, "노이즈 제거 후", seconds);
  drawChart($("chart"), last.times, last.probs, last.threshold, seconds);
}

let resizeTimer;
window.addEventListener("resize", () => { clearTimeout(resizeTimer); resizeTimer = setTimeout(draw, 150); });
