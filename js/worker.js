// 무거운 계산은 이 작업자(Web Worker)에서 해서 화면이 멈추지 않게 한다
import * as ort from "../lib/ort.wasm.min.js";
import { Analyzer } from "./pipeline.js";

// .mjs 대신 .js 이름을 써서 어떤 서버에서도 자바스크립트로 인식되게 함
ort.env.wasm.wasmPaths = {
  mjs: new URL("../lib/ort-wasm-simd-threaded.js", import.meta.url).href,
  wasm: new URL("../lib/ort-wasm-simd-threaded.wasm", import.meta.url).href,
};
ort.env.wasm.numThreads = 1;

const MODELS = ["denoiser.onnx", "classifier_1.onnx", "classifier_2.onnx", "classifier_3.onnx",
                "classifier_4.onnx", "classifier_5.onnx"];
let analyzer = null;

async function download(name, onBytes) {
  const res = await fetch(new URL(`../models/${name}`, import.meta.url));
  if (!res.ok) throw new Error(`모델 파일(${name})을 받지 못했습니다 (${res.status}).`);
  const reader = res.body.getReader(), parts = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    got += value.length;
    onBytes(value.length);
  }
  const out = new Uint8Array(got);
  let o = 0;
  for (const p of parts) { out.set(p, o); o += p.length; }
  return out;
}

async function load() {
  const cfg = await (await fetch(new URL("../config.json", import.meta.url))).json();
  const total = cfg.model_bytes;
  let got = 0;
  const bufs = [];
  for (const name of MODELS) {
    bufs.push(await download(name, (n) => {
      got += n;
      postMessage({ type: "load-progress", value: Math.min(1, got / total) });
    }));
  }
  postMessage({ type: "load-progress", value: 1, preparing: true });
  const sessions = [];
  for (const b of bufs) sessions.push(await ort.InferenceSession.create(b, { graphOptimizationLevel: "all" }));
  analyzer = new Analyzer(ort, cfg, sessions[0], sessions.slice(1));
  postMessage({ type: "ready" });
}

async function analyze({ data, rate }) {
  const step = (name, value) => postMessage({ type: "progress", step: name, value });
  step("prepare", 0);
  const x = analyzer.prepare(data, rate);
  step("prepare", 1);
  const y = await analyzer.denoise(x, (v) => step("denoise", v));
  const main = await analyzer.crackleProbs(y, (v) => step("classify", v));
  postMessage({ type: "result", x, y, ...main, threshold: analyzer.cfg.threshold, test: analyzer.cfg.test });
  const raw = await analyzer.crackleProbs(x, (v) => step("compare", v));
  postMessage({ type: "compare", probs: raw.probs });
}

onmessage = async (e) => {
  try {
    if (e.data.type === "load") await load();
    else if (e.data.type === "analyze") await analyze(e.data);
  } catch (err) {
    postMessage({ type: "error", stage: e.data.type, message: err?.message || String(err) });
  }
};
