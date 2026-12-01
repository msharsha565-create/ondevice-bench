// On-device food recognizer. Everything runs in the browser; no image leaves the device.
// Preprocessing must match food_demo/scripts/evaluate.py (resize, scale, normalize).

const $ = (id) => document.getElementById(id);

const state = { cfg: null, nutrition: {}, session: null };

function setStatus(msg) {
  $("status").textContent = msg;
}

function showError(err) {
  console.error(err);
  setStatus("Something went wrong: " + (err && err.message ? err.message : err));
}

async function loadJSON(url, fallback) {
  try {
    const r = await fetch(url, { cache: "no-cache" });
    if (!r.ok) throw new Error(r.status + " " + url);
    return await r.json();
  } catch (e) {
    if (fallback !== undefined) return fallback;
    throw e;
  }
}

async function getSession() {
  if (state.session) return state.session;
  // Absolute URL: a bare "vendor/" is treated as a module specifier and fails in browsers.
  ort.env.wasm.wasmPaths = new URL("vendor/", document.baseURI).href;
  ort.env.wasm.numThreads = 1; // no COOP/COEP headers needed, so no SharedArrayBuffer threads
  setStatus("Loading model (first time only, then it works offline)…");
  state.session = await ort.InferenceSession.create(state.cfg.model, {
    executionProviders: ["wasm"],
    graphOptimizationLevel: "all",
  });
  return state.session;
}

function preprocess(img, size, mean, std) {
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.fillStyle = "#fff";
  ctx.fillRect(0, 0, size, size);
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(img, 0, 0, size, size);
  const { data } = ctx.getImageData(0, 0, size, size);

  const plane = size * size;
  const out = new Float32Array(3 * plane);
  for (let i = 0; i < plane; i++) {
    for (let c = 0; c < 3; c++) {
      out[c * plane + i] = (data[i * 4 + c] / 255 - mean[c]) / std[c];
    }
  }
  return out;
}

function softmax(logits) {
  let max = -Infinity;
  for (const v of logits) if (v > max) max = v;
  let sum = 0;
  const out = new Float32Array(logits.length);
  for (let i = 0; i < logits.length; i++) {
    out[i] = Math.exp(logits[i] - max);
    sum += out[i];
  }
  for (let i = 0; i < out.length; i++) out[i] /= sum;
  return out;
}

function topK(probs, labels, k) {
  return Array.from(probs)
    .map((p, i) => ({ label: labels[i], p, i }))
    .sort((a, b) => b.p - a.p)
    .slice(0, k);
}

async function classify(img) {
  const session = await getSession();
  const { input_size: size, mean, std, labels } = state.cfg;
  const x = preprocess(img, size, mean, std);
  const tensor = new ort.Tensor("float32", x, [1, 3, size, size]);

  const t0 = performance.now();
  const outputs = await session.run({ [session.inputNames[0]]: tensor });
  const ms = performance.now() - t0;

  const logits = outputs[session.outputNames[0]].data;
  return { top: topK(softmax(logits), labels, 3), ms };
}

function renderResults(top, ms) {
  const list = $("results");
  list.innerHTML = "";
  for (const r of top) {
    const li = document.createElement("li");
    const pct = (r.p * 100).toFixed(1);
    li.innerHTML =
      `<div class="row"><span class="name"></span><span class="pct">${pct}%</span></div>` +
      `<div class="bar"><div style="width:${Math.max(1, r.p * 100)}%"></div></div>`;
    li.querySelector(".name").textContent = r.label.replace(/_/g, " ");
    list.appendChild(li);
  }
  $("timing").textContent = `Ran on this device in ${ms.toFixed(0)} ms.`;

  const best = top[0].label;
  const card = $("nutrition");
  const info = state.nutrition[best];
  if (info) {
    card.hidden = false;
    card.innerHTML = "";
    const h = document.createElement("h3");
    h.textContent = `${best.replace(/_/g, " ")} (${info.serving})`;
    const dl = document.createElement("dl");
    for (const [k, v] of [["Calories", `${info.kcal} kcal`], ["Protein", `${info.protein_g} g`],
                          ["Carbohydrate", `${info.carb_g} g`], ["Fat", `${info.fat_g} g`]]) {
      const dt = document.createElement("dt");
      dt.textContent = k;
      const dd = document.createElement("dd");
      dd.textContent = v;
      dl.append(dt, dd);
    }
    const src = document.createElement("p");
    src.className = "muted";
    src.textContent = `Source: ${info.source}. Estimate for one typical serving; portions vary.`;
    card.append(h, dl, src);
  } else {
    card.hidden = false;
    card.innerHTML = "";
    const p = document.createElement("p");
    p.textContent = `No verified calorie data for "${best.replace(/_/g, " ")}" yet.`;
    card.append(p);
  }
}

async function onFile(ev) {
  const file = ev.target.files && ev.target.files[0];
  if (!file) return;
  const url = URL.createObjectURL(file);
  try {
    const img = new Image();
    img.src = url;
    await img.decode();
    $("preview").src = url;
    $("preview").hidden = false;
    setStatus("Recognizing…");
    const { top, ms } = await classify(img);
    setStatus("");
    renderResults(top, ms);
  } catch (e) {
    showError(e);
  }
}

function updateOnlineBadge() {
  const b = $("netbadge");
  b.textContent = navigator.onLine ? "Online" : "Offline: still works";
  b.className = navigator.onLine ? "badge" : "badge ok";
}

async function init() {
  updateOnlineBadge();
  window.addEventListener("online", updateOnlineBadge);
  window.addEventListener("offline", updateOnlineBadge);

  if ("serviceWorker" in navigator) {
    navigator.serviceWorker.register("sw.js").catch((e) => console.warn("sw", e));
  }

  try {
    state.cfg = await loadJSON("models/config.json");
    state.nutrition = await loadJSON("nutrition.json", {});
    if (state.cfg.demo) $("demo-banner").hidden = false;
    $("model-name").textContent = state.cfg.name;
    $("picker").addEventListener("change", onFile);
    setStatus("Choose a photo of a dish to start.");
  } catch (e) {
    showError(e);
  }
}

init();
