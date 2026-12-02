// TerraLens web app: plain JavaScript, no build step, no external requests.
"use strict";

const LABELS = ["Favour", "Against", "None"];
const $ = (id) => document.getElementById(id);

function show(el, on = true) { el.hidden = !on; }

function badgeClass(label) { return "badge badge-" + String(label).toLowerCase(); }

async function errorText(res) {
  try {
    const body = await res.json();
    if (typeof body.detail === "string") return body.detail;
    if (Array.isArray(body.detail)) return body.detail.map((d) => d.msg).join("; ");
    if (body.error) return body.error;
  } catch (_) { /* not JSON */ }
  return `The server answered ${res.status} ${res.statusText || ""}`.trim();
}

function networkError(err) {
  return "Could not reach the server (" + (err && err.message ? err.message : "network error") +
    "). If the Space was asleep, wait a minute and try again.";
}

function fmtInt(n) { return Number(n).toLocaleString("en-US"); }

// ---------------------------------------------------------------------------------------------- status and model
async function loadHealth() {
  const status = $("status"), text = $("status-text");
  try {
    const res = await fetch("/api/health");
    const body = await res.json();
    if (res.ok && body.status === "ok") {
      status.className = "status ok";
      text.textContent = `Model ready: ${body.model}`;
      if (body.max_rows) $("max-rows").textContent = fmtInt(body.max_rows);
      if (body.has_figure) {
        $("figure-img").src = "/architecture.png";
        show($("figure"));
      }
      loadModel();
    } else {
      status.className = "status bad";
      text.textContent = "Model not loaded: " + (body.error || "still starting, reload in a minute");
      $("model-info").innerHTML = "<dt>Status</dt><dd>not loaded</dd>";
    }
  } catch (err) {
    status.className = "status bad";
    text.textContent = "The server is not reachable.";
  }
}

function addKV(dl, key, value) {
  if (value === null || value === undefined || value === "") return;
  const dt = document.createElement("dt"), dd = document.createElement("dd");
  dt.textContent = key;
  dd.textContent = value;
  dl.append(dt, dd);
}

const METRIC_NAMES = { macro_f1: "Macro F1", against_f1: "Against F1", accuracy: "Accuracy" };

function addMetrics(dl, prefix, metrics) {
  if (!metrics || typeof metrics !== "object") return;
  for (const [k, v] of Object.entries(metrics)) {
    if (typeof v === "number" && METRIC_NAMES[k]) addKV(dl, `${prefix} ${METRIC_NAMES[k]}`, v.toFixed(3));
    else if (v && typeof v === "object" && !Array.isArray(v) && !(k in { per_class_f1: 1, confusion_matrix: 1 })) {
      addMetrics(dl, `${prefix} ${k.replace(/_/g, " ")}`.trim(), v);
    }
  }
}

async function loadModel() {
  const dl = $("model-info");
  try {
    const res = await fetch("/api/model");
    if (!res.ok) throw new Error(await errorText(res));
    const info = await res.json();
    dl.innerHTML = "";
    addKV(dl, "Name", info.name);
    if (info.ensemble) addKV(dl, "Ensemble of", `${info.members.length} models`);
    const m = info.members[0] || {};
    addKV(dl, "Type", m.model_type === "qlora" ? "LLM with LoRA adapters (QLoRA)" : m.model_type === "encoder" ? "Fine-tuned encoder" : m.model_type);
    addKV(dl, "Base model", info.members.map((x) => x.base_model).filter(Boolean).join(", "));
    addKV(dl, "Max length", m.max_length ? `${m.max_length} tokens` : null);
    if (m.training_rows) addKV(dl, "Training rows", fmtInt(m.training_rows));
    if (m.reported_metrics) addMetrics(dl, "", m.reported_metrics);
    else if (m.val_metrics) addMetrics(dl, "Validation", m.val_metrics);
    addKV(dl, "Version", info.version);
  } catch (err) {
    dl.innerHTML = "";
    addKV(dl, "Status", "model details unavailable");
  }
}

// ---------------------------------------------------------------------------------------------- classify
function renderBars(probs) {
  const dl = $("result-bars");
  dl.innerHTML = "";
  for (const lab of LABELS) {
    const p = probs ? probs[lab] : 0;
    const dt = document.createElement("dt");
    dt.textContent = lab;
    const dd = document.createElement("dd");
    dd.innerHTML = `<div class="track" role="img" aria-label="${lab} ${(p * 100).toFixed(1)} percent"><div class="fill fill-${lab}"></div></div>`;
    const pct = document.createElement("dd");
    pct.className = "pct";
    pct.textContent = (p * 100).toFixed(1) + "%";
    dl.append(dt, dd, pct);
    const fill = dd.querySelector(".fill");
    fill.style.transform = "scaleX(0)";
    requestAnimationFrame(() => requestAnimationFrame(() => { fill.style.transform = `scaleX(${p})`; }));
  }
}

function renderWords(words) {
  const box = $("result-words");
  box.innerHTML = "";
  const scored = words.filter((w) => typeof w.weight === "number");
  const max = Math.max(0.005, ...scored.map((w) => Math.abs(w.weight)));
  $("words-hint").textContent = max >= 0.005
    ? "Darker highlight = removing the word lowers the confidence in this label more."
    : "No single word changes the confidence by more than half a point.";
  words.forEach((w, i) => {
    const span = document.createElement("span");
    span.className = "w";
    span.textContent = w.word;
    if (typeof w.weight === "number") {
      const s = w.weight / max;
      if (s > 0.05) {
        span.style.backgroundColor = `rgba(232, 131, 58, ${(0.12 + 0.33 * s).toFixed(3)})`;
      } else if (s < -0.05) {
        span.classList.add("w-neg");
      }
      span.title = `Removing this word changes the confidence by ${(-w.weight * 100).toFixed(1)} points`;
    }
    box.append(span);
    if (i < words.length - 1) box.append(" ");
  });
  show($("words-block"), words.length > 0);
}

async function onClassify(ev) {
  ev.preventDefault();
  const text = $("comment").value;
  const btn = $("classify-btn"), err = $("classify-error");
  show(err, false);
  if (!text.trim()) {
    err.textContent = "Type or paste a comment first, or pick an example.";
    show(err);
    $("comment").focus();
    return;
  }
  btn.disabled = true;
  btn.setAttribute("aria-busy", "true");
  btn.textContent = "Classifying…";
  try {
    const res = await fetch("/api/classify", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text, explain: true }),
    });
    if (!res.ok) throw new Error(await errorText(res));
    const out = await res.json();
    const badge = $("result-badge");
    badge.className = badgeClass(out.label);
    badge.textContent = out.label;
    $("result-note").textContent = out.note || "";
    show($("result-note"), Boolean(out.note));
    renderBars(out.probabilities);
    renderWords(out.words || []);
    show($("classify-result"));
  } catch (e) {
    err.textContent = e instanceof TypeError ? networkError(e) : e.message;
    show(err);
  } finally {
    btn.disabled = false;
    btn.removeAttribute("aria-busy");
    btn.textContent = "Classify";
  }
}

// ---------------------------------------------------------------------------------------------- predict a file
const TOUCH = window.matchMedia("(hover: none)").matches;
let chosenFile = null;
let downloadUrl = null;

function setFile(file) {
  chosenFile = file || null;
  const drop = $("drop");
  drop.classList.toggle("has-file", Boolean(chosenFile));
  if (chosenFile) $("drop-title").textContent = chosenFile.name;
  else $("drop-title").innerHTML = TOUCH ? "<u>Choose a file</u>" : "Drop a file here or <u>choose one</u>";
  $("drop-sub").textContent = chosenFile
    ? `${chosenFile.size < 1024 ? chosenFile.size + " bytes" : (chosenFile.size / 1024).toFixed(chosenFile.size < 10240 ? 1 : 0) + " KB"} · ${TOUCH ? "tap" : "click"} to choose another file`
    : ".csv or .xlsx, columns Id and text";
  $("file-btn").disabled = !chosenFile;
  show($("file-error"), false);
}

function renderSummary(summary, blob) {
  const stats = $("summary-stats");
  stats.innerHTML = "";
  $("summary-ok").textContent = summary.checks_passed
    ? `Checks passed: header Id,label, all ${fmtInt(summary.rows)} Ids in the input order, valid labels.`
    : "";
  const items = [["Rows", fmtInt(summary.rows)], ["Runtime", `${Number(summary.seconds).toFixed(1)} s`]];
  for (const lab of LABELS) items.push([lab, fmtInt((summary.label_counts || {})[lab] || 0)]);
  for (const [k, v] of items) {
    const div = document.createElement("div");
    div.innerHTML = "<dt></dt><dd></dd>";
    div.querySelector("dt").textContent = k;
    div.querySelector("dd").textContent = v;
    stats.append(div);
  }
  const ul = $("summary-warnings");
  ul.innerHTML = "";
  for (const w of summary.warnings || []) {
    const li = document.createElement("li");
    li.textContent = w;
    ul.append(li);
  }
  if (downloadUrl) URL.revokeObjectURL(downloadUrl);
  downloadUrl = URL.createObjectURL(blob);
  const a = $("download");
  a.href = downloadUrl;
  a.download = summary.file;
  a.textContent = `Download ${summary.file}`;
  show($("file-summary"));
}

async function onPredictFile(ev) {
  ev.preventDefault();
  const err = $("file-error"), btn = $("file-btn");
  show(err, false);
  if (!chosenFile) return;
  const gid = $("group-id").value.trim();
  if (!/^\d{1,4}$/.test(gid)) {
    err.textContent = "Group id must be a whole number from 0 to 9999.";
    show(err);
    $("group-id").focus();
    return;
  }
  const form = new FormData();
  form.append("file", chosenFile, chosenFile.name);
  form.append("group_id", gid);
  btn.disabled = true;
  btn.setAttribute("aria-busy", "true");
  btn.textContent = "Predicting…";
  show($("file-summary"), false);
  show($("file-progress"));
  const t0 = performance.now();
  const ticker = setInterval(() => {
    $("file-progress-text").textContent = `Predicting… ${Math.round((performance.now() - t0) / 1000)} s`;
  }, 1000);
  $("file-progress-text").textContent = "Predicting…";
  try {
    const res = await fetch("/api/predict-file", { method: "POST", body: form });
    if (!res.ok) throw new Error(await errorText(res));
    const summary = JSON.parse(res.headers.get("X-TerraLens-Summary") || "{}");
    const blob = await res.blob();
    renderSummary(summary, blob);
  } catch (e) {
    const msg = (e instanceof TypeError ? networkError(e) : e.message).trim();
    err.textContent = msg.replace(/[.!?]?$/, ".") + " No output file was written.";
    show(err);
  } finally {
    clearInterval(ticker);
    show($("file-progress"), false);
    btn.disabled = !chosenFile;
    btn.removeAttribute("aria-busy");
    btn.textContent = "Predict";
  }
}

// ---------------------------------------------------------------------------------------------- wiring
document.addEventListener("DOMContentLoaded", () => {
  $("classify-form").addEventListener("submit", onClassify);
  $("comment").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) $("classify-form").requestSubmit();
  });
  document.querySelectorAll(".chip").forEach((chip) => chip.addEventListener("click", () => {
    $("comment").value = chip.dataset.text;
    $("classify-form").requestSubmit();
  }));

  const input = $("file-input"), drop = $("drop");
  setFile(null);
  input.addEventListener("change", () => setFile(input.files[0]));
  ["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((t) => drop.addEventListener(t, () => drop.classList.remove("over")));
  drop.addEventListener("drop", (e) => {
    e.preventDefault();
    if (e.dataTransfer.files.length) setFile(e.dataTransfer.files[0]);
  });
  $("file-form").addEventListener("submit", onPredictFile);

  $("figure-img").addEventListener("error", () => show($("figure"), false));
  loadHealth();
});
