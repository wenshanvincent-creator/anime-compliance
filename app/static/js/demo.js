import {
  $,
  DISCLAIMER_EN,
  fmtPct,
  scopeLabel,
  renderOod,
  renderTop3,
  renderRegional,
  renderForensic,
  renderArtistReport,
  renderHeroStatus,
} from "./report_shared.js";
import { API_BASE as CONFIG_API_BASE } from "./api_config.js";

const HISTORY_KEY = "anime_compliance_history_v1";
const HISTORY_MAX = 20;
const UI_LOCALE = "en";
const API_BASE = (CONFIG_API_BASE || "").replace(/\/$/, "");

const $$ = (sel) => document.querySelectorAll(sel);

let selectedFile = null;
let batchFiles = [];
let lastPayload = null;

function apiUrl(path) {
  const p = path.startsWith("/") ? path : `/${path}`;
  return `${API_BASE}${p}`;
}

async function exportMarkdownReport() {
  if (!lastPayload) return;
  const res = await fetch(apiUrl("/report/json"), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(lastPayload),
  });
  if (!res.ok) throw new Error(await res.text());
  const text = await res.text();
  const blob = new Blob([text], { type: "text/markdown;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `compliance-report-${Date.now()}.md`;
  a.click();
  URL.revokeObjectURL(url);
}

function renderSingle(data) {
  lastPayload = data;
  $("#results").hidden = false;

  const uploadMode = data.upload_mode || getUploadMode();
  renderHeroStatus(data, { uploadMode, locale: UI_LOCALE });

  const oodCard = $("#oodCard");
  if (oodCard) oodCard.hidden = uploadMode === "doujin";
  renderOod(data.ood, { locale: UI_LOCALE });
  renderArtistReport(data.artist_report, { locale: UI_LOCALE });
  renderTop3(data.top_matches, { locale: UI_LOCALE });
  renderRegional(data.regional_hits || data.exceeded_features);
  renderForensic(data.forensic_metrics);

  const ul = $("#hintsList");
  ul.innerHTML = "";
  (data.hints || []).forEach((h) => {
    const li = document.createElement("li");
    li.textContent = h;
    ul.appendChild(li);
  });

  const disc = $("#disclaimer");
  if (disc) disc.textContent = DISCLAIMER_EN;
  $("#rawJson").textContent = JSON.stringify(data, null, 2);

  saveHistory(data);
}

async function runDetect(file) {
  const fd = new FormData();
  fd.append("file", file);
  const mode = getUploadMode();
  const res = await fetch(
    apiUrl(`/detect?upload_mode=${encodeURIComponent(mode)}`),
    {
      method: "POST",
      body: fd,
    }
  );
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

function getUploadMode() {
  const el = document.querySelector('input[name="uploadMode"]:checked');
  return el?.value === "doujin" ? "doujin" : "original";
}

function updateModeHint() {
  const hint = $("#modeHint");
  if (!hint) return;
  if (getUploadMode() === "doujin") {
    hint.textContent =
      "Fanart mode: no ownership or legality judgment — region visual reference only.";
  } else {
    hint.textContent =
      "Original mode: check whether distinctive region combos resemble watchlist characters and suggest edits.";
  }
  const appEl = $(".app");
  if (appEl) appEl.classList.toggle("is-doujin", getUploadMode() === "doujin");
}

function saveHistory(data) {
  const entry = {
    ts: Date.now(),
    filename: data.source_filename || "upload",
    compliance_status: data.compliance_status,
    risk_level: data.risk_level,
    top1: data.top_matches?.[0]?.character_name,
    payload: data,
  };
  let list = JSON.parse(localStorage.getItem(HISTORY_KEY) || "[]");
  list.unshift(entry);
  list = list.slice(0, HISTORY_MAX);
  localStorage.setItem(HISTORY_KEY, JSON.stringify(list));
  renderHistory();
}

function renderHistory() {
  const list = JSON.parse(localStorage.getItem(HISTORY_KEY) || "[]");
  const container = $("#historyList");
  const empty = $("#historyEmpty");
  container.innerHTML = "";
  if (!list.length) {
    empty.hidden = false;
    return;
  }
  empty.hidden = true;
  list.forEach((item) => {
    const div = document.createElement("div");
    div.className = "history-item";
      div.innerHTML = `
      <span>${new Date(item.ts).toLocaleString()} · ${item.filename}</span>
      <span>${scopeLabel(item.compliance_status, item.payload?.screening_mode, UI_LOCALE)} / ${item.risk_level} / ${item.top1 || "—"}</span>`;
    div.addEventListener("click", () => openDialog(item.filename, item.payload));
    container.appendChild(div);
  });
}

function openDialog(title, payload) {
  $("#dialogTitle").textContent = title;
  $("#dialogJson").textContent = JSON.stringify(payload, null, 2);
  $("#detailDialog").showModal();
}

async function loadCases(filter = "") {
  const url = filter
    ? apiUrl(`/api/cases?case_type=${encodeURIComponent(filter)}`)
    : apiUrl("/api/cases");
  const res = await fetch(url);
  const data = await res.json();
  const container = $("#casesList");
  container.innerHTML = "";
  (data.cases || []).forEach((c) => {
    const div = document.createElement("div");
    div.className = "case-item";
    const notes = c.notes ? ` · ${c.notes}` : "";
    div.innerHTML = `
      <span><strong>${c.case_type}</strong> ${c.image_path}</span>
      <span class="meta-line">Expected ${c.expected_character || "—"}${notes}</span>`;
    container.appendChild(div);
  });
}

async function checkHealth() {
  try {
    const res = await fetch(apiUrl("/health"));
    const data = await res.json();
    const chip = $("#healthChip");
    const hint = $("#latencyHint");
    if (data.model_ready) {
      chip.textContent = "Model ready";
      chip.classList.add("ok");
    } else if (data.model_loading) {
      chip.textContent = "Warming up…";
      chip.classList.remove("ok");
    } else {
      chip.textContent = "Service OK";
      chip.classList.add("ok");
    }
    if (data.scheme) $("#schemeChip").textContent = data.scheme;
    if (data.screening_mode && $("#modeChip")) {
      $("#modeChip").textContent = data.screening_mode;
      $("#modeChip").classList.toggle("ok", data.screening_mode === "feature_first");
    }
    if (hint) {
      hint.textContent = data.latency_hint_zh || hint.textContent;
      hint.classList.toggle("ready", !!data.model_ready);
      hint.classList.toggle("loading", !!data.model_loading);
    }
  } catch {
    $("#healthChip").textContent = "Service offline";
  }
}

async function runWarmup() {
  const btn = $("#btnWarmup");
  const hint = $("#latencyHint");
  if (btn) btn.disabled = true;
  if (hint) {
    hint.textContent = "Warming up the model, please wait…";
    hint.classList.add("loading");
    hint.classList.remove("ready");
  }
  try {
    await fetch(apiUrl("/warmup"), { method: "POST" });
    for (let i = 0; i < 60; i++) {
      await new Promise((r) => setTimeout(r, 3000));
      const res = await fetch(apiUrl("/health"));
      const data = await res.json();
      if (data.model_ready) {
        await checkHealth();
        return;
      }
      if (hint && data.latency_hint_zh) hint.textContent = data.latency_hint_zh;
    }
    await checkHealth();
  } catch (err) {
    alert("Warm-up failed: " + err.message);
  } finally {
    if (btn) btn.disabled = false;
  }
}

// Tabs
$$(".tab").forEach((tab) => {
  tab.addEventListener("click", () => {
    $$(".tab").forEach((t) => t.classList.remove("active"));
    tab.classList.add("active");
    const id = tab.dataset.tab;
    $$(".panel").forEach((p) => {
      p.hidden = p.id !== `panel-${id}`;
      p.classList.toggle("active", p.id === `panel-${id}`);
    });
    if (id === "history") renderHistory();
    if (id === "cases") loadCases($("#caseFilter").value);
  });
});

// Single upload
const dropZone = $("#dropZone");
const fileInput = $("#fileInput");
const preview = $("#preview");

dropZone.addEventListener("click", () => fileInput.click());
dropZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropZone.classList.add("is-drag");
});
dropZone.addEventListener("dragleave", () => dropZone.classList.remove("is-drag"));
dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropZone.classList.remove("is-drag");
  if (e.dataTransfer.files[0]) setFile(e.dataTransfer.files[0]);
});
fileInput.addEventListener("change", () => {
  if (fileInput.files[0]) setFile(fileInput.files[0]);
});

function setFile(file) {
  selectedFile = file;
  $("#btnDetect").disabled = false;
  preview.src = URL.createObjectURL(file);
  preview.hidden = false;
}

$("#btnDetect").addEventListener("click", async () => {
  if (!selectedFile) return;
  $("#btnDetect").disabled = true;
  $("#loader").hidden = false;
  $("#results").hidden = true;
  try {
    const data = await runDetect(selectedFile);
    renderSingle(data);
  } catch (err) {
    alert("Detect failed: " + err.message);
  } finally {
    $("#btnDetect").disabled = false;
    $("#loader").hidden = true;
  }
});

$("#btnExportReport").addEventListener("click", async () => {
  try {
    await exportMarkdownReport();
  } catch (err) {
    alert("Export failed: " + err.message);
  }
});

$("#oodToggle")?.addEventListener("click", () => {
  const btn = $("#oodToggle");
  const body = $("#oodBody");
  if (!btn || !body) return;
  const open = btn.getAttribute("aria-expanded") === "true";
  btn.setAttribute("aria-expanded", String(!open));
  body.hidden = open;
});

// JSON collapse
$("#jsonToggle").addEventListener("click", () => {
  const btn = $("#jsonToggle");
  const body = $("#jsonBody");
  const open = btn.getAttribute("aria-expanded") === "true";
  btn.setAttribute("aria-expanded", String(!open));
  body.hidden = open;
});

// Batch
const batchDrop = $("#batchDrop");
const batchInput = $("#batchInput");
batchDrop.addEventListener("click", () => batchInput.click());
batchInput.addEventListener("change", () => {
  batchFiles = Array.from(batchInput.files || []).slice(0, 20);
  $("#btnBatch").disabled = batchFiles.length === 0;
  batchDrop.querySelector("p").textContent = batchFiles.length
    ? `${batchFiles.length} selected`
    : "Select multiple images (max 20)";
});

$("#btnBatch").addEventListener("click", async () => {
  if (!batchFiles.length) return;
  $("#btnBatch").disabled = true;
  $("#batchLoader").hidden = false;
  $("#batchTableWrap").hidden = true;
  const body = $("#batchBody");
  body.innerHTML = "";
  try {
    const fd = new FormData();
    batchFiles.forEach((f) => fd.append("files", f));
    const res = await fetch(apiUrl("/detect/batch"), { method: "POST", body: fd });
    const data = await res.json();
    $("#batchTableWrap").hidden = false;
    (data.results || []).forEach((r, i) => {
      const tr = document.createElement("tr");
      tr.className = "row-done";
      const top = r.top_matches?.[0];
      tr.innerHTML = `
        <td>${r.source_filename || "—"}</td>
        <td>${scopeLabel(r.compliance_status, r.screening_mode, UI_LOCALE)}</td>
        <td>${r.risk_level}</td>
        <td>${top ? `${top.character_name} (${fmtPct(top.similarity)})` : "—"}</td>
        <td><button type="button" class="link-btn" data-idx="${i}">Details</button></td>`;
      tr.querySelector("button").addEventListener("click", () =>
        openDialog(r.source_filename, r)
      );
      body.appendChild(tr);
    });
    (data.errors || []).forEach((e) => {
      const tr = document.createElement("tr");
      tr.innerHTML = `<td colspan="5" style="color:var(--high)">${e.filename}: ${e.error}</td>`;
      body.appendChild(tr);
    });
  } catch (err) {
    alert("Batch failed: " + err.message);
  } finally {
    $("#btnBatch").disabled = false;
    $("#batchLoader").hidden = true;
  }
});

$("#btnClearHistory").addEventListener("click", () => {
  if (confirm("Clear local history?")) {
    localStorage.removeItem(HISTORY_KEY);
    renderHistory();
  }
});

$("#caseFilter").addEventListener("change", (e) => loadCases(e.target.value));

$("#dialogClose").addEventListener("click", () => $("#detailDialog").close());
$("#detailDialog").addEventListener("click", (e) => {
  if (e.target === $("#detailDialog")) $("#detailDialog").close();
});

checkHealth();
renderHistory();
updateModeHint();
$$('input[name="uploadMode"]').forEach((el) => {
  el.addEventListener("change", updateModeHint);
});
// 页面打开后自动触发预热（不阻塞 UI）
fetch(apiUrl("/warmup"), { method: "POST" }).then(() => checkHealth()).catch(() => {});
setInterval(() => checkHealth(), 8000);
$("#btnWarmup")?.addEventListener("click", () => runWarmup());
