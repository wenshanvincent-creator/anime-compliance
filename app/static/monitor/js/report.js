/**
 * Creation Monitor alert report page
 * URL: /monitor/report?id=<alert_id>
 * Data: GET /monitor/alerts/{id} → detect payload
 */
import {
  $,
  DISCLAIMER_EN,
  renderHeroStatus,
  renderArtistReport,
} from "/static/js/report_shared.js";

function alertIdFromQuery() {
  const id = new URLSearchParams(window.location.search).get("id");
  return id?.trim() || "";
}

function showError(title, message) {
  $("#loader").hidden = true;
  $("#results").hidden = true;
  const box = $("#errorBox");
  box.hidden = false;
  $("#errorTitle").textContent = title;
  $("#errorMessage").textContent = message;
}

function normalizePayload(raw) {
  if (!raw || typeof raw !== "object") return null;
  if (raw.artist_report || raw.risk_level || raw.compliance_status) return raw;
  if (raw.detect && typeof raw.detect === "object") return raw.detect;
  if (raw.result && typeof raw.result === "object") return raw.result;
  if (raw.payload && typeof raw.payload === "object") return raw.payload;
  return raw;
}

function renderReport(data, alertId) {
  $("#loader").hidden = true;
  $("#errorBox").hidden = true;
  $("#results").hidden = false;

  const meta = $("#alertMeta");
  if (meta) {
    meta.hidden = false;
    meta.textContent = `Alert ID: ${alertId}`;
  }

  renderHeroStatus(data, { locale: "en", uploadMode: data.upload_mode });
  renderArtistReport(data.artist_report, { locale: "en" });

  const disc = $("#disclaimer");
  if (disc) {
    disc.textContent = DISCLAIMER_EN;
  }

  document.querySelectorAll(".monitor-results .reveal").forEach((el, i) => {
    el.style.animationDelay = `${0.05 * (i + 1)}s`;
  });
}

async function loadAlert(alertId) {
  const res = await fetch(`/monitor/alerts/${encodeURIComponent(alertId)}`);
  if (res.status === 404) {
    showError("Alert not found", `No alert with ID “${alertId}”. It may have expired or was never saved.`);
    return;
  }
  if (res.status === 400) {
    showError("Invalid alert ID", "The id in the URL is malformed. Reopen the report from the desktop client.");
    return;
  }
  if (!res.ok) {
    const text = await res.text().catch(() => "");
    showError("Load failed", text || `Server returned ${res.status}. Please try again.`);
    return;
  }
  const raw = await res.json();
  const data = normalizePayload(raw);
  if (!data || (!data.risk_level && !data.artist_report && !data.compliance_status)) {
    showError("Incomplete report data", "Alert found, but required detection fields are missing.");
    return;
  }
  renderReport(data, alertId);
}

async function main() {
  const disc = $("#disclaimer");
  if (disc) disc.textContent = DISCLAIMER_EN;

  const alertId = alertIdFromQuery();
  if (!alertId) {
    showError(
      "Missing alert ID",
      "Open the report from the desktop client (/monitor/report?id=…), or add an id query parameter."
    );
    return;
  }

  $("#loader").hidden = false;
  $("#errorBox").hidden = true;
  $("#results").hidden = true;

  try {
    await loadAlert(alertId);
  } catch (err) {
    showError("Network error", err?.message || "Cannot reach the detection service. Is the API running?");
  }
}

main();
