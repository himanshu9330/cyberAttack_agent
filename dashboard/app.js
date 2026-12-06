/* SentinelAI-X v2 SOC Dashboard (zero fake data; all state comes from FastAPI endpoints) */

const PAGE_LIMIT = 20;
const MAX_STREAM_ROWS = 100;

const state = {
  scanId: null,
  summary: null,
  alerts: [],
  totalAlerts: 0,
  offset: 0,
  selectedAlert: null,
  eventSource: null,
  streamPaused: false,
  bufferedStreamItems: [],
  classChart: null,
  severityChart: null,
};

const el = (id) => document.getElementById(id);

function escapeHtml(text) {
  return String(text)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function severityPillClass(severity) {
  if (severity === "High") return "pill pill-danger";
  if (severity === "Medium") return "pill pill-warn";
  return "pill pill-muted";
}

function showGlobalError(msg) {
  const box = el("global-error");
  if (!msg) {
    box.classList.add("hidden");
    box.textContent = "";
    return;
  }
  box.textContent = msg;
  box.classList.remove("hidden");
}

function showUploadError(msg) {
  const box = el("upload-error");
  if (!msg) {
    box.classList.add("hidden");
    box.textContent = "";
    return;
  }
  box.textContent = msg;
  box.classList.remove("hidden");
}

async function loadHealth() {
  const pill = el("health-pill");
  const metricsGrid = el("model-metrics-grid");
  try {
    const res = await fetch("/api/health");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();

    pill.textContent = "API Ready";
    pill.className = "pill pill-ok";
    el("kpi-model-version").textContent = data.model_version.slice(0, 12);
    el("kpi-model-version").title = data.model_version;
    el("model-arch-label").textContent =
      `${data.supervised_model_type} + ${data.anomaly_detector_type} | ${data.num_classes} classes | ${data.num_selected_features}/${data.num_raw_columns} features`;

    const chips = [
      ["AE Threshold", Number(data.ae_threshold).toFixed(6)],
      ...(data.target_fpr != null ? [["Target FPR", Number(data.target_fpr).toFixed(4)]] : []),
      ...Object.entries(data.supervised_test_metrics || {}).map(([k, v]) => [
        `${data.supervised_model_type} ${k}`,
        Number(v).toFixed(4),
      ]),
      ...Object.entries(data.anomaly_test_metrics || {}).map(([k, v]) => [
        `${data.anomaly_detector_type} ${k}`,
        Number(v).toFixed(4),
      ]),
    ];

    metricsGrid.innerHTML = chips.length
      ? chips
          .map(
            ([label, val]) =>
              `<div class="metric-chip"><span>${escapeHtml(label)}</span><strong>${escapeHtml(val)}</strong></div>`,
          )
          .join("")
      : '<p class="empty-state">No evaluation metrics reported by /api/health.</p>';
  } catch (err) {
    pill.textContent = "API Offline";
    pill.className = "pill pill-danger";
    metricsGrid.innerHTML = '<p class="empty-state">Unable to load metrics from /api/health.</p>';
    showGlobalError(`Failed to reach /api/health: ${err.message}`);
  }
}

function updateSummaryCards(summary) {
  if (!summary) return;
  const known = summary.verdict_counts?.KNOWN_ATTACK || 0;
  const anom = summary.verdict_counts?.SUSPICIOUS_ANOMALY || 0;
  const high = summary.severity_counts?.High || 0;

  el("kpi-total-flows").textContent = String(summary.total_flows);
  el("kpi-attacks-found").textContent = String(known + anom);
  el("kpi-high-severity").textContent = String(high);
  el("kpi-zero-days").textContent = String(summary.possible_zero_day_count);
}

function populateClassFilter(classCounts) {
  const select = el("filter-class");
  const current = select.value;
  const classes = Object.keys(classCounts || {}).sort();
  select.innerHTML = '<option value="">All</option>';
  for (const cls of classes) {
    const opt = document.createElement("option");
    opt.value = cls;
    opt.textContent = `${cls} (${classCounts[cls]})`;
    select.appendChild(opt);
  }
  if (classes.includes(current)) {
    select.value = current;
  }
}

function renderCharts(summary) {
  if (!summary) return;
  const hasChartJs = typeof window.Chart === "function";

  const classEntries = Object.entries(summary.class_counts || {}).sort((a, b) => b[1] - a[1]);
  const sevEntries = Object.entries(summary.severity_counts || {});

  if (!hasChartJs || classEntries.length === 0) {
    el("class-chart-empty").textContent = hasChartJs
      ? "No class counts in this scan."
      : "Chart.js failed to load; inspect summary counts in the table below.";
    el("class-chart-empty").classList.remove("hidden");
    el("class-chart-wrap").classList.add("hidden");
  } else {
    el("class-chart-empty").classList.add("hidden");
    el("class-chart-wrap").classList.remove("hidden");
    if (state.classChart) state.classChart.destroy();
    state.classChart = new window.Chart(el("class-chart"), {
      type: "bar",
      data: {
        labels: classEntries.map(([k]) => k),
        datasets: [
          {
            label: "Flows",
            data: classEntries.map(([, v]) => v),
            backgroundColor: "#38bdf8",
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        indexAxis: "y",
        plugins: { legend: { display: false } },
        scales: {
          x: { ticks: { color: "#94a3b8" }, grid: { color: "#1e293b" } },
          y: { ticks: { color: "#f1f5f9" }, grid: { display: false } },
        },
      },
    });
  }

  if (!hasChartJs || sevEntries.length === 0) {
    el("severity-chart-empty").textContent = hasChartJs
      ? "No severity counts in this scan."
      : "Chart.js failed to load; inspect severity counts in the table below.";
    el("severity-chart-empty").classList.remove("hidden");
    el("severity-chart-wrap").classList.add("hidden");
  } else {
    el("severity-chart-empty").classList.add("hidden");
    el("severity-chart-wrap").classList.remove("hidden");
    const colorMap = { High: "#f87171", Medium: "#fbbf24", None: "#64748b" };
    if (state.severityChart) state.severityChart.destroy();
    state.severityChart = new window.Chart(el("severity-chart"), {
      type: "doughnut",
      data: {
        labels: sevEntries.map(([k]) => k),
        datasets: [
          {
            data: sevEntries.map(([, v]) => v),
            backgroundColor: sevEntries.map(([k]) => colorMap[k] || "#38bdf8"),
            borderColor: "#111827",
            borderWidth: 2,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { position: "bottom", labels: { color: "#f1f5f9" } },
        },
      },
    });
  }
}

function sortAlertItems(items) {
  const mode = el("sort-alerts").value;
  const copy = [...items];
  const sorters = {
    risk_desc: (a, b) => b.risk_score - a.risk_score || a.row_index - b.row_index,
    risk_asc: (a, b) => a.risk_score - b.risk_score || a.row_index - b.row_index,
    conf_desc: (a, b) => b.rf_confidence - a.rf_confidence,
    anom_desc: (a, b) => b.anomaly_ratio - a.anomaly_ratio,
    row_asc: (a, b) => a.row_index - b.row_index,
  };
  copy.sort(sorters[mode] || sorters.risk_desc);
  return copy;
}

function renderAlertsTable() {
  const emptyEl = el("alerts-empty");
  const wrapEl = el("alerts-table-wrap");
  const tbody = el("alerts-tbody");
  const pagBar = el("pagination-bar");

  if (!state.scanId) {
    emptyEl.textContent = "No alerts loaded. Upload a CSV file above to inspect scored threats.";
    emptyEl.classList.remove("hidden");
    wrapEl.classList.add("hidden");
    pagBar.classList.add("hidden");
    return;
  }

  const sorted = sortAlertItems(state.alerts);
  if (sorted.length === 0) {
    emptyEl.textContent = "No alerts match the current filters.";
    emptyEl.classList.remove("hidden");
    wrapEl.classList.add("hidden");
    pagBar.classList.remove("hidden");
  } else {
    emptyEl.classList.add("hidden");
    wrapEl.classList.remove("hidden");
    pagBar.classList.remove("hidden");
  }

  tbody.innerHTML = sorted
    .map((a) => {
      const mitreText = a.mitre ? `${a.mitre.technique_id} (${a.mitre.tactic})` : "—";
      const src = a.source_ip || a.flow_id || `row-${a.row_index}`;
      return `
        <tr tabindex="0" data-alert-id="${escapeHtml(a.id)}" aria-label="Alert row ${a.row_index}, ${escapeHtml(a.attack_class)}, risk ${a.risk_score}">
          <td>${a.row_index}</td>
          <td><code>${escapeHtml(src)}</code></td>
          <td>${escapeHtml(a.verdict)}</td>
          <td>${escapeHtml(a.attack_class)}</td>
          <td><strong>${a.risk_score}</strong></td>
          <td><span class="${severityPillClass(a.severity)}">${escapeHtml(a.severity)}</span></td>
          <td>${(a.rf_confidence * 100).toFixed(1)}%</td>
          <td>${a.anomaly_ratio.toFixed(2)}x</td>
          <td>${escapeHtml(mitreText)}</td>
          <td><button type="button" class="btn btn-secondary btn-inspect" data-alert-id="${escapeHtml(a.id)}">Inspect</button></td>
        </tr>
      `;
    })
    .join("");

  tbody.querySelectorAll("tr[data-alert-id]").forEach((row) => {
    const open = () => openAlertDrawer(row.dataset.alertId);
    row.addEventListener("click", open);
    row.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" || ev.key === " ") {
        ev.preventDefault();
        open();
      }
    });
  });

  const start = state.totalAlerts === 0 ? 0 : state.offset + 1;
  const end = Math.min(state.offset + PAGE_LIMIT, state.totalAlerts);
  el("pagination-info").textContent = `Showing ${start}–${end} of ${state.totalAlerts} alerts`;
  el("prev-page-btn").disabled = state.offset <= 0;
  el("next-page-btn").disabled = state.offset + PAGE_LIMIT >= state.totalAlerts;
}

async function fetchAlertsPage() {
  if (!state.scanId) return;
  const params = new URLSearchParams({
    offset: String(state.offset),
    limit: String(PAGE_LIMIT),
  });
  const sev = el("filter-severity").value;
  const cls = el("filter-class").value;
  const verdict = el("filter-verdict").value;
  if (sev) params.set("severity", sev);
  if (cls) params.set("class", cls);
  if (verdict) params.set("verdict", verdict);

  try {
    const res = await fetch(`/api/scans/${encodeURIComponent(state.scanId)}/alerts?${params}`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const page = await res.json();
    state.alerts = page.items;
    state.totalAlerts = page.total;
    renderAlertsTable();
  } catch (err) {
    showGlobalError(`Failed to load alerts: ${err.message}`);
  }
}

async function openAlertDrawer(alertId) {
  const alertObj = state.alerts.find((a) => a.id === alertId);
  if (!alertObj) return;
  state.selectedAlert = alertObj;

  el("drawer-backdrop").classList.remove("hidden");
  el("alert-drawer").classList.remove("hidden");
  el("drawer-title").textContent = `${alertObj.attack_class} — Risk ${alertObj.risk_score}`;
  el("drawer-subtitle").textContent = `Alert ${alertObj.id} | Row ${alertObj.row_index}`;
  el("feedback-status").textContent = "";
  el("feedback-note").value = "";

  const kvEntries = [
    ["Verdict", alertObj.verdict],
    ["Severity", alertObj.severity],
    ["Stage Fired", alertObj.stage_that_fired],
    ["Possible Zero-Day", alertObj.possible_zero_day ? "Yes" : "No"],
    ["RF Top Class", `${alertObj.rf_class} (${(alertObj.rf_confidence * 100).toFixed(1)}%)`],
    ["Low-Conf RF Attack", alertObj.rf_low_confidence_attack ? "Yes" : "No"],
    ["Attack Prob", `${(alertObj.attack_prob * 100).toFixed(1)}%`],
    ["AE MSE / Ratio", `${alertObj.anomaly_score.toFixed(5)} (${alertObj.anomaly_ratio.toFixed(2)}x)`],
  ];
  el("drawer-risk-grid").innerHTML = kvEntries
    .map(([k, v]) => `<div><dt>${escapeHtml(k)}</dt><dd>${escapeHtml(v)}</dd></div>`)
    .join("");

  el("drawer-mitre-box").textContent = alertObj.mitre
    ? `${alertObj.mitre.technique_id} — ${alertObj.mitre.technique_name} (Tactic: ${alertObj.mitre.tactic})`
    : "No MITRE technique mapped (Benign or Unknown zero-day anomaly).";

  el("drawer-explain-status").textContent = "Loading explanation…";
  el("drawer-shap-list").innerHTML = "";
  el("drawer-waterfall-img").classList.add("hidden");

  try {
    const res = await fetch(`/api/alerts/${encodeURIComponent(alertId)}/explain`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    const expl = data.explanation;

    if (!expl.items || expl.items.length === 0) {
      el("drawer-explain-status").textContent =
        expl.skipped_reason || `No feature attributions (${expl.method}).`;
    } else {
      el("drawer-explain-status").textContent = `Method: ${expl.method}`;
      el("drawer-shap-list").innerHTML = expl.items
        .map(
          (item) =>
            `<li><span><strong>${escapeHtml(item.feature)}</strong> (raw: ${Number(item.raw_value).toFixed(4)})</span><span>${Number(item.contribution).toFixed(4)}</span></li>`,
        )
        .join("");
    }

    const img = el("drawer-waterfall-img");
    img.src = `data:image/png;base64,${data.waterfall_png_base64}`;
    img.classList.remove("hidden");
  } catch (err) {
    el("drawer-explain-status").textContent = `Failed to load explanation: ${err.message}`;
  }
}

function closeDrawer() {
  el("drawer-backdrop").classList.add("hidden");
  el("alert-drawer").classList.add("hidden");
  state.selectedAlert = null;
}

async function submitFeedback(label) {
  if (!state.selectedAlert) return;
  const note = el("feedback-note").value.trim();
  const statusEl = el("feedback-status");
  statusEl.textContent = "Saving feedback…";
  try {
    const res = await fetch(
      `/api/alerts/${encodeURIComponent(state.selectedAlert.id)}/feedback`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ label, analyst_note: note }),
      },
    );
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const saved = await res.json();
    statusEl.textContent = `Saved ${saved.label} feedback (${saved.id.slice(0, 8)}).`;
  } catch (err) {
    statusEl.textContent = `Feedback failed: ${err.message}`;
  }
}

function appendStreamItem(alertItem) {
  const list = el("stream-list");
  el("stream-empty").classList.add("hidden");
  list.classList.remove("hidden");

  const li = document.createElement("li");
  li.className = "stream-item";
  const src = alertItem.source_ip || alertItem.flow_id || `row-${alertItem.row_index}`;
  li.innerHTML = `
    <span><strong>#${alertItem.row_index}</strong> <code>${escapeHtml(src)}</code> — ${escapeHtml(alertItem.attack_class)} (${escapeHtml(alertItem.verdict)})</span>
    <span class="${severityPillClass(alertItem.severity)}">Risk ${alertItem.risk_score} · ${escapeHtml(alertItem.severity)}</span>
  `;
  list.prepend(li);
  while (list.children.length > MAX_STREAM_ROWS) {
    list.removeChild(list.lastElementChild);
  }
}

function stopStream() {
  if (state.eventSource) {
    state.eventSource.close();
    state.eventSource = null;
  }
}

function startStream() {
  if (!state.scanId) return;
  stopStream();
  state.streamPaused = false;
  state.bufferedStreamItems = [];
  el("stream-list").innerHTML = "";
  el("stream-pause-btn").textContent = "Pause";
  el("stream-pause-btn").disabled = false;
  el("stream-clear-btn").disabled = false;

  const pill = el("stream-status-pill");
  pill.textContent = "STREAMING";
  pill.className = "pill pill-ok";

  const url = `/api/scans/${encodeURIComponent(state.scanId)}/stream?batch_size=10&delay_seconds=0.15`;
  const es = new EventSource(url);
  state.eventSource = es;

  es.addEventListener("batch", (ev) => {
    const payload = JSON.parse(ev.data);
    for (const item of payload.batch || []) {
      if (state.streamPaused) {
        state.bufferedStreamItems.push(item);
      } else {
        appendStreamItem(item);
      }
    }
  });

  es.addEventListener("done", (ev) => {
    const payload = JSON.parse(ev.data);
    pill.textContent = `DONE (${payload.total_sent})`;
    pill.className = "pill pill-muted";
    el("stream-pause-btn").disabled = true;
    stopStream();
  });

  es.onerror = () => {
    pill.textContent = "STREAM ERROR";
    pill.className = "pill pill-danger";
    stopStream();
  };
}

function togglePauseStream() {
  state.streamPaused = !state.streamPaused;
  const btn = el("stream-pause-btn");
  const pill = el("stream-status-pill");
  if (state.streamPaused) {
    btn.textContent = "Resume";
    pill.textContent = "PAUSED";
    pill.className = "pill pill-warn";
  } else {
    btn.textContent = "Pause";
    pill.textContent = "STREAMING";
    pill.className = "pill pill-ok";
    while (state.bufferedStreamItems.length > 0) {
      appendStreamItem(state.bufferedStreamItems.shift());
    }
  }
}

function uploadCsvFile(file) {
  showGlobalError("");
  showUploadError("");

  const wrap = el("upload-progress-wrap");
  const bar = el("upload-progress-bar");
  const pTrack = el("upload-progressbar");
  const statusText = el("upload-status-text");

  wrap.classList.remove("hidden");
  bar.style.width = "0%";
  pTrack.setAttribute("aria-valuenow", "0");
  statusText.textContent = "Uploading 0%";
  el("upload-btn").disabled = true;

  const formData = new FormData();
  formData.append("file", file);

  const xhr = new XMLHttpRequest();
  xhr.open("POST", "/api/scans");

  xhr.upload.onprogress = (ev) => {
    if (ev.lengthComputable) {
      const pct = Math.round((ev.loaded / ev.total) * 100);
      bar.style.width = `${pct}%`;
      pTrack.setAttribute("aria-valuenow", String(pct));
      statusText.textContent = pct < 100 ? `Uploading ${pct}%` : "Scoring flows…";
    }
  };

  xhr.onload = () => {
    el("upload-btn").disabled = false;
    if (xhr.status >= 200 && xhr.status < 300) {
      const data = JSON.parse(xhr.responseText);
      statusText.textContent = `Completed scan ${data.scan_id.slice(0, 8)}`;
      state.scanId = data.scan_id;
      state.summary = data.summary;
      state.offset = 0;

      el("active-scan-label").textContent = `Scan ${data.scan_id.slice(0, 8)} (${data.filename})`;
      el("export-pdf-btn").disabled = false;
      el("stream-start-btn").disabled = false;

      updateSummaryCards(data.summary);
      populateClassFilter(data.summary.class_counts);
      renderCharts(data.summary);
      fetchAlertsPage();
    } else {
      let detail = `Upload failed (HTTP ${xhr.status})`;
      try {
        const errBody = JSON.parse(xhr.responseText);
        detail = errBody.detail || errBody.error || detail;
      } catch {
        // Keep HTTP status fallback.
      }
      wrap.classList.add("hidden");
      showUploadError(detail);
    }
  };

  xhr.onerror = () => {
    el("upload-btn").disabled = false;
    wrap.classList.add("hidden");
    showUploadError("Network error while uploading CSV.");
  };

  xhr.send(formData);
}

function wireEvents() {
  const input = el("csv-file-input");
  const dropZone = el("drop-zone");
  const uploadBtn = el("upload-btn");

  const setSelectedFile = (file) => {
    if (!file) return;
    el("file-label-text").textContent = `Selected: ${file.name} (${Math.max(1, Math.round(file.size / 1024))} KB)`;
    uploadBtn.disabled = false;
    showUploadError("");
  };

  input.addEventListener("change", () => setSelectedFile(input.files?.[0]));

  dropZone.addEventListener("dragover", (ev) => {
    ev.preventDefault();
    dropZone.classList.add("drag-over");
  });
  dropZone.addEventListener("dragleave", () => dropZone.classList.remove("drag-over"));
  dropZone.addEventListener("drop", (ev) => {
    ev.preventDefault();
    dropZone.classList.remove("drag-over");
    const file = ev.dataTransfer?.files?.[0];
    if (file) {
      const dt = new DataTransfer();
      dt.items.add(file);
      input.files = dt.files;
      setSelectedFile(file);
    }
  });
  dropZone.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter" || ev.key === " ") {
      ev.preventDefault();
      input.click();
    }
  });

  el("upload-form").addEventListener("submit", (ev) => {
    ev.preventDefault();
    const file = input.files?.[0];
    if (file) uploadCsvFile(file);
  });

  ["filter-severity", "filter-class", "filter-verdict"].forEach((id) => {
    el(id).addEventListener("change", () => {
      state.offset = 0;
      fetchAlertsPage();
    });
  });
  el("sort-alerts").addEventListener("change", renderAlertsTable);

  el("prev-page-btn").addEventListener("click", () => {
    state.offset = Math.max(0, state.offset - PAGE_LIMIT);
    fetchAlertsPage();
  });
  el("next-page-btn").addEventListener("click", () => {
    state.offset += PAGE_LIMIT;
    fetchAlertsPage();
  });

  el("close-drawer-btn").addEventListener("click", closeDrawer);
  el("drawer-backdrop").addEventListener("click", closeDrawer);
  document.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape" && !el("alert-drawer").classList.contains("hidden")) {
      closeDrawer();
    }
  });

  el("fb-tp-btn").addEventListener("click", () => submitFeedback("TP"));
  el("fb-fp-btn").addEventListener("click", () => submitFeedback("FP"));

  el("stream-start-btn").addEventListener("click", startStream);
  el("stream-pause-btn").addEventListener("click", togglePauseStream);
  el("stream-clear-btn").addEventListener("click", () => {
    stopStream();
    el("stream-list").innerHTML = "";
    el("stream-list").classList.add("hidden");
    el("stream-empty").classList.remove("hidden");
    el("stream-status-pill").textContent = "IDLE";
    el("stream-status-pill").className = "pill pill-muted";
    el("stream-pause-btn").disabled = true;
  });

  el("export-pdf-btn").addEventListener("click", () => {
    if (!state.scanId) return;
    window.open(`/api/scans/${encodeURIComponent(state.scanId)}/report.pdf`, "_blank");
  });
}

document.addEventListener("DOMContentLoaded", () => {
  wireEvents();
  loadHealth();
});
