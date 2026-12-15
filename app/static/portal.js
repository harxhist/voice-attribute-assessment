"use strict";
/* Metrics portal — LLD §15.4, METRICS.md §2–§4, ADR-0011.
 * Vanilla JS, no build step, no external resources (offline, CSP
 * default-src 'self'). Charts are inline-SVG builders written through
 * innerHTML; each carries role="img" + aria-label and shows values as text.
 * A missing report keeps the panel's placeholder (with the command that
 * produces it); an empty /stats window renders "no data", never an error. */

const STATS_URL = "/stats";
const MOCK_URL = "mock-stats.json";
const REPORTS = [
  ["bench", "/reports/bench-latest.json"],
  ["eval", "/reports/eval-latest.json"],
  ["gemini", "/reports/eval-gemini-latest.json"],
  ["load", "/reports/load-latest.json"],
];
const STAGES = ["total", "decode", "preprocess", "quality", "age_gender", "language", "gemini", "policy"];
const ATTRS = ["gender", "age_bracket", "language"];
const REF_MS = 500; /* README latency budget on a 5 s clip (METRICS §2) */
const state = { stats: null, bench: null, eval: null, gemini: null, load: null, mock: false, timer: null };

/* ------------------------------------------------------------- helpers */

const $ = (id) => document.getElementById(id);
const isNum = (v) => typeof v === "number" && Number.isFinite(v);
const num = (v, d = 0) => (isNum(v) ? v.toFixed(d) : "–");
const pct = (v, d = 0) => (isNum(v) ? (100 * v).toFixed(d) + " %" : "–");
const ms = (v) => (isNum(v) ? Math.round(v) + " ms" : "–");
const sec = (v) => (isNum(v) ? (v / 1000).toFixed(1) + " s" : "–");
const verdict = (pass) => (pass === null || pass === undefined ? "nodata" : pass ? "pass" : "fail");
const ok = (value, pass, source) => ({ value, verdict: verdict(pass), source });
const none = (source) => ({ value: null, verdict: "nodata", source });
const p95 = (block) => (block && isNum(block.p95) ? block.p95 : null);
const stageOf = (result, stage) => ((result || {}).latency_ms || {})[stage] || {};
const slicesOf = (report, attr) => ((((report || {}).attributes || {})[attr] || {}).slices) || {};
const chosenBench = () => ((state.bench || {}).results || []).find((r) => r.name === state.bench.chosen) || null;
const statsTotal = () => (((state.stats || {}).latency_ms || {}).total) || {};
const esc = (v) => String(v).replace(/[&<>"']/g, (c) => (
  { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]
));

const setHtml = (id, html) => { const n = $(id); if (n) n.innerHTML = html; };

async function getJson(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error("HTTP " + res.status);
  return res.json();
}

const table = (caption, cols, body) => `<table class="data"><caption>${caption}</caption><thead><tr>` +
  cols.map((c) => `<th>${esc(c)}</th>`).join("") + `</tr></thead><tbody>${body || ""}</tbody></table>`;

const emptyRow = (cols, text) => `<tr><td colspan="${cols}">${text}</td></tr>`;

/* ------------------------------------------------- inline-SVG builders */

function stageChart(latency) {
  const rows = STAGES.map((name) => ({ name, block: (latency || {})[name] })).filter((r) => r.block);
  const values = rows.flatMap((r) => [r.block.p50, r.block.p95]).filter(isNum);
  if (!values.length) return '<p class="missing">No completed requests in the window yet.</p>';
  const X = 92, W = 430, TOP = 16, ROW = 27;
  const scale = Math.max(REF_MS * 1.12, ...values.map((v) => v * 1.06));
  const H = TOP + rows.length * ROW + 4;
  const out = [
    `<svg class="chart" viewBox="0 0 ${X + W + 78} ${H}" role="img" aria-label="Latency by stage: p50 and p95 in milliseconds, grouped bars with a dashed ${REF_MS} ms reference line">`,
  ];
  const refX = X + (REF_MS / scale) * W;
  out.push(`<line class="refline" x1="${refX.toFixed(1)}" x2="${refX.toFixed(1)}" y1="${TOP - 4}" y2="${H - 2}"/>`,
    `<text class="reftext" x="${(refX + 3).toFixed(1)}" y="${TOP - 5}">${REF_MS} ms budget</text>`);
  rows.forEach((row, i) => {
    const y = TOP + i * ROW;
    out.push(`<text class="slabel" x="0" y="${y + 16}">${esc(row.name)}</text>`);
    [["p50", row.block.p50, "b50"], ["p95", row.block.p95, "b95"]].forEach(([k, v, cls], j) => {
      const by = y + j * 11;
      if (!isNum(v)) { out.push(`<text class="cval" x="${X}" y="${by + 8}">no data</text>`); return; }
      const w = (v / scale) * W;
      out.push(`<rect class="bar ${cls}" x="${X}" y="${by}" width="${w.toFixed(1)}" height="8"/>`,
        `<text class="cval" x="${(X + w + 4).toFixed(1)}" y="${by + 8}">${k} ${Math.round(v)} ms</text>`);
    });
  });
  return out.join("") + "</svg>";
}

function vbars(bars, opts) {
  const values = bars.map((b) => (isNum(b.value) ? b.value : 0));
  const scale = Math.max(1, ...values.map((v) => v * 1.12), opts.ref ? opts.ref * 1.12 : 0);
  const W = Math.max(1, bars.length) * 42 + 6, BASE = 86;
  const out = [`<svg class="chart" viewBox="0 0 ${W} 116" role="img" aria-label="${esc(opts.aria)}">`];
  if (opts.ref) {
    const ry = BASE - (opts.ref / scale) * (BASE - 24);
    out.push(`<line class="refline" x1="0" x2="${W}" y1="${ry.toFixed(1)}" y2="${ry.toFixed(1)}"/>`,
      `<text class="reftext" x="2" y="${(ry - 3).toFixed(1)}">${esc(opts.refLabel)}</text>`);
  }
  bars.forEach((bar, i) => {
    const x = 3 + i * 42;
    const h = isNum(bar.value) ? (bar.value / scale) * (BASE - 24) : 0;
    if (h > 0) out.push(`<rect class="bar ${bar.cls || ""}" x="${x}" y="${(BASE - h).toFixed(1)}" width="26" height="${h.toFixed(1)}"/>`);
    out.push(`<text class="cval" x="${x}" y="${(BASE - h - 5).toFixed(1)}">${esc(bar.text)}</text>`,
      `<text class="slabel" x="${x}" y="${BASE + 12}">${esc(bar.label)}</text>`);
  });
  return out.join("") + "</svg>";
}

function reliabilityChart(bins) {
  const P = 26, S = 150;
  const out = [
    `<svg class="chart" viewBox="0 0 ${P + S + 10} ${S + 20}" role="img" aria-label="Reliability diagram: observed accuracy against mean confidence per bin; the dashed diagonal is perfect calibration">`,
    `<line class="axis" x1="${P}" y1="0" x2="${P}" y2="${S}"/><line class="axis" x1="${P}" y1="${S}" x2="${P + S}" y2="${S}"/>`,
    `<line class="refline" x1="${P}" y1="${S}" x2="${P + S}" y2="0"/>`,
  ];
  bins.filter((b) => isNum(b.mean_conf) && isNum(b.acc)).forEach((b) =>
    out.push(`<rect class="pt" x="${(P + b.mean_conf * S - 4).toFixed(1)}" y="${(S - b.acc * S - 4).toFixed(1)}" width="8" height="8"/>`));
  out.push(`<text class="slabel" x="0" y="${S + 14}">acc 0</text>`, `<text class="slabel" x="${P}" y="${S + 14}">confidence →</text>`,
    `<text class="slabel" x="${P + S}" y="${S + 14}" text-anchor="end">1</text>`);
  return out.join("") + "</svg>";
}

/* ----------------------------------------------------- /stats renderers */

function renderHeader(s) {
  const ready = s.ready ? '<span class="chip pass">READY</span>' : '<span class="chip warn">LOADING</span>';
  setHtml("header-status", `${ready} <span class="meta">uptime ${isNum(s.uptime_s) ? num(s.uptime_s, 0) + " s" : "–"} · window ${s.window} requests · ${num(s.throughput_rps_1m, 2)} req/s (last minute) · ${s.inflight} in flight</span>`);
}

function renderLatency(s) {
  const rows = STAGES.filter((name) => s.latency_ms[name]).map((name) => {
    const b = s.latency_ms[name];
    return `<tr><th>${esc(name)}</th><td>${b.n}</td><td>${num(b.p50)}</td><td>${num(b.p95)}</td><td>${num(b.p99)}</td><td>${num(b.max)}</td></tr>`;
  }).join("");
  setHtml("latency-data",
    stageChart(s.latency_ms) +
    table("Latency percentiles by stage (ms)", ["Stage", "n", "p50", "p95", "p99", "max"], rows || emptyRow(6, "no requests yet")) +
    `<p class="meta">Real-time factor (processing_ms / audio_ms): p50 ${num(s.rtf.p50, 3)} · p95 ${num(s.rtf.p95, 3)} · max ${num(s.rtf.max, 3)} — target p95 &lt; 0.10. Queue wait: p50 ${ms(s.queue_wait_ms.p50)} · p95 ${ms(s.queue_wait_ms.p95)} · max ${ms(s.queue_wait_ms.max)} — target p95 &lt; 100 ms at nominal load.</p>`);
}

function renderThroughput(s) {
  const c = s.counters, rej = c.rejected || {};
  const statusRows = Object.entries(c.by_status || {})
    .map(([code, count]) => `<tr><th>${esc(code)}</th><td>${count}</td></tr>`).join("");
  setHtml("throughput-data",
    `<p class="meta">Requests: ${c.requests_total} total · ${num(s.throughput_rps_1m, 2)} req/s (1 min) · ${s.inflight} in flight · ${c.ws_sessions} WS sessions.</p>` +
    table("HTTP status counts since start", ["Status", "Count"], statusRows || emptyRow(2, "none yet")) +
    `<p class="meta">Rejected: overloaded ${rej.overloaded} · model_loading ${rej.model_loading} · payload_too_large ${rej.payload_too_large}. Estimator errors ${c.estimator_errors}, timeouts ${c.estimator_timeouts} (target 0) · decode errors ${c.decode_errors}.</p>`);
}

function renderQuality(s) {
  const q = s.quality, total = q.good + q.degraded + q.insufficient;
  const share = total ? q.insufficient / total : null;
  const alertChip = !isNum(share) ? "" : share > 0.2 ? '<span class="chip fail">ABOVE 20 %</span> ' : '<span class="chip pass">OK</span> ';
  const bars = [["good", "bgood"], ["degraded", "bwarn"], ["insufficient", "bbad"]]
    .map(([label, cls]) => ({ label, value: q[label], cls, text: String(q[label]) }));
  const reasons = Object.entries(s.reasons || {}).sort((a, b) => b[1] - a[1])
    .map(([code, count]) => `<tr><th>${esc(code)}</th><td>${count}</td></tr>`).join("");
  setHtml("quality-data",
    vbars(bars, { aria: `Audio quality counts: good ${q.good}, degraded ${q.degraded}, insufficient ${q.insufficient}` }) +
    `<p class="meta">good ${q.good} (${pct(total ? q.good / total : null)}) · degraded ${q.degraded} (${pct(total ? q.degraded / total : null)}) · insufficient ${q.insufficient} (${pct(share)}). ${alertChip}Alert when the insufficient share is above 20 % (METRICS §2).</p>` +
    table("Reason codes in the window (most frequent first)", ["Reason", "Count"], reasons || emptyRow(2, "none")));
}

function renderOutcomes(s) {
  const targets = { gender: "≥ 0.90", language: "≥ 0.85", age_bracket: "n/a" };
  setHtml("outcomes-data", ATTRS.map((a) => {
    const st = (s.attributes || {})[a] || {};
    const hist = st.confidence_hist || [];
    const bars = hist.map((n, i) => ({ label: num((i + 1) / 10, 1), value: n, cls: "b95", text: n > 0 ? String(n) : "" }));
    return `<h3>${a}</h3>` +
      `<p class="meta">Coverage ${pct(st.coverage)} (target ${targets[a]} on good audio) · non-unknown confidences: ${hist.reduce((x, y) => x + y, 0)} · bins [${hist.join(", ")}].</p>` +
      vbars(bars, { aria: `${a}: non-unknown confidence counts per 0.1-wide bin, low to high` });
  }).join(""));
}

function renderSystem(s) {
  const st = s.startup, sys = s.system;
  const loads = Object.entries(st.model_load_ms || {})
    .map(([name, msV]) => `<tr><th>${esc(name)}</th><td>${ms(msV)}</td><td>${esc((sys.models || {})[name] || "")}</td></tr>`).join("");
  setHtml("system-data",
    table("Model load times and versions", ["Model", "Load", "Version"], loads || emptyRow(3, "not loaded yet")) +
    `<p class="meta">Time to ready: ${sec(st.time_to_ready_ms)} (target &lt; 60 s) · RSS ${num(sys.rss_mb, 1)} MB (limit 3072) · ${sys.cpu_count} CPUs · torch threads ${sys.torch_threads} · weights: ${sys.quantized ? "int8" : "fp32"}.</p>`);
}

/* ----------------------------------------------------- report renderers */

function confusionTable(attr, conf) {
  if (!conf || !Array.isArray(conf.labels) || !Array.isArray(conf.matrix)) return "";
  const body = conf.labels.map((lt, i) =>
    `<tr><th>${esc(lt)}</th>${(conf.matrix[i] || []).map((c, j) => `<td${i === j ? ' class="diag"' : ""}>${num(c)}</td>`).join("")}</tr>`).join("");
  return table(`Confusion matrix, ${esc(attr)} (all slice; rows true, columns predicted)`,
    ["true ↓ pred →", ...conf.labels], body);
}

function reliabilityBlock(attr, bins) {
  if (!Array.isArray(bins) || !bins.length) return "";
  const rows = bins.filter((b) => b.n > 0 && isNum(b.mean_conf) && isNum(b.acc))
    .map((b) => `<tr><td>${num(b.bin_lo, 2)}–${num(b.bin_hi, 2)}</td><td>${b.n}</td><td>${num(b.mean_conf, 2)}</td><td>${pct(b.acc)}</td></tr>`).join("");
  return `<div class="split"><div class="chartbox">${reliabilityChart(bins)}</div>` +
    table(`Reliability bins with samples, ${esc(attr)} (all slice)`,
      ["Confidence bin", "n", "Mean conf", "Accuracy"], rows || emptyRow(4, "no samples")) + "</div>";
}

function geminiCompare() {
  const ev = state.eval, gm = state.gemini;
  if (!gm) return '<p class="missing">No Gemini run yet — run <code>python -m scripts.eval --backend gemini</code> to compare backends here.</p>';
  const rows = ATTRS.flatMap((a) =>
    [["coverage", "coverage"], ["selective_acc", "selective accuracy"], ["ece", "ECE"]].map(([key, label]) => {
      const fmt = key === "ece" ? (v) => num(v, 3) : (v) => pct(v, 3);
      return `<tr><th>${a}</th><td>${label}</td><td>${fmt((slicesOf(ev, a).all || {})[key])}</td><td>${fmt((slicesOf(gm, a).all || {})[key])}</td></tr>`;
    }));
  const lt = (ev || {}).latency_ms ? ev.latency_ms.total : {};
  const gt = gm.latency_ms ? gm.latency_ms.total : {};
  rows.push(`<tr><th>latency (total)</th><td>p50 / p95</td><td>${ms(lt.p50)} / ${ms(lt.p95)}</td><td>${ms(gt.p50)} / ${ms(gt.p95)}</td></tr>`);
  return "<h3>Local vs Gemini gateway</h3>" +
    table("Local pipeline against the Gemini gateway (all slice)", ["Subject", "Metric", "Local", "Gemini gateway"], rows.join(""));
}

function renderEval() {
  const ev = state.eval;
  if (!ev) return; /* the placeholder with the command stays */
  const rows = ATTRS.flatMap((a) => Object.entries(slicesOf(ev, a)).map(([name, m]) =>
    `<tr><th>${a}</th><td>${esc(name)}</td><td>${m.n}</td><td>${pct(m.coverage)}</td><td>${pct(m.selective_acc, 3)}</td><td>${pct(m.overall_acc)}</td><td>${num(m.ece, 3)}</td></tr>`)).join("");
  const ageMae = ((ev.attributes || {}).age_bracket || {}).age_mae_years;
  const detail = ATTRS.map((a) => {
    const all = slicesOf(ev, a).all || {};
    return `<h3>${a}</h3>` + confusionTable(a, all.confusion) + reliabilityBlock(a, all.reliability);
  }).join("");
  setHtml("eval-data",
    `<p class="meta">${esc(ev.dataset)} · n = ${ev.n} · created ${esc(ev.created)}.</p>` +
    table("Accuracy and calibration by attribute and slice",
      ["Attribute", "Slice", "n", "Coverage", "Selective acc", "Overall acc", "ECE"], rows || emptyRow(7, "no slices")) +
    `<p class="meta">Age MAE: ${num(ageMae, 1)} years (regressed age vs decade midpoint; target ≤ 10) · selective accuracy on good must beat degraded: that is the quality gate.</p>` +
    detail + geminiCompare());
}

function benchWhy(bench) {
  const p95t = (r) => (r ? p95(stageOf(r, "total")) : null);
  const chosen = chosenBench() || (bench.results || [])[0] || null;
  const find = (name) => (bench.results || []).find((r) => r.name === name) || null;
  const fp = find("fp32-parallel"), i8p = find("int8-parallel"), i8s = find("int8-sequential");
  const items = [
    `6-layer wav2vec2 (not 24-layer): age_gender p95 ${ms(chosen ? p95(stageOf(chosen, "age_gender")) : null)} against the 300 ms stage budget; accuracy sits in the eval panel (METRICS §4).`,
    `In-memory PyAV decode: decode p95 ${ms(chosen ? p95(stageOf(chosen, "decode")) : null)} on the bench clip (METRICS §4).`,
  ];
  if (fp && i8p) items.push(`int8 on or off: end-to-end p95 ${ms(p95t(i8p))} (int8) vs ${ms(p95t(fp))} (fp32) — weigh this latency delta against the eval accuracy delta (METRICS §4).`);
  if (i8p && i8s) items.push(`Parallel estimators: end-to-end p95 ${ms(p95t(i8p))} (parallel) vs ${ms(p95t(i8s))} (sequential) (METRICS §4).`);
  return '<ul class="why">' + items.map((t) => `<li>${t}</li>`).join("") + "</ul>";
}

function renderBench() {
  const b = state.bench;
  if (!b) return;
  const rows = (b.results || []).map((r) => {
    const chosen = r.name === b.chosen;
    return `<tr${chosen ? ' class="chosen"' : ""}><th>${esc(r.name)}${chosen ? " (chosen)" : ""}</th>` +
      `<td>${r.quantized ? "int8" : "fp32"}</td><td>${r.parallel ? "parallel" : "sequential"}</td><td>${r.runs}</td>` +
      `<td>${ms(stageOf(r, "total").p50)}</td><td>${ms(p95(stageOf(r, "total")))}</td><td>${ms(p95(stageOf(r, "age_gender")))}</td>` +
      `<td>${ms(p95(stageOf(r, "language")))}</td><td>${num(p95(r.rtf), 3)}</td></tr>`;
  }).join("");
  setHtml("bench-data",
    `<p class="meta">${esc(b.created)} · clip ${num(b.clip_s, 1)} s · the service runs <strong>${esc(b.chosen)}</strong>.</p>` +
    table("Configurations side by side; the row marked (chosen) is what the service runs",
      ["Configuration", "Weights", "Estimators", "Runs", "Total p50", "Total p95", "age_gender p95", "language p95", "RTF p95"], rows) +
    benchWhy(b));
}

function renderLoad() {
  const L = state.load;
  if (!L) return;
  const steps = L.steps || [];
  const atSlo = (s) => isNum(p95(s.latency_ms)) && p95(s.latency_ms) < REF_MS && s.rejected_rate === 0;
  const rows = steps.map((s) =>
    `<tr><th>${s.concurrency}</th><td>${s.requests}</td><td>${num(s.achieved_rps, 2)}</td><td>${ms(s.latency_ms.p50)}</td>` +
    `<td>${ms(s.latency_ms.p95)}</td><td>${pct(s.rejected_rate, 1)}</td><td${atSlo(s) ? "" : ' class="failtext"'}>${atSlo(s) ? "yes" : "no"}</td></tr>`).join("");
  const maxRps = isNum(L.max_rps_at_slo) ? num(L.max_rps_at_slo, 2) + " req/s" : "none — no step met the SLO";
  const rpsBars = vbars(steps.map((s) => ({ label: "c" + s.concurrency, value: s.achieved_rps, cls: "b95", text: num(s.achieved_rps, 1) })),
    { aria: "Achieved requests per second at each concurrency step" });
  const p95Bars = vbars(steps.map((s) => ({ label: "c" + s.concurrency, value: p95(s.latency_ms), cls: "b50", text: ms(p95(s.latency_ms)) })),
    { aria: "p95 latency in milliseconds at each concurrency step, with the 500 ms SLO line", ref: REF_MS, refLabel: "500 ms SLO" });
  setHtml("load-data",
    table("Closed-loop steps: “at SLO” means p95 &lt; 500 ms and no 503s",
      ["Concurrency", "Requests", "rps", "p50", "p95", "503 rate", "at SLO"], rows) +
    `<p class="meta">max_rps_at_slo: ${maxRps} (target ≥ 4 per 4-vCPU container, METRICS §2).</p>` +
    `<div class="split"><div class="chartbox">${rpsBars}</div><div class="chartbox">${p95Bars}</div></div>`);
}

/* ------------------------------------------------------- SLO scorecard */

function accCheck(attr, target) {
  const v = (slicesOf(state.eval, attr).all || {}).selective_acc;
  return isNum(v) ? ok(pct(v, 3), v >= target, "eval") : none("eval");
}

/* [name, threshold, run -> { value, verdict, source }]: METRICS.md §3. */
const CHECKS = [
  ["Latency p95 (5 s clip)", "< 500 ms", () => {
    const bp = p95(stageOf(chosenBench(), "total"));
    if (isNum(bp)) return ok(ms(bp), bp < REF_MS, "bench (authoritative)");
    const lp = p95(statsTotal());
    return isNum(lp) ? ok(ms(lp), lp < REF_MS, "live (indicative)") : none("bench, live");
  }],
  ["Real-time factor p95", "< 0.10", () => {
    const v = chosenBench() ? p95(chosenBench().rtf) : null;
    return isNum(v) ? ok(num(v, 3), v < 0.10, "bench") : none("bench"); }],
  ["Time to ready", "< 60 s", () => {
    const v = ((state.stats || {}).startup || {}).time_to_ready_ms;
    return isNum(v) ? ok(sec(v), v < 60000, "live") : none("live"); }],
  ["503 rate at nominal load", "0 %", () => {
    const steps = (state.load || {}).steps || [];
    if (!steps.length) return none("load");
    const want = isNum((state.load.config || {}).max_concurrency) ? state.load.config.max_concurrency : 2;
    const step = steps.find((s) => s.concurrency === want) || steps[steps.length - 1];
    return ok(`concurrency ${step.concurrency}: ${pct(step.rejected_rate, 1)}`, step.rejected_rate === 0, "load");
  }],
  ["Estimator errors and timeouts", "0", () => {
    const c = (state.stats || {}).counters;
    if (!c) return none("live");
    const total = (c.estimator_errors || 0) + (c.estimator_timeouts || 0);
    return ok(`${total} (errors ${c.estimator_errors}, timeouts ${c.estimator_timeouts})`, total === 0, "live"); }],
  ["Gender selective accuracy", "≥ 0.92", () => accCheck("gender", 0.92)],
  ["Language selective accuracy", "≥ 0.85", () => accCheck("language", 0.85)],
  ["Age strict selective accuracy", "≥ 0.50", () => accCheck("age_bracket", 0.50)],
  ["ECE (each attribute)", "≤ 0.05", () => {
    const eces = ATTRS.map((a) => [a, (slicesOf(state.eval, a).all || {}).ece]);
    if (!eces.some(([, v]) => isNum(v))) return none("eval");
    return ok(eces.map(([a, v]) => `${a} ${num(v, 3)}`).join(" · "),
      eces.every(([, v]) => isNum(v) && v <= 0.05), "eval");
  }],
  ["Insufficient-audio share", "≤ 20 %", () => {
    const s = state.stats;
    if (!s || !s.window) return none("live");
    return ok(pct(s.quality.insufficient / s.window, 1), s.quality.insufficient / s.window <= 0.20, "live"); }],
];

function renderScorecard() {
  const chips = { pass: "PASS", fail: "FAIL", nodata: "NO DATA" };
  const results = CHECKS.map(([name, threshold, run]) => ({ name, threshold, r: run() }));
  const rows = results.map(({ name, threshold, r }) =>
    `<tr class="${r.verdict}"><th>${esc(name)}</th><td>${esc(threshold)}</td><td>${r.value === null ? "–" : r.value}</td><td>${esc(r.source)}</td><td><span class="chip ${r.verdict}">${chips[r.verdict]}</span></td></tr>`).join("");
  const counts = results.reduce((acc, { r }) => ((acc[r.verdict] += 1), acc), { pass: 0, fail: 0, nodata: 0 });
  setHtml("scorecard",
    `<p class="meta">${counts.pass} pass · ${counts.fail} fail · ${counts.nodata} no data (METRICS §3).</p>` +
    table("SLO scorecard: each check with its measured value, source and verdict",
      ["Check", "Threshold", "Value", "Source", "Verdict"], rows));
}

/* --------------------------------------------------------- orchestration */

function renderStats() {
  const s = state.stats;
  if (!s) return;
  [renderHeader, renderLatency, renderThroughput, renderQuality, renderOutcomes, renderSystem].forEach((fn) => fn(s));
  renderScorecard();
}

async function refreshStats() {
  try {
    state.stats = await getJson(state.mock ? MOCK_URL : STATS_URL);
    renderStats();
  } catch {
    setHtml("header-status", '<span class="chip fail">STATS UNAVAILABLE</span> <span class="meta">retrying…</span>');
  }
}

async function refreshReports() {
  await Promise.all(REPORTS.map(async ([key, url]) => {
    try {
      state[key] = await getJson(url);
    } catch { /* 404 or failed fetch: the placeholder with the command stays */ }
  }));
  renderEval();
  renderBench();
  renderLoad();
  renderScorecard();
}

function setAutoRefresh(on) {
  if (state.timer) { clearInterval(state.timer); state.timer = null; }
  if (on && !state.mock) state.timer = setInterval(refreshStats, 2000);
  const btn = $("autorefresh-btn");
  btn.setAttribute("aria-pressed", String(on));
  btn.textContent = on ? "Auto-refresh: on (2 s)" : "Auto-refresh: paused";
  if (on) refreshStats();
}

function init() {
  state.mock = new URLSearchParams(window.location.search).get("mock") === "1";
  if (state.mock) {
    if ($("mock-note")) $("mock-note").hidden = false;
    const btn = $("autorefresh-btn");
    btn.disabled = true;
    btn.textContent = "Auto-refresh: mock mode";
    refreshStats();
  } else {
    setAutoRefresh(true);
  }
  $("refresh-reports-btn").addEventListener("click", refreshReports);
  $("autorefresh-btn").addEventListener("click", () => setAutoRefresh(state.timer === null));
  refreshReports();
}

init();
