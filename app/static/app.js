/**
 * Voice attribute assessment UI (docs/LLD.md §11). Vanilla ES module: no
 * build step, no external resources. The live/streaming mode is deferred
 * (docs/PLAN.md §2) and intentionally absent.
 *
 * State machine: idle -> recording -> sending -> result | error -> idle.
 *
 * Privacy: audio blobs live only in this tab's memory — never in
 * localStorage or IndexedDB — and are dropped once the request finishes.
 * No object URL is ever created (FormData accepts a Blob directly), so
 * there is nothing to revoke; any future preview URL must be revoked
 * immediately after use.
 */

"use strict";

const ANALYZE_URL = "/analyze";
const MAX_UPLOAD_BYTES = 10 * 1024 * 1024; // mirrors the server's MAX_UPLOAD_MB default
const MAX_RECORD_MS = 10000;
const TIMER_TICK_MS = 200;

/** First supported MediaRecorder container; filename keeps the right extension. */
const MIME_CANDIDATES = [
  { mimeType: "audio/webm;codecs=opus", filename: "clip.webm" },
  { mimeType: "audio/ogg;codecs=opus", filename: "clip.ogg" },
  { mimeType: "audio/mp4", filename: "clip.m4a" },
];

/** Browser DSP stays off so the service sees raw call-like audio (LLD §11). */
const MIC_CONSTRAINTS = {
  audio: {
    channelCount: 1,
    echoCancellation: false,
    noiseSuppression: false,
    autoGainControl: false,
  },
};

const ATTRIBUTES = ["gender", "age_bracket", "language"];

/** One-line meanings from docs/contract/API_CONTRACT.md §3.3. */
const QUALITY_MEANING = {
  good: "Trust at face value.",
  degraded: "Usable, but confidences are reduced.",
  insufficient: "Too little usable speech; every prediction is unknown.",
};

const els = {
  recordBtn: document.getElementById("record-btn"),
  timer: document.getElementById("timer"),
  fileInput: document.getElementById("file-input"),
  analyzeBtn: document.getElementById("analyze-btn"),
  secureNote: document.getElementById("secure-note"),
  errorBanner: document.getElementById("error-banner"),
  result: document.getElementById("result"),
  resultStatus: document.getElementById("result-status"),
  qualityBadge: document.getElementById("quality-badge"),
  qualityMeaning: document.getElementById("quality-meaning"),
  processingLine: document.getElementById("processing-line"),
  requestIdLine: document.getElementById("request-id-line"),
};

/** @type {"idle" | "recording" | "sending"} */
let state = "idle";
let micAvailable = false;
/** @type {MediaRecorder | null} */
let recorder = null;
let recordFilename = "clip.webm";
/** @type {Blob[]} */
let chunks = [];
let recordStartMs = 0;
let timerId = 0;
let stopTimeoutId = 0;

function setState(next) {
  state = next;
  const recording = next === "recording";
  const busy = next === "sending";
  els.recordBtn.disabled = busy || !micAvailable;
  els.recordBtn.textContent = recording ? "Stop" : "Record";
  els.recordBtn.setAttribute("aria-pressed", recording ? "true" : "false");
  els.analyzeBtn.disabled = busy || recording;
  els.fileInput.disabled = busy || recording;
  els.timer.hidden = !recording;
}

function showError(title, detail) {
  els.errorBanner.textContent = detail ? `${title} — ${detail}` : title;
  els.errorBanner.hidden = false;
  els.result.hidden = true;
}

function hideError() {
  els.errorBanner.hidden = true;
  els.errorBanner.textContent = "";
}

function showStatus(message) {
  els.resultStatus.textContent = message;
  els.resultStatus.hidden = false;
  els.result.hidden = false;
}

function formatClock(seconds) {
  const whole = Math.floor(seconds);
  return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, "0")}`;
}

function updateTimer() {
  const elapsed = (performance.now() - recordStartMs) / 1000;
  els.timer.textContent =
    `${formatClock(elapsed)} / ${formatClock(MAX_RECORD_MS / 1000)}`;
}

function startTimer() {
  recordStartMs = performance.now();
  updateTimer();
  timerId = window.setInterval(updateTimer, TIMER_TICK_MS);
}

function clearRecordingTimers() {
  if (timerId) {
    window.clearInterval(timerId);
    timerId = 0;
  }
  if (stopTimeoutId) {
    window.clearTimeout(stopTimeoutId);
    stopTimeoutId = 0;
  }
}

function pickMimeType() {
  if (typeof MediaRecorder === "undefined" ||
      typeof MediaRecorder.isTypeSupported !== "function") {
    return null;
  }
  return MIME_CANDIDATES.find(
    (candidate) => MediaRecorder.isTypeSupported(candidate.mimeType),
  ) || null;
}

function stopTracks(stream) {
  for (const track of stream.getTracks()) {
    track.stop();
  }
}

async function startRecording() {
  hideError();
  if (typeof MediaRecorder === "undefined") {
    showError("Recording not supported",
      "This browser cannot record audio; upload a file instead.");
    return;
  }
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia(MIC_CONSTRAINTS);
  } catch (err) {
    const reason = err && err.name === "NotAllowedError"
      ? "Microphone permission was denied."
      : "No microphone could be opened.";
    showError("Microphone unavailable", reason);
    return;
  }
  const candidate = pickMimeType();
  recordFilename = candidate ? candidate.filename : "clip.webm";
  chunks = [];
  const activeRecorder = new MediaRecorder(
    stream, candidate ? { mimeType: candidate.mimeType } : {},
  );
  recorder = activeRecorder;
  activeRecorder.ondataavailable = (event) => {
    if (event.data && event.data.size > 0) {
      chunks.push(event.data);
    }
  };
  activeRecorder.onstop = () => {
    clearRecordingTimers();
    stopTracks(stream);
    if (recorder === activeRecorder) {
      recorder = null;
    }
    const blob = new Blob(chunks, {
      type: activeRecorder.mimeType || "audio/webm",
    });
    chunks = [];
    analyze(blob, recordFilename);
  };
  activeRecorder.start(250);
  setState("recording");
  startTimer();
  stopTimeoutId = window.setTimeout(() => {
    if (activeRecorder.state === "recording") {
      activeRecorder.stop(); // auto-stop at the 10 s cap
    }
  }, MAX_RECORD_MS);
}

function stopRecording() {
  if (recorder && recorder.state === "recording") {
    recorder.stop();
  }
}

async function showProblem(response, requestId) {
  let title = `Request failed (status ${response.status})`;
  let detail = "The service rejected the request.";
  try {
    const problem = await response.json();
    if (problem && typeof problem.title === "string" && problem.title) {
      title = problem.title;
    }
    if (problem && typeof problem.detail === "string" && problem.detail) {
      detail = problem.detail;
    }
  } catch (err) {
    // Not a problem+json body; the defaults above stand.
  }
  if (requestId) {
    detail = `${detail} (request ID: ${requestId})`;
  }
  showError(title, detail);
}

function clamp01(value) {
  if (!Number.isFinite(value)) {
    return 0;
  }
  return Math.min(1, Math.max(0, value));
}

function renderResult(body, requestId) {
  for (const key of ATTRIBUTES) {
    const item = body && typeof body[key] === "object" && body[key] ? body[key] : {};
    const unknown = item.prediction === undefined ||
      item.prediction === null || item.prediction === "unknown";
    const valueEl = document.getElementById(`${key}-value`);
    const meterEl = document.getElementById(`${key}-meter`);
    const pctEl = document.getElementById(`${key}-pct`);
    valueEl.textContent = unknown ? "not confident" : String(item.prediction);
    valueEl.classList.toggle("muted", unknown);
    const confidence = unknown ? 0 : clamp01(Number(item.confidence));
    meterEl.value = confidence;
    pctEl.textContent = unknown ? "—" : `${Math.round(confidence * 100)}%`;
  }
  const quality = body && typeof body.audio_quality === "string"
    ? body.audio_quality : "insufficient";
  els.qualityBadge.textContent = quality;
  els.qualityBadge.className = `badge badge-${quality}`;
  els.qualityMeaning.textContent =
    QUALITY_MEANING[quality] || QUALITY_MEANING.insufficient;
  const ms = body ? Number(body.processing_ms) : NaN;
  els.processingLine.textContent = Number.isFinite(ms)
    ? `Processed in ${ms} ms (server-side; upload excluded).`
    : "Processing time unavailable.";
  els.requestIdLine.textContent = requestId
    ? `Request ID: ${requestId}` : "Request ID: not provided.";
  els.resultStatus.hidden = true;
  els.result.hidden = false;
}

async function analyze(blob, filename) {
  hideError();
  if (blob.size === 0) {
    showError("No audio captured", "Nothing was recorded; try again.");
    setState("idle");
    return;
  }
  if (blob.size > MAX_UPLOAD_BYTES) {
    showError("Audio too large",
      `The clip is ${(blob.size / (1024 * 1024)).toFixed(1)} MB; the limit is 10 MB.`);
    setState("idle");
    return;
  }
  setState("sending");
  showStatus("Analyzing…");
  const form = new FormData();
  form.append("audio", blob, filename);
  let response;
  try {
    response = await fetch(ANALYZE_URL, { method: "POST", body: form });
  } catch (err) {
    showError("Service unreachable",
      "The request never left the browser. Check the service is running, then try again.");
    setState("idle");
    return;
  }
  const requestId = response.headers.get("X-Request-ID") || "";
  if (!response.ok) {
    await showProblem(response, requestId);
    setState("idle");
    return;
  }
  let body;
  try {
    body = await response.json();
  } catch (err) {
    showError("Bad response", "The service returned an unreadable body.");
    setState("idle");
    return;
  }
  renderResult(body, requestId);
  setState("idle");
}

function init() {
  const secure = window.isSecureContext === true;
  const hasMedia = typeof MediaRecorder !== "undefined" &&
    !!(navigator.mediaDevices &&
       typeof navigator.mediaDevices.getUserMedia === "function");
  micAvailable = secure && hasMedia;
  if (!secure) {
    els.secureNote.hidden = false; // mic needs HTTPS or localhost
  } else if (!hasMedia) {
    els.secureNote.textContent =
      "This browser does not expose getUserMedia/MediaRecorder, " +
      "so recording is unavailable. Uploading a file below still works.";
    els.secureNote.hidden = false;
  }
  setState("idle");
  els.recordBtn.addEventListener("click", () => {
    if (state === "recording") {
      stopRecording();
    } else if (state === "idle") {
      void startRecording();
    }
  });
  els.analyzeBtn.addEventListener("click", () => {
    const file = els.fileInput.files && els.fileInput.files[0];
    if (!file) {
      showError("No file chosen", "Pick an audio file to analyze.");
      return;
    }
    void analyze(file, file.name);
  });
}

init();
