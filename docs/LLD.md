# Low-Level Design: Caller Attribute Inference Service

> **Status:** accepted · **Date:** 2026-12-15 · Related: [HLD](HLD.md) · [PLAN](PLAN.md) · [Contract](contract/API_CONTRACT.md)
>
> Values marked **(P0)** are checked in the spike and may change; the ADRs record the final numbers.

## 1. Module layout

```text
app/
  __init__.py
  main.py              FastAPI app factory, lifespan, routes, middleware wiring
  config.py            Settings (pydantic-settings, env vars)                       §3
  models.py            Public contract: AnalyzeResponse and attribute models        §4
  types.py             Internal dataclasses: Waveform, QualityReport, raw results   §2
  audio.py             decode() and preprocess()                                    §5
  quality.py           VAD, metrics, classify(), speech window                      §6
  estimators/
    __init__.py
    base.py            Estimator protocol                                           §7
    age_gender.py      audeering wav2vec2 6-layer head                              §7.1
    language.py        SpeechBrain VoxLingua107 ECAPA                               §7.2
    pitch.py           F0 fallback for gender (deferred)                            §7.3
    accent.py          (stretch) CommonAccent ECAPA                                 §7.4
  calibration.py       to_probs(), decide(), Calibration file loader                §8
  inference.py         Predictor: orchestration, deadlines, isolation               §9
  streaming.py         WS /ws/analyze session state machine                         §10
  errors.py            Problem details (RFC 9457) and exception handlers             §9.4
  observability.py     JSON logging, request-ID middleware                          §14
  timing.py            StageTimer, shared by inference and the API                   §14
  metrics.py           MetricsRegistry: rolling window + counters, GET /stats       §15
  static/              index.html, app.js, pcm-worklet.js, styles.css               §11
                       portal.html, portal.js (metrics portal)                      §15
scripts/
  download_models.py   fetch weights into MODEL_DIR at build time                   §13
  bench.py             per-stage latency benchmark                                  §13
  eval.py              eval harness (see EVALUATION.md)                             §13
  loadgen.py           concurrency-step load test, writes reports/load-latest.json  §15
reports/               git-ignored JSON reports (bench, eval, load) for the portal   §15
tests/                 see TEST_PLAN.md
```

## 2. Internal types (`app/types.py`)

These are frozen dataclasses with no I/O, so they are cheap to build in tests.

```python
@dataclass(frozen=True, slots=True)
class Waveform:
    samples: np.ndarray        # float32, mono, range [-1, 1], unnormalised (as decoded)
    sr: int                    # always settings.target_sr (16_000)
    source_sr: int             # sample rate of the original stream (8_000 for telephony)
    duration_s: float

@dataclass(frozen=True, slots=True)
class QualityReport:
    label: Literal["good", "degraded", "insufficient"]
    reasons: tuple[str, ...]   # reason codes, see §6.3
    duration_s: float
    voiced_s: float
    snr_db: float | None
    level_dbfs: float
    clip_ratio: float
    bandwidth_hz: float | None
    speech: np.ndarray         # voiced-only window fed to models (<= ANALYSIS_WINDOW_S)

@dataclass(frozen=True, slots=True)
class AgeGenderRaw:
    p_female: float; p_male: float; p_child: float   # 3-way softmax
    age_years: float                                 # 0..100

@dataclass(frozen=True, slots=True)
class LanguageRaw:
    codes: tuple[str, ...]     # ISO codes aligned with log_probs
    log_probs: np.ndarray      # shape (107,)

@dataclass(frozen=True, slots=True)
class PitchRaw:
    f0_median_hz: float | None
    voiced_frames: int

@dataclass(frozen=True, slots=True)
class AttributeProbs:
    labels: tuple[str, ...]    # e.g. ("female", "male", "child")
    probs: np.ndarray          # sums to 1
    abstain_labels: frozenset[str] = frozenset()  # labels that map to "unknown" (e.g. "child")
    max_conf: float = 1.0      # cap for heuristic sources (pitch: 0.75)
```

## 3. Configuration

`app/config.py` uses `pydantic_settings.BaseSettings`, so every field can be overridden by an environment variable of the same name in upper case. This table is the canonical reference; [OPERATIONS.md](OPERATIONS.md) points here.

| Env var | Default | Meaning |
|---|---|---|
| `MODEL_DIR` | `/models` | Read-only directory holding the baked weights |
| `TARGET_SR` | `16000` | Internal sample rate |
| `MAX_UPLOAD_MB` | `10` | Larger request bodies get 413 |
| `MAX_AUDIO_SECONDS` | `60` | Decode stops after this; also guards against decompression bombs |
| `ANALYSIS_WINDOW_S` | `4.0` | Maximum voiced audio fed to the models (was 8.0; cut to 4 s to meet < 500 ms in the container, PLAN §12 A-008) |
| `MIN_DURATION_S` | `0.5` | Shorter clips are `insufficient` |
| `MIN_VOICED_S` | `1.0` | Less voiced audio than this is `insufficient` |
| `GOOD_VOICED_S` | `2.0` | Less voiced audio than this is `degraded` |
| `SILENCE_DBFS` | `-55` | Overall RMS level below this is silence, so `insufficient` |
| `SNR_INSUFFICIENT_DB` | `0` | Lower SNR is `insufficient` |
| `SNR_DEGRADED_DB` | `10` | Lower SNR is `degraded` |
| `CLIP_DEGRADED_RATIO` | `0.01` | A higher clipped-sample ratio is `degraded` |
| `NARROWBAND_HZ` | `4000` | Effective bandwidth at or below this is `degraded`; `0` disables the check (PLAN §11, decision 6) |
| `DEGRADED_CONF_FACTOR` | `0.8` | Confidence multiplier for degraded audio |
| `GENDER_MIN_CONF` | `0.60` | Abstain below this |
| `AGE_MIN_CONF` | `0.35` | Abstain below this (bracket mass is wide, see §8.3) |
| `LANGUAGE_MIN_CONF` | `0.40` | Abstain below this |
| `CHILD_THRESHOLD` | `0.50` | Child probability at or above this makes gender and age `unknown` |
| `AGE_SIGMA_YEARS` | `10.0` | σ of the Gaussian around the regressed age; overridden by `calibration.json` |
| `LANGUAGE_CANDIDATES` | *(empty = all 107)* | Comma-separated ISO codes used as a deployment prior, e.g. `en,hi,ta,te,bn,mr` (*deferred*) |
| `CALIBRATION_PATH` | `/app/calibration.json` | Optional; temperatures and σ fitted by the eval harness |
| `AGE_GENDER_RUNTIME` | `onnx` | `onnx` (ONNX Runtime int8, exported at build) or `torch` (fallback) |
| `TORCH_MKLDNN` | `true` | oneDNN on/off; the container sets `false` (slower on Linux ARM for these models) |
| `QUANTIZE_INT8` | `false` | Dynamic int8 quantisation of wav2vec2 `nn.Linear` layers (P0) |
| `TORCH_THREADS` | `cpu_count // MAX_CONCURRENCY` | `torch.set_num_threads` |
| `MAX_CONCURRENCY` | `2` | Requests that may infer at once |
| `QUEUE_TIMEOUT_MS` | `1000` | Longer limiter waits get 503 `overloaded` |
| `INFERENCE_TIMEOUT_MS` | `1500` | Per-request estimator deadline; late attributes become `unknown` |
| `ENABLE_ACCENT` | `false` | Stretch feature (§7.4) |
| `LOG_LEVEL` | `INFO` | |
| `LOG_PREDICTIONS` | `false` | Include labels and confidences in logs (off by default, see PRIVACY) |
| `WS_HOP_S` | `1.0` | New audio needed between streaming inferences |
| `WS_BUFFER_S` | `15` | Ring-buffer capacity |
| `WS_MAX_SESSION_S` | `120` | Hard session cap |
| `WS_IDLE_TIMEOUT_S` | `10` | Close a session that sends nothing for this long |
| `WS_EMA_ALPHA` | `0.5` | Weight of the newest window in the EMA |
| `INFERENCE_BACKEND` | `local` | `local` (wav2vec2 + VoxLingua107) or `gemini` (Dialflo gateway, falls back to local); PLAN §12 A-007 |
| `GEMINI_API_KEY` | *(empty)* | Assessment key, from the environment only; empty means gemini mode falls back to local |
| `GOOGLE_GEMINI_BASE_URL` | `https://llm-gateway.dialflo.ai` | Gateway base URL (`/v1/chat/completions` is appended) |
| `GEMINI_MODEL` | `gemini-4-hydrogen` | The only model the gateway serves |
| `GEMINI_TIMEOUT_MS` | `15000` | Per-call deadline in gemini mode; on timeout the local models answer |
| `PORTAL_ENABLED` | `true` | Mounts `/portal`, `/stats` and `/reports/*`. When `false` they return 404 `not-found`. Set `false` in production, or gate the paths at the gateway (PLAN §11, decision 7). |
| `STATS_WINDOW` | `1000` | Completed analyses kept in the metrics rolling window |
| `STATS_LABEL_COUNTS` | `false` | Add predicted-label counts to `/stats` (opt-in; see PRIVACY) |
| `REPORTS_DIR` | `/app/reports` | Directory served read-only at `/reports/{name}`; mount a volume to show fresh reports in Docker |

## 4. Public contract models (`app/models.py`)

The JSON shape is exactly the one in the README. The types are tightened so that OpenAPI shows the enums. The authoritative contract is [`contract/openapi.yaml`](contract/openapi.yaml); these models must validate against it (contract test TC-C1).

```python
GenderLabel = Literal["male", "female", "unknown"]
AgeBracketLabel = Literal["18-30", "31-45", "46-60", "60+", "unknown"]
AudioQuality = Literal["good", "degraded", "insufficient"]
Confidence = Annotated[float, Field(ge=0.0, le=1.0)]

class _Attr(BaseModel):
    model_config = ConfigDict(extra="forbid")
    confidence: Confidence = 0.0

    @model_validator(mode="after")
    def _unknown_has_zero_confidence(self):
        if self.prediction == "unknown" and self.confidence != 0.0:
            raise ValueError("unknown must carry confidence 0.0")
        return self

class GenderAttribute(_Attr):     prediction: GenderLabel = "unknown"
class AgeBracketAttribute(_Attr): prediction: AgeBracketLabel = "unknown"
class LanguageAttribute(_Attr):
    prediction: Annotated[str, Field(pattern=r"^(unknown|[a-z]{2,3})$")] = "unknown"

class AnalyzeResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    contact_id: str                     # UUID string; echoed from request or generated
    gender: GenderAttribute = Field(default_factory=GenderAttribute)
    age_bracket: AgeBracketAttribute = Field(default_factory=AgeBracketAttribute)
    language: LanguageAttribute = Field(default_factory=LanguageAttribute)
    processing_ms: Annotated[int, Field(ge=0)] = 0
    audio_quality: AudioQuality = "insufficient"
```

## 5. Audio ingestion (`app/audio.py`)

### 5.1 `decode(raw: bytes, *, target_sr: int, max_seconds: float) -> Waveform`

1. `raw` is empty: raise `DecodeError("empty")`.
2. `av.open(io.BytesIO(raw), mode="r")`. A seekable in-memory buffer lets MP4 files with the `moov` atom at the end decode (Safari recordings). No temp file and no subprocess.
3. Take the first audio stream, or raise `DecodeError("no_audio_stream")`. Record `source_sr = stream.codec_context.sample_rate`.
4. `av.AudioResampler(format="flt", layout="mono", rate=target_sr)`. Decode frames, resample, and append `frame.to_ndarray().ravel()`.
5. Stop once `max_seconds * target_sr` samples are collected; this guards against decompression bombs. Flush the resampler with `resample(None)`.
6. Catch `av.FFmpegError`, `StopIteration` and `ValueError` and raise `DecodeError(code)`. Never let a codec exception reach the handler.
7. No samples: raise `DecodeError("no_samples")`.

Containers covered by tests: WAV (PCM16 and float), MP3, FLAC, OGG/Opus, WebM/Opus, MP4/AAC, and 8 kHz μ-law WAV.

### 5.2 `preprocess(w: Waveform) -> np.ndarray`

1. Remove DC: `x = w.samples - w.samples.mean()`.
2. 2nd-order Butterworth high-pass at 80 Hz (`scipy.signal.butter(..., output="sos")` with `sosfilt`) to remove road, engine and HVAC rumble below the voice band.
3. Peak-normalise to −1 dBFS when the peak is above 1e-4; otherwise leave the signal as is, since it is silence.

Absolute-level metrics (`level_dbfs`, `clip_ratio`) are computed on `w.samples` **before** normalisation. SNR and VAD use the preprocessed signal.

No spectral denoising by default: it introduces artefacts the models were not trained on ([ADR-0005](adr/0005-quality-gate-and-abstention.md)).

## 6. Quality gate (`app/quality.py`)

### 6.1 Metrics

| Metric | Computation |
|---|---|
| `duration_s` | `len(samples) / sr` |
| `level_dbfs` | `20·log10(rms(samples) + 1e-12)` on the unnormalised signal |
| `clip_ratio` | `mean(abs(samples) >= 0.999)` |
| Speech segments | Silero VAD `get_speech_timestamps(x, model, sampling_rate=16000, threshold=0.5, min_speech_duration_ms=250, min_silence_duration_ms=100, speech_pad_ms=50)` |
| `voiced_s` | Sum of segment lengths |
| `snr_db` | 25 ms frames with a 10 ms hop, energy in dB. If there is at least 0.3 s of non-speech: `median(speech frames) − median(non-speech frames)`. Otherwise: `P90 − P10` of all frames. `None` when there is no speech. |
| `bandwidth_hz` | Median over voiced frames of the 99 % spectral roll-off (512-point FFT). **3-hour build:** approximated as `source_sr / 2`, so 8 kHz input gives 4000 Hz and is flagged `narrowband`; the roll-off measure is deferred. |

### 6.2 Classification (first match wins)

| Label | Condition |
|---|---|
| `insufficient` | `DecodeError`, or `duration_s < MIN_DURATION_S`, or `level_dbfs < SILENCE_DBFS`, or `voiced_s < MIN_VOICED_S`, or `snr_db < SNR_INSUFFICIENT_DB` |
| `degraded` | `voiced_s < GOOD_VOICED_S`, or `snr_db < SNR_DEGRADED_DB`, or `clip_ratio > CLIP_DEGRADED_RATIO`, or `bandwidth_hz ≤ NARROWBAND_HZ` |
| `good` | otherwise |

All matching reasons are collected, not just the first, so the logs and the UI can show why.

### 6.3 Reason codes

`decode_error` · `empty` · `too_short` · `silence` · `no_speech` · `short_speech` · `very_low_snr` · `low_snr` · `clipping` · `narrowband`

Reason codes are diagnostics in logs and the UI. They are **not** part of the `/analyze` JSON contract (the README contract has no field for them), but they appear in WS `partial` and `final` messages ([asyncapi.yaml](contract/asyncapi.yaml)).

### 6.4 Speech window

Concatenate the VAD segments (already padded by 50 ms) in time order and truncate to `ANALYSIS_WINDOW_S`. For REST this is the **first** N seconds of speech, which matches the start of a call. Streaming uses the **latest** window (§10).

## 7. Estimators (`app/estimators/`)

```python
class Estimator(Protocol):
    name: str                                   # "age_gender" | "language" | "pitch" | "accent"
    def load(self, model_dir: Path, settings: Settings) -> None: ...
    def warmup(self) -> None: ...               # one forward pass on 1 s of pink noise
    def estimate(self, speech: np.ndarray, sr: int) -> object: ...   # returns a *Raw type
```

Rules: load once in `Predictor.load()`. `estimate()` is thread-safe for concurrent calls (inference only, under `torch.inference_mode()`), holds no request state, and never logs audio.

### 7.1 `AgeGenderEstimator`: `audeering/wav2vec2-large-robust-6-ft-age-gender`

- **Architecture:** the `AgeGenderModel(Wav2Vec2PreTrainedModel)` and `ModelHead` classes are copied from the model card (the HF repo ships no modelling code). Mean-pool the last hidden state, then `age` head (1 output, about 0–1) and `gender` head (3 outputs, softmaxed in `forward`).
- **Input normalisation:** zero mean, unit variance per clip (`(x − μ) / sqrt(σ² + 1e-7)`), matching `Wav2Vec2FeatureExtractor(do_normalize=True)`.
- **Output:** `AgeGenderRaw(p_female, p_male, p_child, age_years = clip(100·age, 0, 100))`. **(P0)** confirm the label order `[female, male, child]` and the ×100 scaling.
- **Speed:** with `QUANTIZE_INT8`, `torch.ao.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)`. **(P0)** confirm the accuracy change on 50 clips is within ±1 pp.

### 7.2 `LanguageEstimator`: `speechbrain/lang-id-voxlingua107-ecapa`

- `EncoderClassifier.from_hparams(source=MODEL_DIR/"voxlingua107", savedir=MODEL_DIR/"voxlingua107", run_opts={"device": "cpu"})`. Using the same `source` and `savedir` keeps loading from writing to the read-only filesystem **(P0: verify under `read_only: true`)**.
- `out_prob, _, _, _ = clf.classify_batch(torch.from_numpy(speech)[None])` returns log-posteriors over 107 classes.
- Labels: `clf.hparams.label_encoder` gives strings such as `"en: English"`; keep `split(":")[0]`, which is ISO 639-1 or 639-3.
- Output: `LanguageRaw(codes, log_probs)`.

### 7.3 `PitchEstimator`: gender fallback only

> **Deferred in the 3-hour build** (PLAN §2, first item to back-fill). Until it exists, an age/gender failure leaves both of those attributes `unknown`.

- `librosa.yin(speech, fmin=60, fmax=400, sr=16000, frame_length=1024)`; keep frames whose RMS is above the clip's 50th percentile; take the median F0.
- `p_male = 1 / (1 + exp((f0 − 165) / 12))`, `max_conf = 0.75`.
- Only used when `AgeGenderEstimator` raises or misses the deadline. Age stays `unknown` in that case.

### 7.5 `GeminiEstimator` (`INFERENCE_BACKEND=gemini`, PLAN §12 A-007)

- One `httpx` POST to `{GOOGLE_GEMINI_BASE_URL}/v1/chat/completions` with `model=GEMINI_MODEL`, `temperature=0`, a fixed instruction asking for compact JSON `{gender, age_bracket, language}` each with `prediction` and `confidence`, and the voiced speech window as an `input_audio` WAV part (16 kHz PCM16, built in memory).
- The JSON is parsed strictly; labels outside the contract enums become `unknown`. Each attribute becomes an `AttributeProbs` (the predicted label gets its confidence, the rest is spread over the other labels) and goes through the same `decide()` policy, so the degraded cap and thresholds still apply.
- Errors, non-200 responses, invalid JSON, a timeout or a missing key raise; the Predictor then runs the local estimators for that request and counts `gemini_fallbacks`.
- No audio or response text is logged.

### 7.4 `AccentEstimator` (stretch, `ENABLE_ACCENT=true`)

- `Jzuluaga/accent-id-commonaccent_ecapa` (16 English accents) runs only when the decided language is `en`.
- It is exposed as an **additive** optional field `language.accent` only after the contract change protocol ([API_CONTRACT §7](contract/API_CONTRACT.md#7-versioning-and-change-policy)). It is off by default, so the default response stays byte-for-byte the README contract.

## 8. Calibration and decision policy (`app/calibration.py`)

There are two pure functions per attribute, which makes them easy to unit-test and lets streaming average probabilities before deciding:

```python
def to_probs(raw, cal: Calibration, settings) -> AttributeProbs     # §8.1–8.4
def decide(p: AttributeProbs, quality: QualityReport, min_conf: float) -> Attribute   # §8.5
```

### 8.1 Temperature scaling

`p_T = softmax(log(p) / T_attr)`. The default is `T = 1`. `calibration.json` (written by `scripts/eval.py --fit-calibration`) overrides it:

```json
{ "version": 1,
  "gender":   { "temperature": 1.0 },
  "language": { "temperature": 1.0 },
  "age":      { "sigma_years": 10.0 },
  "fitted_on": "common_voice <version> <split> n=<N>", "created": "<ISO-8601>" }
```

A missing or invalid file logs a warning and falls back to the defaults. It never stops startup.

> **3-hour build:** the loader ships, but fitting is deferred, so the defaults (T = 1, σ = 10) apply. The eval harness still *reports* ECE.

### 8.2 Gender

`labels = (female, male, child)` with tempered probabilities and `abstain_labels = {child}`. Confidence is the maximum of `p_female` and `p_male` taken from the 3-way distribution, so child mass lowers confidence without extra rules. If `p_child ≥ CHILD_THRESHOLD`, the result is `unknown`.

### 8.3 Age bracket

The regressed age μ becomes bracket probabilities through a Gaussian N(μ, σ²) truncated to adult ages [18, 100]:

| Bracket | Continuous interval (integer ages) |
|---|---|
| `18-30` | [18, 31) |
| `31-45` | [31, 46) |
| `46-60` | [46, 61), so **60 belongs here** (PLAN §11, decision 1) |
| `60+` | [61, 100] |

`P(b) = (Φ((hi−μ)/σ) − Φ((lo−μ)/σ)) / (Φ((100−μ)/σ) − Φ((18−μ)/σ))`, with `Φ` computed from `math.erf`. Each P(b) is then multiplied by `(1 − p_child)`, and `child = p_child` is appended as an abstain label.

*Worked example:* μ = 38, σ = 10, p_child ≈ 0. The normaliser is Z = 1 − Φ(−2.0) = 0.977. Then P(18-30) = 0.22, P(31-45) = 0.56, P(46-60) = 0.21 and P(60+) = 0.01. The result is `31-45` with 0.56; on degraded audio it is 0.56 × 0.8 = 0.45, which is still above 0.35. This is why `AGE_MIN_CONF` is lower than the other thresholds. With σ = 10, the middle brackets (15 years wide) seldom go above about 0.6. The edge brackets reach higher, for example μ = 22 gives P(18-30) = 0.72 and μ = 75 gives P(60+) = 0.92.

### 8.4 Language

Tempered softmax over 107 classes. If `LANGUAGE_CANDIDATES` is set, keep only those codes and renormalise; this is a deployment prior that lifts accuracy in known markets. Code-switched speech (Hinglish) usually gives a low top-1, so the result is `unknown` rather than a coin flip.

### 8.5 `decide()`: shared for all attributes

1. `quality.label == "insufficient"`: return `unknown, 0.0`. In practice the models are not even run.
2. `k = argmax(probs)`. If `labels[k] ∈ abstain_labels`: return `unknown, 0.0`.
3. `conf = min(probs[k], max_conf)`, then multiply by `DEGRADED_CONF_FACTOR` if degraded.
4. `conf < min_conf`: return `unknown, 0.0`.
5. Return `labels[k]` and `round(conf, 2)`.

## 9. Predictor and API layer

### 9.1 `Predictor` (`app/inference.py`)

```python
class Predictor:
    def __init__(self, settings: Settings, calibration: Calibration) -> None
    def load(self) -> None            # runs in a background thread at startup; sets .ready
    @property
    def ready(self) -> bool
    def analyze(self, raw: bytes) -> AnalysisResult          # sync; runs in a worker thread
    def analyze_wave(self, w: Waveform) -> AnalysisResult     # used by streaming and eval
    def analyze_detailed(self, raw: bytes) -> tuple[AnalysisResult, Details]
    def analyze_wave_detailed(self, w: Waveform) -> tuple[AnalysisResult, Details]
    def close(self) -> None

@dataclass(frozen=True, slots=True)
class Details:                      # amendment A-005: for the eval harness and the streaming EMA
    gender: AttributeProbs | None
    age_bracket: AttributeProbs | None
    language: AttributeProbs | None
    age_years: float | None
```

`analyze()` and `analyze_wave()` call the `*_detailed` variants and drop `Details`. The eval harness uses the probability vectors for the Brier score and ECE, and `age_years` for the age MAE. The streaming session averages the vectors (EMA) before calling `decide()`.

`load()` does the following: `torch.set_num_threads(TORCH_THREADS)`, load the Silero VAD (ONNX), load the estimators, quantise, run a warm-up forward pass on each, then `ready = True`. A failure is logged at `CRITICAL` and leaves `ready = False`, so `/readyz` returns 503 and the container healthcheck fails visibly.

`analyze_wave()` flow:

```python
timer = StageTimer()
with timer("preprocess"): x = preprocess(w)
with timer("quality"):    q = assess_quality(w, x, self._vad, s)
if q.label == "insufficient":
    return AnalysisResult.all_unknown(q, timer)
futures = {e.name: self._pool.submit(e.estimate, q.speech, s.target_sr) for e in self._primary}
deadline = monotonic() + s.inference_timeout_ms / 1000
raws = {}
for name, fut in futures.items():
    try:
        with timer(name):
            raws[name] = fut.result(timeout=max(0.0, deadline - monotonic()))
    except FuturesTimeout:
        log.warning("estimator.timeout", extra={"estimator": name})
    except Exception:
        log.exception("estimator.error", extra={"estimator": name})
if "age_gender" not in raws:                       # pitch fallback: deferred in the 3-hour build
    with timer("pitch"):
        raws["pitch"] = self._pitch.estimate(q.speech, s.target_sr)
preds = {attr: decide(to_probs(...), q, min_conf[attr]) for attr in ATTRS}
return AnalysisResult(preds, q, timer)
```

`self._pool` is a `ThreadPoolExecutor(max_workers=2 * MAX_CONCURRENCY)` created once. A timed-out future cannot be killed; it finishes in the background and its result is dropped. The limiter (§9.2) bounds how much of this can pile up.

### 9.2 `POST /analyze` (`app/main.py`)

```python
@app.post("/analyze", response_model=AnalyzeResponse,
          responses={413: PROBLEM, 422: PROBLEM, 503: PROBLEM, 500: PROBLEM})
async def analyze(request: Request, response: Response,
                  audio: UploadFile = File(...),
                  contact_id: UUID | None = Form(default=None)) -> AnalyzeResponse:
    t0 = perf_counter()
    p: Predictor = request.app.state.predictor
    if not p.ready:
        raise ProblemError(503, "model-loading", retry_after=5)
    raw = await read_capped(audio, settings.max_upload_bytes)     # 413 when over the cap
    try:
        with anyio.fail_after(settings.queue_timeout_ms / 1000):
            await request.app.state.limiter.acquire()
    except TimeoutError:
        raise ProblemError(503, "overloaded", retry_after=1)
    try:
        result = await anyio.to_thread.run_sync(p.analyze, raw)
    finally:
        request.app.state.limiter.release()
        await audio.close()
        del raw
    response.headers["Server-Timing"] = result.timer.server_timing()
    return result.to_response(contact_id=str(contact_id or uuid4()),
                              processing_ms=int((perf_counter() - t0) * 1000))
```

- `processing_ms` runs from handler entry (after Starlette has parsed the multipart body) to just before serialisation.
- `read_capped` checks `Content-Length` first (a fast 413), then reads in 64 KiB chunks up to the cap plus one byte.
- **Upload spooling:** at startup, set `starlette.formparsers.MultiPartParser.spool_max_size = MAX_UPLOAD_MB * 2**20`. The `SpooledTemporaryFile` then never rolls over to disk. **(P1: verify the attribute name on the pinned Starlette.)** `tmpfs /tmp` is the second line of defence ([ADR-0008](adr/0008-privacy-request-scoped-memory.md)).

### 9.3 Other routes

| Route | Behaviour |
|---|---|
| `GET /` | `StaticFiles(directory="app/static", html=True)`, mounted last |
| `GET /healthz` | Liveness: `{"ok": true}` as soon as the process serves HTTP |
| `GET /readyz` | `200 {"ready": true, "models": {...}}` once loaded; `503` problem response otherwise |
| `WS /ws/analyze` | §10 |

### 9.4 Errors (`app/errors.py`)

All non-200 responses are `application/problem+json` (RFC 9457): `{type, title, status, detail, instance, request_id}`. `type` is a URN such as `urn:vai:problem:overloaded`.

| Condition | Status | `type` suffix | Notes |
|---|---|---|---|
| Undecodable, empty or no-speech audio | **200** | n/a | `audio_quality: insufficient`, all `unknown` (README requirement) |
| Body over `MAX_UPLOAD_MB` | 413 | `payload-too-large` | |
| Unknown route, report not produced yet, or metrics surface disabled | 404 | `not-found` | Starlette's 404 is mapped to problem+json |
| Missing `audio` part / invalid `contact_id` | 422 | `validation-error` | Overrides FastAPI's default 422 body |
| Models still loading | 503 | `model-loading` | `Retry-After: 5` |
| Limiter wait timed out | 503 | `overloaded` | `Retry-After: 1` |
| Unhandled exception | 500 | `internal` | No stack trace in the body; logged with `request_id` |

## 10. Streaming (`app/streaming.py`)

### 10.1 State machine

```mermaid
stateDiagram-v2
  [*] --> AwaitingStart: accept
  AwaitingStart --> Streaming: valid start, send ready
  AwaitingStart --> Closed: invalid start, error bad_start, close 1008
  Streaming --> Streaming: binary frame, append
  Streaming --> Streaming: hop due and idle, run inference, send partial
  Streaming --> Finalizing: stop message
  Streaming --> Finalizing: client disconnect
  Streaming --> Closed: session over cap, error session_too_long, close 1008
  Streaming --> Closed: idle timeout, error idle_timeout, close 1008
  Finalizing --> Closed: send final, close 1000
  Closed --> [*]: buffers released
```

### 10.2 Session data

```python
@dataclass
class StreamSession:
    session_id: str
    contact_id: str
    source_sr: int                 # from start: one of 8000, 16000, 44100, 48000
    buf: RingBuffer                # int16 at source_sr, capacity WS_BUFFER_S
    total_samples: int = 0
    samples_at_last_infer: int = 0
    pending_byte: bytes = b""      # carries an odd byte between frames
    inflight: bool = False
    seq: int = 0
    ema: dict[str, np.ndarray] = field(default_factory=dict)
    best_quality: str = "insufficient"
```

### 10.3 Algorithm

- **Frame intake:** prepend `pending_byte`, split off any odd trailing byte, `np.frombuffer(..., "<i2")`, append to `buf`. If `total_samples / source_sr > WS_MAX_SESSION_S`, send `session_too_long` and close.
- **Hop trigger:** when `not inflight` and `total_samples − samples_at_last_infer ≥ WS_HOP_S · source_sr`, take the latest `min(len(buf), ANALYSIS_WINDOW_S + 2 s)` samples. Resample to 16 kHz with `scipy.signal.resample_poly`, build a `Waveform`, and `await anyio.to_thread.run_sync(predictor.analyze_wave, ...)` under the **shared** limiter. If the limiter is full, skip this hop instead of queueing.
- **Aggregation:** for each attribute whose window quality is not `insufficient`, `ema = α·p + (1−α)·ema`, where α = `WS_EMA_ALPHA` (halved for degraded windows). Then run `decide()` on the EMA vector, using the window's quality. `best_quality` keeps the best label seen.
- **Partial:** `{"type": "partial", "seq", "audio_ms", "quality_reasons", "result": AnalyzeResponse}`. It is sent every hop, including `insufficient` ones, so the UI can show "listening…".
- **Final:** on `stop` (or disconnect), run one last inference if at least 0.5 s of new audio arrived. `audio_quality = best_quality`. Send `final` and close with 1000. If the client has already gone, skip the send.
- **Cleanup:** `finally:` clear `buf` and the EMA, and drop references. Nothing is retained after the session.

## 11. UI (`app/static/`)

| File | Purpose |
|---|---|
| `index.html` | One page: Record, Upload, and a Live toggle (*deferred*); a result card; an error banner |
| `app.js` | State machine `idle → recording → sending → result or error`; fetch and WS clients |
| `pcm-worklet.js` | `AudioWorkletProcessor` that posts mono Float32 blocks; the main thread converts to Int16 and sends ~100 ms frames |
| `styles.css` | Minimal styling; quality badge uses colour **and** text |

- **Record:** `getUserMedia({audio: {channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false}})`. Browser DSP is off so the service sees raw call-like audio. MediaRecorder `mimeType` is the first supported of `audio/webm;codecs=opus`, `audio/ogg;codecs=opus`, `audio/mp4`. Recording auto-stops at 10 s and shows a timer.
- **Upload:** `<input type="file" accept="audio/*">`; POST `FormData` to `/analyze`.
- **Live:** `new AudioContext()` at the device rate (Firefox cannot mix rates). Send `start` with `sample_rate: ctx.sampleRate`; the server resamples.
- **Result card:** per attribute, show the label or "not confident", plus a `<meter>` and a percentage. Also a quality badge with reasons (from WS) and `processing_ms`. Problem `title` and `detail` go into the error banner.
- **Accessibility:** native buttons with clear names, an `aria-live="polite"` result region, a `role="alert"` error banner, keyboard operation, and visible focus.
- **Privacy:** blobs stay in memory, object URLs are revoked after sending, and nothing goes into `localStorage` or IndexedDB.

## 12. Dependencies

Additions to `requirements.txt`, pinned there and resolved in P0 on **Python 3.11**: torch 2.15.0 and torchaudio 2.11.1 (CPU), transformers 5.27.1, speechbrain 1.1.2, silero-vad 6.3, av 18.1.1, scipy 1.17.1, pydantic-settings 2.16.4, httpx 0.29.0, PyYAML 6.0.5, jsonschema 4.26.0, huggingface_hub 2.7.0.

| Package | Why |
|---|---|
| `torch`, `torchaudio` (CPU wheels: `--index-url https://download.pytorch.org/whl/cpu`) | Model runtime; SpeechBrain needs torchaudio |
| `transformers` | `Wav2Vec2Model` and `Wav2Vec2PreTrainedModel` for the audeering head |
| `speechbrain>=1.0` | VoxLingua107 `EncoderClassifier` (and CommonAccent for the stretch goal) |
| `silero-vad>=5.1` | VAD with the ONNX model bundled in the wheel |
| `av` | In-memory decoding with bundled FFmpeg |
| `scipy` | Butterworth high-pass, `resample_poly` |
| `librosa` | `yin` F0 for the pitch fallback. **Not installed** in the 3-hour build (fallback deferred), which also removes numba |
| `pyarrow` (eval only, `requirements-eval.txt`) | Read the Common Voice 17 parquet shards (PLAN §12 A-002) |
| `pydantic-settings` | `Settings` |
| `httpx` | Required by `fastapi.testclient` (missing from the skeleton) |
| `pyyaml`, `jsonschema` (test only) | Validate responses against `openapi.yaml` (OpenAPI 3.1 schemas are JSON Schema 2020-12) |

The system `ffmpeg` apt package is no longer needed, because PyAV ships its own libraries. Drop it from the Dockerfile to save about 80 MB.

## 13. Scripts

| Script | Interface | Notes |
|---|---|---|
| `scripts/download_models.py` | `python -m scripts.download_models --dest /models` | `huggingface_hub.snapshot_download` for both repos, at pinned revisions (commit SHAs set in P0); prints sizes and SHA-256 sums; run in a Docker build layer |
| `scripts/bench.py` | `python -m scripts.bench --clip samples/sample.wav --runs 50 [--int8/--fp32] [--sequential]` | Prints p50/p95 per stage and end to end; writes nothing. **3-hour build:** a ~20-line timing loop without flags. |
| `scripts/ws_client.py` | `python -m scripts.ws_client samples/sample.wav [--url ws://localhost:8000/ws/analyze]` | Streams a WAV file as 100 ms PCM16 frames and prints each partial and the final result (it stands in for the deferred UI live mode) |
| `scripts/eval.py` | see [EVALUATION.md](EVALUATION.md) | in-process `Predictor.analyze_detailed()` or `--target http://…` |
| `scripts/smoke.py` | `python -m scripts.smoke [--load-only]` | Loads every model. Without `--load-only`, it also POSTs a generated clip through `TestClient` and validates the response against `openapi.yaml`. Used in the Docker build and the offline check (TC-D2). |

## 14. Observability (`app/observability.py`)

- **Logging:** stdlib `logging` with a JSON formatter writing to stdout, one line per event. Uvicorn's access log is replaced by `analyze.done`.
- **Request ID:** middleware accepts an inbound `X-Request-ID` matching `^[A-Za-z0-9._-]{1,64}$`, otherwise generates `uuid4().hex`. It stores the ID in a `contextvars` variable and echoes it in the response header and problem bodies.
- **`StageTimer`** (`app/timing.py`): a context manager, `with timer("decode"):`, that records milliseconds per stage. It produces both the log field `timings_ms` and the `Server-Timing` header (`decode;dur=14, quality;dur=12, age_gender;dur=168, language;dur=61, total;dur=214`).

Example `analyze.done` line (no audio, and no predictions unless `LOG_PREDICTIONS=true`):

```json
{"ts":"2026-12-15T10:00:00.123Z","level":"INFO","event":"analyze.done","request_id":"7f3c…",
 "status":200,"bytes":81234,"container":"webm","source_sr":48000,"duration_s":5.02,"voiced_s":3.9,
 "audio_quality":"good","quality_reasons":[],"snr_db":18.2,
 "timings_ms":{"decode":14,"preprocess":2,"quality":12,"age_gender":168,"language":61,"total":214}}
```

Other events: `startup.models_loaded` (load time per model), `estimator.timeout`, `estimator.error`, `ws.open`, `ws.partial` (debug), `ws.close` (reason, duration), `request.rejected` (413/503).

## 15. Metrics registry and portal

The reviewer asked for every pipeline metric to be measured and quantified, with a small portal in the repo. The catalog, targets and justification matrix are in [METRICS.md](METRICS.md); the decision is [ADR-0011](adr/0011-metrics-portal-in-process.md); the wire shapes (`Stats`, `BenchReport`, `EvalReport`, `LoadReport`) are in [`openapi.yaml`](contract/openapi.yaml).

```mermaid
flowchart LR
  REQ["POST /analyze and WS inferences"] -->|"RequestRecord, numbers only"| REG["MetricsRegistry, in memory"]
  REJ["413 and 503 rejections"] --> REG
  BOOT["Predictor.load timings"] --> REG
  REG -->|"snapshot"| ST["GET /stats"]
  B["scripts/bench.py"] --> RB["reports/bench-latest.json"]
  E["scripts/eval.py"] --> RE["reports/eval-latest.json"]
  L["scripts/loadgen.py"] --> RL["reports/load-latest.json"]
  RB --> RP["GET /reports/name"]
  RE --> RP
  RL --> RP
  ST --> P["GET /portal: portal.html and portal.js"]
  RP --> P
```

### 15.1 `MetricsRegistry` (`app/metrics.py`)

```python
@dataclass(frozen=True, slots=True)
class RequestRecord:                      # numbers and enums only: no audio, labels or IDs
    ts: float
    channel: Literal["rest", "ws"]
    status: int
    audio_ms: int
    processing_ms: int
    queue_wait_ms: int
    stages_ms: Mapping[str, int]          # decode, preprocess, quality, age_gender, language, policy
    quality: Literal["good", "degraded", "insufficient"]
    reasons: tuple[str, ...]
    snr_db: float | None
    voiced_s: float
    attrs: Mapping[str, tuple[bool, float]]   # attr -> (is_unknown, confidence)
    labels: Mapping[str, str] | None = None   # only when STATS_LABEL_COUNTS=true

class MetricsRegistry:
    def __init__(self, window: int = 1000, label_counts: bool = False) -> None
    def record(self, rec: RequestRecord) -> None             # O(1): deque append + counter bumps under a Lock
    def record_status(self, status: int) -> None              # every HTTP response (middleware)
    def record_rejection(self, kind: Literal["overloaded", "model_loading", "payload_too_large"]) -> None
    def record_estimator_issue(self, kind: Literal["error", "timeout"]) -> None
    def record_ws_session(self) -> None
    def record_startup(self, model_load_ms: dict[str, int], time_to_ready_ms: int) -> None
    def inflight(self) -> ContextManager[None]                # increments/decrements the gauge
    def snapshot(self, *, ready: bool) -> dict                # -> Stats (validated in TC-M1)
```

- **Storage:** `collections.deque(maxlen=STATS_WINDOW)` of `RequestRecord`, plus `Counter`s. One `threading.Lock`, because records arrive from worker threads.
- **Snapshot:** copy the deque under the lock, then compute outside it. Percentiles are nearest-rank (`sorted(xs)[ceil(q·n) − 1]`). `rtf = processing_ms / audio_ms` (skipped when `audio_ms` is 0). `coverage` uses only records whose quality is not `insufficient`. The histogram uses 10 equal bins over non-`unknown` confidences. `throughput_rps_1m` counts records with `ts ≥ now − 60` and divides by 60. `rss_mb` comes from `resource.getrusage` (Linux reports KiB).
- **Wiring:** `Predictor.analyze()` fills `stages_ms` from its `StageTimer`. The `/analyze` handler measures `queue_wait_ms` around `limiter.acquire()` and calls `record()` after building the response. Middleware calls `record_status()` for every response. The WS session calls `record()` per inference with `channel="ws"`.
- **Overhead budget:** under 0.1 ms per request; `snapshot()` over 1000 records takes about 2 ms and runs only when polled.

### 15.2 Report producers

| Script | Writes | Content (schema in `openapi.yaml`) |
|---|---|---|
| `scripts/bench.py` | `reports/bench-latest.json` | `BenchReport`: per configuration (`fp32-parallel`, `int8-parallel`, `int8-sequential`), per-stage percentiles and RTF; `chosen` = the configuration the service runs |
| `scripts/eval.py` | `reports/eval-latest.json` | `EvalReport`: per attribute, slices `all`, `quality:good` and `quality:degraded` with coverage, accuracies, ECE, Brier score, confusion matrix and reliability bins; age MAE |
| `scripts/loadgen.py` | `reports/load-latest.json` | `LoadReport`: closed-loop steps at concurrency 1, 2, 4 and 8 (`--requests 50` per step, the same clip); achieved rps, latency percentiles, rejected rate; `max_rps_at_slo` |

All three write atomically (temp file + `os.replace` inside `reports/`; these are aggregates, not audio) and record `created` and `config`.

### 15.3 Routes

| Route | Implementation |
|---|---|
| `GET /stats` | `registry.snapshot(ready=predictor.ready)` returns `Stats`; served before readiness too |
| `GET /reports/{name}` | `name` is checked against the enum (no path traversal), then the file is read from `REPORTS_DIR`. A missing file returns 404 `not-found` with the command to run in `detail`. |
| `GET /portal` | `FileResponse("app/static/portal.html")` |

All three routes are registered only when `PORTAL_ENABLED=true`. Otherwise they fall through to the 404 handler (§9.4). The registry still records metrics either way, so turning the portal on later needs only a restart and loses only history.

### 15.4 Portal (`app/static/portal.html`, `portal.js`)

Vanilla JS, no build step and **no external scripts** (works offline; `Content-Security-Policy: default-src 'self'`). Charts are small inline-SVG helpers (`bars()`, `stackedBar()`, `histogram()`, `reliability()`). Every chart has a data table and an `aria-label` next to it.

| Panel | Data | Shows |
|---|---|---|
| Header | `/stats` | ready state, uptime, window size, auto-refresh toggle (2 s) |
| **SLO scorecard** | all sources | The pass / fail / no-data chips from [METRICS §3](METRICS.md#3-slo-scorecard-top-of-the-portal), with value and source |
| Live latency | `/stats.latency_ms`, `rtf`, `queue_wait_ms` | p50/p95 per stage as a stacked bar (where the time goes); p95 vs the 500 ms line; RTF; queue wait |
| Throughput and health | `/stats.counters`, `inflight`, `throughput_rps_1m` | rps, in-flight, status counts, rejections, estimator errors and timeouts |
| Input quality | `/stats.quality`, `reasons` | good/degraded/insufficient split; top reason codes |
| Outcomes | `/stats.attributes` | coverage per attribute; confidence histograms |
| Accuracy and calibration | `eval-latest.json` | per-attribute table (`all`, `quality:good`, `quality:degraded`); confusion matrices; reliability diagram; age MAE |
| Benchmark | `bench-latest.json` | configuration comparison with the chosen one highlighted, which justifies int8 and parallel execution |
| Load | `load-latest.json` | rps vs p95 per concurrency step; `max_rps_at_slo` |
| Startup and system | `/stats.startup`, `system` | model load times, time to ready, RSS, threads, model versions |

The portal is developed against the `Stats` example in `openapi.yaml` (contract-first), so it can be built before `/stats` exists. That example is copied to `app/static/mock-stats.json`, and TC-M4 validates the copy against the `Stats` schema. A `?mock=1` query flag loads it instead of polling.
