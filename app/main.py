"""FastAPI app factory: POST /analyze, /healthz, /readyz, metrics routes, static UI mount.

See docs/LLD.md §9.2–§9.3 (API layer), §15.3 (metrics routes) and §14. The
Predictor contract is in LLD §9.1 (`Predictor(settings)`, `.load()`, `.ready`,
`.analyze(raw)`, `.close()`, `.load_ms`, `.estimator_errors`,
`.estimator_timeouts`); tests inject a fake with the same surface via
`create_app(predictor=...)`.

Privacy (ADR-0008): uploaded audio lives only for the duration of the
request — decoded from memory, never written to disk, dropped (`del raw`)
as soon as inference returns, and never logged. The metrics window carries
numbers and enums only (LLD §15.1).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from time import monotonic, perf_counter
from typing import Any, AsyncIterator, Literal

import anyio
from fastapi import FastAPI, File, Form, Request, Response, UploadFile, WebSocket
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.formparsers import MultiPartParser

from app.config import Settings, get_settings
from app.errors import ProblemError, register_exception_handlers
from app.inference import Predictor
from app.streaming import handle_analyze
from app.metrics import MetricsRegistry, build_record
from app.models import AnalyzeResponse
from app.observability import (
    MetricsMiddleware,
    RequestIdMiddleware,
    configure_logging,
    log_analyze_done,
)
from app.timing import StageTimer
from app.types import AnalysisResult

log = logging.getLogger(__name__)

_CHUNK_BYTES = 64 * 1024
_MB = 2**20
_STATIC_DIR = Path(__file__).resolve().parent / "static"
#: Captured at import: the closest stdlib proxy for process start, used for
#: the `time_to_ready_ms` metric (LLD §15.1).
_PROCESS_START = monotonic()

#: The only report names `/reports/{name}` accepts (openapi.yaml enum).
_REPORT_NAMES = (
    "bench-latest.json",
    "eval-latest.json",
    "eval-gemini-latest.json",
    "load-latest.json",
)
ReportName = Literal[_REPORT_NAMES]
_REPORT_COMMANDS: dict[str, str] = {
    "bench-latest.json": "python -m scripts.bench",
    "eval-latest.json": "python -m scripts.eval",
    "eval-gemini-latest.json": "python -m scripts.eval --backend gemini",
    "load-latest.json": "python -m scripts.loadgen",
}


def _problem_response(description: str) -> dict[str, Any]:
    return {
        "description": description,
        "content": {
            "application/problem+json": {
                "schema": {"$ref": "#/components/schemas/Problem"}
            }
        },
    }


_ANALYZE_PROBLEM_RESPONSES: dict[int, dict[str, Any]] = {
    413: _problem_response("Body exceeds MAX_UPLOAD_MB."),
    422: _problem_response("Missing audio part or invalid contact_id."),
    500: _problem_response("Unexpected failure."),
    503: _problem_response("Models still loading, or admission queue full."),
}


def _declared_length(request: Request) -> int | None:
    raw = request.headers.get("content-length")
    if raw is None:
        return None
    try:
        value = int(raw)
    except ValueError:
        return None
    return value if value >= 0 else None


def _too_large(cap: int) -> ProblemError:
    return ProblemError(
        413,
        "payload-too-large",
        "Payload too large",
        f"Upload exceeds {cap // _MB} MB.",
    )


async def read_capped(request: Request, audio: UploadFile, cap: int) -> bytes:
    """Read the upload in 64 KiB chunks, rejecting anything over `cap` (413).

    The Content-Length header is checked first for a fast rejection, then the
    stream is capped byte by byte (LLD §9.2). The upload is closed on the
    rejection path so nothing lingers.
    """
    try:
        if (declared := _declared_length(request)) is not None and declared > cap:
            raise _too_large(cap)
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = await audio.read(_CHUNK_BYTES)
            if not chunk:
                break
            total += len(chunk)
            if total > cap:
                raise _too_large(cap)
            chunks.append(chunk)
        return b"".join(chunks)
    except ProblemError:
        await audio.close()
        log.info(
            "request.rejected", extra={"status": 413, "reason": "payload-too-large"}
        )
        raise


def _model_loading() -> ProblemError:
    return ProblemError(
        503,
        "model-loading",
        "Models still loading",
        "The models are still loading; retry shortly.",
        retry_after=5,
    )


def _raise_multipart_spool(max_bytes: int) -> None:
    """Keep multipart uploads out of the OS temp dir (PRIVACY §3, TC-PR1).

    Starlette spools file parts to disk above this threshold, so raise it to
    the upload cap. Starlette 0.41.x calls the threshold `max_file_size`;
    newer versions (0.47+) call it `spool_max_size`.
    """
    if hasattr(MultiPartParser, "spool_max_size"):
        MultiPartParser.spool_max_size = max_bytes
    else:
        MultiPartParser.max_file_size = max_bytes


def create_app(
    settings: Settings | None = None, predictor: Predictor | None = None
) -> FastAPI:
    """Build the service. Nothing heavy happens here or at import time."""
    s = settings or get_settings()
    p = predictor or Predictor(s)
    registry = MetricsRegistry(
        window=s.stats_window,
        label_counts=s.stats_label_counts,
        threads=s.torch_threads,
        quantized=s.quantize_int8,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        configure_logging(s.log_level)
        _raise_multipart_spool(s.max_upload_bytes)
        app.state.limiter = anyio.CapacityLimiter(s.max_concurrency)

        async def load_models() -> None:
            # Load in a background thread so /healthz answers at once (§9.1),
            # then record the startup metrics once the models are ready.
            await asyncio.to_thread(p.load)
            if p.ready:
                registry.record_startup(
                    dict(getattr(p, "load_ms", None) or {}),
                    int((monotonic() - _PROCESS_START) * 1000),
                )

        loader = asyncio.create_task(load_models())
        try:
            yield
        finally:
            loader.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await loader
            p.close()

    app = FastAPI(
        title="Caller Attribute Inference API",
        version="1.2.0",
        lifespan=lifespan,
    )
    app.state.predictor = p
    app.state.settings = s
    app.state.registry = registry
    app.add_middleware(RequestIdMiddleware)
    app.add_middleware(MetricsMiddleware)
    register_exception_handlers(app)

    @app.get("/healthz")
    async def healthz() -> dict[str, bool]:
        return {"ok": True}

    @app.get("/readyz")
    async def readyz(request: Request) -> dict[str, Any]:
        predictor_: Predictor = request.app.state.predictor
        if not predictor_.ready:
            raise _model_loading()
        load_ms = dict(getattr(predictor_, "load_ms", None) or {})
        return {
            "ready": True,
            "models": {name: f"loaded in {ms} ms" for name, ms in load_ms.items()},
        }

    @app.post(
        "/analyze",
        response_model=AnalyzeResponse,
        responses=_ANALYZE_PROBLEM_RESPONSES,
    )
    async def analyze(
        request: Request,
        response: Response,
        audio: UploadFile = File(...),
        contact_id: uuid.UUID | None = Form(default=None),
    ) -> AnalyzeResponse:
        t0 = perf_counter()
        settings_: Settings = request.app.state.settings
        predictor_: Predictor = request.app.state.predictor
        registry_: MetricsRegistry = request.app.state.registry
        if not predictor_.ready:
            await audio.close()
            registry_.record_rejection("model_loading")
            log.info("request.rejected", extra={"status": 503, "reason": "model-loading"})
            raise _model_loading()
        try:
            raw = await read_capped(request, audio, settings_.max_upload_bytes)
        except ProblemError:
            registry_.record_rejection("payload_too_large")
            raise
        bytes_in = len(raw)
        try:
            queue_start = perf_counter()
            try:
                with anyio.fail_after(settings_.queue_timeout_ms / 1000.0):
                    await request.app.state.limiter.acquire()
            except TimeoutError:
                registry_.record_rejection("overloaded")
                raise ProblemError(
                    503,
                    "overloaded",
                    "Service overloaded",
                    "Too many concurrent analyses; retry shortly.",
                    retry_after=1,
                )
            queue_wait_ms = int((perf_counter() - queue_start) * 1000)
            t_infer = perf_counter()
            try:
                with registry_.inflight():
                    result: AnalysisResult = await anyio.to_thread.run_sync(
                        predictor_.analyze, raw
                    )
            finally:
                request.app.state.limiter.release()
                del raw  # drop the only reference to the audio bytes (ADR-0008)
        finally:
            await audio.close()

        timings_ms = dict(result.timings_ms)
        timings_ms["total"] = int((perf_counter() - t_infer) * 1000)
        timer = StageTimer()
        for name, ms in timings_ms.items():
            timer.record(name, ms)
        response.headers["Server-Timing"] = timer.server_timing()

        quality = result.quality
        body = AnalyzeResponse(
            contact_id=str(contact_id or uuid.uuid4()),
            gender=result.gender,
            age_bracket=result.age_bracket,
            language=result.language,
            processing_ms=int((perf_counter() - t0) * 1000),
            audio_quality=quality.label if quality is not None else "insufficient",
        )
        log_analyze_done(settings_, bytes_in, timings_ms, quality, body)
        registry_.sync_estimator_counters(
            int(getattr(predictor_, "estimator_errors", 0)),
            int(getattr(predictor_, "estimator_timeouts", 0)),
        )
        registry_.record(
            build_record(
                body=body,
                quality=quality,
                queue_wait_ms=queue_wait_ms,
                stages_ms=dict(result.timings_ms),
                label_counts=settings_.stats_label_counts,
            )
        )
        return body

    @app.websocket("/ws/analyze")
    async def ws_analyze(websocket: WebSocket) -> None:
        """Progressive analysis of streamed PCM16 (LLD §10, asyncapi.yaml)."""
        # The lifespan may not have run (bare TestClient): stash a limiter
        # then, so the session still shares one with later requests
        # instead of bypassing admission control.
        limiter = getattr(app.state, "limiter", None)
        if limiter is None:
            limiter = app.state.limiter = anyio.CapacityLimiter(s.max_concurrency)
        await handle_analyze(
            websocket,
            predictor=p,
            settings=s,
            limiter=limiter,
            registry=registry,
        )

    if s.portal_enabled:
        # Metrics surface (LLD §15.3, ADR-0011). With PORTAL_ENABLED=false
        # the routes do not exist and requests fall through to the 404
        # handler (§9.4).

        @app.get(
            "/stats",
            tags=["metrics"],
            summary="Live pipeline metrics (aggregates only)",
        )
        async def stats(request: Request) -> dict[str, Any]:
            predictor_: Predictor = request.app.state.predictor
            registry_: MetricsRegistry = request.app.state.registry
            return registry_.snapshot(ready=predictor_.ready)

        @app.get(
            "/reports/{name}",
            tags=["metrics"],
            summary="Latest offline report written by a metrics script",
        )
        async def report(name: ReportName, request: Request) -> FileResponse:
            path = Path(request.app.state.settings.reports_dir) / name
            if not path.is_file():
                raise ProblemError(
                    404,
                    "not-found",
                    "Report not found",
                    f"Run `{_REPORT_COMMANDS[name]}` to produce {name}.",
                )
            return FileResponse(path, media_type="application/json")

        @app.get("/portal", tags=["metrics"], summary="Metrics portal")
        async def portal() -> FileResponse:
            page = _STATIC_DIR / "portal.html"
            if not page.is_file():
                raise ProblemError(
                    404,
                    "not-found",
                    "Portal not found",
                    "The portal page has not been built yet.",
                )
            return FileResponse(page, media_type="text/html")

    # Mounted last so the exact routes above always win (LLD §9.3).
    if _STATIC_DIR.is_dir():
        app.mount("/", StaticFiles(directory=str(_STATIC_DIR), html=True), name="ui")

    return app


app = create_app()
