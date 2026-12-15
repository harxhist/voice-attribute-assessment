"""JSON logging and request-ID correlation.

See docs/LLD.md §14 and docs/PRIVACY.md §3–4. The formatter emits one JSON
object per line to stdout with an explicit field allow-list; audio bytes,
file names, predicted labels and contact IDs are never logged (labels are
attached by the caller only when LOG_PREDICTIONS=true).
"""

from __future__ import annotations

import contextvars
import json
import logging
import numbers
import re
import sys
import uuid
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any

from starlette.requests import Request
from starlette.types import ASGIApp, Message, Receive, Scope, Send

#: Fields a log record may carry beyond ts/level/event/request_id.
#: PRVACY §4 allow-list, plus `load_ms` (LLD §14 startup.models_loaded),
#: `reason` (LLD §14 request.rejected; a code, not data) and `predictions`
#: (attached by /analyze only when LOG_PREDICTIONS=true).
_ALLOWED_FIELDS = frozenset(
    {
        "status",
        "bytes",
        "container",
        "source_sr",
        "duration_s",
        "voiced_s",
        "snr_db",
        "audio_quality",
        "quality_reasons",
        "timings_ms",
        "estimator",
        "error_type",
        "load_ms",
        "reason",
        "predictions",
    }
)

_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_REQUEST_ID_HEADER = b"x-request-id"
#: Scope key carrying the request ID; readable by handlers that run outside
#: the middleware's context (the unhandled-exception handler, which Starlette
#: runs in its outermost ServerErrorMiddleware).
_REQUEST_ID_SCOPE_KEY = "vai.request_id"

_request_id_var: contextvars.ContextVar[str] = contextvars.ContextVar(
    "vai.request_id", default=""
)

log = logging.getLogger(__name__)


def current_request_id(request: Request | None = None) -> str:
    """The active request ID, or the one stored on the request scope."""
    request_id = _request_id_var.get("")
    if request_id:
        return request_id
    if request is not None:
        scoped = request.scope.get(_REQUEST_ID_SCOPE_KEY)
        if isinstance(scoped, str) and scoped:
            return scoped
    return uuid.uuid4().hex


@contextmanager
def bind_request_id(request_id: str) -> Iterator[None]:
    """Temporarily bind a request ID to the logging context."""
    token = _request_id_var.set(request_id)
    try:
        yield
    finally:
        _request_id_var.reset(token)


def _iso_ts(created: float) -> str:
    moment = datetime.fromtimestamp(created, tz=timezone.utc)
    return moment.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _jsonify(value: Any) -> Any:
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        return round(float(value), 3)
    if isinstance(value, Mapping):
        return {str(key): _jsonify(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_jsonify(item) for item in value]
    return str(value)


class JsonLogFormatter(logging.Formatter):
    """One JSON object per log line: ts, level, event, request_id + extras."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": _iso_ts(record.created),
            "level": record.levelname,
            "event": record.getMessage(),
        }
        request_id = _request_id_var.get("")
        if request_id:
            payload["request_id"] = request_id
        for key, value in record.__dict__.items():
            if key in _ALLOWED_FIELDS:
                payload[key] = _jsonify(value)
        if record.exc_info and record.exc_info[0] is not None:
            payload.setdefault("error_type", record.exc_info[0].__name__)
        return json.dumps(payload, ensure_ascii=False, default=str)


def configure_logging(level: str = "INFO") -> None:
    """Install the JSON formatter on the root logger (idempotent)."""
    root = logging.getLogger()
    root.setLevel(level.upper())
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonLogFormatter())
    # Keep every non-JSON handler (pytest's caplog, another library's), drop
    # only the formatter a previous create_app() installed, then append ours.
    kept = [
        existing
        for existing in root.handlers
        if not isinstance(getattr(existing, "formatter", None), JsonLogFormatter)
    ]
    root.handlers = kept + [handler]


class RequestIdMiddleware:
    """Echo or mint an X-Request-ID and expose it to logs and error bodies.

    An inbound value is used only if it matches ^[A-Za-z0-9._-]{1,64}$;
    otherwise a uuid4().hex is generated. The ID is stored in a contextvar
    (visible to handlers and inner exception handlers) and on the request
    scope (visible to the outermost unhandled-exception handler).
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        inbound = ""
        for key, value in scope.get("headers") or []:
            if key.lower() == _REQUEST_ID_HEADER:
                inbound = value.decode("latin-1")
                break
        request_id = (
            inbound if _REQUEST_ID_RE.fullmatch(inbound) else uuid.uuid4().hex
        )
        scope[_REQUEST_ID_SCOPE_KEY] = request_id

        async def send_with_request_id(message: Message) -> None:
            if message["type"] == "http.response.start":
                message.setdefault("headers", []).append(
                    (_REQUEST_ID_HEADER, request_id.encode("latin-1"))
                )
            await send(message)

        token = _request_id_var.set(request_id)
        try:
            await self.app(scope, receive, send_with_request_id)
        finally:
            _request_id_var.reset(token)


def log_analyze_done(
    settings: Any,
    bytes_in: int,
    timings_ms: dict[str, int],
    quality: Any,
    body: Any,
) -> None:
    """Emit `analyze.done` (LLD §14): numbers only, no audio or file names.

    Labels are attached only when the operator opts in with
    `LOG_PREDICTIONS=true` (PRIVACY §4); the allow-list formatter drops
    anything else.
    """
    extra: dict[str, Any] = {
        "status": 200,
        "bytes": bytes_in,
        "timings_ms": timings_ms,
        "audio_quality": body.audio_quality,
    }
    if quality is not None:
        extra["duration_s"] = quality.duration_s
        extra["voiced_s"] = quality.voiced_s
        if quality.snr_db is not None:
            extra["snr_db"] = quality.snr_db
        if quality.reasons:
            extra["quality_reasons"] = list(quality.reasons)
    if settings.log_predictions:
        extra["predictions"] = {
            "gender": body.gender.prediction,
            "age_bracket": body.age_bracket.prediction,
            "language": body.language.prediction,
        }
    log.info("analyze.done", extra=extra)


def registry_from_scope(scope: Scope) -> Any:
    """The app's MetricsRegistry, or None when no registry is wired."""
    state = getattr(scope.get("app"), "state", None)
    return getattr(state, "registry", None)


class MetricsMiddleware:
    """Record every HTTP response status into the metrics registry (LLD §15.1).

    Responses generated by the outermost ServerErrorMiddleware (unhandled
    exceptions) never pass through user middleware, so
    `errors.unhandled_exception_handler` records those itself; everything
    else — 200s, problem responses, 404s from the static mount — is counted
    exactly once here, at `http.response.start`.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        registry = registry_from_scope(scope)
        if registry is None:  # pragma: no cover - create_app always wires one
            await self.app(scope, receive, send)
            return

        async def send_with_status(message: Message) -> None:
            if message["type"] == "http.response.start":
                registry.record_status(int(message["status"]))
            await send(message)

        await self.app(scope, receive, send_with_status)
