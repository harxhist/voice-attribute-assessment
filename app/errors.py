"""RFC 9457 problem details for every non-2xx response.

See docs/LLD.md §9.4 and docs/contract/openapi.yaml (`components.schemas.Problem`).
The body always carries `type` (a URN), `title`, `status`, `detail`,
`instance` and `request_id`; a stack trace never reaches the client.
"""

from __future__ import annotations

import logging
from http import HTTPStatus
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.observability import (
    bind_request_id,
    current_request_id,
    registry_from_scope,
)

log = logging.getLogger(__name__)

PROBLEM_MEDIA_TYPE = "application/problem+json"
_TYPE_PREFIX = "urn:vai:problem:"


class ProblemError(Exception):
    """Raise anywhere in a handler to produce a problem+json response."""

    def __init__(
        self,
        status: int,
        type_suffix: str,
        title: str,
        detail: str,
        retry_after: int | None = None,
    ) -> None:
        self.status = status
        self.type_suffix = type_suffix
        self.title = title
        self.detail = detail
        self.retry_after = retry_after
        super().__init__(detail)


def _problem_body(
    request: Request,
    *,
    status: int,
    type_suffix: str,
    title: str,
    detail: str,
    errors: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "type": _TYPE_PREFIX + type_suffix,
        "title": title,
        "status": status,
        "detail": detail,
        "instance": request.url.path,
        "request_id": current_request_id(request),
    }
    if errors is not None:
        body["errors"] = errors
    return body


def _response(
    body: dict[str, Any], status: int, headers: dict[str, str] | None = None
) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content=body,
        media_type=PROBLEM_MEDIA_TYPE,
        headers=headers or {},
    )


async def problem_error_handler(request: Request, exc: ProblemError) -> JSONResponse:
    headers: dict[str, str] = {}
    if exc.retry_after is not None:
        headers["Retry-After"] = str(exc.retry_after)
    return _response(
        _problem_body(
            request,
            status=exc.status,
            type_suffix=exc.type_suffix,
            title=exc.title,
            detail=exc.detail,
        ),
        exc.status,
        headers,
    )


def _validation_errors(exc: RequestValidationError) -> list[dict[str, Any]]:
    errors: list[dict[str, Any]] = []
    for error in exc.errors():
        loc = [
            part if isinstance(part, int) else str(part)
            for part in error.get("loc", ())
        ]
        errors.append({"loc": loc, "msg": str(error.get("msg", "invalid"))})
    return errors


def _validation_detail(errors: list[dict[str, Any]]) -> str:
    if not errors:
        return "The request body is invalid."
    first = errors[0]
    field = ".".join(
        str(part) for part in first["loc"] if str(part) not in ("body",)
    )
    msg = first["msg"]
    if msg.lower().rstrip(".") == "field required":
        return f"Field '{field or 'body'}' is required."
    return f"Field '{field or 'body'}': {msg.rstrip('.')}."


async def validation_error_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    errors = _validation_errors(exc)
    return _response(
        _problem_body(
            request,
            status=422,
            type_suffix="validation-error",
            title="Invalid request",
            detail=_validation_detail(errors),
            errors=errors,
        ),
        422,
    )


def _status_title(status: int) -> str:
    try:
        return HTTPStatus(status).phrase
    except ValueError:  # pragma: no cover - non-standard status
        return "Error"


async def http_exception_handler(
    request: Request, exc: StarletteHTTPException
) -> JSONResponse:
    status = int(exc.status_code)
    if status == 413:
        suffix = "payload-too-large"
    elif status == 422:
        suffix = "validation-error"
    elif 400 <= status < 500:
        suffix = "not-found"
    else:
        suffix = "internal"
    detail = exc.detail if isinstance(exc.detail, str) else _status_title(status)
    return _response(
        _problem_body(
            request,
            status=status,
            type_suffix=suffix,
            title=_status_title(status),
            detail=detail,
        ),
        status,
        headers={str(k): str(v) for k, v in (exc.headers or {}).items()},
    )


async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Last resort: log with the request ID, return a body with no internals."""
    request_id = current_request_id(request)
    with bind_request_id(request_id):
        log.error(
            "request.failed",
            extra={"error_type": type(exc).__name__},
            exc_info=True,
        )
    # This response is generated by the outermost ServerErrorMiddleware, so
    # MetricsMiddleware never sees it (LLD §15.1): count it here instead.
    registry = registry_from_scope(request.scope)
    if registry is not None:
        registry.record_status(500)
    body = _problem_body(
        request,
        status=500,
        type_suffix="internal",
        title="Internal server error",
        detail=(
            "An unexpected error occurred; no details are exposed. "
            "Correlate with the request_id in the service logs."
        ),
    )
    # The outermost ServerErrorMiddleware sends this response outside the
    # request-ID middleware, so the header must be set here.
    headers = {"X-Request-ID": request_id}
    return _response(body, 500, headers)


def register_exception_handlers(app: FastAPI) -> None:
    """Attach the problem+json handlers to an application."""
    app.add_exception_handler(ProblemError, problem_error_handler)
    app.add_exception_handler(RequestValidationError, validation_error_handler)
    app.add_exception_handler(StarletteHTTPException, http_exception_handler)
    app.add_exception_handler(Exception, unhandled_exception_handler)
