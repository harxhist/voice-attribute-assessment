"""Gemini inference backend through the Dialflo LLM gateway.

See docs/LLD.md §7.5 and docs/PLAN.md §12 A-007. Active only when
INFERENCE_BACKEND=gemini; the Predictor falls back to the local estimators
whenever a call raises GeminiError or misses the deadline.

Privacy: the voiced speech window leaves the box (one HTTPS POST per request,
PRIVACY.md §5). Audio, response text and the API key are never logged; the
only log event this module emits is ``gemini.error`` with an error_type and
a status code.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import math
import re
import wave
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from app.calibration import AGE_LABELS, GENDER_LABELS
from app.config import Settings
from app.types import AttributeProbs

log = logging.getLogger(__name__)

GEMINI_INSTRUCTION = (
    "You estimate caller attributes from a short phone audio clip. "
    'Reply with ONLY compact JSON: {"gender":{"prediction":"male|female|unknown",'
    '"confidence":0-1},"age_bracket":{"prediction":"18-30|31-45|46-60|60+|unknown",'
    '"confidence":0-1},"language":{"prediction":"ISO 639-1 code or unknown",'
    '"confidence":0-1}}'
)

# Enumerations the gateway reply must land in (docs/LLD.md §4).
GENDER_ENUM: tuple[str, ...] = ("female", "male")
AGE_ENUM: tuple[str, ...] = ("18-30", "31-45", "46-60", "60+")
_LANGUAGE_RE = re.compile(r"[a-z]{2,3}")
_UND = "und"
_CHILD = "child"


class GeminiError(Exception):
    """Raised when the gateway call fails; the Predictor then serves local."""


def _clamp_confidence(value: object) -> float | None:
    """Clamp a reply confidence to [0, 1]; None when it carries no signal.

    Non-numeric, non-finite and non-positive values return None so the
    attribute becomes unknown instead of manufacturing certainty for a label
    the model did not pick (abstain instead of guessing, ADR-0005).
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    conf = float(value)
    if not math.isfinite(conf):
        return None
    conf = min(1.0, max(0.0, conf))
    return conf if conf > 0.0 else None


def _speech_to_wav_b64(speech: np.ndarray, sr: int) -> str:
    """Encode mono float32 speech as a 16-bit PCM WAV in memory; base64 it."""
    x = np.asarray(speech, dtype=np.float32).reshape(-1)
    pcm16 = (np.clip(x, -1.0, 1.0) * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sr))
        wf.writeframes(pcm16.tobytes())
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _strip_fences(text: str) -> str:
    """Remove ``` / ```json fences a model may wrap around the JSON."""
    t = text.strip()
    while t.startswith("```"):
        newline = t.find("\n")
        t = t[3:] if newline == -1 else t[newline + 1 :]
        t = t.strip()
    if t.endswith("```"):
        t = t[: t.rfind("```")].strip()
    return t


def _abstain(labels: tuple[str, ...], real: tuple[str, ...]) -> AttributeProbs:
    """Uniform over the real labels with every real label abstaining.

    ``decide()`` then returns ``unknown, 0.0`` for the attribute. ``labels``
    is the full (dispatch) label tuple; ``real`` excludes the phantom child.
    """
    probs = np.zeros(len(labels), dtype=np.float64)
    for label in real:
        probs[labels.index(label)] = 1.0 / len(real)
    return AttributeProbs(labels=labels, probs=probs, abstain_labels=frozenset(real))


def _enum_probs(
    entry: object,
    *,
    labels: tuple[str, ...],
    enum: tuple[str, ...],
) -> AttributeProbs:
    """Map one reply attribute to AttributeProbs over the local label space.

    The predicted label gets the clamped confidence; the rest is spread evenly
    over the other enum labels. Labels live on the local tuple (child kept at
    0.0) so the shared ``decide()`` dispatch works unchanged.
    """
    if not isinstance(entry, dict):
        return _abstain(labels, enum)
    pred = entry.get("prediction")
    conf = _clamp_confidence(entry.get("confidence"))
    if not isinstance(pred, str) or pred not in enum or conf is None:
        return _abstain(labels, enum)

    probs = np.zeros(len(labels), dtype=np.float64)
    probs[labels.index(pred)] = conf
    rest = (1.0 - conf) / (len(enum) - 1)
    for label in enum:
        if label != pred:
            probs[labels.index(label)] = rest
    return AttributeProbs(labels=labels, probs=probs, abstain_labels=frozenset({_CHILD}))


def _gender_probs(entry: object) -> AttributeProbs:
    return _enum_probs(entry, labels=GENDER_LABELS, enum=GENDER_ENUM)


def _age_probs(entry: object) -> AttributeProbs:
    return _enum_probs(entry, labels=AGE_LABELS, enum=AGE_ENUM)


def _language_probs(entry: object) -> AttributeProbs:
    """Predicted code gets the confidence; ``und`` abstains.

    An invalid code (not ^[a-z]{2,3}$, or ``und`` itself) becomes a lone
    all-abstaining ``und`` vector, so decide() returns unknown.
    """
    if isinstance(entry, dict):
        pred = entry.get("prediction")
        conf = _clamp_confidence(entry.get("confidence"))
        if (
            isinstance(pred, str)
            and pred != _UND
            and _LANGUAGE_RE.fullmatch(pred) is not None
            and conf is not None
        ):
            return AttributeProbs(
                labels=(pred, _UND),
                probs=np.array([conf, 1.0 - conf], dtype=np.float64),
                abstain_labels=frozenset({_UND}),
            )
    return AttributeProbs(
        labels=(_UND,),
        probs=np.array([1.0], dtype=np.float64),
        abstain_labels=frozenset({_UND}),
    )


def _log_error(error_type: str, status: int) -> None:
    # PRIVACY §4: never log audio, the response text or the key.
    log.warning("gemini.error", extra={"error_type": error_type, "status": int(status)})


class GeminiEstimator:
    """One gateway call per request returning all three attributes.

    ``estimate`` returns ``dict[str, AttributeProbs]`` keyed by "gender",
    "age_bracket" and "language" — unlike the local estimators' Raw types,
    because a single call carries every attribute.
    """

    name: str = "gemini"

    def __init__(self, *, transport: httpx.BaseTransport | None = None) -> None:
        # transport lets tests intercept the HTTP call (httpx.MockTransport).
        self._transport = transport
        self._client: httpx.Client | None = None
        self._url: str = ""
        self._model: str = ""

    def load(self, model_dir: Path, settings: Settings) -> None:
        if not settings.gemini_api_key:
            raise GeminiError("missing_api_key")
        self._url = f"{settings.gemini_base_url.rstrip('/')}/v1/chat/completions"
        self._model = settings.gemini_model
        self._client = httpx.Client(
            timeout=settings.gemini_timeout_ms / 1000.0,
            headers={"Authorization": f"Bearer {settings.gemini_api_key}"},
            transport=self._transport,
        )

    def warmup(self) -> None:
        """No-op: never spend a gateway call at startup."""

    def estimate(self, speech: np.ndarray, sr: int) -> dict[str, AttributeProbs]:
        if self._client is None:
            raise GeminiError("not_loaded")

        payload: dict[str, Any] = {
            "model": self._model,
            "temperature": 0,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": GEMINI_INSTRUCTION},
                        {
                            "type": "input_audio",
                            "input_audio": {
                                "data": _speech_to_wav_b64(speech, sr),
                                "format": "wav",
                            },
                        },
                    ],
                }
            ],
        }

        try:
            response = self._client.post(self._url, json=payload)
        except httpx.TimeoutException as exc:
            _log_error("timeout", 0)
            raise GeminiError("timeout") from exc
        except httpx.HTTPError as exc:
            _log_error(type(exc).__name__, 0)
            raise GeminiError("transport_error") from exc

        if response.status_code != 200:
            _log_error("http_status", response.status_code)
            raise GeminiError(f"http_{response.status_code}")

        try:
            content = response.json()["choices"][0]["message"]["content"]
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            _log_error("bad_response", response.status_code)
            raise GeminiError("bad_response") from exc
        if not isinstance(content, str):
            _log_error("bad_response", response.status_code)
            raise GeminiError("bad_response")

        try:
            parsed = json.loads(_strip_fences(content))
        except ValueError as exc:
            _log_error("invalid_json", response.status_code)
            raise GeminiError("invalid_json") from exc
        if not isinstance(parsed, dict):
            _log_error("invalid_json", response.status_code)
            raise GeminiError("invalid_json")

        return {
            "gender": _gender_probs(parsed.get("gender")),
            "age_bracket": _age_probs(parsed.get("age_bracket")),
            "language": _language_probs(parsed.get("language")),
        }

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None
