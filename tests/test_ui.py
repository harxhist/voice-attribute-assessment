"""UI tests (Task 4, LLD §11): the static page is served, offline-safe, and
wired to POST /analyze.

Runs without model weights: ``create_app`` gets a fake predictor whose
``ready`` flag is True (the Predictor surface of LLD §9.1), so these tests
exercise only the static mount that ``app.main`` owns.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.types import AnalysisResult

STATIC_DIR = Path(__file__).resolve().parents[1] / "app" / "static"


class ReadyFakePredictor:
    """Predictor stand-in (LLD §9.1): ready at once, never loads weights."""

    def __init__(self) -> None:
        self.ready = True
        self.load_ms: dict[str, int] = {}

    def load(self) -> None:
        self.ready = True

    def analyze(self, raw: bytes) -> AnalysisResult:  # pragma: no cover
        raise AssertionError("UI tests must not POST audio")

    def close(self) -> None:
        pass


@pytest.fixture()
def client() -> Iterator[TestClient]:
    with TestClient(create_app(Settings(), ReadyFakePredictor())) as c:
        yield c


def test_index_page_is_served_with_required_controls(client: TestClient) -> None:
    res = client.get("/")
    assert res.status_code == 200
    html = res.text.lower()
    assert "<html" in html
    assert 'id="record-btn"' in html  # Record button (toggles to Stop)
    assert 'id="analyze-btn"' in html  # Upload Analyze button
    assert 'type="file"' in html
    assert 'accept="audio/*"' in html
    assert 'href="/portal"' in html  # Metrics portal link
    assert 'role="alert"' in html  # Error banner
    assert 'aria-live="polite"' in html  # Result region


def test_app_js_and_styles_css_are_served(client: TestClient) -> None:
    js = client.get("/app.js")
    css = client.get("/styles.css")
    assert js.status_code == 200
    assert css.status_code == 200
    assert "javascript" in js.headers["content-type"]
    assert "css" in css.headers["content-type"]
    assert js.text.strip()
    assert css.text.strip()
    assert "outline" in css.text  # visible focus is styled


def test_no_file_in_static_references_external_urls() -> None:
    files = sorted(p for p in STATIC_DIR.rglob("*") if p.is_file())
    assert files, "app/static is missing its UI files"
    for path in files:
        text = path.read_text(encoding="utf-8").lower()
        assert "http://" not in text, f"{path.name} contains an external URL"
        assert "https://" not in text, f"{path.name} contains an external URL"


def test_app_js_posts_audio_field_to_analyze() -> None:
    js = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    assert '"/analyze"' in js
    assert re.search(r'\.append\(\s*"audio"', js)  # FormData field name
    assert re.search(r'method:\s*"POST"', js)
    # Raw-mic recording constraints (LLD §11).
    assert "channelCount: 1" in js
    assert "echoCancellation: false" in js
    assert "noiseSuppression: false" in js
    assert "autoGainControl: false" in js
    # First supported MediaRecorder container of the three.
    assert "audio/webm;codecs=opus" in js
    assert "audio/ogg;codecs=opus" in js
    assert "audio/mp4" in js
    # The request ID header and the problem+json title/detail are read.
    assert "X-Request-ID" in js
    assert "problem+json" in js.lower()
    assert "problem.title" in js
    assert "problem.detail" in js
