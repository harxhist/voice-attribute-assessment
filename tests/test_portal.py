"""Metrics portal (Ticket T9, LLD §15.4, METRICS.md §2–§4): TC-M4 and the
static part of TC-M6.

The portal is a no-build static page served by ``app.main``, so these tests
check the contract-first mock against the ``Stats`` schema, the offline-only
rule for every file under ``app/static``, the fetch wiring in portal.js, and
that the page and its assets are served with local sources only. No model
weights are needed.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.types import AnalysisResult
from tests.contract import contract_document, validate_component

ROOT = Path(__file__).resolve().parents[1]
STATIC_DIR = ROOT / "app" / "static"
STATS_SCHEMA = "#/components/schemas/Stats"

#: The 10 SLO scorecard checks, verbatim from METRICS.md §3.
SCORECARD_CHECKS = (
    "Latency p95 (5 s clip)",
    "Real-time factor p95",
    "Time to ready",
    "503 rate at nominal load",
    "Estimator errors and timeouts",
    "Gender selective accuracy",
    "Language selective accuracy",
    "Age strict selective accuracy",
    "ECE (each attribute)",
    "Insufficient-audio share",
)


class ReadyFakePredictor:
    """Predictor stand-in (LLD §9.1): ready at once, never loads weights."""

    def __init__(self) -> None:
        self.ready = True
        self.load_ms: dict[str, int] = {}

    def load(self) -> None:
        self.ready = True

    def analyze(self, raw: bytes) -> AnalysisResult:  # pragma: no cover
        raise AssertionError("portal tests never POST audio")

    def close(self) -> None:
        pass


@pytest.fixture()
def client() -> Iterator[TestClient]:
    with TestClient(create_app(Settings(), ReadyFakePredictor())) as c:
        yield c


@pytest.fixture(scope="module")
def portal_js() -> str:
    return (STATIC_DIR / "portal.js").read_text(encoding="utf-8")


def _mock_stats() -> dict:
    return json.loads((STATIC_DIR / "mock-stats.json").read_text(encoding="utf-8"))


# ------------------------------------------------------------------ TC-M4


def test_tc_m4_mock_stats_is_exact_copy_of_the_stats_example() -> None:
    example = (
        contract_document()["paths"]["/stats"]["get"]["responses"]["200"]
        ["content"]["application/json"]["example"]
    )
    assert _mock_stats() == example


def test_tc_m4_mock_stats_validates_against_stats_schema() -> None:
    validate_component(STATS_SCHEMA, _mock_stats())


# -------------------------------------------------------- offline-only rule


def test_no_file_under_app_static_contains_external_urls() -> None:
    files = sorted(p for p in STATIC_DIR.rglob("*") if p.is_file())
    assert files, "app/static is missing its files"
    for path in files:
        text = path.read_text(encoding="utf-8").lower()
        assert "http://" not in text, f"{path.name} contains an external URL"
        assert "https://" not in text, f"{path.name} contains an external URL"


# ------------------------------------------------------------ fetch wiring


def test_portal_js_fetches_stats_reports_and_mock(portal_js: str) -> None:
    for literal in (
        '"/stats"',
        '"/reports/bench-latest.json"',
        '"/reports/eval-latest.json"',
        '"/reports/eval-gemini-latest.json"',
        '"/reports/load-latest.json"',
        '"mock-stats.json"',
    ):
        assert literal in portal_js, f"portal.js does not reference {literal}"


def test_portal_js_renders_all_ten_scorecard_checks(portal_js: str) -> None:
    html = (STATIC_DIR / "portal.html").read_text(encoding="utf-8")
    for name in SCORECARD_CHECKS:
        assert name in portal_js or name in html, f"check {name!r} is missing"


def test_missing_report_placeholders_name_the_commands() -> None:
    html = (STATIC_DIR / "portal.html").read_text(encoding="utf-8")
    for command in (
        "python -m scripts.bench",
        "python -m scripts.eval",
        "python -m scripts.eval --backend gemini",
        "python -m scripts.loadgen",
    ):
        assert command in html, f"{command} is missing from the placeholders"


def test_portal_js_element_ids_exist_in_portal_html(portal_js: str) -> None:
    ids = set(re.findall(r'\$\("([A-Za-z0-9_-]+)"\)', portal_js))
    assert ids, "portal.js looks up no elements"
    html = (STATIC_DIR / "portal.html").read_text(encoding="utf-8")
    for element_id in ids:
        assert f'id="{element_id}"' in html, f"#{element_id} is missing from portal.html"


def test_charts_carry_aria_labels_and_verdicts_carry_text(portal_js: str) -> None:
    assert 'role="img"' in portal_js
    assert "aria-label" in portal_js
    for chip in ("PASS", "FAIL", "NO DATA"):
        assert chip in portal_js, f"verdict text {chip!r} is missing"


# -------------------------------------------------------- TC-M6 (static)


def test_tc_m6_portal_page_is_served_with_local_sources_only(
    client: TestClient,
) -> None:
    res = client.get("/portal")
    assert res.status_code == 200
    assert res.headers["content-type"].startswith("text/html")
    assert "<html" in res.text.lower()
    urls = re.findall(r"""(?:src|href)\s*=\s*["']([^"']+)["']""", res.text)
    assert urls, "the portal page references no assets"
    for url in urls:
        assert not url.lower().startswith(("http://", "https://", "//")), url
    assert "portal.css" in urls
    assert "portal.js" in urls


def test_tc_m6_portal_assets_are_served(client: TestClient) -> None:
    js = client.get("/portal.js")
    css = client.get("/portal.css")
    mock = client.get("/mock-stats.json")
    assert js.status_code == 200
    assert "javascript" in js.headers["content-type"]
    assert css.status_code == 200
    assert "css" in css.headers["content-type"]
    assert mock.status_code == 200
    assert "json" in mock.headers["content-type"]
    assert mock.json() == _mock_stats()
