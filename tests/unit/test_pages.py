"""Web pages as documents (ADR 0018): the text of a page, captured and versioned."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import respx

from retrievr.candidates import parse_html
from retrievr.config import BrowserSettings, OutputSettings, Settings, StateSettings
from retrievr.pages import page_text

SITE = "https://www.bank.example"
PAGE = SITE + "/insurance/car-insurance"

HTML = """<html lang="fr"><head><title>Car insurance</title><style>p{color:red}</style>
<script>var tracking = "noise";</script></head><body>
<nav><a href="/">Home</a><a href="/loans">Loans</a></nav>
<main><h1>Car <span>insurance</span></h1>
<p>Cover from   <b>15 EUR</b> a month.</p><ul><li>Third party</li><li>Comprehensive</li></ul>
<button>Get a quote</button></main>
<footer><p>The car insurance contract is underwritten by Example Assurances SA
and distributed by the bank.</p></footer></body></html>"""


def test_page_text_keeps_visible_blocks_and_footer_notices() -> None:
    text = page_text(parse_html(HTML.encode()))
    assert text.splitlines() == [
        "# Car insurance",
        "Cover from 15 EUR a month.",
        "Third party",
        "Comprehensive",
        "The car insurance contract is underwritten by Example Assurances SA",
        "and distributed by the bank.",
    ]
    assert text == page_text(parse_html(HTML.encode()))  # deterministic


@pytest.fixture
def retrievr(tmp_path: Path) -> Any:
    from retrievr import Retrievr

    settings = Settings(
        state=StateSettings(state_dir=tmp_path / "state"),
        output=OutputSettings(output_dir=tmp_path / "out"),
        browser=BrowserSettings(enabled=False),
    )
    return Retrievr(settings=settings, sleep=lambda _s: None)


def _serve(router: respx.MockRouter, html: str) -> None:
    router.get(PAGE).respond(200, content=html.encode(), headers={"content-type": "text/html"})


def test_capture_saves_new_then_changed_then_unchanged_versions(
    no_network: respx.MockRouter, retrievr: Any, tmp_path: Path
) -> None:
    no_network.get(SITE + "/robots.txt").respond(404)
    _serve(no_network, HTML)
    first = retrievr.capture(PAGE, issuer="bank", doc_type="product_page")
    assert first.status == "new" and first.title == "Car insurance"
    assert first.path.startswith("bank/pages/product_page_insurance-car-insurance_")
    saved = (tmp_path / "out" / first.path).read_text(encoding="utf-8")
    assert "underwritten by Example Assurances SA" in saved

    assert retrievr.capture(PAGE, issuer="bank").status == "unchanged"

    _serve(no_network, HTML.replace("Example Assurances SA", "Other Insurer plc"))
    second = retrievr.capture(PAGE, issuer="bank", doc_type="product_page")
    assert second.status == "changed"
    assert second.previous_sha256 == first.sha256 and second.path != first.path
    assert (tmp_path / "out" / first.path).exists()  # earlier versions are kept

    _serve(no_network, HTML)  # back to the first text: that version is the latest again
    third = retrievr.capture(PAGE, issuer="bank", doc_type="product_page")
    assert third.status == "changed" and third.path == first.path
    assert retrievr.capture(PAGE, issuer="bank").status == "unchanged"

    manifest = json.loads((tmp_path / "out" / "manifest.json").read_text(encoding="utf-8"))
    entries = manifest if isinstance(manifest, list) else manifest["documents"]
    assert len(entries) == 2
    assert {e["type"] for e in entries} == {"product_page"}
    assert {e["language"] for e in entries} == {"fr"}


def test_capture_reports_robots_refusal_and_short_text(
    no_network: respx.MockRouter, retrievr: Any
) -> None:
    no_network.get(SITE + "/robots.txt").respond(200, text="User-agent: *\nDisallow: /private\n")
    no_network.get(SITE + "/private").respond(200, text="<html></html>")
    refused = retrievr.capture(SITE + "/private")
    assert refused.status == "error" and "robots" in refused.errors[0]

    _serve(no_network, "<html><body><div id='app'></div></body></html>")
    short = retrievr.capture(PAGE)
    assert short.status == "new" and short.site == "bank"
    assert "JavaScript" in short.warnings[0]


def test_capture_command_prints_json(no_network: respx.MockRouter, tmp_path: Path) -> None:
    import io

    from retrievr.cli import main

    no_network.get(SITE + "/robots.txt").respond(404)
    _serve(no_network, HTML)
    out = io.StringIO()
    argv = ["capture", PAGE, "--type", "product_page", "--json"]
    argv += ["--state-dir", str(tmp_path / "s"), "--output-dir", str(tmp_path / "o")]
    assert main(argv, out=out) == 0
    payload = json.loads(out.getvalue())
    assert payload["command"] == "capture" and payload["status"] == "new"
    assert payload["path"].startswith("bank/pages/product_page_")
