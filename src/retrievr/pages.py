"""Web pages as documents: the text of a page, captured and versioned (ADR 0018).

Some information is written on a page, not in a file it links (a product page naming the
company that carries the risk, a notice). ``capture`` saves the visible text of one page
as a ``.txt`` document of the manifest, and says whether it changed since the last
capture. Deterministic: no LLM, no recipe.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Literal

from lxml.html import HtmlElement

from retrievr.candidates import page_title, parse_html
from retrievr.download import Manifest, ManifestEntry, safe_component
from retrievr.fetch import Fetcher
from retrievr.urls import normalize_url

CaptureStatus = Literal["new", "changed", "unchanged", "blocked", "unauthorized", "error"]

SHORT_TEXT_CHARS = 300
"""Below this, the page is probably filled by JavaScript (the text says little)."""

_DROPPED = ("script", "style", "noscript", "template", "svg", "iframe", "nav", "button", "select")
_BLOCKS = (
    "p", "div", "section", "article", "main", "aside", "header", "footer", "li", "ul", "ol",
    "table", "tr", "td", "th", "dl", "dt", "dd", "blockquote", "pre", "figure", "figcaption",
    "h1", "h2", "h3", "h4", "h5", "h6", "br", "hr", "form", "label", "details", "summary",
)  # fmt: skip
_SPACES = re.compile(r"\s+")


@dataclass
class CaptureResult:
    url: str
    site: str
    status: CaptureStatus
    title: str = ""
    path: str | None = None
    """Relative to the output directory (POSIX separators)."""
    sha256: str | None = None
    chars: int = 0
    previous_sha256: str | None = None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def page_text(root: HtmlElement) -> str:
    """The visible text of a page, one line per block, headings marked with ``#``.

    Menus, scripts and forms controls are left out; footers stay (legal notices live
    there). The same page always gives the same text."""
    body = root.find("body")
    if body is None:
        body = root
    for el in list(body.iter(*_DROPPED)):
        if el.getparent() is not None:
            el.drop_tree()
    for el in body.iter(*_BLOCKS):
        if el.tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
            el.text = "#" * int(el.tag[1]) + " " + (el.text or "")
        el.tail = "\n" + (el.tail or "")
        if el.tag != "br":
            el.text = "\n" + (el.text or "")
    lines: list[str] = []
    for raw in body.text_content().splitlines():
        line = _SPACES.sub(" ", raw).strip()
        if line and line.strip("#").strip() and (not lines or lines[-1] != line):
            lines.append(line)
    return "\n".join(lines) + "\n" if lines else ""


def capture_page(
    fetcher: Fetcher,
    output_dir: Path,
    url: str,
    *,
    site: str,
    doc_type: str = "web_page",
    now: datetime | None = None,
) -> CaptureResult:
    """Fetch ``url`` and save its text when it is new or changed. Fetch errors (block,
    robots, HTTP) propagate to the caller."""
    page = fetcher.get(url)
    root = parse_html(page.content)
    result = CaptureResult(url=url, site=site, status="new", title=page_title(root))
    text = page_text(root)
    data = text.encode("utf-8")
    sha = hashlib.sha256(data).hexdigest()
    result.sha256, result.chars = sha, len(text)
    if len(text) < SHORT_TEXT_CHARS:
        result.warnings.append(
            f"page text is short ({len(text)} characters): the page may be filled by JavaScript"
        )
    key = normalize_url(url)
    manifest = Manifest.load(output_dir)
    versions = [e for e in manifest.entries if e.normalized_url == key and e.recipe == "capture"]
    latest = max(versions, key=lambda e: e.downloaded_at, default=None)
    result.previous_sha256 = latest.sha256 if latest else None
    when = now or datetime.now(UTC)
    if latest is not None and latest.sha256 == sha:
        result.status, result.path = "unchanged", latest.path
        return result
    if latest is not None:
        result.status = "changed"
    same = next((e for e in versions if e.sha256 == sha), None)
    if same is not None:  # back to an earlier version: that file is the latest again
        same.downloaded_at = when
        result.path = same.path
        manifest.save()
        return result
    rel = _version_path(site, doc_type, key, sha)
    target = output_dir / Path(*PurePosixPath(rel).parts)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    manifest.entries.append(
        ManifestEntry(
            url=url,
            normalized_url=key,
            title=result.title or url,
            issuer=site,
            type=doc_type,
            date=when.date(),
            period=None,
            fiscal_year=None,
            language=(root.get("lang") or "")[:2].lower() or None,
            sha256=sha,
            size=len(data),
            content_type="text/plain; charset=utf-8",
            path=rel,
            recipe="capture",
            recipe_version=0,
            score=1.0,
            justification=f"text of {page.final_url}",
            downloaded_at=when,
        )
    )
    manifest.save()
    result.path = rel
    return result


def _version_path(site: str, doc_type: str, key: str, sha: str) -> str:
    """``<site>/pages/<type>_<page>_<sha8>.txt``: one file per version of the page."""
    tail = [p for p in PurePosixPath(key.split("?", 1)[0].split("://", 1)[-1]).parts[1:] if p]
    page = safe_component("-".join(tail[-2:]))[:60] if tail else "home"
    name = f"{safe_component(doc_type)}_{page}_{sha[:8]}.txt"
    return f"{safe_component(site)}/pages/{name}"
