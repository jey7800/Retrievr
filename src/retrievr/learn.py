"""Cold path: learn a recipe for a new site, and compile a request into a filter.

The LLM never writes code. It fills small JSON objects (pydantic schemas below) that the
engine turns into a :class:`~retrievr.recipe.Recipe`, then replays to check them:

1. **Structure** (bounded loop): the LLM sees a digest of the pages (document link groups,
   navigation links, pruned HTML). It may ask to open up to 5 listed links (twice at
   most), then proposes the listing sources. The engine runs them and compares with the
   groups the LLM selected; a diagnostic goes back for at most two repairs.
2. **Rules**: the LLM writes the type, period and language rules and labels a sample of
   documents. The engine measures how well the rules reproduce the labels and asks for
   one repair if they do not.
3. **Request**: the natural-language request becomes a :class:`Filter`, applied without
   the LLM.

Page content is wrapped as untrusted data in every prompt, and every URL a recipe holds
must stay within its allowed domains.
"""

from __future__ import annotations

import json
import logging
import math
import re
from collections import Counter
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from functools import cache
from typing import Any, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, ValidationError, create_model, field_validator

from retrievr.browser import BrowserBlockedError, BrowserUnavailableError, Discoverer, Exchange
from retrievr.candidates import (
    DOCUMENT_EXTENSIONS,
    LinkGroup,
    NavLink,
    entry_element,
    group_document_links,
    in_site,
    json_path,
    navigation_links,
    opaque_patterns,
    page_controls,
    page_title,
    parse_html,
    pruned_html,
    select,
    site_domain,
)
from retrievr.classify import (
    ClassifyRules,
    Decision,
    DocumentLabel,
    LanguageRule,
    PeriodRule,
    TypeRule,
    apply_decisions,
    classify,
    classify_with_llm,
    document_table,
    label_model,
    needs_decision,
)
from retrievr.endpoints import (
    Endpoint,
    ResponseDocuments,
    digest_endpoints,
    document_extensions,
    document_hosts,
    embedded_exchanges,
    endpoints,
    field_value,
    request_fields,
    templated_body,
    templated_url,
)
from retrievr.fetch import BlockedError, Fetcher, FetchError
from retrievr.health import period_end
from retrievr.llm import (
    UNTRUSTED_NOTICE,
    Message,
    StructuredLLM,
    StructuredOutputError,
    untrusted,
)
from retrievr.recipe import (
    LATEST_SCHEMA_VERSION,
    SCHEMA_VERSION,
    Cadence,
    Defaults,
    DetailPages,
    EmbeddedJson,
    FoundDocument,
    HealthSpec,
    ItemsSpec,
    JsonItems,
    NextLinkPagination,
    OptionsParam,
    PageNumberPagination,
    Provenance,
    Recipe,
    RequestSource,
    ResponseSpec,
    RunResult,
    Source,
    UrlTemplateSource,
    YearRange,
    run_recipe,
)
from retrievr.taxonomy import (
    DOCUMENT_TYPES,
    INVESTOR_RELATIONS,
    DocumentType,
    Taxonomy,
    adapt,
    type_literal,
)
from retrievr.urls import host_of, is_allowed, normalize_url

log = logging.getLogger("retrievr.learn")

M = TypeVar("M", bound=BaseModel)
MAX_GROUPS_PER_PAGE = 30
MAX_SNIPPETS_PER_PAGE = 12
MAX_NAV_PER_PAGE = 60
MAX_OPEN_PER_ROUND = 5
RULES_AGREEMENT = 0.9
MIN_RULES_SAMPLE = 30
DISCOVERY_MAX_DOCUMENTS = 5
EMBEDDED_MIN_DOCUMENTS = 3
"""JSON held by a page is offered when it lists at least this many documents the page
does not link."""
_YEAR_PLACEHOLDER = "{year}"
_YEAR_IN_VALUE = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")


class _Reply(BaseModel):
    model_config = ConfigDict(extra="forbid")


# -- structure step ------------------------------------------------------------------


class SourceDraft(_Reply):
    url: str
    """Exact URL of a listing page; the year may be replaced by {year}."""
    year_from: int | None
    """Earliest year available, when the URL contains {year}."""
    container: str | None
    item: str | None
    title: str | None
    pagination_next_selector: str | None
    table_context: bool


class StructureReply(_Reply):
    reasoning: str
    action: Literal["open_pages", "recipe"]
    open_links: list[str]
    """Navigation link ids (``P1.N4``) to open, for action ``open_pages``."""
    document_groups: list[str]
    """Group ids (``P1.G2``) holding the documents in scope, for action ``recipe``."""
    sources: list[SourceDraft]
    default_language: str | None


class FieldChange(_Reply):
    field: str
    """Form field name, dotted path in the JSON body (``queries.0.params.page``), or
    ``?name`` for a parameter of the URL query string."""
    value: Literal["page", "options", "year"]


class RequestDraft(_Reply):
    exchange: str
    """Id (``X3``) of the captured call whose request is copied."""
    vary: list[FieldChange]
    options_selector: str | None
    """CSS selector of the ``<option>`` elements on the start page, for value options."""
    options_year: Literal["fiscal", "publication"] | None
    year_from: int | None
    page_start: int | None
    has_more_path: str | None
    html_path: str | None
    items_path: str | None
    url_paths: list[str]
    title_path: str | None
    file_name_path: str | None
    date_path: str | None
    context_paths: list[str]
    container: str | None
    item: str | None
    title: str | None


class StructureReplyWithRequests(StructureReply):
    request_sources: list[RequestDraft]


class SourceDraftWithDetail(SourceDraft):
    detail_links: str | None
    """CSS selector of the links (on the listing page) to detail pages that hold the
    documents, one page per event or period; null when the listing holds them."""


class StructureReplyWithDetails(StructureReply):
    sources: list[SourceDraftWithDetail]  # type: ignore[assignment]


STRUCTURE_SYSTEM = f"""You configure retrievr, a deterministic engine that lists the
financial documents of investor-relations web pages. You never write code: you fill a
JSON object that the engine interprets and checks.

Goal: describe where the site lists its documents (reports, results presentations, press
releases, financial data, transcripts, registration documents...) so that the engine can
find ALL of them for every fiscal year, now and in future years, with no help from you.
{UNTRUSTED_NOTICE}

You get a digest of each fetched page: groups of document links (links to files that
share a DOM path; digits are folded, so per-year panels form one group) and navigation
links to other pages of the site.

Choose an action:
1. "open_pages": the listing of past years (or the full listing) is on pages you have not
   seen yet: an archive, per-year pages, an "all reports" view, a bigger page size. List up
   to 5 navigation link ids in open_links. Do not open pages you do not need.
2. "recipe": describe the listing.
   - document_groups: ids of the groups that are the document listing in scope. Leave out
     navigation menus, banners, footers, legal or cookie documents, documents repeated
     on every page, and separate sections for debt investors (credit updates, ratings,
     debt programmes and prospectuses).
   - sources: one per listing page. When the listing exists per year and the page URLs
     differ only by the year, use ONE source whose url contains the placeholder {{year}}
     and set year_from to the earliest year offered. A page that already holds every year
     needs no placeholder (year_from null). Copy the URL of a page you saw exactly (keep its
     query string), only replacing the year by {{year}}. When several pages show the same
     listing (default view, bigger page size, "show all"), use the one that lists the most
     documents.
   - container: CSS selector of the element(s) that enclose the listing (every match is
     used); it must leave out menus, banners and footers. item: optional CSS selector of
     one entry (card, row) inside the container, whose text describes the document.
     title: optional CSS selector of the entry title inside the item.
     pagination_next_selector: CSS selector of the "next page" link when the listing is
     paginated (prefer a[rel=next]), else null. table_context: true when documents sit in
     table cells whose row or column headers tell their type or period.
   - CSS is lxml cssselect (CSS3: tag, #id, .class, [attr], [attr*=value], descendant and
     child combinators, :not(), :nth-child()). No :has(), no :contains(). Prefer stable ids
     and classes; avoid year-specific ids or generated class names.
   - default_language: ISO 639-1 code when every document is in one language, else null.
Keep reasoning under 60 words. Fields that do not apply to the chosen action are empty
lists or null."""

ENDPOINTS_ADDENDUM = """

Some listings of this site are loaded by the page's JavaScript. The engine opened the page
in a browser, picked years in its year selectors and pressed "load more", and lists below
the endpoints those actions called (E ids) with each call (X ids). Prefer them when the
static groups only show part of the listing (e.g. the default year).
To use one, add a request_sources entry (the engine copies the request of the call you
name, exactly as captured; fields equal to today's date are templated by the engine):
- exchange: the X id of a call of that listing; vary: the fields that change (body
  fields by name or JSON path, URL query parameters as "?name", e.g. "?page"):
  "page" (page number: give page_start, the first page number, and has_more_path, a JSON
  path to a boolean telling whether another page exists, if there is one), "options" (the
  value of a year-selector option: give options_selector, the CSS selector of its <option>
  elements on the start page, and options_year: "fiscal" when the option year is the
  fiscal year of the documents, "publication" when it is their publication year, e.g. a
  2025 bucket holding the 2024 annual report or the amendments published in 2025). Decide
  per section from the calls you see: registration documents, their amendments and annual
  reports are usually listed by publication year. "year" (a plain year: give year_from).
  Several sections of one endpoint (a body field telling the section) are several
  request_sources, one per section in scope. Leave out sections that are not financial
  reporting (thematic or marketing presentations, product news) and sections for debt
  investors (credit updates, ratings, debt programmes and prospectuses).
- response: for a JSON list of documents give items_path (the list), url_paths (paths of
  the document URL inside one item; several if items differ), title_path, file_name_path,
  date_path and context_paths (texts such as category or tags). For a JSON response that
  holds an HTML fragment give html_path, and item/title/container CSS selectors for the
  fragment. For an HTML response give item/title/container only.
The sources list (static pages) may stay empty when request_sources cover the listing."""

EMBEDDED_ADDENDUM = """
J ids are not calls: they are JSON the page already holds (a year selector that filters,
in the browser, a list the page carries for every year). When one lists the documents of
the requested years, use it as a request_sources entry with exchange = the J id, vary = []
and the response paths (items_path, url_paths...); the engine reads that JSON from the
page on every run."""

DETAILS_ADDENDUM = """

The start page lists no document. On many sites the listing links to one detail page per
event or period ("H1 2025 results", "View details"), and the documents are on those
pages. Then open one or two detail pages (open_pages) to see their documents, and give
the LISTING page as the source (with {year} when it exists per year) with detail_links:
the CSS selector of the links to the detail pages on the listing page (for example
a[href*='/event/']). container, item and title then describe the documents on a detail
page, and document_groups are the groups of the detail pages you opened. Leave
detail_links null when the listing page itself holds the documents."""

REPAIR_ADDENDUM = """

This site was configured before, but its pages changed and the previous configuration no
longer finds its documents (the health check below says what failed). Describe the
listing as the pages are NOW: selectors, URLs, pagination or endpoints may all have
changed. The documents listed before are still on the site and must all be found again;
the engine checks your proposal against them."""

MAX_HINT_DOCUMENTS = 15


@dataclass(frozen=True)
class RepairHint:
    """What a repair knows: the recipe that broke, why, and the documents it listed."""

    previous: Recipe
    failures: list[str]
    known: list[tuple[str, str]]
    """(normalized URL, title) of the documents to find again."""

    def text(self) -> str:
        sources = [
            s.model_dump(mode="json", by_alias=True, exclude_none=True)
            for s in self.previous.sources
        ]
        lines = [
            "Previous configuration (no longer works): "
            + json.dumps(sources, ensure_ascii=False)[:3000],
            "Health check: " + "; ".join(self.failures[:6]),
            f"{len(self.known)} documents listed before, e.g.:",
        ]
        step = max(1, len(self.known) // MAX_HINT_DOCUMENTS)
        lines += [f'- "{title[:70]}" -> {url}' for url, title in self.known[::step]][
            :MAX_HINT_DOCUMENTS
        ]
        return "\n".join(lines)


@dataclass
class VisitedPage:
    id: str
    url: str
    final_url: str
    title: str
    groups: list[LinkGroup]
    nav: list[NavLink]
    year_selects: list[str] = field(default_factory=list)
    load_more: list[str] = field(default_factory=list)

    def group_ids(self) -> list[str]:
        return [f"{self.id}.G{i + 1}" for i in range(len(self.groups))]

    def nav_ids(self) -> list[str]:
        return [f"{self.id}.N{i + 1}" for i in range(len(self.nav))]


_ERROR_TITLE = re.compile(
    r"\b(error|erreur|fehler|not found|page not found|access denied|forbidden|unavailable)\b",
    re.I,
)


def is_error_page(page: VisitedPage) -> bool:
    """An error page served with HTTP 200: an error title, no document link and at most
    a couple of links. Nothing to learn from it (and no LLM call to spend on it)."""
    return (
        bool(_ERROR_TITLE.search(page.title))
        and not any(g.candidates for g in page.groups)
        and len(page.nav) <= 3
    )


def digest_page(page: VisitedPage, base_url: str) -> str:
    lines = [f"== Page {page.id}: {page.final_url}", f"Title: {page.title}"]
    order = sorted(range(len(page.groups)), key=lambda i: -len(page.groups[i].candidates))
    shown = order[:MAX_GROUPS_PER_PAGE]
    lines.append(f"Document link groups ({len(page.groups)}):")
    for rank, index in enumerate(shown):
        group = page.groups[index]
        exts = ", ".join(f"{e or '?'} {n}" for e, n in group.extensions.most_common())
        lines.append(
            f"- {page.id}.G{index + 1}: {len(group.candidates)} links ({exts}) on "
            f"{', '.join(sorted(group.hosts))}; DOM path: {group.example_path}"
        )
        for cand in group.candidates[:3]:
            heading = f' [heading: "{cand.heading[:60]}"]' if cand.heading else ""
            tail = cand.url.split("?", 1)[0].rsplit("/", 1)[-1][:80]
            lines.append(f'  e.g. "{cand.link_text[:70] or cand.title[:70]}"{heading} -> {tail}')
        if rank < MAX_SNIPPETS_PER_PAGE and group.elements:
            entry = entry_element(group.elements[0], base_url)
            parent = entry.getparent()
            snippet = pruned_html(parent if parent is not None else entry, 900)
            lines.append(f"  HTML around one entry: {snippet}")
    if len(page.groups) > len(shown):
        lines.append(f"  ({len(page.groups) - len(shown)} smaller groups not shown)")
    lines.append(f"Navigation links ({len(page.nav)} shown):")
    for nav_id, nav in zip(page.nav_ids(), page.nav, strict=True):
        lines.append(f'- {nav_id}: "{nav.text}" -> {nav.url}')
    return "\n".join(lines)


@dataclass
class StructureResult:
    recipe: Recipe
    run: RunResult
    reply: StructureReply
    pages: dict[str, VisitedPage]
    expected: set[str]
    missing: list[str]
    extra: list[str]
    attempts: int
    origins: dict[str, str] = field(default_factory=dict)
    """Where each expected document was seen (group or captured call, DOM path)."""

    @property
    def clean(self) -> bool:
        return self.run.status == "ok" and bool(self.run.documents) and not self.missing


class LearnError(Exception):
    pass


@dataclass
class LearnContext:
    issuer: str
    start_url: str
    years: Collection[int] | None
    today: date
    taxonomy: Taxonomy = INVESTOR_RELATIONS

    @property
    def recipe_name(self) -> str:
        return f"{self.issuer}-ir"

    @property
    def domain(self) -> str:
        return site_domain(host_of(self.start_url))


class Learner:
    def __init__(
        self,
        fetcher: Fetcher,
        llm: StructuredLLM,
        context: LearnContext,
        *,
        max_open_rounds: int = 2,
        max_repairs: int = 2,
        max_rule_repairs: int = 1,
        sample_size: int = 80,
        discoverer: Discoverer | None = None,
        hint: RepairHint | None = None,
    ) -> None:
        self.fetcher = fetcher
        self.discoverer = discoverer
        self.hint = hint
        self.endpoints: list[Endpoint] = []
        self.discovered: set[str] = set()
        self.details = False
        """Detail-page mode: the start page lists no document (see DETAILS_ADDENDUM)."""
        self.llm = llm
        self.ctx = context
        self.max_open_rounds = max_open_rounds
        self.max_repairs = max_repairs
        self.max_rule_repairs = max_rule_repairs
        self.sample_size = sample_size
        self.pages: dict[str, VisitedPage] = {}
        self.notes: list[str] = []

    # -- pages -------------------------------------------------------------------------

    def visit(self, url: str) -> VisitedPage | None:
        if not in_site(host_of(url), self.ctx.domain):
            self.notes.append(f"not opened (other site): {url}")
            return None
        if any(normalize_url(p.url) == normalize_url(url) for p in self.pages.values()):
            return None
        try:
            page = self.fetcher.get(url, allowed_domains=[host_of(url)])
        except BlockedError:
            raise
        except FetchError as exc:
            self.notes.append(f"could not open {url}: {exc}")
            return None
        root = parse_html(page.content)
        page_id = f"P{len(self.pages) + 1}"
        controls = page_controls(root)
        visited = VisitedPage(
            id=page_id,
            url=url,
            final_url=page.final_url,
            title=page_title(root),
            groups=group_document_links(root, page.final_url),
            nav=navigation_links(root, page.final_url, self.ctx.domain, limit=MAX_NAV_PER_PAGE),
            year_selects=controls.year_selects,
            load_more=controls.load_more,
        )
        self.pages[page_id] = visited
        self._embedded(root, visited)
        return visited

    def _embedded(self, root: Any, page: VisitedPage) -> None:
        """Offer the JSON the page holds when it lists documents the page does not link
        (the page renders them from it in the browser)."""
        first = 1 + sum(1 for ep in self.endpoints for ex in ep.exchanges if ex.embedded)
        linked = {c.normalized_url for g in page.groups for c in g.candidates}
        for ep in endpoints(embedded_exchanges(root, page.final_url, first)):
            unseen: set[str] = set()
            for found in ep.documents.values():
                unseen |= found.documents - linked
            if len(unseen) < EMBEDDED_MIN_DOCUMENTS or not self._own_listing(ep):
                continue
            ep.id = f"E{len(self.endpoints) + 1}"
            self.endpoints.append(ep)
            self.notes.append(
                f"{page.id} holds JSON listing {len(unseen)} documents it does not link"
            )

    def _nav_url(self, link_id: str) -> str | None:
        page_id, _, rest = link_id.partition(".")
        page = self.pages.get(page_id)
        if page is None or not rest.startswith("N") or not rest[1:].isdigit():
            return None
        index = int(rest[1:]) - 1
        return page.nav[index].url if 0 <= index < len(page.nav) else None

    def _group(self, group_id: str) -> LinkGroup | None:
        page_id, _, rest = group_id.partition(".")
        page = self.pages.get(page_id)
        if page is None or not rest.startswith("G") or not rest[1:].isdigit():
            return None
        index = int(rest[1:]) - 1
        return page.groups[index] if 0 <= index < len(page.groups) else None

    # -- structure ---------------------------------------------------------------------

    def _structure_messages(self, history: Sequence[Message]) -> list[Message]:
        years = ", ".join(str(y) for y in sorted(self.ctx.years)) if self.ctx.years else "all"
        digests = "\n\n".join(digest_page(p, p.final_url) for p in self.pages.values())
        notes = ("\nEngine notes: " + "; ".join(self.notes[-10:])) if self.notes else ""
        user = (
            f"Start page: {self.ctx.start_url}\nToday: {self.ctx.today.isoformat()}\n"
            f"Fiscal years checked now: {years} (the recipe must still cover every year)."
            f"{notes}\n\n{untrusted('pages', digests)}"
        )
        system = structure_system(self.ctx.taxonomy)
        embedded = any(ex.embedded for ep in self.endpoints for ex in ep.exchanges)
        if self.hint is not None:
            system += REPAIR_ADDENDUM
            user = untrusted("previous", self.hint.text()) + "\n\n" + user
        if self.details:
            system += DETAILS_ADDENDUM
        if self.endpoints:
            system += endpoints_addendum(self.ctx.taxonomy)
            system += EMBEDDED_ADDENDUM if embedded else ""
            user += "\n\n" + untrusted(
                "endpoints", digest_endpoints(self.endpoints, self.ctx.today)
            )
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
            *history,
        ]

    def _discover(self, page: VisitedPage, *, archive: bool = False) -> None:
        """Open the page in a browser when its listing looks loaded by JavaScript: few
        documents, few of the requested years (the page shows the current period only),
        a year selector, or (``archive``, a page the LLM opened) a "load more" button."""
        documents = sum(len(g.candidates) for g in page.groups)
        if self.discoverer is None or page.url in self.discovered:
            return
        looks_dynamic = (
            documents < DISCOVERY_MAX_DOCUMENTS
            or bool(page.year_selects)
            or self._few_requested_years(page)
        )
        if archive:
            if not (looks_dynamic or page.load_more) or len(self.discovered) >= 2:
                return
        elif not looks_dynamic:
            return
        self.discovered.add(page.url)
        try:
            found = self.discoverer.discover(page.url, self.ctx.years)
        except BrowserBlockedError as exc:
            raise BlockedError(page.url, str(exc)) from exc
        except BrowserUnavailableError as exc:
            self.notes.append(f"browser discovery skipped: {exc}")
            return
        new = [ep for ep in endpoints(found.exchanges, found.links) if self._own_listing(ep)]
        for ep in new:  # ids stay unique across discoveries
            ep.id = f"E{len(self.endpoints) + 1}"
            self.endpoints.append(ep)
        where = f" of {page.id}" if archive else ""
        self.notes.append(
            f"browser discovery{where}: {len(found.actions)} actions, "
            f"{len(found.exchanges)} calls, {len(new)} endpoints with documents"
        )
        # Say why a listing may be missing: calls the site's robots.txt disallows.
        self.notes.extend(n for n in found.notes if n.startswith("calls of the page refused"))

    def _few_requested_years(self, page: VisitedPage) -> bool:
        """Whether the page's documents hardly name the requested fiscal years: its
        static listing then shows another period (often the current one only) and the
        requested years load some other way."""
        if not self.ctx.years:
            return False
        wanted = {str(y) for y in self.ctx.years}
        texts = [f"{c.url} {c.title} {c.context_text}" for g in page.groups for c in g.candidates]
        named = sum(1 for t in texts if any(y in t for y in wanted))
        return named < DISCOVERY_MAX_DOCUMENTS

    def _has_options(self, selector: str | None) -> bool:
        """Whether ``selector`` matches ``<option>`` elements in the start page as the
        engine fetches it (a selector rendered by JavaScript does not)."""
        if not selector:
            return False
        try:
            page = self.fetcher.get(
                self.ctx.start_url, allowed_domains=[host_of(self.ctx.start_url)]
            )
            return bool(select(parse_html(page.content), selector))
        except (FetchError, ValueError):
            return False

    def _own_listing(self, endpoint: Endpoint) -> bool:
        """A call to the site, or to another host (a content provider's API) whose
        response lists documents of the site."""
        if in_site(host_of(endpoint.url), self.ctx.domain):
            return True
        hosts = document_hosts(endpoint.documents.values())
        return bool(hosts) and all(in_site(h, self.ctx.domain) for h in hosts)

    def learn_structure(self) -> StructureResult:
        start = self.visit(self.ctx.start_url)
        if start is None:
            raise LearnError(f"start page unavailable: {'; '.join(self.notes)}")
        if is_error_page(start):
            raise LearnError(
                f"the start page is an error page ({start.title!r}, no document and almost "
                "no link): the site may be down, or refuse this client"
            )
        self._discover(start)
        # No document on the start page and none listed by a call of the page: the
        # documents may be on detail pages the listing links to.
        self.details = not self.endpoints and not any(g.candidates for g in start.groups)
        schema: type[StructureReply] = StructureReply
        if self.endpoints:
            schema = StructureReplyWithRequests
        elif self.details:
            schema = StructureReplyWithDetails
        history: list[Message] = []
        best: StructureResult | None = None
        opened = repairs = 0
        for attempt in range(1, 2 + self.max_open_rounds + self.max_repairs):
            reply = self.llm.structured(self._structure_messages(history), schema, step="structure")
            history.append({"role": "assistant", "content": reply.model_dump_json()})
            if reply.action == "open_pages":
                if opened >= self.max_open_rounds:
                    history.append(_user("No more pages can be opened: return action recipe."))
                    continue
                opened += 1
                before = set(self.pages)
                new = self._open(reply.open_links)
                for page_id in [p for p in self.pages if p not in before]:
                    self._discover(self.pages[page_id], archive=True)
                if self.endpoints and schema is not StructureReplyWithRequests:
                    schema, self.details = StructureReplyWithRequests, False
                text = f"Opened {new} new page(s); the digest above now includes them."
                history.clear()  # the digest is rebuilt with the new pages
                self.notes.append(text)
                continue
            try:
                recipe = self.build_recipe(reply)
            except (ValueError, ValidationError) as exc:
                diagnostic = f"The engine could not build a recipe from your reply: {exc}"
                log.info("structure attempt %d rejected: %s", attempt, exc)
            else:
                result = self._check_structure(recipe, reply, attempt)
                if best is None or _structure_score(result) > _structure_score(best):
                    best = result
                if result.clean and not result.extra:
                    break
                diagnostic = self._diagnostic(result)
            if repairs >= self.max_repairs:
                break
            repairs += 1
            history.append(_user(diagnostic))
        if best is None:
            raise LearnError("the LLM produced no usable recipe structure")
        return best

    def _open(self, link_ids: Sequence[str]) -> int:
        count = 0
        for link_id in list(link_ids)[:MAX_OPEN_PER_ROUND]:
            url = self._nav_url(link_id)
            if url is None:
                self.notes.append(f"unknown link id {link_id}")
                continue
            if self.visit(url) is not None:
                count += 1
        return count

    def build_recipe(
        self,
        reply: StructureReply,
        *,
        rules: ClassifyRules | None = None,
        health: HealthSpec | None = None,
        version: int = 1,
    ) -> Recipe:
        drafts = reply.request_sources if isinstance(reply, StructureReplyWithRequests) else []
        drafts = self._merge_drafts(drafts)
        if not reply.sources and not drafts:
            raise ValueError("no source given")
        chosen = [g for gid in reply.document_groups if (g := self._group(gid)) is not None]
        doc_hosts = {h for g in chosen for h in g.hosts}
        exts = {e for g in chosen for e in g.extensions if e in DOCUMENT_EXTENSIONS}
        exts |= {"pdf", "xlsx", "xls", "xlsb"}
        opaque = opaque_patterns([c for g in chosen for c in g.candidates]) or None
        site = host_of(self.ctx.start_url)
        sources: list[Source] = []
        source_hosts = set()
        for i, draft in enumerate(reply.sources):
            url = self._year_form(draft.url.strip())
            placeholders = set(re.findall(r"\{([^}]*)\}", url))
            if placeholders - {"year", "yy"}:
                raise ValueError(f"source {url}: only the {{year}} placeholder is allowed")
            host = host_of(url.replace(_YEAR_PLACEHOLDER, "2000").replace("{yy}", "00"))
            if not in_site(host, self.ctx.domain):
                raise ValueError(f"source {url} is not on the site {self.ctx.domain}")
            source_hosts.add(host)
            params = {}
            if placeholders & {"year", "yy"}:
                first = draft.year_from or min(self.ctx.years or [self.ctx.today.year - 5])
                params["year"] = YearRange.model_validate({"from": first, "to": "current"})
            pagination = (
                NextLinkPagination(selector=draft.pagination_next_selector, max_pages=50)
                if draft.pagination_next_selector
                else None
            )
            items = ItemsSpec(
                container=draft.container or None,
                item=draft.item or None,
                title=draft.title or None,
                extensions=sorted(exts),
                table_context=draft.table_context,
                document_urls=opaque,
            )
            detail_links = getattr(draft, "detail_links", None)
            detail = DetailPages(link=detail_links, items=items) if detail_links else None
            sources.append(
                UrlTemplateSource(
                    id=f"listing-{i + 1}",
                    url=url,
                    params=params,
                    pagination=pagination,
                    items=ItemsSpec() if detail else items,
                    detail=detail,
                )
            )
        for i, request in enumerate(drafts):
            source, hosts = self._request_source(request, i, exts)
            sources.append(source)
            source_hosts.add(host_of(source.url))
            doc_hosts |= hosts
        language = (reply.default_language or "").lower() or None
        if language and not re.fullmatch(r"[a-z]{2,3}", language):
            language = None
        embedded = any(isinstance(s, RequestSource) and s.response.embedded for s in sources)
        return Recipe(
            schema_version=LATEST_SCHEMA_VERSION if embedded else SCHEMA_VERSION,
            recipe=self.ctx.recipe_name,
            version=version,
            issuer=self.ctx.issuer,
            site=site,
            allowed_domains=sorted({site} | source_hosts | doc_hosts),
            defaults=Defaults(language=language),
            sources=sources,
            classify=rules or ClassifyRules(),
            health=health or HealthSpec(),
            provenance=Provenance(
                method="learned", created_at=self.ctx.today, notes=reply.reasoning[:300]
            ),
        )

    def _year_form(self, url: str) -> str:
        """``{year}`` as ``{yy}`` when the pages seen hold the year in two digits
        (``/ar25/``) and none matches the four-digit form."""
        if _YEAR_PLACEHOLDER not in url:
            return url
        seen = [p.final_url for p in self.pages.values()] + [p.url for p in self.pages.values()]

        def matches(digits: int) -> bool:
            pattern = re.escape(url).replace(re.escape(_YEAR_PLACEHOLDER), rf"\d{{{digits}}}")
            return any(re.fullmatch(pattern, u) for u in seen)

        if not matches(4) and matches(2):
            self.notes.append("listing URLs hold two-digit years: {yy}")
            return url.replace(_YEAR_PLACEHOLDER, "{yy}")
        return url

    def _merge_drafts(self, drafts: Sequence[RequestDraft]) -> list[RequestDraft]:
        """One source per listing: drafts of the same endpoint, items and varying fields
        that differ only by the URL path of the items are one source with both paths
        (otherwise every document would be listed twice, under two URLs)."""
        merged: dict[tuple[object, ...], RequestDraft] = {}
        for draft in drafts:
            try:
                endpoint = self._exchange(draft.exchange)[0].id
            except ValueError:
                endpoint = draft.exchange
            key = (
                endpoint,
                draft.items_path,
                draft.html_path,
                tuple(sorted((v.field, v.value) for v in draft.vary)),
                draft.options_selector,
            )
            if key in merged:
                first = merged[key]
                paths = [
                    *first.url_paths,
                    *(u for u in draft.url_paths if u not in first.url_paths),
                ]
                merged[key] = first.model_copy(update={"url_paths": paths})
                self.notes.append(f"merged request sources of {draft.exchange} (same listing)")
            else:
                merged[key] = draft
        return list(merged.values())

    def _exchange(self, exchange_id: str) -> tuple[Endpoint, int]:
        for ep in self.endpoints:
            for index, ex in enumerate(ep.exchanges):
                if ex.id == exchange_id:
                    return ep, index
        raise ValueError(f"unknown exchange {exchange_id!r} (use an X id listed above)")

    def _request_source(
        self, draft: RequestDraft, index: int, base_exts: set[str]
    ) -> tuple[RequestSource, set[str]]:
        endpoint, position = self._exchange(draft.exchange)
        exchange = endpoint.exchanges[position]
        found = endpoint.documents[exchange.id]
        if not self._own_listing(endpoint):
            raise ValueError(f"{exchange.id} does not list documents of {self.ctx.domain}")
        if exchange.embedded is not None:
            draft = draft.model_copy(update={"vary": []})  # no request to vary
        vary: dict[str, str] = {}
        params: dict[str, YearRange | OptionsParam] = {}
        pagination = None
        for change in draft.vary:
            name = _field_name(exchange, change.field)
            kind = change.value
            if kind == "options" and not self._has_options(draft.options_selector):
                values = endpoint.varying_fields().get(name) or [field_value(exchange, name) or ""]
                if not any(_YEAR_IN_VALUE.search(v) for v in values):
                    raise ValueError(
                        f"options_selector {draft.options_selector!r} matches no <option> in "
                        "the start page as served (rendered by JavaScript?)"
                    )
                # The selector only exists in the browser, but its values are years.
                kind = "year"
                self.notes.append(f"{name}: options not in the served page, varied by year")
            if kind == "page":
                vary[name] = "{page}"
                start = draft.page_start
                if start is None:
                    current = field_value(exchange, name) or "1"
                    start = int(current) if current.strip().isdigit() else 1
                pagination = PageNumberPagination(
                    start=start, max_pages=60, has_more=_has_more(exchange, draft.has_more_path)
                )
            elif kind == "options":
                assert draft.options_selector is not None  # noqa: S101 - checked above
                vary[name] = "{option}"
                params["option"] = OptionsParam(
                    page=self.ctx.start_url,
                    selector=draft.options_selector,
                    year=draft.options_year or "fiscal",
                )
            else:
                current = field_value(exchange, name) or ""
                # A date or a label holding the year keeps its format: 2026-05-01 ->
                # {year}-05-01.
                vary[name] = (
                    _YEAR_IN_VALUE.sub("{year}", current, count=1)
                    if _YEAR_IN_VALUE.search(current) and not current.strip().isdigit()
                    else "{year}"
                )
                first = draft.year_from or min(self.ctx.years or [self.ctx.today.year - 5])
                params["year"] = YearRange.model_validate({"from": first, "to": "current"})
        form, json_body = templated_body(exchange, vary, self.ctx.today)
        url = templated_url(exchange, vary)
        if draft.items_path:
            if not draft.url_paths:
                raise ValueError(f"source from {exchange.id}: items_path needs url_paths")
            response = ResponseSpec(
                format="json",
                items=JsonItems(
                    path=draft.items_path,
                    url=draft.url_paths,
                    title=draft.title_path or None,
                    file_name=draft.file_name_path or None,
                    date=draft.date_path or None,
                    context=draft.context_paths,
                    url_template=_url_template(found, draft.items_path, draft.url_paths),
                ),
            )
        elif draft.html_path:
            response = ResponseSpec(format="json", html_path=draft.html_path)
        else:
            response = ResponseSpec(format="html")
        if exchange.embedded is not None:
            if response.format != "json":
                raise ValueError(f"{exchange.id} is JSON: give items_path or html_path")
            selector, attribute = exchange.embedded
            response = response.model_copy(
                update={"embedded": EmbeddedJson(selector=selector, attribute=attribute)}
            )
        # A listing endpoint only lists documents: accept every known kind of file.
        exts = sorted(base_exts | document_extensions([found]) | DOCUMENT_EXTENSIONS | {"xhtml"})
        source = RequestSource(
            id=f"request-{index + 1}",
            method="POST" if exchange.method.upper() == "POST" else "GET",
            url=url,
            form=form,
            json_body=json_body,
            headers={"X-Requested-With": exchange.requested_with}
            if exchange.requested_with
            else {},
            params=params,
            pagination=pagination,
            response=response,
            items=ItemsSpec(
                container=draft.container or None,
                item=draft.item or None,
                title=draft.title or None,
                extensions=exts,
            ),
        )
        return source, document_hosts([found])

    def check_years(self, recipe: Recipe) -> set[int] | None:
        """Years to replay while learning: the requested ones plus those of the listing
        pages already seen (so the check covers what the LLM looked at)."""
        if self.ctx.years is None:
            return None
        years = set(self.ctx.years)
        seen = {normalize_url(p.url) for p in self.pages.values()}
        seen |= {normalize_url(p.final_url) for p in self.pages.values()}
        for source in recipe.sources:
            if not isinstance(source, UrlTemplateSource):
                continue
            for params, url in source.expand(self.ctx.today):
                if normalize_url(url) in seen:
                    years.update(params.values())
        return years

    def _check_structure(
        self, recipe: Recipe, reply: StructureReply, attempt: int
    ) -> StructureResult:
        run = run_recipe(recipe, self.fetcher, years=self.check_years(recipe), today=self.ctx.today)
        chosen = {gid for gid in reply.document_groups if self._group(gid) is not None}
        expected: set[str] = set()
        others: set[str] = set()
        origins: dict[str, str] = {}
        for page in self.pages.values():
            for gid, group in zip(page.group_ids(), page.groups, strict=True):
                urls = {c.normalized_url for c in group.candidates}
                (expected if gid in chosen else others).update(urls)
                for url in urls:
                    origins.setdefault(url, f"group {gid}, DOM path {group.example_path}")
        if isinstance(reply, StructureReplyWithRequests):
            for draft in reply.request_sources:
                try:
                    endpoint, position = self._exchange(draft.exchange)
                except ValueError:
                    continue
                found_docs = endpoint.documents[endpoint.exchanges[position].id]
                expected |= found_docs.documents
                for group in found_docs.groups:
                    for cand in group.candidates:
                        origins.setdefault(
                            cand.normalized_url,
                            f"call {draft.exchange}, DOM path {group.example_path}",
                        )
                for url in found_docs.documents:
                    origins.setdefault(url, f"call {draft.exchange}")
        if self.hint is not None:
            for url, _title in self.hint.known:
                expected.add(url)
                origins.setdefault(url, "listed by the previous configuration")
        others -= expected
        found = {d.normalized_url for d in run.documents}
        result = StructureResult(
            recipe=recipe,
            run=run,
            reply=reply,
            pages=dict(self.pages),
            expected=expected,
            missing=sorted(expected - found),
            extra=sorted(found & others),
            attempts=attempt,
            origins=origins,
        )
        log.info(
            "structure attempt %d: %s, %d documents, %d missing, %d extra",
            attempt,
            run.status,
            len(found),
            len(result.missing),
            len(result.extra),
        )
        return result

    def _diagnostic(self, result: StructureResult) -> str:
        run = result.run
        lines = [
            "The engine ran your proposal.",
            f"- status: {run.status}" + (f" ({'; '.join(run.errors[:3])})" if run.errors else ""),
            f"- {len(run.documents)} documents found on {len(run.pages)} listing page(s):",
        ]
        for v in run.pages[:12]:
            where = f"{v.method} {v.url}" + (f" {dict(v.values)}" if v.values else "")
            lines.append(f"  {v.source_id}: {where} -> {v.items} links")
        if result.missing:
            lines.append(
                f"- {len(result.missing)} documents of the groups you selected were NOT "
                "found, e.g.:"
            )
            lines += [
                f"  {u} (seen in {result.origins.get(u, 'a selected group')})"
                for u in result.missing[:8]
            ]
        if result.extra:
            lines.append(
                f"- {len(result.extra)} documents of groups you did NOT select were found "
                "(menus, banners?), e.g.:"
            )
            lines += [f"  {u}" for u in result.extra[:5]]
        if not run.documents:
            lines.append("- No document at all: check the source URLs and the container.")
        lines.append("Fix the proposal and return action recipe.")
        return "\n".join(lines)

    # -- rules -------------------------------------------------------------------------

    def sample(self, docs: Sequence[FoundDocument], size: int | None = None) -> list[FoundDocument]:
        size = size or self.sample_size
        if len(docs) <= size:
            return list(docs)
        years = {str(y) for y in self.ctx.years or ()}

        def relevant(d: FoundDocument) -> bool:
            blob = d.url + " " + " ".join(v or "" for v in d.fields.values())
            return any(y in blob for y in years) or d.params.get("year") in (self.ctx.years or ())

        first = [d for d in docs if years and relevant(d)][:size]
        rest = [d for d in docs if d not in first]
        return first + rest[: size - len(first)]

    def _rules_prompt(
        self, structure: StructureResult, docs: Sequence[FoundDocument]
    ) -> tuple[list[Message], dict[str, FoundDocument]]:
        table, ids = document_table(docs)
        sources = "\n".join(f"- {s.url}" for s in structure.recipe.sources)
        user = (
            f"Issuer: {self.ctx.issuer}\nListing sources:\n{sources}\n"
            f"Default language of the site: {structure.recipe.defaults.language or 'none'}\n"
            f"{len(docs)} documents (of {len(structure.run.documents)} listed):\n"
            + untrusted("documents", table)
        )
        messages: list[Message] = [
            {"role": "system", "content": RULES_SYSTEM + self.ctx.taxonomy.text()},
            {"role": "user", "content": user},
        ]
        return messages, dict(zip(ids, docs, strict=True))

    def learn_rules(self, structure: StructureResult) -> RulesResult:
        docs = self.sample(structure.run.documents)
        messages, by_id = self._rules_prompt(structure, docs)
        best: RulesResult | None = None
        attempt = 0
        shrunk = False
        while attempt < 1 + self.max_rule_repairs:
            attempt += 1
            try:
                model = rules_reply_model(self.ctx.taxonomy.ids)
                reply = self.llm.structured(messages, model, step="rules")
            except StructuredOutputError as exc:
                if best is not None:
                    log.info("rules repair failed (%s): keeping the best rules", exc)
                    break
                if shrunk or len(docs) <= MIN_RULES_SAMPLE:
                    raise
                # Usually a truncated reply: ask again about fewer documents.
                shrunk = True
                attempt -= 1
                docs = self.sample(docs, max(MIN_RULES_SAMPLE, len(docs) // 2))
                messages, by_id = self._rules_prompt(structure, docs)
                continue
            rules, errors = rules_from_reply(reply)
            evaluation = evaluate_rules(
                rules, reply.labels, by_id, structure.recipe.defaults.language, self.ctx.today
            )
            result = RulesResult(rules, reply, evaluation, errors, attempt)
            if best is None or result.score > best.score:
                best = result
            log.info(
                "rules attempt %d: type %.0f%%, period %.0f%%, %d invalid rules",
                attempt,
                100 * evaluation.type_agreement,
                100 * evaluation.period_agreement,
                len(errors),
            )
            if result.good:
                break
            messages = [
                *messages,
                {"role": "assistant", "content": reply.model_dump_json()},
                _user(rules_diagnostic(result)),
            ]
        if best is None:  # pragma: no cover - the loop runs at least once
            raise LearnError("no rules")
        best.decisions = {
            by_id[label.id].normalized_url: label.decision("llm:learn")
            for label in best.reply.labels
            if label.id in by_id
        }
        return best


def _url_template(
    found: ResponseDocuments, items_path: str, url_paths: Sequence[str]
) -> str | None:
    """The template that turns the file names at ``url_paths`` into URLs, when the
    analysis of the response found one (from the links of the rendered page)."""
    for lst in found.lists:
        if lst.path.strip(".") != items_path.strip("."):
            continue
        for path in url_paths:
            if template := lst.url_templates.get(path):
                return template
    return None


def _field_name(exchange: Exchange, name: str) -> str:
    """The field as the engine names it: a URL parameter named without its ``?``, a body
    field named with one, or the last part of a JSON path (``page`` for
    ``queries.0.params.page``) when exactly one field ends so, are matched leniently."""
    fields = request_fields(exchange)
    if name in fields:
        return name
    if not name.startswith("?") and f"?{name}" in fields:
        return f"?{name}"
    if name.startswith("?") and name[1:] in fields:
        return name[1:]
    short = name.lstrip("?")
    ending = [f for f in fields if f.lstrip("?").rsplit(".", 1)[-1] == short]
    return ending[0] if len(ending) == 1 else name


def _has_more(exchange: Exchange, path: str | None) -> str | None:
    """``path`` if the captured response holds a value there: pagination would otherwise
    stop after the first page."""
    if not path:
        return None
    try:
        data = json.loads(exchange.body)
    except ValueError:
        return None
    return path if json_path(data, path) is not None else None


def _user(text: str) -> Message:
    return {"role": "user", "content": text}


def _structure_score(result: StructureResult) -> tuple[int, int, int, int]:
    return (
        int(result.run.status == "ok"),
        -len(result.missing),
        -len(result.extra),
        len(result.run.documents),
    )


# -- rules step ----------------------------------------------------------------------

RuleTarget = Literal[
    "url",
    "link_text",
    "title",
    "heading",
    "row_header",
    "column_header",
    "link_title",
    "context",
    "any",
]


class TypeRuleDraft(_Reply):
    pattern: str
    target: RuleTarget
    type: DocumentType


class PeriodRuleDraft(_Reply):
    pattern: str
    target: RuleTarget


class LanguageRuleDraft(_Reply):
    pattern: str
    target: RuleTarget
    language: str | None


class RulesReply(_Reply):
    reasoning: str
    type_rules: list[TypeRuleDraft]
    period_rules: list[PeriodRuleDraft]
    language_rules: list[LanguageRuleDraft]
    labels: list[DocumentLabel]


@cache
def rules_reply_model(ids: tuple[str, ...]) -> type[RulesReply]:
    """:class:`RulesReply` whose types are ``ids`` (a host taxonomy, ADR 0017)."""
    if ids == tuple(DOCUMENT_TYPES):
        return RulesReply
    rule: Any = create_model("TypeRuleDraft", __base__=TypeRuleDraft, type=(type_literal(ids), ...))
    label: Any = label_model(ids)
    return create_model(
        "RulesReply", __base__=RulesReply, type_rules=(list[rule], ...), labels=(list[label], ...)
    )


def structure_system(taxonomy: Taxonomy) -> str:
    """The structure prompt for ``taxonomy`` (the default one keeps it as written)."""
    in_scope = "; ".join(v for k, v in taxonomy.types.items() if k != "other")
    leave_out = f", {taxonomy.leave_out}" if taxonomy.leave_out else ""
    return adapt(
        STRUCTURE_SYSTEM,
        taxonomy,
        {
            "financial documents of investor-relations web pages": taxonomy.collects,
            "(reports, results presentations, press\nreleases, financial data, transcripts, "
            "registration documents...)": f"({in_scope})",
            "navigation menus, banners, footers, legal or cookie documents, documents repeated\n"
            "     on every page, and separate sections for debt investors (credit updates, "
            "ratings,\n     debt programmes and prospectuses).": "navigation menus, banners, "
            f"cookie or privacy notices, documents repeated on every page{leave_out}.",
        },
    )


def endpoints_addendum(taxonomy: Taxonomy) -> str:
    leave_out = f": {taxonomy.leave_out}" if taxonomy.leave_out else ""
    return adapt(
        ENDPOINTS_ADDENDUM,
        taxonomy,
        {
            "Leave out sections that are not financial\n  reporting (thematic or marketing "
            "presentations, product news) and sections for debt\n  investors (credit updates, "
            "ratings, debt programmes and prospectuses).": (
                f"Leave out sections out of scope{leave_out}."
            )
        },
    )


RULES_SYSTEM = f"""You write the classification rules of a retrievr recipe, and you label
documents. Rules are Python regular expressions, matched case-insensitively. The engine
applies them to every document of the site, now and in future years, so they must rely
on stable patterns of this site (file names, link labels, headings, table headers),
never on one year or one URL. {UNTRUSTED_NOTICE}

Each rule has a pattern and a target, the document field it is searched in: url (decoded
URL path, without the query string), link_text, title, heading (nearest heading above the
link), row_header and column_header (table cells), link_title (title attribute), context
(text of the entry), or any (url, then title and context).
- type_rules: ordered, the first match wins, so put specific rules before general ones
  (e.g. "fixed income ... transcript" before "transcript"). Each gives one type id. Cover
  every kind of document you see; a document that no rule matches stays undecided.
- period_rules: ordered, the first match wins. Named groups: year (4 or 2 digits,
  required) and optionally q (the quarter: "Q3", "3Q", "T3" or a word such as "third"
  or "troisième" all work), h (the half: "H1", "S1", "1H") or fy (any text meaning full
  year). Without q, h or fy the period is the year only. Example:
  (?P<q>Q[1-4])[ _-]?(?P<year>20\\d{{2}}). The period is the one the document reports on:
  take it from titles and file names, never from upload folders of the URL
  (/files/2026-01/ is when the file was published, e.g. the fourth quarter of 2025). A
  document giving figures as at a date ("au 30 juin 2026", "as at 30 September 2026")
  reports on the period ending that day (2026-H1, 2026-Q3), even when its title also
  names an older document (an amendment to the 2025 registration document).
- language_rules: either a named group lang (2-letter code) or a fixed language value.
  Leave empty when the site default language is right for every document.
Then label every document id with its type, period and language: your own judgement,
which the engine compares with what the rules give.
Keep reasoning under 60 words.

"""


@dataclass
class RulesEvaluation:
    type_agreement: float
    period_agreement: float
    disagreements: list[str]
    future: list[str] = field(default_factory=list)
    """Documents the rules give a period that has not ended yet (impossible)."""


@dataclass
class RulesResult:
    rules: ClassifyRules
    reply: RulesReply
    evaluation: RulesEvaluation
    errors: list[str]
    attempts: int
    decisions: dict[str, Decision] = field(default_factory=dict)

    @property
    def score(self) -> float:
        return (
            self.evaluation.type_agreement
            + self.evaluation.period_agreement
            - 0.01 * len(self.errors)
            - 0.5 * bool(self.evaluation.future)
        )

    @property
    def good(self) -> bool:
        ev = self.evaluation
        return (
            not self.errors
            and ev.type_agreement >= RULES_AGREEMENT
            and ev.period_agreement >= RULES_AGREEMENT
            and not ev.future
        )


def rules_from_reply(reply: RulesReply) -> tuple[ClassifyRules, list[str]]:
    """Valid rules of the reply, and why the others were dropped."""
    errors: list[str] = []

    def keep(model: type[M], raw: Iterable[BaseModel]) -> list[M]:
        kept = []
        for draft in raw:
            try:
                kept.append(model.model_validate(draft.model_dump()))
            except ValidationError as exc:
                message = exc.errors()[0]["msg"]
                errors.append(f"{model.__name__} {draft.model_dump_json()}: {message}")
        return kept

    rules = ClassifyRules(
        type=keep(TypeRule, reply.type_rules),
        period=keep(PeriodRule, reply.period_rules),
        language=[
            r
            for r in keep(LanguageRule, reply.language_rules)
            if r.language is None or re.fullmatch(r"[a-z]{2,3}", r.language)
        ],
    )
    return rules, errors


def evaluate_rules(
    rules: ClassifyRules,
    labels: Sequence[DocumentLabel],
    docs: Mapping[str, FoundDocument],
    default_language: str | None,
    today: date | None = None,
) -> RulesEvaluation:
    type_ok = period_ok = period_total = 0
    labelled = 0
    disagreements: list[str] = []
    future: list[str] = []
    for label in labels:
        doc = docs.get(label.id)
        if doc is None:
            continue
        labelled += 1
        cls = classify(rules, url=doc.url, fields=doc.fields, default_language=default_language)
        good_type = cls.type == label.type
        type_ok += good_type
        good_period = True
        if label.period is not None:
            period_total += 1
            good_period = cls.period == label.period
            period_ok += good_period
        end = period_end(cls.period, None) if cls.period else None
        if today is not None and end is not None and end > today:
            # A published document cannot report on a period that has not ended.
            future.append(f'{label.id}: {cls.period} for "{doc.title[:60]}" ({doc.url[-60:]})')
        if not (good_type and good_period):
            disagreements.append(
                f"{label.id}: rules give type={cls.type} period={cls.period}, your label "
                f"type={label.type} period={label.period}"
            )
    return RulesEvaluation(
        type_agreement=type_ok / labelled if labelled else 0.0,
        period_agreement=period_ok / period_total if period_total else 1.0,
        disagreements=disagreements,
        future=future,
    )


def rules_diagnostic(result: RulesResult) -> str:
    ev = result.evaluation
    lines = [
        f"The engine applied your rules to the documents: type agrees with your labels "
        f"for {ev.type_agreement:.0%}, period for {ev.period_agreement:.0%}."
    ]
    if result.errors:
        lines.append("Invalid rules (dropped):")
        lines += [f"- {e}" for e in result.errors[:10]]
    if ev.future:
        lines.append(
            f"{len(ev.future)} documents get a period that has not ended yet, which is "
            "impossible for a published document: the year is wrong (it often comes from a "
            "publication date or an upload folder of the URL), e.g.:"
        )
        lines += [f"- {f}" for f in ev.future[:10]]
    if ev.disagreements:
        lines.append(f"Disagreements ({len(ev.disagreements)}), e.g.:")
        lines += [f"- {d}" for d in ev.disagreements[:30]]
    lines.append("Return corrected rules (and labels if they were wrong).")
    return "\n".join(lines)


# -- health --------------------------------------------------------------------------


def health_for(docs: Sequence[FoundDocument]) -> HealthSpec:
    """Health expectations stored with a learned recipe (checked by later runs)."""
    per_year = Counter(d.fiscal_year for d in docs if d.fiscal_year is not None)
    items = None
    if per_year:
        # The last three years before the latest one, which may still be in progress.
        years = sorted(per_year)
        past = years[:-1] if len(years) > 1 else years
        recent = [per_year[y] for y in past[-3:]]
        low = max(1, math.floor(min(recent) * 0.5))
        items = (low, max(low + 1, math.ceil(max(recent) * 2)))
    periods = {d.period or "" for d in docs}
    if any("-Q" in p for p in periods):
        cadence = Cadence(every="quarter", max_gap_days=110)
    elif any("-H" in p for p in periods):
        cadence = Cadence(every="half_year", max_gap_days=200)
    else:
        cadence = Cadence(every="year", max_gap_days=400)
    typed = [d for d in docs if d.type is not None and d.fiscal_year is not None]
    anchors: list[str] = []
    if typed:
        latest = max(d.fiscal_year or 0 for d in typed)
        seen_types: set[str] = set()
        for doc in (d for d in typed if d.fiscal_year == latest):
            if doc.type not in seen_types:
                anchors.append(doc.url)
                seen_types.add(doc.type or "")
            if len(anchors) == 3:
                break
    return HealthSpec(anchors=anchors, items_per_year=items, cadence=cadence)


def classify_remaining(
    llm: StructuredLLM,
    docs: Sequence[FoundDocument],
    decisions: Mapping[str, Decision],
    *,
    issuer: str,
    years: Collection[int] | None,
    taxonomy: Taxonomy = INVESTOR_RELATIONS,
) -> dict[str, Decision]:
    """LLM decisions for documents the rules and earlier decisions leave undecided.

    Only documents of the requested years (or of no known year) are sent."""
    pending = [
        d
        for d in apply_decisions(docs, decisions)
        if needs_decision(d)
        and d.normalized_url not in decisions
        and (years is None or d.fiscal_year is None or d.fiscal_year in years)
    ]
    if not pending:
        return {}
    return classify_with_llm(llm, pending, issuer=issuer, taxonomy=taxonomy)


# -- request -> filter ---------------------------------------------------------------


class Filter(_Reply):
    """A compiled request: applied to documents without any LLM call."""

    types: list[DocumentType] | None = None
    """Types to keep; null keeps every type."""
    exclude_types: list[DocumentType] = Field(default_factory=list)
    year_from: int | None = None
    """First fiscal year (inclusive); null for no lower bound."""
    year_to: int | None = None
    """Last fiscal year (inclusive); null for no upper bound."""
    languages: list[str] | None = None
    """ISO 639-1 codes to keep; null keeps every language."""

    @field_validator("languages")
    @classmethod
    def _lower(cls, value: list[str] | None) -> list[str] | None:
        return [v.lower() for v in value] if value else None

    def matches(self, type_: str | None, fiscal_year: int | None, language: str | None) -> bool:
        if self.types is not None and type_ not in self.types:
            return False
        if type_ is not None and type_ in self.exclude_types:
            return False
        if self.year_from is not None or self.year_to is not None:
            if fiscal_year is None:
                return False
            if self.year_from is not None and fiscal_year < self.year_from:
                return False
            if self.year_to is not None and fiscal_year > self.year_to:
                return False
        return self.languages is None or language in self.languages

    def select(self, docs: Iterable[FoundDocument]) -> list[FoundDocument]:
        return [d for d in docs if self.matches(d.type, d.fiscal_year, d.language)]


FILTER_SYSTEM = """You compile a request for documents into a JSON filter. The filter is
applied by code to documents already typed with the ids below.
- types: every type id the request asks for (null when it asks for all documents or names
  no kind of document). Map words to ids generously but precisely: "results documents",
  "all documents" or "all the annual documents of 2025" is null (the year is the only
  constraint). "Results", "earnings", "quarterly results", "annual results" or "results
  publications" name the periods of a results release, not a kind of document: they are
  null too, unless a kind is also named ("quarterly results presentations" is
  results_presentation). When results are asked for as an item of their own next to
  other kinds ("annual reports and quarterly results"), list the named kinds and the
  documents of a results release: RESULTS_TYPES_TEXT. When "results" only qualifies a
  kind ("results press releases", "communiqués de résultats", "results presentations"),
  that kind alone is meant. Sales or revenue publications are results releases too:
  "sales presentations" is results_presentation.
  "annual financial reports" (rapports financiers annuels) is annual_report and urd,
  since a registration document contains the annual financial report; "annual reports"
  alone is annual_report; "interim reports" (rapports intermédiaires,
  Zwischenberichte) is quarterly_report and half_year_report; "registration documents" is
  urd; "Form 20-F" or "10-K" is annual_report; "10-Q" is quarterly_report; "data packs" or
  "financial supplements" is financial_data_supplement; "transcripts" without more detail
  is analyst_call_transcript (add fixed_income_call_transcript when fixed income calls
  are named).
- exclude_types: types the request explicitly excludes ("no press releases").
- year_from, year_to: fiscal years, inclusive. "since 2024" is year_from 2024 and year_to
  null; "for 2024" or "2024 only" is 2024 to 2024; "2024 and 2025" is 2024 to 2025.
  Relative phrases use today's date.
- languages: only when the request restricts the language ("English only" is ["en"]).
- File formats (PDF, Excel, XBRL) and issuer or entity names are not part of the filter.
"""
RESULTS_TYPES: tuple[DocumentType, ...] = (
    "quarterly_report",
    "results_presentation",
    "press_release",
    "financial_statements",
    "financial_data_supplement",
    "quarterly_series",
    "analyst_call_transcript",
)
"""The documents of a results release (what "results" asks for)."""
FILTER_SYSTEM = FILTER_SYSTEM.replace("RESULTS_TYPES_TEXT", ", ".join(RESULTS_TYPES))
_RESULTS_WORDS = re.compile(
    r"\b(results?|earnings|r[ée]sultats?|risultati|resultados?|ergebnis(?:se)?)\b", re.I
)


_IR_REQUEST_NOTES = FILTER_SYSTEM[
    FILTER_SYSTEM.index('"results documents",') : FILTER_SYSTEM.index("are named).") + 11
]
"""The investor-relations vocabulary of the filter prompt (replaced for other taxonomies)."""


def filter_system(taxonomy: Taxonomy) -> str:
    notes = taxonomy.request_notes or "use the type descriptions."
    return adapt(FILTER_SYSTEM, taxonomy, {_IR_REQUEST_NOTES: notes})


@cache
def filter_model(ids: tuple[str, ...]) -> type[Filter]:
    """:class:`Filter` whose types are ``ids`` (a host taxonomy, ADR 0017)."""
    if ids == tuple(DOCUMENT_TYPES):
        return Filter
    kind: Any = type_literal(ids)
    return create_model(
        "Filter",
        __base__=Filter,
        types=(list[kind] | None, None),
        exclude_types=(list[kind], Field(default_factory=list)),
    )


def compile_request(
    llm: StructuredLLM, request: str, *, today: date, taxonomy: Taxonomy = INVESTOR_RELATIONS
) -> Filter:
    messages: list[Message] = [
        {"role": "system", "content": filter_system(taxonomy) + taxonomy.text()},
        {"role": "user", "content": f"Today: {today.isoformat()}\nRequest: {request}"},
    ]
    compiled = llm.structured(messages, filter_model(taxonomy.ids), step="filter")
    if not taxonomy.is_default:  # the vocabulary fixes below are investor-relations ones
        return compiled
    return with_named_types(request, with_results_types(request, compiled))


_FIXED_INCOME = r"(?:fixed[- ]income|debt investors?|obligataires?)"
_NAMED_PHRASES: tuple[tuple[str, DocumentType], ...] = (
    (r"\bpil(?:lar|ier)\s*(?:3|iii)\b", "pillar3"),
    (
        r"\buniversal registration documents?|documents? d.enregistrement universel"
        r"|\b(?:urd|deu)s?\b",
        "urd",
    ),
    (
        r"\bexcel\b|spreadsheets?|tableaux financiers|financial tables"
        r"|data ?packs?|financial (?:data )?supplements?",
        "financial_data_supplement",
    ),
    (_FIXED_INCOME + r"[^,;.]*\btranscripts?\b", "fixed_income_call_transcript"),
    (r"\btranscripts?\b[^,;.]*" + _FIXED_INCOME, "fixed_income_call_transcript"),
    (_FIXED_INCOME + r"[^,;.]*\bpresentations?\b", "fixed_income_presentation"),
    (r"\bpress releases?\b|\bcommuniqu[ée]s?\b", "press_release"),
)
_NAMED_TYPES = tuple((re.compile(p, re.I), t) for p, t in _NAMED_PHRASES)
"""Phrases that always name one kind of document: checked after the LLM compiles a
request, so that a kind the request clearly names is never dropped."""
_NEGATION = re.compile(
    r"\b(?:no|not|without|except|excluding|sans|hors|pas de|aucun)\W+\S*\W*$", re.I
)


def with_named_types(request: str, compiled: Filter) -> Filter:
    """Add the kinds that a phrase of the request names without ambiguity ("Pillar 3",
    "Excel", "press releases") when the compiled filter lists kinds but missed them. A
    phrase preceded by a negation ("no press releases") adds nothing."""
    if compiled.types is None:
        return compiled
    added: list[DocumentType] = []
    for pattern, type_ in _NAMED_TYPES:
        if type_ in compiled.types or type_ in compiled.exclude_types or type_ in added:
            continue
        for m in pattern.finditer(request):
            if not _NEGATION.search(request[max(0, m.start() - 25) : m.start()]):
                added.append(type_)
                break
    if not added:
        return compiled
    return compiled.model_copy(update={"types": [*compiled.types, *added]})


def with_results_types(request: str, compiled: Filter) -> Filter:
    """A request naming kinds of documents and results ("annual reports and quarterly
    results") also wants the documents of a results release: added when the compiled
    filter kept only the named kinds."""
    if compiled.types is None or not _RESULTS_WORDS.search(request):
        return compiled
    if any(t in RESULTS_TYPES for t in compiled.types):
        return compiled
    added = [t for t in RESULTS_TYPES if t not in compiled.exclude_types]
    return compiled.model_copy(update={"types": [*compiled.types, *added]})


def filter_json(f: Filter) -> str:
    return json.dumps(f.model_dump(mode="json"), sort_keys=True)


def is_inside(recipe: Recipe, docs: Iterable[FoundDocument]) -> bool:
    return all(is_allowed(d.url, recipe.allowed_domains) for d in docs)
