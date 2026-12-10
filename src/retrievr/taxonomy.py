"""Canonical document types (ADR 0005) and host taxonomies (ADR 0017).

Recipes may still use other ``snake_case`` ids; the benchmark ground truth, and later
the compiled request filters, use these. A host that collects other documents than
investor-relations publications gives its own :class:`Taxonomy` (``[taxonomy]`` in the
settings): its types replace these in every prompt and LLM schema.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, get_args

DOCUMENT_TYPES: dict[str, str] = {
    "urd": "Universal registration document (or equivalent registration document)",
    "annual_report": "Annual report, annual financial report, 10-K style report",
    "half_year_report": "Half-year (interim) financial report",
    "quarterly_report": "Quarterly report, earnings report, quarterly full report",
    "pillar3": "Pillar 3 risk disclosure",
    "results_presentation": "Results presentation slides (equity analysts)",
    "fixed_income_presentation": "Fixed income / debt investor presentation",
    "press_release": "Results press release, media release",
    "financial_statements": "Financial statements published on their own",
    "financial_data_supplement": "Financial data supplement (PDF or spreadsheet)",
    "quarterly_series": "Quarterly data series (usually a spreadsheet)",
    "quarterly_series_restated": "Restated quarterly data series",
    "analyst_call_transcript": "Transcript or prepared remarks of the analyst call",
    "fixed_income_call_transcript": "Transcript of the fixed income call",
    "other": "Any other document in scope",
}


DocumentType = Literal[
    "urd",
    "annual_report",
    "half_year_report",
    "quarterly_report",
    "pillar3",
    "results_presentation",
    "fixed_income_presentation",
    "press_release",
    "financial_statements",
    "financial_data_supplement",
    "quarterly_series",
    "quarterly_series_restated",
    "analyst_call_transcript",
    "fixed_income_call_transcript",
    "other",
]
"""The same ids as a type, for schemas the LLM must fill (it cannot invent a type)."""

if set(get_args(DocumentType)) != set(DOCUMENT_TYPES):  # pragma: no cover
    raise RuntimeError("DocumentType and DOCUMENT_TYPES differ")

PERIOD = re.compile(r"^(?P<year>\d{4})(-(Q[1-4]|H[12]|FY))?$")
"""Canonical period: ``2025``, ``2025-Q3``, ``2025-H1`` or ``2025-FY``."""

CONVENTIONS = """Labelling conventions:
- An earnings release filed as a 6-K or 8-K is a press_release; a 10-Q is a
  quarterly_report; a 10-K or 20-F is an annual_report.
- An ESEF/XBRL package of a registration document or report has the type of that document.
- Prepared remarks, management speeches and Q&A transcripts are analyst_call_transcript.
- Pillar 3 annexes (capital composition, own funds instruments) are pillar3.
- Restated or historical data packs are quarterly_series_restated.
- An amendment to a universal registration document is a urd.
Periods: the period the document covers, written 2025-Q3 (quarter), 2025-H1 (half
year), 2025-FY (full year or annual document) or 2025 (year only, when nothing finer is
known). The fiscal year is the year covered, even when the document is published the
following year. A fourth-quarter document labelled "Q4"/"4Q" is 2025-Q4; one labelled
only "full year"/"FY"/"annual" is 2025-FY. Annual results documents (annual results
presentations, annual reports, registration documents, annual financial statements) are
2025-FY even when only the year is shown; the year alone is for documents that cover no
reporting period (a policy, a tax strategy)."""


GENERIC_PERIODS = """Periods: the reporting period a document covers, written 2025-Q3,
2025-H1, 2025-FY or 2025; null when it covers no reporting period (terms and conditions,
product sheets, policies), even when it shows an edition date."""

_TYPE_ID = re.compile(r"^[a-z][a-z0-9_]*$")


@dataclass(frozen=True)
class Taxonomy:
    """What the host collects: document types and how to tell them apart (ADR 0017)."""

    types: Mapping[str, str]
    """Type id (snake_case) -> description, as the LLM sees them. Always has ``other``."""
    collects: str
    """What the documents are, e.g. "insurance product documents of bank websites"."""
    conventions: str = GENERIC_PERIODS
    leave_out: str = ""
    """What a listing must not include (prompt text)."""
    request_notes: str = ""
    """How words of a request map to type ids (prompt text)."""

    @classmethod
    def custom(
        cls,
        types: Mapping[str, str],
        collects: str,
        conventions: str = "",
        leave_out: str = "",
        request_notes: str = "",
    ) -> Taxonomy:
        bad = [t for t in types if not _TYPE_ID.match(t)]
        if bad or not types:
            raise ValueError(f"taxonomy type ids must be snake_case, got {bad or 'none'}")
        if not collects.strip():
            raise ValueError("taxonomy collects is required")
        full = {**types, "other": types.get("other", "Any other document in scope")}
        notes = (conventions.strip() + "\n" if conventions.strip() else "") + GENERIC_PERIODS
        return cls(full, collects.strip(), notes, leave_out.strip(), request_notes.strip())

    @property
    def ids(self) -> tuple[str, ...]:
        return tuple(self.types)

    @property
    def is_default(self) -> bool:
        return self.ids == tuple(DOCUMENT_TYPES)

    def text(self) -> str:
        """The taxonomy as prompt text."""
        lines = [f"- {key}: {label}" for key, label in self.types.items()]
        return "Document types:\n" + "\n".join(lines) + "\n" + self.conventions


INVESTOR_RELATIONS = Taxonomy(
    types=DOCUMENT_TYPES,
    collects="financial documents of investor-relations web pages",
    conventions=CONVENTIONS,
)
"""The default taxonomy, the one the prompts were written for."""


def adapt(prompt: str, taxonomy: Taxonomy, replacements: Mapping[str, str]) -> str:
    """``prompt`` for ``taxonomy``: unchanged for the default taxonomy; for another, its
    investor-relations phrases (keys, each found exactly once) are replaced."""
    if taxonomy.is_default:
        return prompt
    for old, new in replacements.items():
        if prompt.count(old) != 1:  # pragma: no cover - guards prompt edits (tested)
            raise RuntimeError(f"prompt phrase not found once: {old[:60]!r}")
        prompt = prompt.replace(old, new)
    return prompt


def type_literal(ids: tuple[str, ...]) -> Any:
    """``Literal[ids]``: the type field of a schema the LLM fills (it cannot invent a type)."""
    return Literal.__getitem__(ids)


def is_known_type(value: str) -> bool:
    return value in DOCUMENT_TYPES


def taxonomy_text() -> str:
    """The default taxonomy as prompt text."""
    return INVESTOR_RELATIONS.text()


def canonical_period(value: str | None) -> str | None:
    """``value`` if it is a canonical period, else None."""
    if value is None:
        return None
    text = value.strip().upper()
    return text if PERIOD.match(text) else None
