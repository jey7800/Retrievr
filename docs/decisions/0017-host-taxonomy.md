# 0017 — Host taxonomies

Date: 2026-12-10 · Status: accepted · Extends 0005

## Context

The document types (ADR 0005) and the prompts were written for investor-relations pages.
A host that collects other documents (the terms and conditions of a product, a product
information document) had only `other`: every document got that type, so a request
could not tell "general conditions" from "management report". Seen live: learning from
a product page that links no document, the learner explored the site's financial pages
and returned 62 annual and governance reports for a request about car insurance terms;
the prompt also told it to leave out "legal documents", which terms and conditions are.

## Decision

- A host may give its own taxonomy in the settings:

  ```toml
  [taxonomy]
  collects = "insurance product documents of bank websites"
  types = { general_conditions = "General terms and conditions", product_information = "IPID" }
  conventions = ""     # optional labelling notes
  leave_out = ""       # optional: what a listing must not include
  request_notes = ""   # optional: how request words map to type ids
  ```

  Type ids are snake_case; `other` is added when missing.
- Its types replace the investor-relations ones in every LLM schema (the type fields are
  an enum of the host's ids: the LLM cannot invent a type) and in every prompt that lists
  them (structure, rules, classification, request filter).
- The investor-relations phrases of the prompts (what the engine collects, the examples
  of documents, the sections to leave out, the request vocabulary) are replaced by the
  taxonomy's own text. Each phrase must be found exactly once (a test renders every
  prompt for a custom taxonomy), so a prompt edit cannot silently break this.
- Without `[taxonomy]` nothing changes: prompts, schemas and the cached filters are
  byte-identical, so recorded LLM responses still replay.

## Consequences

- The recipe schema does not change: rules already store type ids as strings.
- The taxonomy is host configuration, not part of a recipe: run a recipe with the
  taxonomy it was learned with.
- The period conventions stay; for a custom taxonomy they say that documents covering no
  reporting period (terms, product sheets) have no period.
