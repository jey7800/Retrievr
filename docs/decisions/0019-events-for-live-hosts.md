# 0019 — Events a host can show live

Date: 2026-12-11 · Status: accepted

## Context

A host that serves Retrievr runs to other programs (a local service with a REST API) has
only the events to tell what a run is doing: it cannot watch Retrievr's transports or
logs from another process. Hosts were reading the cost of a run from the result, which
is lost when an exception leaves `learn` or `run`, and parsing the message of
`document_downloaded` to tell what each file is.

## Decision

All changes are additive: no field or event is removed or renamed.

- `run_finished` carries `llm_calls` and `cost_usd`. It is emitted in the `finally` block,
  so the host receives it before an unexpected exception leaves `learn` or `run`.
- New event `llm_call_started` (`step`, `model`): emitted before each LLM network call,
  never for an answer read from the response cache. `LLMClient` gains an `on_start`
  callback for it.
- New event `llm_call` (`step`, `model`, `cached`, `input_tokens`, `output_tokens`,
  `cost_usd`): one per call, cached or not, after the ledger records it.
- `document_downloaded` adds `title`, `type`, `period`, `fiscal_year`, `path` (relative to
  the output folder, or null) and `reason` (null when none).

Prompts, responses and page content never appear in events: the ledger keeps those.

## Consequences

- A host can count pages (its fetch transport), animate LLM calls and show each document
  without reading Retrievr's logs or state.
- Events are more numerous during learning (two per network LLM call). Handlers must stay
  fast; a failing handler is logged and never stops the run (unchanged).
