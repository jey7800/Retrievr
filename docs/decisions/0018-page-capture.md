# 0018 — Web pages as documents (capture)

Date: 2026-12-10 · Status: accepted

## Context

Some information is written on a page rather than in a file the page links: a product
page naming the company that underwrites the product, a notice, a rate table. Seen live:
on two of four product pages tested, the only place stating the insurer was the page
text. Hosts also asked for "all the text of a given page" to analyse it. Retrievr only
handled files.

## Decision

- `Retrievr.capture(url, issuer=None, doc_type="web_page")` and
  `retrievr capture <url> [--issuer] [--type]`: fetch one page (robots, rate limit, block
  detection and host session as for any fetch), extract its visible text and save it as
  a `.txt` document of the manifest.
- Text extraction is deterministic: scripts, styles, menus (`<nav>`), buttons and select
  lists are dropped; one line per block; headings marked with `#`; whitespace collapsed.
  Footers are kept (legal notices live there).
- Versions: the file is `<site>/pages/<type>_<page>_<sha8>.txt`. A capture whose text
  has the hash of the latest version is `unchanged` (nothing written); otherwise it is
  `new` or `changed` and a new version is saved; earlier versions are kept. The result
  gives the previous hash, so the host can diff and re-analyse only what changed.
- Manifest entries of captures have `recipe = "capture"` and `content_type = text/plain`.
- A text under 300 characters gives a warning: the page is probably filled by JavaScript.

No LLM, no recipe, no crawling: the host names the page.

## Consequences

- Pages filled by JavaScript are not rendered (no browser here). If hosts need them, the
  optional browser could render the page before extraction.
- Dynamic bits of a page (a date, a promotion) make a new version. Acceptable: the host
  analyses versions, and an unchanged text costs nothing.
