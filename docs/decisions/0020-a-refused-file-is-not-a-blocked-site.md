# 0020 — A file refused with HTTP 403 is not a blocked site

Date: 2026-12-11 · Status: accepted · Refines 0016

## Context

Any HTTP 403 stopped the downloader: the outcome was `blocked`, no other file was
requested and the run ended `blocked`. Seen live on an issuer's publications page: one
link among about sixty pointed to the editor page of the site's CMS (`/media/<id>/edit`),
which answers 403 to everyone. Each run downloaded the files listed before it, then
stopped; the thirteen files listed after it were never downloaded, on any run, since the
broken link stays in the listing.

A site that refuses us refuses every file, not one: a 403 on one file between files the
site serves is that file's refusal (a broken, private or withdrawn link).

## Decision

- During downloads, a bare HTTP 403 on a file is `rejected` for that file ("HTTP 403: the
  site refuses this file, the next ones are tried"), with `http_status = 403` on the
  outcome, and the next file is tried.
- **Three 403 in a row** with no file served in between (`downloaded` or
  `duplicate_content`) is a block: the third is `blocked`, the downloader stops and the
  run ends `blocked`, as before. Files already known (`known_url`) are not requested and
  do not count either way.
- Unchanged: 429 and 503 stop at once, and so does a challenge or block page served in
  place of a file (0016); 403 on a listing page, a probe or any request outside the
  download loop is still a block.

At most two extra requests reach a site that refuses us, at the usual rate limit: the
crawl stays respectful, and one broken link no longer hides the rest of a site.
