# Dependency audit exceptions

The release dependency audit is fail-closed except for the exact advisories
listed below. Each exception must name the transitive dependency path, explain
why the vulnerable API is not reachable from untrusted input, and be removed
as soon as a stable patched release is available.

**Status as of 2026-12-22:** two exceptions, both in features SuperLocalMemory
does not use. The audit fails on any other known advisory.

## GHSA-fhjh-xqqj-cjf5 (CVE-2026-92786): LightGBM 4.6.0

- **Dependency path:** `superlocalmemory -> lightgbm`, pinned `lightgbm==4.6.0`.
- **Advisory:** a crafted text model can write out of bounds during SHAP
  prediction (`pred_contrib`). Every release up to 4.7.0 is affected and no
  patched release exists.
- **Exposure:** SuperLocalMemory never asks for SHAP prediction; its ranker calls
  only plain `predict`, on models kept in its own local learning store.
- **Removal condition:** a LightGBM release that fixes the advisory.
- **Review deadline:** 2027-01-22.

## GHSA-p9cj-vqc4-6qf6 (CVE-2026-145808): Transformers 5.10.4

- **Dependency path:** `superlocalmemory -> transformers`, pinned
  `transformers==5.10.4`.
- **Advisory:** the `transformers serve` web server lets a client load a model
  other than the pinned one. Fixed in 5.25.0.
- **Exposure:** SuperLocalMemory never starts that server. Models run in local
  worker processes that expose no such endpoint.
- **Why not upgrade now:** 5.17 removed `get_extended_attention_mask`, which the
  embedding model's code calls, so a newer version has to be tested against
  existing stores first.
- **Removal condition:** the embedding model verified on 5.25.0 or later.
- **Review deadline:** 2027-01-22.

## Closed exceptions

- **GHSA-8mgp-746c-j5xp (NLTK, via llmlingua 0.2.2).** Ignored from 2026-10-02
  because no patched release existed and SuperLocalMemory never reaches the
  affected model-artifact APIs (LLMLingua calls only `nltk.sent_tokenize`).
  NLTK 3.10.4 fixes it, together with eight further advisories published
  against 3.10.3. SuperLocalMemory 4.2.18 pins `nltk==3.10.4` and the
  `--ignore-vuln` line is removed from the audit.

---

## Why these stay published

Naming an advisory, proving the vulnerable API is unreachable from untrusted
input, and committing to a removal condition is more useful to a reader than
silence. Ignoring the advisories and saying nothing would be worse.

The obligation that comes with publishing is that the entries must stay true: each one has to be rechecked against upstream releases, and removed once a stable patched release exists.
