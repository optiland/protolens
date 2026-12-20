# Changelog

## 1.1.0

Release-pipeline check; no functional changes.

## 1.0.0

First release.

- `protolens.design(fno, hfov, efl, ...)` returns ranked, valid starting points as Optiland `Optic` objects.
- Effort tiers `standard` (default) and `fast` (quick preview). CPU inference with one torch thread.
- Constraints: `max_ttl`, `min_bfd`, `n_elements`, `catalogs`.
- Weights from Hugging Face `optiland/protolens`, pinned by revision and SHA-256.
- Command line: `protolens design | download | info`.
