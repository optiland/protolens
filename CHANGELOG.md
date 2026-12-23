# Changelog

## Unreleased

- `design` is about 10 times faster (`fast`) to 20 times faster (`standard`) once warm. Ray tracing, aiming, vignetting
  and paraxial traces run in Numba kernels on the CPU; the network skips empty slots and the topology prior caches its
  attention. Results for a given seed differ from 1.1.0.
- `protolens download` also compiles the kernels. `PROTOLENS_NATIVE=0` turns them off.
- Levenberg-Marquardt holds the vignetting fixed during finite differences, as documented.
- New dependency: `numba` (already required by Optiland).

## 1.1.0

Release-pipeline check; no functional changes.

## 1.0.0

First release.

- `protolens.design(fno, hfov, efl, ...)` returns ranked, valid starting points as Optiland `Optic` objects.
- Effort tiers `standard` (default) and `fast` (quick preview). CPU inference with one torch thread.
- Constraints: `max_ttl`, `min_bfd`, `n_elements`, `catalogs`.
- Weights from Hugging Face `optiland/protolens`, pinned by revision and SHA-256.
- Command line: `protolens design | download | info`.
