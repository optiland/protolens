---
license: mit
library_name: protolens
pipeline_tag: other
tags:
  - optics
  - lens-design
  - flow-matching
  - generative-model
---

# protolens model card

Weights of [protolens](https://github.com/optiland/protolens) 1.0: a generative model that proposes starting points
for rotationally symmetric, spherical, refractive lens designs. This repository holds the inference bundle; the code
that uses it is the `protolens` Python package (`pip install protolens`).

## Intended use

- Starting points for lens design: given F-number, half field of view and focal length, return ranked, valid
  prescriptions with catalog glasses as Optiland `Optic` objects.
- Meant to be optimized further in a lens design program. They are not final designs and carry no tolerance,
  coating, stray-light or manufacturing analysis.
- Not intended for safety-critical decisions without independent verification of the optical performance.

## Domain

| quantity | range |
|---|---|
| F-number | 0.95 to 16 |
| half field of view | 2 to 80 degrees |
| elements | 1 to 18 (a cemented doublet counts 2) |
| surfaces | spherical, rotationally symmetric |
| spectrum | visible (F, d, C lines) |
| object | at infinity |

Requests outside this box still run, with a warning and `flags["out_of_domain"] = True`.

## Model

- Flow-matching transformer (conditional flow, Heun ODE, 8 steps at inference) over a fixed grid of 40 surface slots
  (curvature, thickness, glass index and dispersion at unit focal length). Conditions: F-number, half field, element
  count, requested quality, track length. Classifier-free guidance on quality (weight 1.5) and gradient guidance from a
  differentiable ray trace (strength 0.5).
- Autoregressive transformer prior over the surface sequence (temperature 0.8).
- After sampling: a batched differentiable polish (Adam), catalog glass snap, finalize, and Levenberg-Marquardt
  refinement of the best designs (`standard` tier), constraint rescue, a Bloom-filter near-duplicate check, ranking by
  spot size with a mild track-length term, and farthest-point selection.
- Under 10 million parameters; bundle size 35 MB (float32 safetensors, JSON tables, SHA-256 sums).

Training data: internal datasets of lens prescriptions.

## Evaluation

Sealed test: 247 queries, the shipped `standard` configuration (polish 200, finalize 60,
Levenberg-Marquardt on the best 2; 8 flow steps, guidance 0.5, topology temperature 0.8). The queries are the operating
points of held-out lenses and a grid over the domain (F-number and half field, log-spaced). Metrics: *held success* is
the share of held-out queries where the best returned design is at least as good as a reference lens polished with the
same budget; *any valid* the share of grid queries with at least one valid design; *validation* the share of valid designs
among the requested ones; *raw valid* the share valid before any polish; *best q* the worst-field RMS spot radius in
Airy radii (lower is better).

| metric | result | gate |
|---|---|---|
| held-out success | 0.976 | >= 0.95 |
| grid any valid | 0.980 | >= 0.95 |
| grid validation | 0.675 | >= 0.65 |
| grid raw valid | 0.430 | >= 0.40 |
| held-out median best q (Airy radii) | 5.42 | <= 5.58 |
| near-duplicates among returned designs | 0 of 5,708 valid candidates | 0 |

Values are the mean of two sampling seeds. All gates pass. The `fast` tier (polish 50, finalize 20, no
Levenberg-Marquardt) is a quick preview; no quality gates are claimed for it beyond its timing.

The gates were measured with version 1.0; the faster code since then follows the same algorithm but does not reproduce
its designs bit for bit, and the sealed test has not been repeated with it.

Latency on one CPU thread, n = 8, on a busy laptop: `fast` 5-10 s, `standard` 11-14 s warm; first call in a process
13-21 s and 24 s. See docs/benchmarks.md.

## Limitations

- Spherical, refractive, visible, infinite-conjugate designs only. No aspheres, mirrors, diffractive or gradient-index
  elements, zoom or multiple configurations.
- The corner of very wide fields (half field near 80 degrees) with F-numbers below 6 is weak; expect few or no valid
  designs there.
- Wavefront error is evaluated at the requested focal length and scales with it.
- About 98 % of grid specifications return at least one valid design, and 0.675 of the requested designs are valid:
  fewer than `n` can come back.
- Returned designs can be long when `max_ttl` is not given (track length of 4 to 9 times the focal length occurs); long
  designs are ranked lower, not removed.
- Seeds reproduce results only at a fixed torch thread count and device.
- Designs close to training designs are filtered by a Bloom filter that catches copies, not close neighbours.

## Compute

Training: a single consumer laptop GPU (NVIDIA RTX 3070 Laptop). Inference: CPU, one thread, no GPU needed.

## Use

```python
import protolens

candidates = protolens.design(2.8, 20.0, 50.0, n=8)  # F/#, half field (deg), focal length (mm)
```

The package pins this repository's revision and verifies the SHA-256 of each file.

## License

MIT, for the code and the weights.
