# protolens

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25461015.svg)](https://doi.org/10.5281/zenodo.25461015)

Generative starting points for rotationally symmetric, spherical, refractive lens designs.

Give `protolens` an F-number, a half field of view and a focal length. It returns ranked, valid lens prescriptions
(catalog glasses, scaled to your focal length) as [Optiland](https://github.com/optiland/optiland) `Optic` objects,
ready to optimize further.

![Generation of an F/2, HFOV 8 lens: flow matching from noise, Adam polish, glass snap, Levenberg-Marquardt refinement](docs/assets/hero.gif)

![Six generated designs](docs/assets/showcase.png)

The images show model outputs only (`effort="fast"`, one design per specification).

## Install

```bash
pip install protolens
```

`protolens` needs PyTorch. On a CPU-only machine install the small CPU build first:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install protolens
```

Python 3.11 or newer. Inside Optiland: `pip install "optiland[design]"` (installs this package).

The model weights (about 35 MB) are fetched from the Hugging Face repo
[`optiland/protolens`](https://huggingface.co/optiland/protolens) on the first call. The revision and the SHA-256 of
every file are pinned in `protolens/_weights.py` and checked after download. For offline use run `protolens download`
once (it also compiles the CPU kernels); later calls use the cache (`PROTOLENS_HOME` moves it, `HF_HUB_OFFLINE=1`
forbids network).

## Example

```python
import protolens

# F/2.8, half field of view 20 degrees, focal length 50 mm
candidates = protolens.design(2.8, 20.0, 50.0, n=8)

best = candidates[0]
print(best.metrics["rms_spot_um"], best.metrics["ttl_mm"], best.glasses)
best.optic.draw()  # an optiland Optic: analyze, optimize, export
```

Optional constraints: `max_ttl`, `min_bfd` (mm), `n_elements`, `catalogs=["schott", "ohara"]`, `seed`.
See [docs/api.md](docs/api.md) and [docs/quickstart.md](docs/quickstart.md).

## Effort tiers

| `effort` | what it does | time, n = 8, one CPU thread, warm |
|---|---|---|
| `"standard"` (default) | polish 200 steps, finalize 60 steps, Levenberg-Marquardt on the best 2 | 11-14 s |
| `"fast"` | polish 50 steps, finalize 20 steps, no Levenberg-Marquardt: a quick preview | 5-10 s |

Measured on a busy laptop, where 1.1.0 took 276 s and 70-90 s for the same requests. The first call in a process is
slower: 13-21 s (`fast`) and 24 s (`standard`). The first call after installing also compiles the CPU kernels (about 20
s more); `protolens download` does that ahead of time. `design` runs on the CPU with one torch thread. A seed reproduces
results only at a fixed thread count.

## Domain and limitations

Trained for F/0.95 to F/16, half field of view 2 to 80 degrees, 1 to 18 elements. Outside this box `design` warns
(`flags["out_of_domain"]`) and still tries.

- Spherical surfaces, refractive elements, visible light (F, d, C lines), object at infinity.
- Starting points, not final designs: expect to optimize them. Quality varies with the specification; the corner of very wide
  fields (half field near 80 degrees) with F-numbers below 6 is the weakest.
- Wavefront error is reported at your focal length and scales with it.
- Designs close to a training design are dropped by a near-duplicate filter and replaced by new samples.
- Glasses come from the Optiland catalogs (`catalogs=` restricts them); no manufacturing tolerances, coatings or
  stray light.

## How it works

An autoregressive transformer proposes the surface sequence (air gap or glass after each surface) for the requested
F-number and field. A conditional flow-matching transformer then generates curvatures, thicknesses and glass
properties for that sequence, guided by the physics of the ray trace. A batched, differentiable ray tracer polishes all
candidates at once (Adam, glass snap to catalog glasses, and Levenberg-Marquardt on the best ones). Candidates are
checked against hard constraints, ranked by spot size and track length, and thinned by farthest-point selection so that
the returned set is diverse. The model is small (under 10 million parameters) and trained on internal datasets of lens
prescriptions. Details: [docs/concepts.md](docs/concepts.md), [MODEL_CARD.md](MODEL_CARD.md).

## Results

On a sealed set of 247 queries the standard tier returns at least one valid design for 98 % of the specifications and
matches or beats a reference lens polished with the same budget for 97.6 % of the held-out ones. See [docs/benchmarks.md](docs/benchmarks.md).

## Citation

If you use protolens, please cite it (see also [CITATION.cff](CITATION.cff)):

```bibtex
@software{protolens2026,
  author  = {Harrison, Kramer and Fragata Mendes, Manuel},
  title   = {protolens},
  year    = {2026},
  version = {1.2.0},
  doi     = {10.5281/zenodo.25461015},
  url     = {https://doi.org/10.5281/zenodo.25461015}
}
```

## License

MIT. The model weights are released under the same license.
