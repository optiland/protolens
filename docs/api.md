# protolens public API

```python
import protolens

cands = protolens.design(2.8, 20.0, 50.0, n=8)  # F/#, HFOV (deg), EFL (mm)
best = cands[0]
best.optic          # optiland Optic, catalog glasses, scaled to 50 mm
best.metrics        # dict, see below
best.flags          # dict, see below
best.n_elements, best.glasses
```

## `protolens.design`

```python
design(fno, hfov, efl, *, n=8, n_elements=None, max_ttl=None, min_bfd=None, catalogs=None,
       effort="auto", seed=None, device=None) -> list[Candidate]
```

| argument | meaning |
|---|---|
| `fno` | image-space F/# (the Optic's aperture is `imageFNO` = `fno`) |
| `hfov` | half field of view, degrees |
| `efl` | effective focal length, mm |
| `n` | candidates wanted; fewer come back (with a `UserWarning` naming the most failed constraint) when not enough pass |
| `n_elements` | exact element count (`int`) or inclusive range `(lo, hi)`; a cemented doublet counts 2 |
| `max_ttl` | largest total track, first surface to image, mm |
| `min_bfd` | smallest back focal distance, last surface to image, mm |
| `catalogs` | optiland catalog names glasses may come from, e.g. `["schott", "ohara"]`; unknown name or no glass left: `ValueError` |
| `effort` | `"fast"`, `"standard"` or `"auto"` (see below) |
| `seed` | same seed + device + versions gives identical results; `None` draws a random seed |
| `device` | torch device for sampling; default CPU (see Devices) |

Returned candidates are valid, ranked best first and diverse (farthest-point selection on the design encoding,
started from the best-ranked design, after ranking). Ranking score (lower is better):
`log q + w * max(0, TTL/EFL / ref(HFOV) - 1)^2`, with `q` the worst-field polychromatic spot score and
`ref(HFOV)` = 1.5 up to 20 deg, rising linearly to 5.0 at 70 deg and above (retrofocus and fisheye designs are long by
nature). Long designs are ranked lower, never filtered. The TTL term applies only when `max_ttl` is not given (then
`max_ttl` filters as described under Constraints); it is not part of the polish loss. Its weight `w` is
`protolens.pipeline.infer.TTL_RANK_WEIGHT` (default 0.1; 0 turns it off). Zero valid candidates raise `protolens.StartingPointError` with the request, the
most failed constraint and the training domain box.

`protolens.__optiland_contract__ == 1` is the version of this contract that `optiland.design` checks.

### `Candidate`

| field | type | |
|---|---|---|
| `optic` | `optiland.optic.Optic` | built under the caller's active optiland backend (numpy or torch) |
| `metrics` | `dict[str, float]` | at the requested EFL, see below |
| `flags` | `dict[str, bool]` | `valid`, `out_of_domain`, `near_known_design`, `constraint_violated` |
| `n_elements` | `int` | glass elements |
| `glasses` | `list[str]` | catalog glass names, front to back |

Metrics (computed with optiland, numpy backend, float64, on the returned prescription):

| key | definition |
|---|---|
| `rms_spot_um` | worst field of the per-field RMS over F, d, C of optiland's RMS spot radius (`SpotDiagram`, 6 hexapolar rings, chief-ray reference), um |
| `rms_wfe_waves` | worst-field polychromatic RMS wavefront error, waves at the requested EFL (protolens wavefront model; scales linearly with EFL) |
| `strehl_est` | Marechal estimate `exp(-(2 pi rms_wfe_waves)^2)` |
| `efl_mm` | paraxial EFL at d |
| `fno` | EFL / EPD |
| `ttl_mm` | first lens surface to image |
| `bfd_mm` | last lens surface to image |
| `max_distortion_pct` | largest \|distortion\| at 0.7 and 1.0 field: d-line real chief-ray height against `f tan(theta)` |

Flags: `valid` is always true for returned candidates; `out_of_domain` is set (and one `UserWarning` issued) outside
F/0.95-16, HFOV 2-80 deg, 1-18 elements; `near_known_design` is false (designs found in the near-duplicate filter of
the training set are dropped and replaced by resampling); `constraint_violated` marks a candidate within the 0.1 %
tolerance band of `min_bfd` / `max_ttl` but past the exact bound.

## Effort tiers

| effort | sampling | polish | CPU, 1 thread, n = 8, warm |
|---|---|---|---|
| `fast` | bundle defaults (8 ODE steps, physics guidance 0.5, AR temp 0.8) | Adam 50 + glass snap and finalize 20 on every sample; no LM | 25-27 s |
| `standard` | same | Adam 200 + finalize 60 on every sample; Levenberg-Marquardt once per query on the best 2 ranked designs | 96-100 s |
| `auto` | = `standard`; one `INFO` log line on logger `protolens` names the tier | | |

`PROTOLENS_LM_TOP=k` overrides the LM count (best k of the final ranked set, once per query) for either tier; `0`
turns LM off. An LM result replaces the design only if it is valid, better, within the constraints and not a near
duplicate; the set is then re-ranked.

Devices: by default everything runs on the CPU with one torch thread inside the call (the caller's thread count is
restored after). Eager GPU is launch-bound and no faster than one CPU thread; more CPU threads are slower.
`device="cuda"` runs the flow ODE and the AR prior on the GPU, then moves tensors to the CPU once for polish, finalize,
rescue and LM; `PROTOLENS_COMPILE=1` keeps those on `device` with the compiled tracer.

Timings (2026-12-19, quiet machine, CPU, `n=8`, EFL 50 mm, one process per row; cold = first call in a fresh process
with the weights already cached, after a 2-3 s import):

| tier, threads | cold first call (F/2.8 HFOV 20) | F/2.8 HFOV 20 | F/4 HFOV 10 | F/2 HFOV 30 | F/5.6 HFOV 45 | gate (warm) |
|---|---|---|---|---|---|---|
| `fast`, 1 | 35.0 s | 26.7 s | 25.4 s | 24.7 s | 24.6 s | <= 30 s: pass |
| `standard`, 1 | 107.1 s | 95.6 s | 96.9 s | 100.1 s | 98.4 s | <= 120 s: pass |
| `fast`, 4 | 32.7 s | 26.1 s | 26.2 s | 26.8 s | 26.7 s | (no gain over 1 thread) |
Candidates per round: `max(2 n, 16)`, processed in passes of 16 (8 topologies x 2 flow samples), at most 3 rounds;
memory is bounded by the pass, not by `n`. CPU and GPU results differ (floating point), both are reproducible per device.

## Constraints

`min_bfd` and `max_ttl` condition the sampler (`max_ttl`), then candidates that miss them after polishing get a
constraint rescue (Adam on curvatures and thicknesses with hinge penalties); the rest are filtered. `n_elements`
conditions the topology prior and filters. `catalogs` restricts glass snapping and the glass penalty to those catalogs.

## Optic construction (`protolens.io.export`)

Object at infinity; `imageFNO` aperture = `fno`; angle fields 0, 0.7, 1.0 x HFOV (each with the pupil scale the lens
was validated at, as `vy` vignetting); wavelengths F, d, C (d primary); named catalog glasses; stop surface flagged;
image surface at the polished polychromatic best focus; semi-diameters from optiland's automatic sizing; iterative ray
aiming when HFOV > 45 deg. `design` never changes optiland's global backend or precision.

## Weights

Weights come from Hugging Face `optiland/protolens` (pinned in `protolens/_weights.py`: `REPO_ID`, `REVISION`,
per-file SHA-256) and are stored in `$PROTOLENS_HOME/bundle` (default: the platform user cache dir).

- `protolens download` (or `protolens._weights.download()`) pre-fetches them.
- `HF_HUB_OFFLINE=1` uses the cache only; without it, `design` raises `RuntimeError` naming `protolens download`
  and `PROTOLENS_HOME`.
- `PROTOLENS_BUNDLE=<dir>` uses a local bundle directory instead.
- `PROTOLENS_COMPILE=1` enables `torch.compile` of the tracer (off by default; needs Triton, cold compile ~120 s).
