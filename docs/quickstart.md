# Quickstart

## Install

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU-only machines
pip install protolens
protolens download                                                    # optional: fetch the weights and compile now
```

## First design

```python
import protolens

candidates = protolens.design(2.8, 20.0, 50.0, n=8)   # F/#, half field of view (deg), focal length (mm)
for c in candidates:
    m = c.metrics
    print(c.n_elements, c.glasses, f"spot {m['rms_spot_um']:.1f} um, track {m['ttl_mm']:.1f} mm")
```

`design` returns up to `n` valid designs, best first. Each `Candidate` holds an Optiland `Optic` (`c.optic`), metrics
computed with Optiland at your focal length, flags and the glass names. Fewer than `n` can come back; if none is valid
`protolens.StartingPointError` explains which constraint failed most.

## Preview, then standard

```python
quick = protolens.design(2.8, 20.0, 50.0, effort="fast")      # 5-10 s on one CPU thread
final = protolens.design(2.8, 20.0, 50.0, effort="standard")  # default, 11-14 s
```

`fast` is a preview. `standard` polishes harder and refines the best designs with Levenberg-Marquardt.

## Constraints

```python
protolens.design(2.8, 20.0, 50.0, max_ttl=70.0, min_bfd=8.0)           # mm
protolens.design(2.8, 20.0, 50.0, n_elements=(4, 6))                   # element count range
protolens.design(2.8, 20.0, 50.0, catalogs=["schott", "ohara"])        # glass catalogs
```

## Use the result in Optiland

```python
optic = candidates[0].optic
optic.draw()
```

The `Optic` is built under the Optiland backend that is active when you call `design`; `design` does not change it.

## Command line

```bash
protolens design --fno 2.8 --hfov 20 --efl 50 --out designs   # one Optiland JSON file per design
protolens info
```

## Offline use

`protolens download` once, then set `HF_HUB_OFFLINE=1`. `PROTOLENS_HOME` moves the cache;
`PROTOLENS_BUNDLE=<dir>` points at a bundle directory.
