# Benchmarks

Sealed test, 247 queries: operating points of held-out lenses and a log-spaced grid over F/0.95-16 and half field
2-80 degrees. The shipped `standard` configuration (polish 200, finalize 60, Levenberg-Marquardt on the best 2), mean of
two sampling seeds.

| metric | result | gate |
|---|---|---|
| held-out success | 0.976 | >= 0.95 |
| grid any valid | 0.980 | >= 0.95 |
| grid valid@n | 0.675 | >= 0.65 |
| grid raw valid | 0.430 | >= 0.40 |
| held-out median best q (Airy radii) | 5.42 | <= 5.58 |
| near-duplicates among returned designs | 0 of 5,708 valid candidates | 0 |

Definitions are in [../MODEL_CARD.md](../MODEL_CARD.md). `best q` is the worst-field RMS spot radius of the best
returned design in Airy radii at 100 mm focal length (lower is better).

## Latency

One CPU thread, `n = 8`, 50 mm focal length, warm unless noted.

| tier | warm | first call in a process |
|---|---|---|
| `fast` | 25-27 s | 35 s |
| `standard` | 96-100 s | 107 s |

Add 2.4-3.1 s for `import protolens`. More CPU threads do not help. The `fast` tier is a quick preview; no quality
gates are claimed for it.
