# Benchmarks

Sealed test, 247 queries: operating points of held-out lenses and a log-spaced grid over F/0.95-16 and half field
2-80 degrees. The shipped `standard` configuration (polish 200, finalize 60, Levenberg-Marquardt on the best 2), mean of
two sampling seeds. Measured with version 1.0; not repeated since the CPU kernels were added.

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

One CPU thread, `n = 8`, 50 mm focal length, wall seconds. Versions were run in alternation on a laptop busy with other
work, so compare the columns rather than the absolute times (1.1.0 took 25-27 s and 96-100 s on the same requests when
nothing else was running). The current version was run before and after 1.1.0; both times are given.

| tier | request | 1.1.0 | current |
|---|---|---|---|
| `fast` | F/2.8, 20 deg | 89.5 | 8.0, 5.5 |
| `fast` | F/4, 10 deg | 83.7 | 8.2, 6.5 |
| `fast` | F/2, 30 deg | 69.9 | 7.5, 5.3 |
| `fast` | F/5.6, 45 deg | 75.9 | 10.2, 6.5 |
| `fast` | F/2.8, 20 deg, first call in a process | 81.7 | 21.0, 13.0 |
| `standard` | F/2.8, 20 deg | 275.7 | 10.9, 14.1 |
| `standard` | F/4, 10 deg, first call in a process | 294.1 | 24.0, 24.1 |

The first call after installing also compiles the CPU kernels, about 20 s more (`protolens download` does it ahead of
time). The `fast` tier is a quick preview; no quality gates are claimed for it.
