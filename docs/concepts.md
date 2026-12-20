# Concepts

**Representation.** A lens is a fixed grid of 40 surface slots: 19 in front of the stop, the stop, and 20 behind it.
Each slot holds a curvature, a thickness, and, if the surface is followed by glass, the refractive index and
dispersion of that glass. Everything is expressed at unit focal length; `design` scales the result to your focal length.

**Topology prior.** An autoregressive transformer writes the surface sequence (air or glass after each surface) for the
requested F-number and field. Sequences that are not a valid lens layout are redrawn.

**Flow model.** A conditional flow-matching transformer turns noise into curvatures, thicknesses and glass properties
for that sequence. It is conditioned on F-number, half field, element count, a requested quality and an optional track
length, and uses classifier-free guidance on quality. During the second half of the integration the gradient of a
differentiable physics merit nudges the sample towards the requested focal length and back focal distance.

**Polish.** All candidates are polished together with a batched, differentiable ray tracer: Adam on the spot size under
geometric and glass constraints, snap to catalog glasses, a short finalize pass, and (standard tier) Levenberg-Marquardt
on the best designs. Constraints `max_ttl` and `min_bfd` get an additional rescue pass.

**Selection.** Candidates must pass hard validity checks. They are ranked by worst-field spot size with a mild penalty
for tracks that are long for the field of view, then thinned by farthest-point selection so that the returned set is
diverse. A Bloom filter drops designs that repeat a training design.

**Metrics.** Reported with Optiland on the returned prescription: RMS spot radius, RMS wavefront error, Strehl
estimate, focal length, F-number, track length, back focal distance and distortion. See [api.md](api.md).
