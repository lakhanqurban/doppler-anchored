# Phase 1B.1 Radar-Sweep Accumulation Coverage

## Result in brief

The preregistered coverage study ran on the existing nuScenes mini data after
the protocol and runner were committed. It contains 344 eligible GT
object-keyframes: 228 from six official-full-train scenes and 116 from four
official-full-val scenes. `scene-0103` contributes zero eligible
object-keyframes.

At the fixed 1.0 m oriented-box margin, with the frozen radar-state filters
and the additional absolute 1.0 m/s radial-speed gate, cumulative trailing
windows increased geometric association coverage:

| Split | Latest causal group | 0.25 s | 0.50 s | 1.00 s | 2.00 s |
|---|---:|---:|---:|---:|---:|
| Official full train | 4/228 (1.8%) | 58/228 (25.4%) | 80/228 (35.1%) | 112/228 (49.1%) | 129/228 (56.6%) |
| Official full val | 11/116 (9.5%) | 47/116 (40.5%) | 65/116 (56.0%) | 82/116 (70.7%) | 86/116 (74.1%) |

These are coverage measurements, not attack-detection rates. A point inside a
GT box margin is not proven to originate from that vehicle. The val result is
especially uncertain: it has only four scenes, one with no eligible
object-keyframes, and the per-scene results vary sharply.

## Primary result and uncertainty

The scene-bootstrap 95% percentile interval for 2.00 s, 1.0 m,
state-plus-radial-speed-filtered coverage is:

- Official full train: 129/228 (56.6%), 39.6%-74.1%.
- Official full val: 86/116 (74.1%), 9.1%-94.6%.

Intervals use 10,000 scene resamples with NumPy `default_rng(0)`. For val, 44
resamples contained only `scene-0103`, which had no eligible observations.
Those undefined zero-denominator replicates were excluded from the percentile
interval and counted. This rule was added in a dated amendment after the
first output exposed the issue.

At 2.00 s without the radial-speed gate, state-filtered coverage was 173/228
(75.9%) on train and 92/116 (79.3%) on val. The gate therefore materially
reduces measured coverage. At 1.0 m with the gate, the 0 m and 3 m sensitivity
rates were 108/228 (47.4%) and 132/228 (57.9%) on train, and 31/116 (26.7%)
and 93/116 (80.2%) on val.

## Scene-level variation

At 2.00 s, 1.0 m, state-plus-radial-speed-filtered:

| Scene | Eligible | Checkable |
|---|---:|---:|
| `scene-0061` | 14 | 14 |
| `scene-0655` | 3 | 3 |
| `scene-0757` | 41 | 10 |
| `scene-1077` | 108 | 63 |
| `scene-1094` | 23 | 16 |
| `scene-1100` | 39 | 23 |
| `scene-0103` | 0 | 0 |
| `scene-0553` | 56 | 53 |
| `scene-0796` | 49 | 32 |
| `scene-0916` | 11 | 1 |

The aggregate train/val difference should not be read as a generalization
result. The small scene counts and heterogeneity make scene-level estimates
more informative than a pooled point estimate.

## Radar return attrition

Across the six official-full-train scenes, the runner parsed 7,937 radar
sweeps containing 668,556 raw-valid returns; 310,988 remained after the fixed
state filters, and 20,917 remained after the additional radial-speed gate.
Across the four official-full-val scenes, it parsed 5,326 sweeps containing
444,341 raw-valid returns; 208,597 remained after state filters, and 15,183
after the radial-speed gate. These counts precede the common forward/range
region restriction.

The machine-readable result includes every window/filter/margin combination,
scene counts, range and GT-motion strata, per-scene rates, and bootstrap
intervals:
[JSON result](./nuscenes-mini-sweep-accumulation.json).

## Execution audit and limitations

- The first run completed but emitted invalid val bootstrap limits because
  some resamples had zero eligible observations. Its output is preserved at
  [attempt 1](./phase1b-sweep-accumulation-attempt1-invalid-ci.json) and is
  not the accepted result.
- A dated correction excluded and counted those undefined replicates. The
  corrected result is the second invocation; see the frozen
  [preregistration and amendment](./phase1b-sweep-accumulation-preregistration.md).
- The corrected JSON is strict JSON and records the protocol and runner
  hashes. The study implementation and synthetic regression tests were
  committed before data access; the correction was tested and committed
  before the second invocation.
- Runtime: CPython 3.8.10, NumPy 1.18.5, and SciPy 1.4.1. The corrected
  protocol SHA-256 is
  `A34515FA4673DA287822DAC476DC56F05523615B2EE87BC5C84C58E7552C8905`;
  runner SHA-256 is
  `503BE358C72E960FBC9840E4BBA930E089CD9031169A63713FA3A7C370EEF722`;
  corrected result SHA-256 is
  `542AAC0C2FF55B029391BB7BDB9D2383B39AAC42D79AAF2FE7B793E91E602200`.
- This study uses GT boxes, annotation-derived motion, and fixed association
  geometry. It does not evaluate detection, attacks, false alarms, or
  real-time feasibility.
- Mini's ten scenes and the broad val interval do not support deployment or
  generalization claims.
