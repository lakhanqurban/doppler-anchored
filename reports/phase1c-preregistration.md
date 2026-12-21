# Phase 1C Detector-Level Removal Pilot

## Status and scope

**Pre-registered 2026-12-21; no Phase 1C detector replay or holdout result has
been inspected.** This pilot evaluates a data-level LiDAR point-removal
intervention with the frozen OpenPCDet PointPillars checkpoint. It is a
feasibility study on the Part 1 subset, not a deployable alarm evaluation or a
claim of attack-detection performance.

The public checkpoint was trained on official nuScenes train scenes. All
calibration and evaluation scenes below are selected from the official full
`val` split, avoiding the known train/mini overlap.

## Scene split

The available Part 1 subset contains 23 official full-val scenes. Rank scene
names by the ascending SHA-256 digest of
`phase1c-calibration-v1:` + scene name. The first six sorted names are clean
calibration scenes; the other 17 are holdout scenes. This split is determined
only by scene names, before reading detector or attack outputs. The exact
lists are fixed here:

- Calibration: `scene-0015`, `scene-0016`, `scene-0035`, `scene-0038`,
  `scene-0098`, `scene-0102`.
- Holdout: `scene-0003`, `scene-0012`, `scene-0013`, `scene-0014`,
  `scene-0017`, `scene-0018`, `scene-0036`, `scene-0039`, `scene-0092`,
  `scene-0093`, `scene-0094`, `scene-0095`, `scene-0096`, `scene-0097`,
  `scene-0099`, `scene-0100`, `scene-0101`.

Run order is frozen:

1. `calibration-clean`: load only the six calibration scenes, run the clean
   detector, and freeze the point-count threshold in a separate calibration
   record.
2. `holdout-clean`: load only the 17 holdout scenes and evaluate the frozen
   clean operating point.
3. `holdout-removal`: load only the 17 holdout scenes and run the paired
   removal intervention.

Do not run either holdout stage until the calibration result and threshold
have been frozen.

## Detector and population

- Checkpoint/configuration: the existing OpenPCDet nuScenes
  `cbgs_pp_multihead` PointPillars checkpoint and YAML configuration.
- OpenPCDet version: `v0.5.2`; checkpoint SHA-256:
  `0D241EDCFC089A1D1901C2747EA9CB8CB3EEC80C9E86A551727AC526E063E77D`.
  Configuration SHA-256:
  `1F628098208D1619D9373AB8FF90904A4E3582227D5676EA9EF5A94530848DAD`.
  The container uses NumPy `1.23.5` and PyTorch `1.10.0+cu113`; the runner
  rejects mismatched versions, checkpoint, or configuration.
- Use the checkpoint's ten most recent LiDAR sweeps, batch size 1, and the
  established mixed-precision inference path.
- Detector score threshold: `0.3`, unchanged from Gate D.
- Vehicle match: same detector class and horizontal LiDAR-frame center
  distance at most `2.0 m`, one-to-one greedy matching in descending detector
  score order. No radar field participates in detector matching.
- Supported GT classes: car, truck, bus, trailer, and construction vehicle.
- Eligible targets: annotation-derived horizontal speed at least `2 m/s`,
  center in `0 < range <= 50 m`, LiDAR-frame `x > 0`, and absolute azimuth at
  most `45 degrees`.
- Radar-checkable: at least one default-state-filtered radar return with
  absolute ego-compensated radial speed at least `1 m/s`, within `0.75 s` of
  the LiDAR keyframe, and within `1.0 m` of the interpolated oriented 3D GT box.
  Keep `invalid_state == 0`, `dyn_prop in 0..6`, and `ambig_state == 3`.
  Association is position-only; Doppler is used only for the frozen moving
  return filter.
- Count LiDAR points inside the interpolated GT box across the detector's
  ten-sweep input. This GT-conditioned count is an offline diagnostic, not a
  deployable sensor-only feature.

## Clean calibration and fixed operating point

For each eligible object-keyframe, record radar checkability, detector match,
and ten-sweep LiDAR point count. The baseline alert is a radar-checkable GT
target without a matching detector box. The amended alert additionally
requires the ten-sweep point count to be no greater than the calibrated
integer cutoff.

Choose the **largest non-negative point-count cutoff** whose calibration
alert rate is at most 5% among radar-checkable eligible object-keyframes. If
no non-negative cutoff satisfies the budget, freeze `-1`, which disables the
amended alert. The numerator, denominator, cutoff, baseline rate, and amended
rate must be saved before either holdout stage. Never retune on holdout.

Report raw event counts and rates, plus alarm episodes per scene-minute. Merge
alerts for the same GT instance when their timestamps are no more than `1.0 s`
apart. A clean alert in the GT-conditioned population is a natural-miss
nuisance, not proof of an attack.

## Removal intervention

- Select at most one target instance per holdout scene by the stable
  `phase1c-target-v1:` SHA-256 ranking among instances with at least three
  eligible keyframes. Target selection does not use radar coverage, detector
  output, point counts, or attack outcomes.
- Start the sustained removal at the selected target's first eligible
  keyframe. For each detector input during the next `2.0 s`, delete LiDAR
  returns inside the target's interpolated oriented GT box only when the raw
  sweep timestamp is at or after attack onset. Earlier history remains intact.
  This models a causal sustained removal and lets the ten-sweep history clear
  naturally; do not retroactively alter pre-onset sweeps.
- Keep all other LiDAR points unchanged. Do not alter radar data.
- An alert requires a radar-checkable target, no matched detector box, and
  point count at or below the frozen cutoff. Detection latency is at most
  `1.0 s` from attack onset.
- Report the paired clean and attacked outcomes, removed-point counts,
  detector recall change, alert counts, latency, range/speed breakdowns, and
  scene-bootstrap 95% intervals.
- Report both the conditional rate on targets with radar evidence and the
  end-to-end rate over all selected attacks, counting uncheckable attacks as
  misses. With one target per scene, scene is the resampling unit.

## Interpretation limits

The alarm's target location, radar attribution, and point count use GT boxes.
Therefore this is an **oracle-attributed offline intervention**, not an
end-to-end operational monitor. The point-count cue can be evaded by replacing
removed points with plausible background points, and the radar association can
be confused by ghosts or multipath. This pilot does not identify ghost versus
multipath causes or measure a sensor-only unmatched-radar false-alarm rate.
Results on one 85-scene part and one
selected target per holdout scene are feasibility evidence only. Report
negative and uncheckable cases prominently; do not describe the result as
validated attack detection.
