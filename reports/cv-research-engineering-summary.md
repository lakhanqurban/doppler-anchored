# Doppler-Anchored: CV Research-Engineering Summary

## Status

This repository is a reproducible feasibility artifact for a LiDAR integrity
monitor using automotive radar corroboration. It is not a validated,
deployment-ready defense or a paper-scale benchmark study. The Doppler physics
analysis uses nuScenes mini. A separately authorized Part 1 official-val
detector/removal pilot is also complete; its threshold failed to transfer to
clean holdout and its small removal results are exploratory and inconclusive.
Raw trainval data remain external to the repository.

## CV line

> Built a pre-registered LiDAR–radar consistency and attack-injection study on nuScenes, reporting negative results on removal detection and a radar-coverage analysis.

## Threat model and scope

The implemented injection library models LiDAR-only A1 phantom injection and
A2 object removal/relocation. The radar streams remain unchanged. The replay
uses simulator-known attack regions, and the A2 source target can use
ground-truth supported-vehicle annotations. These are oracle-assisted
diagnostics, not realistic attacker targeting or deployable attack detection.
Physical radar attacks, coordinated A4 attacks, and defense-aware A3 attacks
are out of scope.

## Evidence

### Doppler feasibility

The nuScenes mini audit processed 404 samples and 13,234 radar scans from 10
scenes. For 6,846 associated, moving and radially observable object-scans,
the median absolute residual was 0.294 m/s, compared with 6.58 m/s for the
paired zero-velocity baseline: a 95.5% reduction (scene-bootstrap 95% CI
93.0–96.9%) and Pearson correlation 0.992 (95% CI 0.984–0.996). The
relationship persists across broad radial-speed bins, but uses oracle
annotation tracks and does not establish an alarm threshold.

Coverage is the key limitation: only 22.7% of forward, within-50 m labeled
vehicle scans were checkable (scene-bootstrap 95% CI 18.5–27.2%). In the
moving/radially observable stratum, checkability was 28.8%. A missing radar
return is therefore not reliable evidence of a phantom. Static phantoms can
evade the motion check; the motion evidence applies only to checkable moving
tracks.

### Attack and monitor pilot

The scene-disjoint replay used six calibration and four holdout scenes. Its
candidate-level presence rules were not calibrated to a frozen 5% false-alarm
operating point:

- **A1 phantom injection (100 points/frame):** 123/162 holdout attack frames
  alarmed versus 23/162 paired clean frames; 112 attack alarms were new
  unsupported candidates. The clean calibration alarm rate was already
  16/242 (6.6%), above the nominal 5% target.
- **A2 removal:** on radar-visible holdout source frames, 57/143 attack
  frames alarmed versus 30/143 clean frames. The 27/27 attack-attributable
  detections apply only to the restricted subset where a clean LiDAR candidate
  and radar support both existed. Nineteen of 162 holdout frames had no
  eligible radar view; the clean calibration alarm rate was 69/209 (33.0%).
- **A2 relocation:** the source result matches removal. At the destination,
  78/162 attack frames alarmed versus 36/162 clean frames; the clean
  calibration rate was 31/242 (12.8%).

These conditional oracle-ROI results have high clean nuisance rates and do
not demonstrate useful detection at fixed false-alarm rate. The clean
presence model improved Brier/log loss over its range-only baseline
(0.133/0.425 versus 0.152/0.483), but the selected policy under the configured
1 episode/hour budget raised zero alarms. Radar-to-LiDAR detection of a moving
radar return with no LiDAR track remains a separate, unevaluated end-to-end
direction.

### Phase 1B track-level replay — exploratory and inconclusive

The later GT-track removal simulation is not LiDAR point removal or a real
detector evaluation. After a disclosed change to the validation window-gap
tolerance, it detected 5/21 injected tracks overall and 5/12 checkable tracks;
all five detections occurred in one of four scenes. At the 0 m margin
sensitivity it detected 0/21 overall. This is exploratory and inconclusive:
it shows only that the pipeline ran end-to-end, not that the approach is
feasible. The initial validation run had zero eligible trials and is retained
alongside the amended output in the
[execution log](../Doppler-Anchored%204%20GB%20GPU%20Research%20Extension%20Plan.md).

**Real-detector contrast (Phase 1C):** the 1B simulation deletes GT tracks and
therefore has no natural detector misses. With a pretrained detector, the
radar-without-detection rule instead raised 11/32 clean alerts (34.4%) against
a 5% budget; grouping alerts into one-second episodes reduced 11 observations
to eight episodes, still 1.465 episodes per scene-minute. The misses appear
temporally clustered, consistent with the earlier concern, but this pilot did
not formally estimate autocorrelation or compare a separate N-of-M filter.
Removal detection could not be assessed defensibly: only five scenes supplied
eligible targets, and just two were radar-checkable by the deadline. The
[Phase 1C results](./phase1c-results.md) document the complete counts and
limitations.

### Phase 1B.1 sweep accumulation — coverage only

A preregistered causal-window study evaluated the same 344 GT object-keyframes
across the latest radar timestamp group and trailing 0.25, 0.5, 1, and 2 s
windows. With state and radial-speed filters and a 1 m box-surface margin,
geometric association rose from 4/228 (1.8%) to 129/228 (56.6%) on official
train and from 11/116 (9.5%) to 86/116 (74.1%) on official val. The 2 s
scene-bootstrap intervals are 39.6-74.1% and 9.1-94.6%; one val scene has no
eligible object-keyframes. This is not evidence that returns originate from
the GT object or that attacks are detected. Scene-level coverage varies
substantially. The first run's invalid val intervals were preserved and
corrected in a documented second run; see the
[study report](./phase1b-sweep-accumulation-report.md).

### Phase 1C detector-level removal — exploratory and inconclusive

The frozen cutoff of 87,980 points was selected from only six
radar-checkable calibration object-keyframes with no detector misses. On the
17-scene holdout, the rule produced 11/32 clean alerts (34.4%), well above its
registered 5% target, and did not reduce the baseline alert count. The paired
removal intervention had eligible targets in only five scenes: 2/5 were
alerted overall and 2/2 were checkable by the one-second deadline; the other
three were uncheckable and counted as end-to-end misses. Twelve holdout scenes
had no eligible target. With only two checkable attacks and a failed clean
operating point, this is not evidence of useful attack detection. The protocol,
per-stage outputs, and caveats are in the
[Phase 1C result report](./phase1c-results.md).

## Dataset disposition

K-Radar Sequence 1 was attempted, but its Doppler convention and calibration
remain unresolved. It is excluded from all claims; no further K-Radar
investigation or acquisition is planned. The sequence is normal weather and
does not support weather claims. A read-only inspection of the authenticated
nuScenes download listing verified trainval archive sizes and separate
sensor-modality options, including a LiDAR/radar-only candidate that avoids
camera files. The user confirmed non-commercial use under the official terms.
The approved metadata + Part 1 radar-only mapping acquisition matched all
16,880 radar keyframes to 85 scenes (62 official train, 23 official val).
Part 1 LiDAR was separately approved, downloaded, extracted, and used only for
the bounded Phase 1C official-val pilot. No additional parts were acquired.
See the [Phase 3 feasibility report](./phase3-data-feasibility.md).

## Reproduction and validation

Use existing nuScenes mini files stored outside the code checkout, and set
`NUSCENES_MINI_ROOT` to their dataset root. From PowerShell:

```powershell
$env:PYTHONPATH = (Resolve-Path 'src').Path
$env:NUSCENES_MINI_ROOT = 'D:\datasets\nuscenes'
python -m doppler_anchored.nuscenes_mini `
  --root $env:NUSCENES_MINI_ROOT `
  --output 'reports\nuscenes-mini-preregistered-gate1.json'

python -m doppler_anchored.nuscenes_attack_monitor `
  --root $env:NUSCENES_MINI_ROOT `
  --level A1 --mode inject `
  --output 'reports\nuscenes-mini-a1-radar-corroboration.json'

python -m doppler_anchored.nuscenes_attack_monitor `
  --root $env:NUSCENES_MINI_ROOT `
  --level A2 --mode remove --target-policy supported_vehicle_oracle `
  --output 'reports\nuscenes-mini-a2-remove-radar-corroboration.json'

python -m doppler_anchored.nuscenes_attack_monitor `
  --root $env:NUSCENES_MINI_ROOT `
  --level A2 --mode relocate --target-policy supported_vehicle_oracle `
  --output 'reports\nuscenes-mini-a2-relocate-radar-corroboration.json'

python -m unittest discover `
  -s 'E:\GitHub\Doppler-Anchored\tests' -v
```

The repository test suite is **119 tests**. This count is a software sanity
check, not evidence that the scientific hypotheses or attack conclusions are
correct. The principal machine-readable
results are the [preregistered Gate 1 audit](./nuscenes-mini-preregistered-gate1.json),
[A1 replay](./nuscenes-mini-a1-radar-corroboration.json),
[A2 removal replay](./nuscenes-mini-a2-remove-radar-corroboration.json), and
[A2 relocation replay](./nuscenes-mini-a2-relocate-radar-corroboration.json).

## Claims this artifact supports

- A reproducible nuScenes-mini analysis and seeded LiDAR attack-injection
  pipeline.
- Doppler consistency evidence for a restricted subset of checkable moving
  tracks, with scene-level uncertainty reported.
- Explicit coverage, nuisance-alarm, and evasion limitations, including
  negative results.

It does **not** support claims of generalization, calibrated fixed-FPR attack
detection, static-phantom detection, weather robustness, radar-to-LiDAR
removal performance, or superiority to ADoPT/3D-TC2.
