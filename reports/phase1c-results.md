# Phase 1C Detector-Level Removal Pilot — Results

## Status and interpretation

**Gate R was not met:** the real-detector clean alert rate was 34.4%, not the
registered maximum of 5%. The removal rate is not interpretable as performance
at the target false-alarm budget.

The three preregistered stages were run once, in order, on the 23 official-val
scenes available in nuScenes Part 1: six calibration scenes followed by 17
holdout scenes. The pilot is exploratory and inconclusive. The calibration
operating point did not transfer to clean holdout (34.4% alerts, against the
registered 5% budget), and only five holdout scenes contained an eligible
attack target. These results do not establish useful or validated attack
detection.

The protocol and runner were committed before inference as `b8d7f36`.
Calibration was committed separately as `c022730`; clean holdout was committed
before the removal replay as `10f8e34`. No stage was rerun. Raw nuScenes files
remain outside the repository. The removal output SHA-256 is
`E70721AFA1E03C84A90C11418FD6DBD54169DAC9954634A594A4410588409294`.

## Frozen calibration

The cutoff was selected on six calibration scenes from six radar-checkable
eligible object-keyframes. All six had matched detector boxes, so there were
zero clean misses in this small calibration subset. The registered largest
integer cutoff satisfying the 5% budget was therefore **87,980 LiDAR points**.
This is a mechanically reproducible threshold, but it is weakly identified:
the calibration sample was tiny and contained no radar-checkable detector
misses.

| Measure | Result |
|---|---:|
| Radar-checkable calibration object-keyframes | 6 |
| Detector misses / baseline clean alerts | 0 / 6 |
| Frozen point-count cutoff | 87,980 |
| Calibration alert rate | 0% |

## Clean holdout

On the 17 holdout scenes, the frozen cutoff produced the same alerts as the
baseline radar-supported detector-miss rule. It therefore did not reduce
natural-miss alarms. Scene-level uncertainty is broad, and the 17 scenes are
from one archive part rather than an independent full trainval evaluation.

| Measure | Result |
|---|---:|
| Radar-checkable eligible object-keyframes | 32 |
| Baseline clean alerts | 11 / 32 (34.4%) |
| Frozen-cutoff clean alerts | 11 / 32 (34.4%) |
| Frozen-cutoff alarm episodes | 8 |
| Scene-minutes | 5.462 |
| Alarm episodes per scene-minute | 1.465 |
| Unclustered Wilson 95% interval for alert rate | 20.4–51.7% |
| Scene-bootstrap 95% interval for alert rate | 0–52.6% |

This holdout result is substantially above the registered 5% clean false-alarm
target. The attack results below must not be interpreted as detection at a
5% false-alarm operating point. The 11 clean alerts merged into eight
one-second episodes, so episode grouping did not bring the nuisance rate near
budget. The pattern is consistent with persistent natural detector misses,
which are absent from the Phase 1B GT-track simulation. This pilot did not
compare a separate N-of-M or persistence filter, nor formally estimate
temporal autocorrelation. The unclustered Wilson interval ignores scene
clustering; the scene-bootstrap interval remains the appropriate uncertainty
summary for this split.

## Paired LiDAR-removal intervention

Targets were selected without detector or radar outcomes, with at most one
eligible target per holdout scene. Five scenes had a target satisfying the
minimum keyframe rule; the other 12 had no eligible target. All five selected
targets had usable ten-sweep inputs. Point removal ran for the registered
duration, with earlier sweep history preserved.

| Measure | Result |
|---|---:|
| Holdout scenes | 17 |
| Scenes without an eligible target | 12 |
| Selected and completed attack targets | 5 |
| Radar-checkable by the 1 s deadline | 2 / 5 |
| End-to-end alerts | 2 / 5 (40%) |
| Conditional alerts among checkable targets | 2 / 2 (100%) |
| End-to-end scene-bootstrap 95% interval | 0–80% (5 scenes) |
| Total points removed in the selected interventions | 90,029 |

The conditional estimate uses only two scenes and is not informative. Both
checkable detections occurred in distinct scenes; the other three selected
targets were uncheckable by the deadline and count as end-to-end misses.
Uncheckable scenes are not converted into sensor-visible evidence. The frozen
point-count rule produced the same two detections as the baseline rule, so
this pilot shows no measured detection gain from that added cue.

## Execution record and limitations

The removal stage wrote a valid JSON result, then exited non-zero while printing
its summary: the logger indexed the calibration cutoff as an object even though
the removal stage stores the already-frozen cutoff as an integer. The output
was validated by its stage/provenance hashes and was **not rerun**. A
reporting-only fix was made afterward on 2026-12-21 in commit `c867c50` and
covered by a focused test; it does not alter the saved result or any inference.

The result is an offline, GT-attributed point-removal intervention. Ground
truth supplies target selection, radar attribution, and point-count location;
the trial does not measure an operational sensor-only unmatched-radar alarm.
The high holdout clean alert rate, six-object calibration denominator, five
attack trials, and two checkable trials dominate interpretation. Treat the
numbers as a pipeline/coverage observation, not feasibility evidence or a
detection-performance claim.

Machine-readable stages:

- [Frozen calibration](./phase1c-calibration-clean.json)
- [Clean holdout](./phase1c-holdout-clean.json)
- [Removal intervention](./phase1c-holdout-removal.json)
- [Preregistration](./phase1c-preregistration.md)
