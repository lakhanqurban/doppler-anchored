# Experiments

The experiments form one workflow: map the data, measure radar coverage,
generate controlled LiDAR inputs, then evaluate detector and monitor behavior.
Folders are named by purpose rather than project phase. Protocols and results
remain in the top-level `reports/` directory.

## Workflow

1. **Scene mapping** — `scene_mapping/map_part_scenes.py` maps nuScenes archive
   parts to the official train/validation scene lists.
2. **Radar coverage** — `radar_coverage/track_simulation.py` provides shared
   track and radar utilities; `radar_coverage/sweep_accumulation.py` measures
   checkability across causal radar windows.
3. **Detector smoke test** — `detector_smoke/` builds the pinned OpenPCDet
   environment and runs a real LiDAR frame through PointPillars.
4. **Removal monitor** — `removal_monitor/` contains the frozen protocol and
   detector-level point-removal runner. It reuses scene mapping, radar
   coverage, and detector utilities.
5. **Attack input generation** — reusable seeded LiDAR injection, removal, and
   relocation functions live in `src/doppler_anchored/attacks.py`.

## Directory map

- `scene_mapping/` — nuScenes archive-to-scene split mapping.
- `radar_coverage/` — sweep-window analysis and shared track simulation.
- `detector_smoke/` — Dockerfile, runtime runner, and detector helpers.
- `removal_monitor/` — removal protocol and PointPillars experiment runner.

Run commands from the repository root. See the root [README](../README.md)
for dataset setup and quick-start commands; experiment-specific protocols and
results are linked from `reports/`.
