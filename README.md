# Doppler-Anchored LiDAR–Radar Integrity Study

[![Python 3.8](https://img.shields.io/badge/Python-3.8-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![NumPy 1.18.5](https://img.shields.io/badge/NumPy-1.18.5-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![SciPy 1.4.1](https://img.shields.io/badge/SciPy-1.4.1-8CAAE6?logo=scipy&logoColor=white)](https://scipy.org/)
[![PyTorch 1.10.0](https://img.shields.io/badge/PyTorch-1.10.0%2Bcu113-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![nuScenes mini](<https://img.shields.io/badge/Dataset-nuScenes%20mini-orange>)](https://www.nuscenes.org/nuscenes)
[![OpenPCDet 0.5.2](<https://img.shields.io/badge/Detector-OpenPCDet%200.5.2-blue>)](https://github.com/open-mmlab/OpenPCDet)

**A preregistered research-engineering study of LiDAR integrity checks using automotive radar.**

## Project overview

LiDAR provides 3D scene geometry, while automotive radar contributes radial
velocity measurements for moving objects. This project studies how their
complementary measurements can support integrity monitoring for object
injection and removal.

The repository includes nuScenes radar/LiDAR analysis, seeded LiDAR attack
injections, temporal-monitor prototypes, and a PointPillars removal pilot.
Its experiments measure Doppler-motion agreement, radar coverage, clean
operating behavior, and responses to controlled changes in LiDAR point clouds.

## Problem statement

LiDAR perception can be affected by changes to a point cloud, including
injected or removed points. Automotive radar provides a complementary motion
measurement, but its usefulness for an integrity check depends on whether a
radar return can be associated with the object and whether the resulting
monitor can distinguish altered inputs from normal sensor and detector
behavior. This study measures those conditions using nuScenes data and
controlled LiDAR interventions.

## Research questions

1. **RQ1 — Motion agreement:** How closely do associated radar Doppler
   measurements agree with the expected radial motion of moving vehicles?
2. **RQ2 — Observation coverage:** How often is a forward, moving vehicle
   radar-checkable, and how does coverage vary with radar sweep accumulation?
3. **RQ3 — Monitor behavior:** What clean-alert and attack-response outcomes
   occur for controlled LiDAR changes in track-based simulations and a
   pretrained-detector pilot?

## How the project works

1. **Load and align sensor data.** Read nuScenes metadata, radar sweeps, and
   (for attack and detector experiments) LiDAR point clouds. Use sensor
   calibration and ego poses to express measurements in a common frame.
2. **Measure motion agreement and coverage.** Associate radar returns with
   vehicle reference boxes, compare measured Doppler with expected radial
   motion, and record where radar provides a usable observation.
3. **Create controlled attack inputs.** Apply deterministic phantom-injection,
   point-removal, or relocation changes to LiDAR data. Clean and modified
   inputs can then be compared using the same processing path.
4. **Evaluate monitor behavior.** Report clean alerts, attack outcomes,
   checkability, and temporal alarm episodes on fixed scene splits. The
   detector-level removal pilot uses a pretrained PointPillars model and
   ground-truth boxes for controlled target selection and attribution.

## Results at a glance

| Experiment                  | Measured result                                                                                                                                                             |
| --------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Doppler-motion agreement    | Across 6,846 associated moving object-scans, median absolute residual was **0.294 m/s**, versus **6.58 m/s** for a zero-velocity baseline; **r = 0.992**. |
| Radar coverage              | **22.7%** of forward, within-50 m vehicle observations were checkable (scene-bootstrap 95% CI **18.5–27.2%**).                                                 |
| GT-track removal simulation | **5/21** removals flagged overall and **5/12** among checkable cases; the five detections were in one scene. The 0 m margin sensitivity was **0/21**.     |
| Real-detector clean holdout | **11/32 observations (34.4%)** alerted against the registered **5%** target; alerts grouped into 8 episodes (1.465 per scene-minute).                           |
| Point-removal pilot         | **2/5** selected targets alerted (**2/2** radar-checkable); 12 of 17 holdout scenes had no eligible target.                                                     |

![Selected results for Doppler agreement, radar coverage, clean alerts, and the point-removal pilot](./reports/results-summary.svg)

These results provide reproducible measurements of radar coverage, motion
agreement, attack-injection effects, and clean-holdout behavior. See the
[research-engineering summary](./reports/cv-research-engineering-summary.md) for methods,
denominators, and detailed results.

## Quick start

The following command reproduces the headline nuScenes mini Doppler analysis.
It requires the nuScenes mini dataset files described below.

```powershell
py -3.8 -m venv .venv
& .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
$env:PYTHONPATH = (Resolve-Path 'src').Path
$env:NUSCENES_MINI_ROOT = 'D:\datasets\nuscenes'

python -m doppler_anchored.nuscenes_mini `
  --root $env:NUSCENES_MINI_ROOT `
  --output 'reports\nuscenes-mini-doppler-results.json'
```

The analysis uses fixed scene-selection and bootstrap seeds. A clean clone of
implementation commit `a8a8e704b2fa7995798faada6fdfe307f9f4bc1d` reproduced
the committed headline report byte-for-byte with CPython 3.8.10, NumPy 1.18.5,
and SciPy 1.4.1.

## Dataset setup

Obtain nuScenes under its
[terms of use](https://www.nuscenes.org/terms-of-use) and keep the data outside
the source checkout. Set `NUSCENES_MINI_ROOT` to the extracted dataset root.
The headline Doppler analysis uses metadata plus radar keyframes and sweeps.
Attack and detector experiments also use `samples/LIDAR_TOP/`.

```text
<nuscenes-mini-root>/
├── v1.0-mini/
│   ├── category.json
│   ├── calibrated_sensor.json
│   ├── ego_pose.json
│   ├── instance.json
│   ├── sample.json
│   ├── sample_annotation.json
│   ├── sample_data.json
│   ├── scene.json
│   └── sensor.json
├── samples/
│   ├── LIDAR_TOP/
│   └── RADAR_{FRONT,FRONT_LEFT,FRONT_RIGHT,BACK_LEFT,BACK_RIGHT}/
└── sweeps/
    └── RADAR_{FRONT,FRONT_LEFT,FRONT_RIGHT,BACK_LEFT,BACK_RIGHT}/
```

## Reproducing the experiments

### Radar coverage across sweep windows

```powershell
python experiments\radar_coverage\sweep_accumulation.py `
  --dataset-root 'D:\datasets\nuscenes' `
  --output reports\nuscenes-mini-sweep-accumulation.json `
  --preregistration reports\phase1b-sweep-accumulation-preregistration.md
```

See the [sweep-window results](./reports/phase1b-sweep-accumulation-report.md)
for coverage by window, return filter, scene split, and association margin.

### Seeded LiDAR attack inputs

The attack library supports deterministic point injection, point removal, and
object relocation:

```python
from doppler_anchored.attacks import apply_lidar_attack

attacked = apply_lidar_attack(
    original_points,
    level="A1",
    mode="inject",
    center_xyz_m=(20.0, 0.0, 1.0),
    dimensions_xyz_m=(4.0, 2.0, 1.5),
    point_count=100,
    seed=0,
)
```

Generate a synthetic attack report without loading a dataset:

```powershell
$env:PYTHONPATH = 'E:\GitHub\Doppler-Anchored\src'
python -m doppler_anchored.attacks `
  --level A1 --mode inject --point-count 100 --seed 0 `
  --output 'E:\GitHub\Doppler-Anchored\reports\a1-synthetic-smoke.json'
```

### Detector and monitor experiments

An optional Docker smoke test runs one real LiDAR frame through the pretrained
PointPillars model and records runtime and memory:

```powershell
$env:NUSCENES_MINI_ROOT = 'D:\datasets\nuscenes'
.\experiments\detector_smoke\run-smoke.ps1
```

The detector-level removal pilot and its frozen protocol are documented in
[the experiment report](./reports/phase1c-results.md) and
[preregistration](./reports/phase1c-preregistration.md). The report includes
the calibration and holdout outputs, scene eligibility, checkability, and
alarm counts.

## Project structure

```text
Doppler-Anchored/
├── experiments/
│   ├── detector_smoke/      # Pretrained-model runtime smoke test
│   ├── radar_coverage/      # Association and sweep-window analyses
│   ├── removal_monitor/     # Clean and point-removal monitor runs
│   ├── scene_mapping/       # Dataset scene and split utilities
│   └── README.md            # Experiment workflow
├── reports/                 # Protocols, results, figures, and summaries
├── src/doppler_anchored/    # Sensor, monitor, and attack modules
├── tests/                   # Unit and data-adapter tests
├── requirements.txt
└── README.md
```

See [experiments/README.md](./experiments/README.md) for the unified experiment
overview and run order.

## Tests

From PowerShell:

```powershell
$env:PYTHONPATH = 'E:\GitHub\Doppler-Anchored\src'
python -m unittest discover -s 'E:\GitHub\Doppler-Anchored\tests' -v
```
### License
MIT License.
