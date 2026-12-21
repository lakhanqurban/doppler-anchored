"""Measure nuScenes radar checkability across causal sweep windows."""

import argparse
import bisect
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(EXPERIMENT_DIR))

from doppler_anchored.nuscenes import read_nuscenes_radar_pcd
from track_simulation import (
    FORWARD_AZIMUTH_RAD,
    FULL_TRAIN_SCENES,
    FULL_VAL_SCENES,
    MAX_RANGE_M,
    RADAR_KEEP_STATES,
    RADAR_SPEED_MIN_MPS,
    _aligned_box_pose,
    _load_frames,
    _sensor_to_global,
    _track_is_observable,
    _transform_points,
    point_to_box_distances,
)

PREREGISTRATION_PATH = (
    PROJECT_ROOT / "reports" / "phase1b-sweep-accumulation-preregistration.md"
)
WINDOWS_US = {
    "latest_causal_group": None,
    "0.25s": 250_000,
    "0.50s": 500_000,
    "1.00s": 1_000_000,
    "2.00s": 2_000_000,
}
HISTORY_US = 2_000_000
MARGINS_M = (0.0, 1.0, 3.0)
RETURN_VARIANTS = ("raw_valid", "state_filtered", "state_and_radial_speed_filtered")
BOOTSTRAP_REPLICATES = 10_000
BOOTSTRAP_SEED = 0
FLOAT_EPSILON = 1e-9


def _read_json(path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def _group_radar_records(records):
    grouped = {}
    for record in records:
        timestamp_us = int(record["timestamp_microseconds"])
        group = grouped.setdefault(
            timestamp_us,
            {
                "timestamp_microseconds": timestamp_us,
                "channels": set(),
                "sweep_count": 0,
                "positions_global_parts": [],
                "state_valid_parts": [],
                "radial_speed_valid_parts": [],
            },
        )
        group["channels"].add(record["channel"])
        group["sweep_count"] += 1
        group["positions_global_parts"].append(record["positions_global"])
        group["state_valid_parts"].append(record["state_valid"])
        group["radial_speed_valid_parts"].append(record["radial_speed_valid"])

    result = []
    for timestamp_us in sorted(grouped):
        group = grouped[timestamp_us]
        result.append(
            {
                "timestamp_microseconds": timestamp_us,
                "timestamp": timestamp_us / 1_000_000.0,
                "channels": tuple(sorted(group["channels"])),
                "sweep_count": group["sweep_count"],
                "positions_global": np.concatenate(
                    group["positions_global_parts"], axis=0
                ),
                "state_valid": np.concatenate(group["state_valid_parts"]),
                "radial_speed_valid": np.concatenate(
                    group["radial_speed_valid_parts"]
                ),
            }
        )
    return result


def _load_radar_groups(dataset_root, selected_scenes):
    metadata = dataset_root / "v1.0-mini"
    samples = {row["token"]: row for row in _read_json(metadata / "sample.json")}
    scenes = {row["token"]: row["name"] for row in _read_json(metadata / "scene.json")}
    calibrations = {
        row["token"]: row for row in _read_json(metadata / "calibrated_sensor.json")
    }
    sensor_channels = {
        row["token"]: row["channel"] for row in _read_json(metadata / "sensor.json")
    }
    poses = {row["token"]: row for row in _read_json(metadata / "ego_pose.json")}
    records_by_scene = defaultdict(list)

    for record in _read_json(metadata / "sample_data.json"):
        sample = samples.get(record["sample_token"])
        if sample is None:
            raise ValueError("Radar sample_data references an unknown sample")
        scene_name = scenes[sample["scene_token"]]
        if scene_name not in selected_scenes:
            continue
        calibration = calibrations[record["calibrated_sensor_token"]]
        channel = sensor_channels[calibration["sensor_token"]]
        if not channel.startswith("RADAR_"):
            continue

        timestamp_us = int(record["timestamp"])
        returns = read_nuscenes_radar_pcd(
            str(dataset_root / record["filename"]),
            timestamp_seconds=timestamp_us / 1_000_000.0,
            frame_id=channel,
            sigma_mps=0.5,
            keep_states=None,
        )
        if any(
            radar_return.invalid_state is None
            or radar_return.dyn_prop is None
            or radar_return.ambig_state is None
            for radar_return in returns
        ):
            raise ValueError("Radar PCD is missing a state field required by protocol")
        positions_sensor = np.asarray(
            [radar_return.position_xyz_m for radar_return in returns],
            dtype=np.float64,
        ).reshape((-1, 3))
        radial_speed = np.asarray(
            [
                abs(radar_return.measured_radial_velocity_mps)
                for radar_return in returns
            ],
            dtype=np.float64,
        )
        state_valid = np.asarray(
            [
                radar_return.invalid_state == RADAR_KEEP_STATES["invalid_state"][0]
                and radar_return.dyn_prop in RADAR_KEEP_STATES["dyn_prop"]
                and radar_return.ambig_state
                in RADAR_KEEP_STATES["ambig_state"]
                for radar_return in returns
            ],
            dtype=bool,
        )
        radar_to_global = _sensor_to_global(calibration, poses[record["ego_pose_token"]])
        positions_global = _transform_points(positions_sensor, radar_to_global)
        records_by_scene[scene_name].append(
            {
                "timestamp_microseconds": timestamp_us,
                "channel": channel,
                "positions_global": positions_global,
                "state_valid": state_valid,
                "radial_speed_valid": radial_speed >= RADAR_SPEED_MIN_MPS,
            }
        )

    return {
        scene: _group_radar_records(records_by_scene[scene])
        for scene in selected_scenes
    }


def _causal_history(groups, frame_timestamp_us):
    timestamps = [group["timestamp_microseconds"] for group in groups]
    end = bisect.bisect_right(timestamps, frame_timestamp_us)
    start = bisect.bisect_left(timestamps, frame_timestamp_us - HISTORY_US)
    return groups[start:end]


def _window_groups(history, frame_timestamp_us, window_name):
    if window_name == "latest_causal_group":
        return history[-1:] if history else []
    window_us = WINDOWS_US[window_name]
    start_us = frame_timestamp_us - window_us
    return [
        group
        for group in history
        if start_us <= group["timestamp_microseconds"] <= frame_timestamp_us
    ]


def _association_sets(frame, group):
    points = group["positions_global"]
    points_lidar = _transform_points(points, frame["global_to_lidar"])
    ranges = np.linalg.norm(points_lidar[:, :2], axis=1)
    azimuths = np.abs(np.arctan2(points_lidar[:, 1], points_lidar[:, 0]))
    roi = (
        (points_lidar[:, 0] > 0.0)
        & (azimuths <= FORWARD_AZIMUTH_RAD)
        & (ranges <= MAX_RANGE_M)
    )
    variant_masks = {
        "raw_valid": roi,
        "state_filtered": roi & group["state_valid"],
        "state_and_radial_speed_filtered": (
            roi & group["state_valid"] & group["radial_speed_valid"]
        ),
    }
    active_tracks = sorted(
        (
            track
            for track in frame["supported_tracks"]
            if _track_is_observable(frame, track, group["timestamp"])
        ),
        key=lambda track: track["instance_token"],
    )
    if not active_tracks:
        return {
            variant: {margin: set() for margin in MARGINS_M}
            for variant in RETURN_VARIANTS
        }

    poses = [
        _aligned_box_pose(track, group["timestamp"])
        for track in active_tracks
    ]
    output = {}
    for variant, point_mask in variant_masks.items():
        point_indices = np.flatnonzero(point_mask)
        if not len(point_indices):
            output[variant] = {margin: set() for margin in MARGINS_M}
            continue
        selected_points = points[point_indices]
        distances = np.vstack(
            [
                point_to_box_distances(
                    selected_points,
                    track["annotation"],
                    center_global=center,
                    rotation_wxyz=rotation,
                )
                for track, (center, rotation) in zip(active_tracks, poses)
            ]
        )
        nearest_track = np.argmin(distances, axis=0)
        nearest_distance = distances[nearest_track, np.arange(len(point_indices))]
        output[variant] = {}
        for margin in MARGINS_M:
            accepted = nearest_distance <= margin + FLOAT_EPSILON
            output[variant][margin] = {
                active_tracks[int(index)]["instance_token"]
                for index in np.unique(nearest_track[accepted])
            }
    return output


def _track_strata(frame, track):
    speed = float(track["speed_mps"])
    if speed < 5.0:
        speed_bin = "2-5mps"
    elif speed < 10.0:
        speed_bin = "5-10mps"
    else:
        speed_bin = "10mps-or-more"
    range_bin = "0-30m" if track["range_m"] <= 30.0 else "30-50m"

    lidar_to_global = np.linalg.inv(frame["global_to_lidar"])
    lidar_origin = lidar_to_global[:3, 3]
    center = np.asarray(track["annotation"]["translation"], dtype=np.float64)
    line_of_sight = center[:2] - lidar_origin[:2]
    norm = float(np.linalg.norm(line_of_sight))
    radial_speed = (
        abs(float(np.dot(track["velocity"][:2], line_of_sight / norm)))
        if norm > 0.0
        else 0.0
    )
    radial_bin = (
        "below-1mps"
        if radial_speed < 1.0
        else "1-3mps"
        if radial_speed < 3.0
        else "3mps-or-more"
    )
    return {
        "range_bin": range_bin,
        "gt_horizontal_speed_bin": speed_bin,
        "gt_abs_radial_speed_bin": radial_bin,
        "gt_abs_radial_speed_mps": radial_speed,
    }


def _coverage_records(frames_by_scene, radar_groups_by_scene):
    records = []
    for scene, frames in frames_by_scene.items():
        scene_groups = radar_groups_by_scene[scene]
        for frame in frames:
            frame_timestamp_us = int(round(frame["timestamp"] * 1_000_000.0))
            history = _causal_history(scene_groups, frame_timestamp_us)
            target_ids = {
                track["instance_token"] for track in frame["eligible_targets"]
            }
            if not target_ids:
                continue
            covered = {
                window: {
                    variant: {margin: set() for margin in MARGINS_M}
                    for variant in RETURN_VARIANTS
                }
                for window in WINDOWS_US
            }
            latest_timestamp_us = history[-1]["timestamp_microseconds"] if history else None
            for group in history:
                associations = _association_sets(frame, group)
                group_timestamp_us = group["timestamp_microseconds"]
                for window in WINDOWS_US:
                    if window == "latest_causal_group":
                        in_window = group_timestamp_us == latest_timestamp_us
                    else:
                        in_window = (
                            frame_timestamp_us - WINDOWS_US[window]
                            <= group_timestamp_us
                            <= frame_timestamp_us
                        )
                    if not in_window:
                        continue
                    for variant in RETURN_VARIANTS:
                        for margin in MARGINS_M:
                            covered[window][variant][margin].update(
                                associations[variant][margin] & target_ids
                            )

            for track in frame["eligible_targets"]:
                track_id = track["instance_token"]
                row = {
                    "scene": scene,
                    **_track_strata(frame, track),
                    "coverage": {
                        window: {
                            variant: {
                                str(margin): track_id
                                in covered[window][variant][margin]
                                for margin in MARGINS_M
                            }
                            for variant in RETURN_VARIANTS
                        }
                        for window in WINDOWS_US
                    },
                }
                records.append(row)
    return records


def _scene_bootstrap_ci(per_scene, scenes):
    denominators = np.asarray(
        [per_scene.get(scene, {}).get("eligible_object_keyframes", 0) for scene in scenes],
        dtype=np.int64,
    )
    numerators = np.asarray(
        [per_scene.get(scene, {}).get("checkable_object_keyframes", 0) for scene in scenes],
        dtype=np.int64,
    )
    if not len(scenes) or not denominators.sum():
        return None
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = rng.integers(0, len(scenes), size=(BOOTSTRAP_REPLICATES, len(scenes)))
    sampled_denominators = denominators[draws].sum(axis=1)
    sampled_numerators = numerators[draws].sum(axis=1)
    valid = sampled_denominators > 0
    rates = sampled_numerators[valid] / sampled_denominators[valid]
    return {
        "lower": float(np.quantile(rates, 0.025)),
        "upper": float(np.quantile(rates, 0.975)),
        "valid_replicates": int(np.count_nonzero(valid)),
        "undefined_replicates": int(len(valid) - np.count_nonzero(valid)),
    }


def _summarize_records(records, scenes):
    result = {}
    for window in WINDOWS_US:
        result[window] = {}
        for variant in RETURN_VARIANTS:
            result[window][variant] = {}
            for margin in MARGINS_M:
                margin_key = str(margin)
                matching = [
                    record
                    for record in records
                    if record["scene"] in scenes
                ]
                per_scene = {}
                for scene in scenes:
                    scene_rows = [row for row in matching if row["scene"] == scene]
                    checkable = sum(
                        row["coverage"][window][variant][margin_key]
                        for row in scene_rows
                    )
                    per_scene[scene] = {
                        "eligible_object_keyframes": len(scene_rows),
                        "checkable_object_keyframes": int(checkable),
                        "coverage_rate": (
                            checkable / len(scene_rows) if scene_rows else None
                        ),
                    }
                eligible = sum(
                    row["eligible_object_keyframes"] for row in per_scene.values()
                )
                checkable = sum(
                    row["checkable_object_keyframes"] for row in per_scene.values()
                )
                strata = {}
                for field in (
                    "range_bin",
                    "gt_horizontal_speed_bin",
                    "gt_abs_radial_speed_bin",
                ):
                    strata[field] = {}
                    levels = sorted({row[field] for row in matching})
                    for level in levels:
                        subset = [row for row in matching if row[field] == level]
                        successes = sum(
                            row["coverage"][window][variant][margin_key]
                            for row in subset
                        )
                        strata[field][level] = {
                            "eligible_object_keyframes": len(subset),
                            "checkable_object_keyframes": int(successes),
                            "coverage_rate": (
                                successes / len(subset) if subset else None
                            ),
                        }
                result[window][variant][margin_key] = {
                    "eligible_object_keyframes": eligible,
                    "checkable_object_keyframes": int(checkable),
                    "uncheckable_object_keyframes": int(eligible - checkable),
                    "coverage_rate": checkable / eligible if eligible else None,
                    "scene_bootstrap_95pct_ci": _scene_bootstrap_ci(
                        per_scene, scenes
                    ),
                    "per_scene": per_scene,
                    "strata": strata,
                }
    return result


def run_study(dataset_root, preregistration_path=PREREGISTRATION_PATH):
    all_scenes = tuple(FULL_TRAIN_SCENES) + tuple(FULL_VAL_SCENES)
    frames_by_scene = _load_frames(dataset_root, all_scenes)
    radar_groups_by_scene = _load_radar_groups(dataset_root, all_scenes)
    records = _coverage_records(frames_by_scene, radar_groups_by_scene)
    train_results = _summarize_records(records, FULL_TRAIN_SCENES)
    val_results = _summarize_records(records, FULL_VAL_SCENES)
    observation_count = len(records)
    scene_counts = {
        scene: sum(record["scene"] == scene for record in records)
        for scene in all_scenes
    }
    return_counts = {
        scene: {
            "radar_sweeps": sum(group["sweep_count"] for group in groups),
            "radar_timestamp_groups": len(groups),
            "raw_valid_returns": sum(len(group["positions_global"]) for group in groups),
            "state_filtered_returns": sum(
                int(np.count_nonzero(group["state_valid"])) for group in groups
            ),
            "state_and_radial_speed_filtered_returns": sum(
                int(
                    np.count_nonzero(
                        group["state_valid"] & group["radial_speed_valid"]
                    )
                )
                for group in groups
            ),
        }
        for scene, groups in radar_groups_by_scene.items()
    }
    return {
        "status": "completed_coverage_only_study",
        "protocol": "Causal radar sweep accumulation",
        "protocol_sha256": _sha256(preregistration_path),
        "runner_sha256": _sha256(Path(__file__)),
        "scene_splits": {
            "official_full_train": list(FULL_TRAIN_SCENES),
            "official_full_val": list(FULL_VAL_SCENES),
        },
        "fixed_denominator": {
            "definition": (
                "Supported-class GT vehicle object-keyframes with annotation-"
                "derived horizontal speed >=2 m/s, forward LiDAR-frame center "
                "x>0 and abs azimuth<=45 degrees, and range in (0,50] m"
            ),
            "eligible_object_keyframes": observation_count,
            "per_scene": scene_counts,
        },
        "protocol_parameters": {
            "causal_windows_seconds": {
                "latest_causal_group": "single latest group within 2.0 s history",
                "0.25s": 0.25,
                "0.50s": 0.5,
                "1.00s": 1.0,
                "2.00s": 2.0,
            },
            "return_variants": {
                "raw_valid": "Finite, non-zero-range parsed returns; no state or speed filter",
                "state_filtered": RADAR_KEEP_STATES,
                "state_and_radial_speed_filtered": {
                    "state_filters": RADAR_KEEP_STATES,
                    "absolute_ego_compensated_radial_speed_min_mps": RADAR_SPEED_MIN_MPS,
                },
            },
            "association_margins_m": list(MARGINS_M),
            "bootstrap": {
                "unit": "scene, sampled with replacement within each split",
                "replicates": BOOTSTRAP_REPLICATES,
                "seed": BOOTSTRAP_SEED,
                "zero_denominator_replicates": (
                    "Excluded from percentile interval and counted as undefined"
                ),
            },
            "association": (
                "Nearest supported active vehicle oriented 3D box surface; "
                "ties by lexicographic instance token; no Doppler-based matching"
            ),
        },
        "radar_sweep_groups_loaded": {
            scene: len(groups) for scene, groups in radar_groups_by_scene.items()
        },
        "radar_return_attrition": return_counts,
        "results": {
            "official_full_train": train_results,
            "official_full_val": val_results,
        },
        "interpretation": (
            "Coverage-only descriptive study. No attack-detection result or "
            "pass/fail threshold is defined."
        ),
        "limitations": [
            "nuScenes mini has only six official-train and four official-val scenes.",
            "A geometrically associated radar point is not verified to originate from that vehicle.",
            "Results depend on annotation interpolation and fixed GT-based association.",
            "The point filters do not model radar ghosts, multipath, or a deployable object tracker.",
        ],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--preregistration",
        type=Path,
        default=PREREGISTRATION_PATH,
    )
    args = parser.parse_args()
    result = run_study(args.dataset_root.resolve(), args.preregistration.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output": str(args.output.resolve()),
                "eligible_object_keyframes": result["fixed_denominator"][
                    "eligible_object_keyframes"
                ],
                "protocol_sha256": result["protocol_sha256"],
                "runner_sha256": result["runner_sha256"],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
