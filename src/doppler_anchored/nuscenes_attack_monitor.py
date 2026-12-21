"""Replay labelled LiDAR attacks against radar-presence corroboration."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Literal, Mapping, Optional, Sequence

from .association import Track, associate_radar_returns
from .attacks import apply_lidar_attack
from .geometry import RigidTransform
from .lidar_baseline import detect_lidar_clusters
from .nuscenes import read_nuscenes_lidar_bin, read_nuscenes_radar_pcd
from .nuscenes_attack_eval import _annotation_yaw_in_sensor
from .nuscenes_lidar_baseline import _read_records, _vector3
from .radial_velocity import Vector3

_LIDAR_CHANNEL = "LIDAR_TOP"
_RADAR_CHANNELS = (
    "RADAR_FRONT",
    "RADAR_FRONT_LEFT",
    "RADAR_FRONT_RIGHT",
    "RADAR_BACK_LEFT",
    "RADAR_BACK_RIGHT",
)
_MAX_ASSOCIATION_RANGE_M = 50.0
_MAX_RADAR_KEYFRAME_OFFSET_SECONDS = 0.1
_DETECTION_MATCH_DISTANCE_M = 2.5

AttackLevel = Literal["A1", "A2"]
AttackMode = Literal["inject", "remove", "relocate"]
TargetPolicy = Literal["fixed_sensor_region", "supported_vehicle_oracle"]


def _is_candidate_detected(
    detections: Sequence[Track],
    center_xyz_m: Vector3,
) -> bool:
    return any(
        math.dist(detection.center_xyz_m, center_xyz_m)
        <= _DETECTION_MATCH_DISTANCE_M
        for detection in detections
    )


def _radar_support(
    *,
    dataset_root: Path,
    radar_records: Sequence[dict],
    calibrations: Mapping[str, dict],
    poses: Mapping[str, dict],
    center_xyz_m: Vector3,
    dimensions_xyz_m: Vector3,
    yaw_rad: float,
    lidar_to_global: RigidTransform,
    lidar_timestamp_seconds: float,
) -> dict:
    supported_returns = 0
    eligible_channels = 0
    associated_by_channel = {}
    maximum_time_offset_seconds = 0.0

    for record in radar_records:
        radar_timestamp = record["timestamp"] / 1_000_000.0
        time_offset = abs(radar_timestamp - lidar_timestamp_seconds)
        if time_offset > _MAX_RADAR_KEYFRAME_OFFSET_SECONDS:
            continue
        channel = record["channel"]
        radar_to_global = RigidTransform.from_nuscenes_records(
            calibrations[record["calibrated_sensor_token"]],
            poses[record["ego_pose_token"]],
            sensor_frame=channel,
        )
        global_to_radar = radar_to_global.inverse()
        region = Track(
            track_id="attack-roi",
            center_xyz_m=center_xyz_m,
            dimensions_xyz_m=dimensions_xyz_m,
            yaw_rad=yaw_rad,
            velocity_xyz_mps=(0.0, 0.0, 0.0),
            timestamp_seconds=radar_timestamp,
            frame_id=_LIDAR_CHANNEL,
        )
        global_region = lidar_to_global.transform_track(region)
        radar_region = global_to_radar.transform_track(global_region)
        range_m = math.sqrt(sum(value * value for value in radar_region.center_xyz_m))
        if radar_region.center_xyz_m[0] <= 0.0 or range_m > _MAX_ASSOCIATION_RANGE_M:
            continue
        radar_returns = read_nuscenes_radar_pcd(
            str(dataset_root / record["filename"]),
            timestamp_seconds=radar_timestamp,
            frame_id=channel,
            sigma_mps=1.0,
        )
        associated = associate_radar_returns(radar_region, radar_returns)
        associated_by_channel[channel] = len(associated)
        supported_returns += len(associated)
        eligible_channels += 1
        maximum_time_offset_seconds = max(maximum_time_offset_seconds, time_offset)

    return {
        "associated_returns": supported_returns,
        "eligible_radar_channels": eligible_channels,
        "associated_returns_by_channel": associated_by_channel,
        "maximum_keyframe_offset_seconds": maximum_time_offset_seconds,
    }


def _classify_alarm(
    *,
    rule: Literal["phantom", "dropout"],
    candidate_detected: bool,
    radar_support: dict,
) -> Optional[bool]:
    if radar_support["eligible_radar_channels"] == 0:
        return None
    if rule == "phantom":
        return candidate_detected and radar_support["associated_returns"] == 0
    return not candidate_detected and radar_support["associated_returns"] > 0


def _rate_summary(
    rows: Sequence[dict],
    *,
    attacked: bool,
    level: AttackLevel,
    roi: str,
) -> dict:
    effect_key = (
        "injected_points"
        if roi == "destination" or level == "A1"
        else "removed_points"
    )
    target_rows = (
        [row for row in rows if row[effect_key] > 0]
        if attacked
        else list(rows)
    )
    visible = [
        row
        for row in target_rows
        if row[roi]["radar"]["eligible_radar_channels"] > 0
    ]
    evaluated = visible
    alarm_count = sum(
        row[roi]["attack_alarm" if attacked else "clean_alarm"]
        is True
        for row in evaluated
    )
    candidate_count = sum(
        row[roi]["attacked_candidate" if attacked else "clean_candidate"]
        for row in evaluated
    )
    radar_supported = sum(
        row[roi]["radar"]["associated_returns"] > 0 for row in evaluated
    )
    return {
        "frames": len(evaluated),
        "all_target_frames": len(rows),
        "attack_effect_frames": len(target_rows) if attacked else None,
        "radar_visible_frames": len(visible),
        "frames_without_eligible_radar_view": len(target_rows) - len(visible),
        "candidate_detections": candidate_count,
        "radar_supported_frames": radar_supported,
        "radar_support_rate": (
            radar_supported / len(evaluated) if evaluated else None
        ),
        "alarm_frames": alarm_count,
        "alarm_rate_per_evaluated_frame": (
            alarm_count / len(evaluated) if evaluated else None
        ),
    }


def _summarize_scene_split(
    rows_by_scene: Mapping[str, Sequence[dict]],
    scene_names: Sequence[str],
    *,
    level: AttackLevel,
    roi: str,
    include_attack: bool,
) -> dict:
    rows = [row for name in scene_names for row in rows_by_scene.get(name, ())]
    clean = _rate_summary(
        rows, attacked=False, level=level, roi=roi
    )
    if not include_attack:
        return {"clean_reference": clean}
    rule = "phantom" if level == "A1" or roi == "destination" else "dropout"
    attacked = _rate_summary(
        rows, attacked=True, level=level, roi=roi
    )
    if rule == "phantom":
        newly_detected = sum(
            row["attack_effect"]
            and row[roi]["attacked_candidate"]
            and not row[roi]["clean_candidate"]
            and row[roi]["radar"]["eligible_radar_channels"] > 0
            and row[roi]["radar"]["associated_returns"] == 0
            for row in rows
        )
        attacked["new_unsupported_candidate_frames"] = newly_detected
        return {"clean_reference": clean, "attack_replay": attacked}

    paired_eligible = [
        row
        for row in rows
        if row["attack_effect"]
        and row[roi]["clean_candidate"]
        and row[roi]["radar"]["eligible_radar_channels"] > 0
        and row[roi]["radar"]["associated_returns"] > 0
    ]
    paired_drops = sum(
        not row[roi]["attacked_candidate"] for row in paired_eligible
    )
    attacked["paired_attack_eligible_frames"] = len(paired_eligible)
    attacked["paired_attack_attributable_detections"] = paired_drops
    attacked["paired_attack_attributable_recall"] = (
        paired_drops / len(paired_eligible) if paired_eligible else None
    )
    return {"clean_reference": clean, "attack_replay": attacked}


def evaluate_nuscenes_attack_monitor(
    root: str,
    *,
    level: AttackLevel,
    mode: AttackMode,
    target_policy: TargetPolicy = "fixed_sensor_region",
    center_xyz_m: Vector3 = (20.0, 0.0, -0.5),
    dimensions_xyz_m: Vector3 = (4.0, 2.0, 1.5),
    target_center_xyz_m: Vector3 = (10.0, 0.0, -0.5),
    point_count: int = 100,
    seed: int = 0,
    margin_m: float = 0.0,
    max_samples_per_scene: Optional[int] = None,
) -> dict:
    """Measure candidate-level radar-presence signals on held-out attack scenes.

    Clean calibration scenes are used only to estimate the nuisance rate of the
    fixed no-return / radar-supported-dropout rules. The attack ROIs are known
    from the simulator; A2 additionally uses an oracle-selected vehicle box.
    """
    if level not in ("A1", "A2"):
        raise ValueError("level must be A1 or A2")
    if level == "A1" and mode != "inject":
        raise ValueError("A1 supports only inject mode")
    if level == "A2" and mode not in ("remove", "relocate"):
        raise ValueError("A2 supports remove or relocate mode")
    if target_policy not in ("fixed_sensor_region", "supported_vehicle_oracle"):
        raise ValueError("unsupported target_policy")
    if target_policy == "supported_vehicle_oracle" and level != "A2":
        raise ValueError("oracle targeting is available only for A2")
    if point_count < 1:
        raise ValueError("point_count must be positive")
    if max_samples_per_scene is not None and max_samples_per_scene < 1:
        raise ValueError("max_samples_per_scene must be positive")

    dataset_root = Path(root)
    metadata_root = dataset_root / "v1.0-mini"
    if not metadata_root.is_dir() or not (dataset_root / "samples").is_dir():
        raise FileNotFoundError(
            "root must contain v1.0-mini metadata and samples directories"
        )

    samples = _read_records(metadata_root, "sample")
    scenes = {
        record["token"]: record["name"] for record in _read_records(metadata_root, "scene")
    }
    calibrations = {
        record["token"]: record
        for record in _read_records(metadata_root, "calibrated_sensor")
    }
    sensor_channels = {
        record["token"]: record["channel"]
        for record in _read_records(metadata_root, "sensor")
    }
    poses = {
        record["token"]: record for record in _read_records(metadata_root, "ego_pose")
    }
    annotations_by_sample = defaultdict(list)
    for annotation in _read_records(metadata_root, "sample_annotation"):
        annotations_by_sample[annotation["sample_token"]].append(annotation)
    categories = {
        record["token"]: record["name"] for record in _read_records(metadata_root, "category")
    }
    instances = {
        record["token"]: record["category_token"]
        for record in _read_records(metadata_root, "instance")
    }

    lidar_by_sample = defaultdict(list)
    radar_by_sample = defaultdict(list)
    for record in _read_records(metadata_root, "sample_data"):
        calibration = calibrations[record["calibrated_sensor_token"]]
        channel = sensor_channels[calibration["sensor_token"]]
        if not record["is_key_frame"]:
            continue
        if channel == _LIDAR_CHANNEL:
            lidar_by_sample[record["sample_token"]].append(record)
        elif channel in _RADAR_CHANNELS:
            radar_by_sample[record["sample_token"]].append({**record, "channel": channel})

    ordered_samples = sorted(
        samples,
        key=lambda sample: (scenes[sample["scene_token"]], sample["timestamp"]),
    )
    all_scene_names = sorted({scenes[sample["scene_token"]] for sample in ordered_samples})
    split_index = max(1, math.floor(0.6 * len(all_scene_names)))
    calibration_scenes = all_scene_names[:split_index]
    holdout_scenes = all_scene_names[split_index:]
    if max_samples_per_scene is not None:
        scene_sample_counts = defaultdict(int)
        limited_samples = []
        for sample in ordered_samples:
            scene_name = scenes[sample["scene_token"]]
            if scene_sample_counts[scene_name] >= max_samples_per_scene:
                continue
            limited_samples.append(sample)
            scene_sample_counts[scene_name] += 1
        ordered_samples = limited_samples
    rows_by_scene = defaultdict(list)
    skipped_target_frames = 0
    attacked_frames = 0

    for sample_index, sample in enumerate(ordered_samples):
        scene_name = scenes[sample["scene_token"]]
        lidar_records = lidar_by_sample[sample["token"]]
        if len(lidar_records) != 1:
            raise ValueError(
                "expected one LIDAR_TOP keyframe for sample {}, found {}".format(
                    sample["token"], len(lidar_records)
                )
            )
        lidar_record = lidar_records[0]
        timestamp_seconds = lidar_record["timestamp"] / 1_000_000.0
        lidar_to_global = RigidTransform.from_nuscenes_records(
            calibrations[lidar_record["calibrated_sensor_token"]],
            poses[lidar_record["ego_pose_token"]],
            sensor_frame=_LIDAR_CHANNEL,
        )
        points = read_nuscenes_lidar_bin(
            str(dataset_root / lidar_record["filename"])
        )

        source_center = center_xyz_m
        source_dimensions = dimensions_xyz_m
        source_yaw = 0.0
        if target_policy == "supported_vehicle_oracle":
            inverse_lidar = lidar_to_global.inverse()
            candidates = [
                annotation
                for annotation in annotations_by_sample[sample["token"]]
                if categories[instances[annotation["instance_token"]]].startswith(
                    "vehicle."
                )
                and annotation["num_lidar_pts"] > 0
                and math.dist(
                    inverse_lidar.transform_point(
                        _vector3(annotation, "translation")
                    ),
                    (0.0, 0.0, 0.0),
                )
                <= 70.0
            ]
            if not candidates:
                skipped_target_frames += 1
                continue
            selected = candidates[0]
            source_center = inverse_lidar.transform_point(
                _vector3(selected, "translation")
            )
            size = tuple(float(value) for value in selected["size"])
            if len(size) != 3 or not all(math.isfinite(value) for value in size):
                raise ValueError("annotation size must contain three finite values")
            source_dimensions = (size[1], size[0], size[2])
            source_yaw = _annotation_yaw_in_sensor(selected, inverse_lidar)

        attack_result = apply_lidar_attack(
            points,
            level=level,
            mode=mode,
            center_xyz_m=source_center,
            dimensions_xyz_m=source_dimensions,
            target_center_xyz_m=target_center_xyz_m,
            point_count=point_count,
            seed=seed + sample_index,
            margin_m=margin_m,
            yaw_rad=source_yaw,
        )
        clean_detections = detect_lidar_clusters(
            points,
            timestamp_seconds=timestamp_seconds,
            frame_id=_LIDAR_CHANNEL,
        )
        attacked_detections = detect_lidar_clusters(
            attack_result.points,
            timestamp_seconds=timestamp_seconds,
            frame_id=_LIDAR_CHANNEL,
        )
        source_radar = _radar_support(
            dataset_root=dataset_root,
            radar_records=radar_by_sample[sample["token"]],
            calibrations=calibrations,
            poses=poses,
            center_xyz_m=source_center,
            dimensions_xyz_m=source_dimensions,
            yaw_rad=source_yaw,
            lidar_to_global=lidar_to_global,
            lidar_timestamp_seconds=timestamp_seconds,
        )
        source_clean_candidate = _is_candidate_detected(clean_detections, source_center)
        source_attack_candidate = _is_candidate_detected(
            attacked_detections, source_center
        )
        source_clean_alarm = _classify_alarm(
            rule="dropout" if level == "A2" and mode in ("remove", "relocate") else "phantom",
            candidate_detected=source_clean_candidate,
            radar_support=source_radar,
        )
        source_attack_alarm = _classify_alarm(
            rule="dropout" if level == "A2" and mode in ("remove", "relocate") else "phantom",
            candidate_detected=source_attack_candidate,
            radar_support=source_radar,
        )
        row = {
            "sample_token": sample["token"],
            "attack_effect": (
                attack_result.injected_count > 0
                or attack_result.removed_count > 0
            ),
            "removed_points": attack_result.removed_count,
            "injected_points": attack_result.injected_count,
            "source": {
                "clean_candidate": source_clean_candidate,
                "attacked_candidate": source_attack_candidate,
                "radar": source_radar,
                "clean_alarm": source_clean_alarm,
                "attack_alarm": source_attack_alarm,
            },
        }

        if mode == "relocate":
            destination_radar = _radar_support(
                dataset_root=dataset_root,
                radar_records=radar_by_sample[sample["token"]],
                calibrations=calibrations,
                poses=poses,
                center_xyz_m=target_center_xyz_m,
                dimensions_xyz_m=source_dimensions,
                yaw_rad=0.0,
                lidar_to_global=lidar_to_global,
                lidar_timestamp_seconds=timestamp_seconds,
            )
            destination_clean_candidate = _is_candidate_detected(
                clean_detections, target_center_xyz_m
            )
            destination_attack_candidate = _is_candidate_detected(
                attacked_detections, target_center_xyz_m
            )
            row["destination"] = {
                "clean_candidate": destination_clean_candidate,
                "attacked_candidate": destination_attack_candidate,
                "radar": destination_radar,
                "clean_alarm": _classify_alarm(
                    rule="phantom",
                    candidate_detected=destination_clean_candidate,
                    radar_support=destination_radar,
                ),
                "attack_alarm": _classify_alarm(
                    rule="phantom",
                    candidate_detected=destination_attack_candidate,
                    radar_support=destination_radar,
                ),
            }
        rows_by_scene[scene_name].append(row)
        attacked_frames += int(row["attack_effect"])

    roi_names = ["source"]
    if mode == "relocate":
        roi_names.append("destination")
    split_results = {}
    for split_name, split_scenes in (
        ("calibration", calibration_scenes),
        ("holdout", holdout_scenes),
    ):
        split_results[split_name] = {
            roi: _summarize_scene_split(
                rows_by_scene,
                split_scenes,
                level=level,
                roi=roi,
                include_attack=split_name == "holdout",
            )
            for roi in roi_names
        }

    return {
        "dataset": "nuScenes mini",
        "samples_processed": sum(len(rows) for rows in rows_by_scene.values()),
        "protocol": "scene-disjoint clean calibration and attack-labelled holdout",
        "scene_split": {
            "method": "first 60% of sorted scene names for clean calibration",
            "calibration_scenes": calibration_scenes,
            "holdout_scenes": holdout_scenes,
        },
        "attack": {
            "level": level,
            "mode": mode,
            "target_policy": target_policy,
            "coordinate_frame": _LIDAR_CHANNEL,
            "point_count_per_frame": point_count if mode == "inject" else None,
            "seed": seed,
            "margin_m": margin_m,
            "fixed_center_xyz_m": list(center_xyz_m)
            if target_policy == "fixed_sensor_region"
            else None,
            "fixed_dimensions_xyz_m": list(dimensions_xyz_m)
            if target_policy == "fixed_sensor_region"
            else None,
            "relocation_target_center_xyz_m": list(target_center_xyz_m)
            if mode == "relocate"
            else None,
            "attack_effect_frames": attacked_frames,
            "frames_without_oracle_target": skipped_target_frames,
        },
        "detector": {
            "name": "ground-height-filtered Euclidean LiDAR clustering",
            "candidate_match_radius_m": _DETECTION_MATCH_DISTANCE_M,
        },
        "monitor_proxy": {
            "name": (
                "radar-presence corroboration on known attack-region candidate "
                "proposals"
            ),
            "decision_rules": {
                "phantom_candidate": (
                    "phantom candidate detected in attack ROI and zero associated "
                    "radar returns across eligible forward-hemisphere channels"
                ),
                "radar_supported_lidar_dropout": (
                    "candidate missing in source ROI while at least one eligible "
                    "radar channel associates a return"
                ),
                "clean_calibration_use": (
                    "the fixed rules are reported on clean scenes; no attack "
                    "threshold is selected using holdout labels"
                ),
            },
            "maximum_keyframe_offset_seconds": _MAX_RADAR_KEYFRAME_OFFSET_SECONDS,
            "maximum_range_m": _MAX_ASSOCIATION_RANGE_M,
            "calibration_and_holdout": split_results,
        },
        "evaluation": {
            "labels": (
                "known simulator attack ROI; A2 source target uses supported "
                "ground-truth vehicle annotation"
            ),
            "clean_data_use": (
                "calibration scenes quantify clean candidate-level nuisance "
                "alarms; no holdout outcomes tune the rule"
            ),
            "limitations": [
                "Attack ROIs are supplied to the evaluator; this is an oracle candidate-localization diagnostic, not a deployable attack detector.",
                "A2 target selection uses a ground-truth supported-vehicle annotation and is not an attacker policy.",
                "The geometric cluster detector is weak and does not provide validated tracks.",
                "The fixed no-return/radar-supported rules are not learned or temporal policies.",
                "Radar absence is ambiguous because calibrated sensor field of view, occlusion, and visibility are not modeled.",
                "Radar measurements are unchanged by these LiDAR-only attacks; results measure cross-modal corroboration, not physical radar attack detection.",
                "Doppler residual-based classification is not evaluated because candidate motion tracks are not independently validated.",
            ],
        },
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, help="nuScenes mini dataset root")
    parser.add_argument("--level", choices=("A1", "A2"), required=True)
    parser.add_argument("--mode", choices=("inject", "remove", "relocate"), required=True)
    parser.add_argument(
        "--target-policy",
        choices=("fixed_sensor_region", "supported_vehicle_oracle"),
        default="fixed_sensor_region",
    )
    parser.add_argument("--center", type=float, nargs=3, default=(20.0, 0.0, -0.5))
    parser.add_argument("--dimensions", type=float, nargs=3, default=(4.0, 2.0, 1.5))
    parser.add_argument("--target", type=float, nargs=3, default=(10.0, 0.0, -0.5))
    parser.add_argument("--point-count", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--margin-m", type=float, default=0.0)
    parser.add_argument("--max-samples-per-scene", type=int)
    parser.add_argument("--output")
    arguments = parser.parse_args(argv)
    report = evaluate_nuscenes_attack_monitor(
        arguments.root,
        level=arguments.level,
        mode=arguments.mode,
        target_policy=arguments.target_policy,
        center_xyz_m=tuple(arguments.center),
        dimensions_xyz_m=tuple(arguments.dimensions),
        target_center_xyz_m=tuple(arguments.target),
        point_count=arguments.point_count,
        seed=arguments.seed,
        margin_m=arguments.margin_m,
        max_samples_per_scene=arguments.max_samples_per_scene,
    )
    serialized = json.dumps(report, indent=2, sort_keys=True)
    if arguments.output:
        output_path = Path(arguments.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
