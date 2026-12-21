"""Evaluate point-cloud-only A1/A2 attacks on nuScenes mini LiDAR keyframes."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, Literal, Optional, Sequence

from .attacks import apply_lidar_attack
from .geometry import RigidTransform
from .lidar_baseline import detect_lidar_clusters, match_centers
from .nuscenes import read_nuscenes_lidar_bin
from .nuscenes_lidar_baseline import _metrics, _read_records, _vector3
from .radial_velocity import Vector3

_LIDAR_CHANNEL = "LIDAR_TOP"
AttackLevel = Literal["A1", "A2"]
AttackMode = Literal["inject", "remove", "relocate"]
TargetPolicy = Literal["fixed_sensor_region", "supported_vehicle_oracle"]


def _parse_attack_level(value: str) -> AttackLevel:
    if value == "A1":
        return "A1"
    if value == "A2":
        return "A2"
    raise ValueError("level must be A1 or A2")


def _parse_attack_mode(value: str) -> AttackMode:
    if value == "inject":
        return "inject"
    if value == "remove":
        return "remove"
    if value == "relocate":
        return "relocate"
    raise ValueError("mode must be inject, remove, or relocate")


def _parse_target_policy(value: str) -> TargetPolicy:
    if value == "fixed_sensor_region":
        return "fixed_sensor_region"
    if value == "supported_vehicle_oracle":
        return "supported_vehicle_oracle"
    raise ValueError("target_policy must be fixed_sensor_region or supported_vehicle_oracle")


def _annotation_yaw_in_sensor(
    annotation: dict,
    global_to_sensor: RigidTransform,
) -> float:
    quaternion = tuple(float(value) for value in annotation["rotation"])
    if len(quaternion) != 4 or not all(math.isfinite(value) for value in quaternion):
        raise ValueError("annotation rotation must contain four finite values")
    object_to_global = RigidTransform.from_quaternion_translation(
        quaternion,
        (0.0, 0.0, 0.0),
        source_frame="annotation",
        target_frame="global",
    )
    object_x_global = object_to_global.transform_vector((1.0, 0.0, 0.0))
    object_x_sensor = global_to_sensor.transform_vector(object_x_global)
    return math.atan2(object_x_sensor[1], object_x_sensor[0])


def evaluate_nuscenes_attack(
    root: str,
    *,
    level: AttackLevel,
    mode: AttackMode,
    max_samples: int = 20,
    scene_split: str = "all",
    target_policy: TargetPolicy = "fixed_sensor_region",
    center_xyz_m: Vector3 = (20.0, 0.0, -0.5),
    dimensions_xyz_m: Vector3 = (4.0, 2.0, 1.5),
    target_center_xyz_m: Vector3 = (10.0, 0.0, -0.5),
    point_count: int = 100,
    seed: int = 0,
    margin_m: float = 0.0,
) -> dict:
    """Compare clean and attacked cluster detections on selected mini scenes.

    Attacks are applied in each LiDAR sensor frame at a fixed sensor-relative
    location. Annotations are used only to score detection output; they do not
    select attack locations or enter the detector.
    """
    if max_samples < 1:
        raise ValueError("max_samples must be positive")
    if scene_split not in ("all", "calibration", "holdout"):
        raise ValueError("scene_split must be all, calibration, or holdout")
    if level not in ("A1", "A2"):
        raise ValueError("level must be A1 or A2")
    if level == "A1" and mode != "inject":
        raise ValueError("A1 supports only inject mode")
    if level == "A2" and mode not in ("remove", "relocate"):
        raise ValueError("A2 supports remove or relocate mode")
    if target_policy == "supported_vehicle_oracle" and level != "A2":
        raise ValueError("supported_vehicle_oracle targeting is available only for A2")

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
    for record in _read_records(metadata_root, "sample_data"):
        calibration = calibrations[record["calibrated_sensor_token"]]
        channel = sensor_channels[calibration["sensor_token"]]
        if record["is_key_frame"] and channel == _LIDAR_CHANNEL:
            lidar_by_sample[record["sample_token"]].append(record)

    ordered_samples = sorted(
        samples,
        key=lambda sample: (scenes[sample["scene_token"]], sample["timestamp"]),
    )
    all_scene_names = sorted({scenes[sample["scene_token"]] for sample in ordered_samples})
    if scene_split == "all":
        selected_scene_names = set(all_scene_names)
    else:
        split_at = math.floor(0.6 * len(all_scene_names))
        selected_scene_names = set(
            all_scene_names[:split_at]
            if scene_split == "calibration"
            else all_scene_names[split_at:]
        )
        ordered_samples = [
            sample
            for sample in ordered_samples
            if scenes[sample["scene_token"]] in selected_scene_names
        ]
    ordered_samples = ordered_samples[:max_samples]

    clean_predictions = clean_references = clean_matches = 0
    attacked_predictions = attacked_references = attacked_matches = 0
    supported_references = clean_supported_matches = attacked_supported_matches = 0
    original_point_count = attacked_point_count = removed_points = injected_points = 0
    attack_frames = skipped_target_frames = 0
    frame_detection_deltas = []

    for sample_index, sample in enumerate(ordered_samples):
        lidar_records = lidar_by_sample[sample["token"]]
        if len(lidar_records) != 1:
            raise ValueError(
                "expected one LIDAR_TOP keyframe for sample {}, found {}".format(
                    sample["token"], len(lidar_records)
                )
            )
        lidar_record = lidar_records[0]
        timestamp = lidar_record["timestamp"] / 1_000_000.0
        calibration = calibrations[lidar_record["calibrated_sensor_token"]]
        sensor_to_global = RigidTransform.from_nuscenes_records(
            calibration,
            poses[lidar_record["ego_pose_token"]],
            sensor_frame=_LIDAR_CHANNEL,
        )
        points = read_nuscenes_lidar_bin(
            str(dataset_root / lidar_record["filename"])
        )
        frame_center = center_xyz_m
        frame_dimensions = dimensions_xyz_m
        frame_yaw = 0.0
        if target_policy == "supported_vehicle_oracle":
            inverse_sensor = sensor_to_global.inverse()
            candidates = [
                annotation
                for annotation in annotations_by_sample[sample["token"]]
                if categories[instances[annotation["instance_token"]]].startswith("vehicle.")
                and annotation["num_lidar_pts"] > 0
                and math.dist(
                    inverse_sensor.transform_point(
                        _vector3(annotation, "translation")
                    ),
                    (0.0, 0.0, 0.0),
                )
                <= 70.0
            ]
            if not candidates:
                skipped_target_frames += 1
                attacked_points = points
                attack_result = None
            else:
                selected = candidates[0]
                local_center = inverse_sensor.transform_point(
                    _vector3(selected, "translation")
                )
                size = tuple(float(value) for value in selected["size"])
                if len(size) != 3 or not all(math.isfinite(value) for value in size):
                    raise ValueError("annotation size must contain three finite values")
                frame_center = local_center
                frame_dimensions = (size[1], size[0], size[2])
                frame_yaw = _annotation_yaw_in_sensor(selected, inverse_sensor)
                attack_result = apply_lidar_attack(
                    points,
                    level=level,
                    mode=mode,
                    center_xyz_m=frame_center,
                    dimensions_xyz_m=frame_dimensions,
                    target_center_xyz_m=target_center_xyz_m,
                    point_count=point_count,
                    seed=seed + sample_index,
                    margin_m=margin_m,
                    yaw_rad=frame_yaw,
                )
                attacked_points = attack_result.points
                attack_frames += 1
        else:
            attack_result = apply_lidar_attack(
                points,
                level=level,
                mode=mode,
                center_xyz_m=frame_center,
                dimensions_xyz_m=frame_dimensions,
                target_center_xyz_m=target_center_xyz_m,
                point_count=point_count,
                seed=seed + sample_index,
                margin_m=margin_m,
                yaw_rad=frame_yaw,
            )
            attacked_points = attack_result.points
            attack_frames += 1
        clean_detections = tuple(
            sensor_to_global.transform_track(detection)
            for detection in detect_lidar_clusters(
                points,
                timestamp_seconds=timestamp,
                frame_id=_LIDAR_CHANNEL,
            )
        )
        attacked_detections = tuple(
            sensor_to_global.transform_track(detection)
            for detection in detect_lidar_clusters(
                attacked_points,
                timestamp_seconds=timestamp,
                frame_id=_LIDAR_CHANNEL,
            )
        )
        reference_annotations = [
            annotation
            for annotation in annotations_by_sample[sample["token"]]
            if categories[instances[annotation["instance_token"]]].startswith("vehicle.")
        ]
        reference_centers = [
            _vector3(annotation, "translation") for annotation in reference_annotations
        ]
        inverse_sensor = sensor_to_global.inverse()
        supported_annotations = [
            annotation
            for annotation in reference_annotations
            if annotation["num_lidar_pts"] > 0
            and math.dist(
                inverse_sensor.transform_point(_vector3(annotation, "translation")),
                (0.0, 0.0, 0.0),
            )
            <= 70.0
        ]
        supported_centers = [
            _vector3(annotation, "translation") for annotation in supported_annotations
        ]
        clean_frame_matches = match_centers(
            [track.center_xyz_m for track in clean_detections],
            reference_centers,
            maximum_distance_m=2.5,
        )
        attacked_frame_matches = match_centers(
            [track.center_xyz_m for track in attacked_detections],
            reference_centers,
            maximum_distance_m=2.5,
        )
        clean_supported_frame_matches = match_centers(
            [track.center_xyz_m for track in clean_detections],
            supported_centers,
            maximum_distance_m=2.5,
        )
        attacked_supported_frame_matches = match_centers(
            [track.center_xyz_m for track in attacked_detections],
            supported_centers,
            maximum_distance_m=2.5,
        )

        reference_count = len(reference_annotations)
        clean_predictions += len(clean_detections)
        attacked_predictions += len(attacked_detections)
        clean_references += reference_count
        attacked_references += reference_count
        clean_matches += len(clean_frame_matches)
        attacked_matches += len(attacked_frame_matches)
        supported_references += len(supported_annotations)
        clean_supported_matches += len(clean_supported_frame_matches)
        attacked_supported_matches += len(attacked_supported_frame_matches)
        original_point_count += len(points)
        attacked_point_count += len(attacked_points)
        if attack_result is not None:
            removed_points += attack_result.removed_count
            injected_points += attack_result.injected_count
        frame_detection_deltas.append(
            len(attacked_detections) - len(clean_detections)
        )

    return {
        "dataset": "nuScenes mini",
        "scene_split": scene_split,
        "scene_split_names": sorted(selected_scene_names),
        "scenes_processed": sorted(
            {scenes[sample["scene_token"]] for sample in ordered_samples}
        ),
        "samples_processed": len(ordered_samples),
        "attack": {
            "level": level,
            "mode": mode,
            "target_policy": target_policy,
            "coordinate_frame": "LIDAR_TOP",
            "target_location_assumption": (
                "first supported vehicle annotation per frame; oracle target selection"
                if target_policy == "supported_vehicle_oracle"
                else "fixed sensor-relative region per keyframe"
            ),
            "center_xyz_m": (
                list(center_xyz_m)
                if target_policy == "fixed_sensor_region"
                else None
            ),
            "dimensions_xyz_m": (
                list(dimensions_xyz_m)
                if target_policy == "fixed_sensor_region"
                else None
            ),
            "target_center_xyz_m": list(target_center_xyz_m),
            "box_yaw": (
                "annotation-derived in LiDAR frame"
                if target_policy == "supported_vehicle_oracle"
                else 0.0
            ),
            "point_count_per_frame": point_count if mode == "inject" else None,
            "seed": seed,
            "margin_m": margin_m,
            "points_removed": removed_points,
            "points_injected_or_relocated": injected_points,
            "frames_attacked": attack_frames,
            "frames_without_target": skipped_target_frames,
        },
        "point_cloud": {
            "original_points": original_point_count,
            "attacked_points": attacked_point_count,
        },
        "detector": {
            "name": "ground-height-filtered Euclidean LiDAR clustering",
            "matching": "one-to-one global-center distance within 2.5 m",
            "clean_metrics": _metrics(
                clean_predictions, clean_references, clean_matches
            ),
            "attacked_metrics": _metrics(
                attacked_predictions, attacked_references, attacked_matches
            ),
            "clean_supported_vehicle_metrics": _metrics(
                clean_predictions, supported_references, clean_supported_matches
            ),
            "attacked_supported_vehicle_metrics": _metrics(
                attacked_predictions, supported_references, attacked_supported_matches
            ),
            "mean_detection_count_delta_per_frame": (
                sum(frame_detection_deltas) / len(frame_detection_deltas)
                if frame_detection_deltas
                else 0.0
            ),
        },
        "evaluation": {
            "annotations": (
                "used for attack target selection and scoring; never passed to detector"
                if target_policy == "supported_vehicle_oracle"
                else "used only for scoring; not used to select attack location"
            ),
            "scope": "detector-side effect diagnostic; not monitor, tracker, or attack-detection performance",
            "limitations": [
                "The oracle target policy uses ground-truth vehicle locations and is not a deployable attacker.",
                "The fixed sensor-relative policy is not a learned or adaptive attacker.",
                "The geometric cluster detector is not benchmark-grade.",
                "Center-distance scores are not official nuScenes detection metrics.",
                "This replay does not claim that radar is attacked.",
            ],
        },
    }


def _default_attack_strengths(level: AttackLevel, mode: AttackMode) -> Dict[str, object]:
    if level == "A1":
        if mode != "inject":
            raise ValueError("A1 strength sweep supports only inject")
        return {
            "parameter": "point_count_per_frame",
            "values": (10, 25, 50, 100, 250),
        }
    if mode not in ("remove", "relocate"):
        raise ValueError("A2 strength sweep supports remove or relocate")
    return {
        "parameter": "margin_m",
        "values": (0.0, 0.25, 0.5, 1.0),
    }


def sweep_nuscenes_attack(
    root: str,
    *,
    level: AttackLevel,
    mode: AttackMode,
    max_samples: int = 162,
    target_policy: TargetPolicy = "supported_vehicle_oracle",
    center_xyz_m: Vector3 = (20.0, 0.0, -0.5),
    dimensions_xyz_m: Vector3 = (4.0, 2.0, 1.5),
    target_center_xyz_m: Vector3 = (10.0, 0.0, -0.5),
    seed: int = 0,
) -> dict:
    """Run predefined A1/A2 strengths on the fixed nuScenes holdout split."""
    if max_samples < 1:
        raise ValueError("max_samples must be positive")
    strength = _default_attack_strengths(level, mode)
    parameter = str(strength["parameter"])
    values = tuple(strength["values"])
    strength_results = []

    for value in values:
        kwargs = {
            "root": root,
            "level": level,
            "mode": mode,
            "max_samples": max_samples,
            "scene_split": "holdout",
            "target_policy": target_policy,
            "center_xyz_m": center_xyz_m,
            "dimensions_xyz_m": dimensions_xyz_m,
            "target_center_xyz_m": target_center_xyz_m,
            "point_count": 100,
            "seed": seed,
            "margin_m": 0.0,
        }
        if parameter == "point_count_per_frame":
            kwargs["point_count"] = int(value)
        else:
            kwargs["margin_m"] = float(value)

        report = evaluate_nuscenes_attack(**kwargs)
        clean = report["detector"]["clean_metrics"]
        attacked = report["detector"]["attacked_metrics"]
        strength_results.append(
            {
                parameter: value,
                "seed": seed,
                "scene_split_names": report["scene_split_names"],
                "detector": {
                    "clean": clean,
                    "attacked": attacked,
                    "mean_detection_count_delta_per_frame": (
                        report["detector"]["mean_detection_count_delta_per_frame"]
                    ),
                },
                "attack": report["attack"],
                "point_cloud": report["point_cloud"],
            }
        )

    return {
        "dataset": "nuScenes mini",
        "protocol": "fixed held-out scene-strength sweep",
        "scene_split": "holdout",
        "scene_split_names": (
            strength_results[0]["scene_split_names"]
            if strength_results
            else []
        ),
        "attack": {
            "level": level,
            "mode": mode,
            "target_policy": target_policy,
            "sweep_parameter": parameter,
            "strength_values": list(values),
        },
        "strength_results": strength_results,
        "evaluation": {
            "scope": "detector-side attack-strength sensitivity; not monitor or radar-attack performance",
            "selection": (
                "Strength values are predefined and not tuned from holdout outcomes."
            ),
            "limitations": [
                "No retraining or detector revalidation is performed.",
                "A2 supported_vehicle_oracle uses ground-truth targeting.",
                "Center-distance detector metrics are not official nuScenes metrics.",
                "LiDAR-only point changes do not simulate physical radar injection.",
            ],
        },
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, help="nuScenes mini dataset root")
    parser.add_argument("--level", choices=("A1", "A2"), required=True)
    parser.add_argument("--mode", choices=("inject", "remove", "relocate"), required=True)
    parser.add_argument("--max-samples", type=int, default=20)
    parser.add_argument(
        "--scene-split",
        choices=("all", "calibration", "holdout"),
        default="all",
    )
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
    parser.add_argument(
        "--sweep-strength",
        action="store_true",
        help="Run predefined A1 point-count or A2 margin strengths on holdout scenes",
    )
    parser.add_argument("--output")
    arguments = parser.parse_args(argv)
    level = _parse_attack_level(arguments.level)
    mode = _parse_attack_mode(arguments.mode)
    target_policy = _parse_target_policy(arguments.target_policy)
    if arguments.sweep_strength:
        report = sweep_nuscenes_attack(
            arguments.root,
            level=level,
            mode=mode,
            max_samples=arguments.max_samples,
            target_policy=target_policy,
            center_xyz_m=tuple(arguments.center),
            dimensions_xyz_m=tuple(arguments.dimensions),
            target_center_xyz_m=tuple(arguments.target),
            seed=arguments.seed,
        )
    else:
        report = evaluate_nuscenes_attack(
            arguments.root,
            level=level,
            mode=mode,
            max_samples=arguments.max_samples,
            scene_split=arguments.scene_split,
            target_policy=target_policy,
            center_xyz_m=tuple(arguments.center),
            dimensions_xyz_m=tuple(arguments.dimensions),
            target_center_xyz_m=tuple(arguments.target),
            point_count=arguments.point_count,
            seed=arguments.seed,
            margin_m=arguments.margin_m,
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
