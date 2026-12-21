"""Run a bounded LiDAR cluster-detector and tracker pilot on nuScenes."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from .association import Track, associate_radar_returns
from .geometry import RigidTransform
from .lidar_baseline import (
    ConstantVelocityTracker,
    detect_lidar_clusters,
    match_centers,
)
from .nuscenes import read_nuscenes_lidar_bin, read_nuscenes_radar_pcd
from .radial_velocity import Vector3, predict_radial_velocity

_LIDAR_CHANNEL = "LIDAR_TOP"
_RADAR_CHANNELS = (
    "RADAR_FRONT",
    "RADAR_FRONT_LEFT",
    "RADAR_FRONT_RIGHT",
    "RADAR_BACK_LEFT",
    "RADAR_BACK_RIGHT",
)
_MATCH_DISTANCE_M = 2.5
_ZERO_VECTOR: Vector3 = (0.0, 0.0, 0.0)


def _read_records(metadata_root: Path, name: str) -> List[dict]:
    path = metadata_root / "{}.json".format(name)
    with path.open(encoding="utf-8") as stream:
        records = json.load(stream)
    if not isinstance(records, list):
        raise ValueError("{} must contain a JSON array".format(path))
    return records


def _vector3(record: Mapping[str, object], key: str) -> Vector3:
    value = record.get(key)
    if not isinstance(value, (tuple, list)) or len(value) != 3:
        raise ValueError("{} must contain three values".format(key))
    converted = tuple(float(component) for component in value)
    if not all(math.isfinite(component) for component in converted):
        raise ValueError("{} must contain finite values".format(key))
    return converted[0], converted[1], converted[2]


def _f1(precision: float, recall: float) -> float:
    return 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0


def _metrics(predictions: int, references: int, matches: int) -> dict:
    precision = matches / predictions if predictions else 0.0
    recall = matches / references if references else 0.0
    return {
        "predictions": predictions,
        "reference_vehicle_boxes": references,
        "center_matches": matches,
        "center_match_distance_m": _MATCH_DISTANCE_M,
        "precision": precision,
        "recall": recall,
        "f1": _f1(precision, recall),
    }


def _predict_track_to_time(track: Track, timestamp_seconds: float) -> Track:
    if (
        not math.isfinite(timestamp_seconds)
        or timestamp_seconds < track.timestamp_seconds
    ):
        raise ValueError("track prediction timestamp must not precede the track")
    elapsed = timestamp_seconds - track.timestamp_seconds
    predicted_center: Vector3 = (
        track.center_xyz_m[0] + track.velocity_xyz_mps[0] * elapsed,
        track.center_xyz_m[1] + track.velocity_xyz_mps[1] * elapsed,
        track.center_xyz_m[2] + track.velocity_xyz_mps[2] * elapsed,
    )
    return Track(
        track_id=track.track_id,
        center_xyz_m=predicted_center,
        dimensions_xyz_m=track.dimensions_xyz_m,
        yaw_rad=track.yaw_rad,
        velocity_xyz_mps=track.velocity_xyz_mps,
        timestamp_seconds=timestamp_seconds,
        frame_id=track.frame_id,
        orientation_matrix=track.orientation_matrix,
    )


def evaluate_nuscenes_lidar_baseline(
    root: str,
    *,
    max_samples: int = 20,
    scene_split: str = "all",
    minimum_points: int = 8,
    cluster_radius_m: float = 0.6,
    voxel_size_m: float = 0.15,
    minimum_height_m: float = -1.35,
    maximum_height_m: float = 3.0,
    maximum_range_m: float = 70.0,
    confirmation_hits: int = 2,
    maximum_missed_frames: int = 2,
    maximum_track_distance_m: float = 5.0,
    velocity_smoothing: float = 0.5,
) -> dict:
    """Evaluate geometric LiDAR clusters and confirmed tracks against annotations.

    Annotations are used only for scoring. Detection and tracking consume
    LiDAR points and timestamps; no annotation box is fed into either stage.
    """
    if max_samples < 1:
        raise ValueError("max_samples must be positive")
    if scene_split not in ("all", "calibration", "holdout"):
        raise ValueError("scene_split must be all, calibration, or holdout")
    if minimum_points < 1:
        raise ValueError("minimum_points must be positive")
    for name, value in (
        ("cluster_radius_m", cluster_radius_m),
        ("voxel_size_m", voxel_size_m),
        ("maximum_range_m", maximum_range_m),
        ("maximum_track_distance_m", maximum_track_distance_m),
    ):
        if not math.isfinite(value) or value <= 0:
            raise ValueError("{} must be finite and positive".format(name))
    if minimum_height_m >= maximum_height_m:
        raise ValueError("height limits must be increasing")
    if not math.isfinite(velocity_smoothing) or not 0 <= velocity_smoothing <= 1:
        raise ValueError("velocity_smoothing must be between zero and one")
    if confirmation_hits < 1:
        raise ValueError("confirmation_hits must be positive")
    if maximum_missed_frames < 0:
        raise ValueError("maximum_missed_frames must be non-negative")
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
    annotations = _read_records(metadata_root, "sample_annotation")
    annotations_by_sample = defaultdict(list)
    annotations_by_token = {record["token"]: record for record in annotations}
    for annotation in annotations:
        annotations_by_sample[annotation["sample_token"]].append(annotation)
    categories = {
        record["token"]: record["name"] for record in _read_records(metadata_root, "category")
    }
    instances = {
        record["token"]: record["category_token"]
        for record in _read_records(metadata_root, "instance")
    }
    sample_times = {
        record["token"]: record["timestamp"] / 1_000_000.0 for record in samples
    }

    lidar_by_sample = defaultdict(list)
    radar_by_sample = defaultdict(list)
    for record in _read_records(metadata_root, "sample_data"):
        sensor_token = calibrations[record["calibrated_sensor_token"]]["sensor_token"]
        if not record["is_key_frame"]:
            continue
        channel = sensor_channels[sensor_token]
        if channel == _LIDAR_CHANNEL:
            lidar_by_sample[record["sample_token"]].append(record)
        elif channel in _RADAR_CHANNELS:
            radar_by_sample[record["sample_token"]].append(record)

    sorted_samples = sorted(
        samples,
        key=lambda sample: (
            scenes[sample["scene_token"]],
            sample["timestamp"],
        ),
    )
    scene_names = sorted({scenes[sample["scene_token"]] for sample in sorted_samples})
    if scene_split != "all":
        split_index = math.floor(0.6 * len(scene_names))
        if scene_split == "calibration":
            selected_scene_names = set(scene_names[:split_index])
        else:
            selected_scene_names = set(scene_names[split_index:])
        sorted_samples = [
            sample
            for sample in sorted_samples
            if scenes[sample["scene_token"]] in selected_scene_names
        ]
    else:
        selected_scene_names = set(scene_names)
    ordered_samples = sorted_samples[:max_samples]
    trackers: Dict[str, ConstantVelocityTracker] = {}
    detection_predictions = detection_references = detection_matches = 0
    track_predictions = track_references = track_matches = 0
    supported_detection_references = supported_detection_matches = 0
    supported_track_references = supported_track_matches = 0
    causal_velocity_errors = []
    track_id_switches = 0
    radar_keyframes_available = radar_keyframes_used = 0
    radar_track_channel_scans = radar_associated_track_channel_scans = 0
    radar_associated_returns = 0
    radar_scan_median_absolute_residuals = []
    last_track_by_instance: Dict[Tuple[str, str], Tuple[int, str]] = {}
    cluster_count_by_sample = []
    sample_index_by_scene = defaultdict(int)
    last_tracks_by_scene: Dict[str, Tuple[Track, ...]] = {}
    last_lidar_timestamp_by_scene: Dict[str, float] = {}

    for sample in ordered_samples:
        scene_name = scenes[sample["scene_token"]]
        previous_tracks = last_tracks_by_scene.get(scene_name, ())
        previous_lidar_timestamp = last_lidar_timestamp_by_scene.get(scene_name)
        sample_index = sample_index_by_scene[scene_name]
        sample_index_by_scene[scene_name] += 1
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
        sensor_detections = detect_lidar_clusters(
            points,
            timestamp_seconds=timestamp,
            frame_id=_LIDAR_CHANNEL,
            minimum_points=minimum_points,
            cluster_radius_m=cluster_radius_m,
            voxel_size_m=voxel_size_m,
            minimum_height_m=minimum_height_m,
            maximum_height_m=maximum_height_m,
            maximum_range_m=maximum_range_m,
        )
        global_detections = tuple(
            sensor_to_global.transform_track(detection)
            for detection in sensor_detections
        )
        tracker = trackers.setdefault(
            scene_name,
            ConstantVelocityTracker(
                confirmation_hits=confirmation_hits,
                maximum_missed_frames=maximum_missed_frames,
                maximum_distance_m=maximum_track_distance_m,
                velocity_smoothing=velocity_smoothing,
            ),
        )
        global_tracks = tracker.update(global_detections, timestamp)
        radar_records = radar_by_sample[sample["token"]]
        radar_keyframes_available += len(radar_records)
        for radar_record in radar_records:
            radar_timestamp = radar_record["timestamp"] / 1_000_000.0
            if radar_timestamp < timestamp:
                track_snapshot = previous_tracks
                snapshot_timestamp = previous_lidar_timestamp
            else:
                track_snapshot = global_tracks
                snapshot_timestamp = timestamp
            if not track_snapshot or snapshot_timestamp is None:
                continue
            if radar_timestamp < snapshot_timestamp:
                continue
            if radar_timestamp - snapshot_timestamp > 0.75:
                continue

            predicted_global_tracks = tuple(
                _predict_track_to_time(track, radar_timestamp)
                for track in track_snapshot
            )
            radar_calibration = calibrations[radar_record["calibrated_sensor_token"]]
            radar_channel = sensor_channels[radar_calibration["sensor_token"]]
            radar_to_global = RigidTransform.from_nuscenes_records(
                radar_calibration,
                poses[radar_record["ego_pose_token"]],
                sensor_frame=radar_channel,
            )
            radar_returns = read_nuscenes_radar_pcd(
                str(dataset_root / radar_record["filename"]),
                timestamp_seconds=radar_timestamp,
                frame_id=radar_channel,
                sigma_mps=1.0,
            )
            global_to_radar = radar_to_global.inverse()
            radar_keyframes_used += 1
            for global_track in predicted_global_tracks:
                radar_track = global_to_radar.transform_track(global_track)
                radar_track_channel_scans += 1
                associated_returns = associate_radar_returns(
                    radar_track, radar_returns
                )
                if not associated_returns:
                    continue
                radar_associated_track_channel_scans += 1
                radar_associated_returns += len(associated_returns)
                absolute_residuals = [
                    abs(
                        radar_return.measured_radial_velocity_mps
                        - predict_radial_velocity(
                            radar_return.position_xyz_m,
                            radar_track.velocity_xyz_mps,
                            _ZERO_VECTOR,
                            doppler_sign=1,
                        )
                    )
                    for radar_return in associated_returns
                ]
                radar_scan_median_absolute_residuals.append(
                    statistics.median(absolute_residuals)
                )
        last_tracks_by_scene[scene_name] = global_tracks
        last_lidar_timestamp_by_scene[scene_name] = timestamp

        reference_annotations = [
            annotation
            for annotation in annotations_by_sample[sample["token"]]
            if categories[instances[annotation["instance_token"]]].startswith("vehicle.")
        ]
        inverse_sensor_transform = sensor_to_global.inverse()
        supported_annotations = [
            annotation
            for annotation in reference_annotations
            if annotation["num_lidar_pts"] > 0
            and math.dist(
                inverse_sensor_transform.transform_point(
                    _vector3(annotation, "translation")
                ),
                (0.0, 0.0, 0.0),
            )
            <= 70.0
        ]
        reference_centers = [
            _vector3(annotation, "translation") for annotation in reference_annotations
        ]
        supported_reference_centers = [
            _vector3(annotation, "translation") for annotation in supported_annotations
        ]
        detection_matches_for_frame = match_centers(
            [detection.center_xyz_m for detection in global_detections],
            reference_centers,
            maximum_distance_m=_MATCH_DISTANCE_M,
        )
        track_matches_for_frame = match_centers(
            [track.center_xyz_m for track in global_tracks],
            reference_centers,
            maximum_distance_m=_MATCH_DISTANCE_M,
        )
        supported_detection_matches_for_frame = match_centers(
            [detection.center_xyz_m for detection in global_detections],
            supported_reference_centers,
            maximum_distance_m=_MATCH_DISTANCE_M,
        )
        supported_track_matches_for_frame = match_centers(
            [track.center_xyz_m for track in global_tracks],
            supported_reference_centers,
            maximum_distance_m=_MATCH_DISTANCE_M,
        )
        detection_predictions += len(global_detections)
        detection_references += len(reference_annotations)
        detection_matches += len(detection_matches_for_frame)
        track_predictions += len(global_tracks)
        track_references += len(reference_annotations)
        track_matches += len(track_matches_for_frame)
        supported_detection_references += len(supported_annotations)
        supported_detection_matches += len(supported_detection_matches_for_frame)
        supported_track_references += len(supported_annotations)
        supported_track_matches += len(supported_track_matches_for_frame)
        cluster_count_by_sample.append(len(global_detections))

        for annotation_index, track_index, _ in supported_track_matches_for_frame:
            annotation = supported_annotations[annotation_index]
            instance_token = annotation["instance_token"]
            track_id = global_tracks[track_index].track_id
            key = (scene_name, instance_token)
            previous = last_track_by_instance.get(key)
            if previous is not None and previous[0] == sample_index - 1:
                track_id_switches += int(previous[1] != track_id)
            last_track_by_instance[key] = (sample_index, track_id)
            previous_annotation = annotations_by_token.get(annotation["prev"])
            if previous_annotation is not None:
                elapsed = (
                    sample_times[annotation["sample_token"]]
                    - sample_times[previous_annotation["sample_token"]]
                )
                if elapsed > 0:
                    previous_center = _vector3(previous_annotation, "translation")
                    current_center = _vector3(annotation, "translation")
                    ground_truth_velocity = tuple(
                        (current_center[axis] - previous_center[axis]) / elapsed
                        for axis in range(3)
                    )
                    track_velocity = global_tracks[track_index].velocity_xyz_mps
                    causal_velocity_errors.append(
                        math.sqrt(
                            sum(
                                (track_velocity[axis] - ground_truth_velocity[axis]) ** 2
                                for axis in range(3)
                            )
                        )
                    )

    ordered_velocity_errors = sorted(causal_velocity_errors)

    return {
        "dataset": "nuScenes mini",
        "scene_split": scene_split,
        "scene_split_names": sorted(selected_scene_names),
        "samples_processed": len(ordered_samples),
        "scenes_processed": sorted({scenes[sample["scene_token"]] for sample in ordered_samples}),
        "detector": {
            "name": "ground-height-filtered Euclidean LiDAR clustering",
            "parameters": {
                "minimum_points": minimum_points,
                "cluster_radius_m": cluster_radius_m,
                "voxel_size_m": voxel_size_m,
                "height_interval_m": [minimum_height_m, maximum_height_m],
                "maximum_range_m": maximum_range_m,
            },
            "cluster_count_mean_per_sample": (
                sum(cluster_count_by_sample) / len(cluster_count_by_sample)
                if cluster_count_by_sample
                else 0.0
            ),
            "center_match_metrics": _metrics(
                detection_predictions, detection_references, detection_matches
            ),
            "center_match_metrics_on_lidar_supported_vehicles": _metrics(
                detection_predictions,
                supported_detection_references,
                supported_detection_matches,
            ),
        },
        "tracker": {
            "name": "global nearest-neighbor constant-velocity tracker",
            "parameters": {
                "confirmation_hits": confirmation_hits,
                "maximum_missed_frames": maximum_missed_frames,
                "maximum_association_distance_m": maximum_track_distance_m,
                "velocity_smoothing": velocity_smoothing,
            },
            "center_match_metrics": _metrics(
                track_predictions, track_references, track_matches
            ),
            "center_match_metrics_on_lidar_supported_vehicles": _metrics(
                track_predictions,
                supported_track_references,
                supported_track_matches,
            ),
            "consecutive_match_track_id_switches": track_id_switches,
            "causal_velocity_error_mps": {
                "matched_pairs": len(ordered_velocity_errors),
                "median": (
                    statistics.median(ordered_velocity_errors)
                    if ordered_velocity_errors
                    else None
                ),
                "p95": (
                    ordered_velocity_errors[
                        min(
                            len(ordered_velocity_errors) - 1,
                            int(0.95 * (len(ordered_velocity_errors) - 1)),
                        )
                    ]
                    if ordered_velocity_errors
                    else None
                ),
                "definition": (
                    "3D Euclidean error against previous/current linked annotation "
                    "center differences, conditional on a supported GT match."
                ),
            },
            "track_id_switch_scope": (
                "Counted only when the same ground-truth instance matches in "
                "consecutive processed samples of its scene."
            ),
        },
        "radar_motion": {
            "keyframe_radar_scans_available": radar_keyframes_available,
            "keyframe_radar_scans_used_causally": radar_keyframes_used,
            "track_channel_scans_evaluated": radar_track_channel_scans,
            "track_channel_scans_with_association": (
                radar_associated_track_channel_scans
            ),
            "track_channel_association_coverage": (
                radar_associated_track_channel_scans / radar_track_channel_scans
                if radar_track_channel_scans
                else 0.0
            ),
            "associated_returns": radar_associated_returns,
            "median_per_scan_median_absolute_residual_mps": (
                statistics.median(radar_scan_median_absolute_residuals)
                if radar_scan_median_absolute_residuals
                else None
            ),
            "p95_per_scan_median_absolute_residual_mps": (
                sorted(radar_scan_median_absolute_residuals)[
                    min(
                        len(radar_scan_median_absolute_residuals) - 1,
                        int(0.95 * (len(radar_scan_median_absolute_residuals) - 1)),
                    )
                ]
                if radar_scan_median_absolute_residuals
                else None
            ),
            "doppler_sign": 1,
            "residual_units": "m/s (raw; no calibrated uncertainty)",
            "causal_alignment": (
                "For radar keyframes at/before the current LiDAR timestamp, use "
                "the preceding LiDAR track snapshot; for later keyframes, use "
                "the current snapshot. Tracks are constant-velocity extrapolated "
                "and snapshots older than 0.75 s are skipped."
            ),
        },
        "evaluation": {
            "reference": "vehicle.* sample annotations; used only for scoring",
            "supported_reference_scope": (
                "A separate scoring slice requires num_lidar_pts > 0 and "
                "annotation-center range <= 70 m; these labels are not detector inputs."
            ),
            "matching": (
                "one-to-one global-center distance; not 3D IoU or official nuScenes metrics"
            ),
            "limitations": [
                "Lightweight geometric clusters are not a pretrained or benchmark-grade detector.",
                "The run is bounded by max_samples and has no learned parameters.",
                "Clusters are axis-aligned in the LiDAR frame and pose-oriented "
                "after transformation.",
                "The tracker has no covariance output and is not an AB3DMOT/Kalman implementation.",
                "These results do not establish monitor or spoof-detection performance.",
            ],
        },
    }


def _lidar_track_config_score(report: Mapping[str, object]) -> Tuple[float, float, float, float]:
    tracker = report.get("tracker")
    if not isinstance(tracker, Mapping):
        raise ValueError("baseline report is missing tracker metrics")
    metrics = tracker.get("center_match_metrics_on_lidar_supported_vehicles")
    if not isinstance(metrics, Mapping):
        raise ValueError("baseline report is missing supported-vehicle track metrics")
    def number(name: str) -> float:
        value = metrics.get(name)
        return float(value) if isinstance(value, (int, float)) else 0.0
    return (
        number("f1"),
        number("recall"),
        number("precision"),
        -float(metrics.get("predictions", 0)),
    )


def _select_lidar_track_config(
    candidates: Sequence[Mapping[str, object]],
) -> Mapping[str, object]:
    if not candidates:
        raise ValueError("at least one LiDAR track-source candidate is required")
    return max(
        candidates,
        key=lambda candidate: _lidar_track_config_score(candidate["calibration_report"]),
    )


def calibrate_nuscenes_lidar_track_source(
    root: str,
    *,
    max_samples: int = 404,
) -> dict:
    """Choose geometric LiDAR tracker parameters on calibration scenes only."""
    if max_samples < 1:
        raise ValueError("max_samples must be positive")
    configs = (
        {
            "minimum_points": 8,
            "cluster_radius_m": 0.6,
            "voxel_size_m": 0.15,
            "confirmation_hits": 2,
            "maximum_missed_frames": 2,
        },
        {
            "minimum_points": 5,
            "cluster_radius_m": 0.5,
            "voxel_size_m": 0.15,
            "confirmation_hits": 2,
            "maximum_missed_frames": 2,
        },
        {
            "minimum_points": 12,
            "cluster_radius_m": 0.6,
            "voxel_size_m": 0.15,
            "confirmation_hits": 2,
            "maximum_missed_frames": 2,
        },
        {
            "minimum_points": 8,
            "cluster_radius_m": 0.8,
            "voxel_size_m": 0.15,
            "confirmation_hits": 2,
            "maximum_missed_frames": 2,
        },
        {
            "minimum_points": 8,
            "cluster_radius_m": 0.6,
            "voxel_size_m": 0.25,
            "confirmation_hits": 2,
            "maximum_missed_frames": 2,
        },
        {
            "minimum_points": 8,
            "cluster_radius_m": 0.6,
            "voxel_size_m": 0.15,
            "confirmation_hits": 3,
            "maximum_missed_frames": 1,
        },
    )
    candidates = []
    for config in configs:
        calibration_report = evaluate_nuscenes_lidar_baseline(
            root,
            max_samples=max_samples,
            scene_split="calibration",
            **config,
        )
        candidates.append(
            {
                "config": config,
                "calibration_report": calibration_report,
            }
        )
    selected = _select_lidar_track_config(candidates)
    selected_config = dict(selected["config"])
    holdout_report = evaluate_nuscenes_lidar_baseline(
        root,
        max_samples=max_samples,
        scene_split="holdout",
        **selected_config,
    )
    return {
        "dataset": "nuScenes mini",
        "method": (
            "scene-disjoint calibration-only selection of geometric "
            "detector/tracker parameters"
        ),
        "selection_metric": (
            "maximize supported-vehicle confirmed-track F1 on calibration; "
            "tie-break by recall, precision, then fewer predictions"
        ),
        "selected_config": selected_config,
        "calibration_report": selected["calibration_report"],
        "holdout_report": holdout_report,
        "candidate_summary": [
            {
                "config": candidate["config"],
                "calibration_supported_track_metrics": (
                    candidate["calibration_report"]["tracker"][
                        "center_match_metrics_on_lidar_supported_vehicles"
                    ]
                ),
            }
            for candidate in candidates
        ],
        "limitations": [
            "These are tuned geometric clusters, not a pretrained 3D detector.",
            "Selection uses annotation-based supported-vehicle center matching.",
            "Holding out scenes does not validate nuScenes trainval or K-Radar.",
        ],
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, help="nuScenes mini dataset root")
    parser.add_argument("--max-samples", type=int, default=20)
    parser.add_argument(
        "--minimum-points",
        type=int,
        default=8,
        help="Minimum downsampled points per geometric cluster",
    )
    parser.add_argument("--cluster-radius-m", type=float, default=0.6)
    parser.add_argument("--voxel-size-m", type=float, default=0.15)
    parser.add_argument("--minimum-height-m", type=float, default=-1.35)
    parser.add_argument("--maximum-height-m", type=float, default=3.0)
    parser.add_argument("--maximum-range-m", type=float, default=70.0)
    parser.add_argument("--confirmation-hits", type=int, default=2)
    parser.add_argument("--maximum-missed-frames", type=int, default=2)
    parser.add_argument("--maximum-track-distance-m", type=float, default=5.0)
    parser.add_argument("--velocity-smoothing", type=float, default=0.5)
    parser.add_argument(
        "--scene-split",
        choices=("all", "calibration", "holdout"),
        default="all",
        help="Evaluate all scenes or a scene-disjoint calibration/holdout 60/40 split",
    )
    parser.add_argument(
        "--calibrate-track-source",
        action="store_true",
        help="Select geometric detector/tracker parameters on calibration scenes",
    )
    parser.add_argument("--output", help="Write JSON report to this path")
    arguments = parser.parse_args(argv)
    if arguments.calibrate_track_source:
        report = calibrate_nuscenes_lidar_track_source(
            arguments.root,
            max_samples=arguments.max_samples,
        )
    else:
        report = evaluate_nuscenes_lidar_baseline(
            arguments.root,
            max_samples=arguments.max_samples,
            scene_split=arguments.scene_split,
            minimum_points=arguments.minimum_points,
            cluster_radius_m=arguments.cluster_radius_m,
            voxel_size_m=arguments.voxel_size_m,
            minimum_height_m=arguments.minimum_height_m,
            maximum_height_m=arguments.maximum_height_m,
            maximum_range_m=arguments.maximum_range_m,
            confirmation_hits=arguments.confirmation_hits,
            maximum_missed_frames=arguments.maximum_missed_frames,
            maximum_track_distance_m=arguments.maximum_track_distance_m,
            velocity_smoothing=arguments.velocity_smoothing,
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
