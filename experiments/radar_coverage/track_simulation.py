"""Calibrate and replay the preregistered track-level removal simulation."""

import argparse
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from doppler_anchored.nuscenes import read_nuscenes_radar_pcd

FULL_TRAIN_SCENES = (
    "scene-0061",
    "scene-0655",
    "scene-0757",
    "scene-1077",
    "scene-1094",
    "scene-1100",
)
FULL_VAL_SCENES = (
    "scene-0103",
    "scene-0553",
    "scene-0796",
    "scene-0916",
)
GT_CLASS_TO_MODEL = {
    "vehicle.car": "car",
    "vehicle.truck": "truck",
    "vehicle.bus": "bus",
    "vehicle.trailer": "trailer",
    "vehicle.construction": "construction_vehicle",
}
RADAR_KEEP_STATES = {
    "invalid_state": (0,),
    "dyn_prop": tuple(range(7)),
    "ambig_state": (3,),
}
RADAR_SPEED_MIN_MPS = 1.0
MOVING_SPEED_MIN_MPS = 2.0
MAX_RANGE_M = 50.0
FORWARD_AZIMUTH_RAD = math.pi / 4.0
MAX_RADAR_OFFSET_S = 0.75
MARGIN_SEARCH_CAP_M = 3.0
ASSOCIATION_MARGIN_M = 1.0
SPATIAL_TRACK_GATE_M = 10.0
PERSISTENCE_S = 1.0
PERSISTENCE_MIN_POSITIVES = 3
MAX_SAMPLE_GAP_S = 0.51
MAX_POSITIVE_GAP_S = 0.5
ATTACK_DURATION_S = 2.0
ATTACK_LEAD_IN_S = 1.0
DETECTION_LATENCY_LIMIT_S = 1.0
ALARM_MERGE_GAP_S = 1.0
SEED = 0
SUPPORTED_MODEL_CLASSES = frozenset(GT_CLASS_TO_MODEL.values())
FLOAT_EPSILON = 1e-9


def _read_json(path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _rotation(wxyz):
    w, x, y, z = (float(value) for value in wxyz)
    return np.asarray(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _sensor_to_global(calibration, ego_pose):
    sensor_to_ego = np.eye(4, dtype=np.float64)
    sensor_to_ego[:3, :3] = _rotation(calibration["rotation"])
    sensor_to_ego[:3, 3] = np.asarray(calibration["translation"], dtype=np.float64)
    ego_to_global = np.eye(4, dtype=np.float64)
    ego_to_global[:3, :3] = _rotation(ego_pose["rotation"])
    ego_to_global[:3, 3] = np.asarray(ego_pose["translation"], dtype=np.float64)
    return ego_to_global @ sensor_to_ego


def _transform_points(points, transform):
    points = np.asarray(points, dtype=np.float64).reshape((-1, 3))
    if not len(points):
        return points
    homogeneous = np.column_stack((points, np.ones(len(points), dtype=np.float64)))
    return (transform @ homogeneous.T).T[:, :3]


def _annotation_velocity(annotation, annotations, sample_timestamps):
    previous = annotations.get(annotation["prev"]) if annotation.get("prev") else None
    following = annotations.get(annotation["next"]) if annotation.get("next") else None
    if previous is not None and following is not None:
        start, end = previous, following
    elif previous is not None:
        start, end = previous, annotation
    elif following is not None:
        start, end = annotation, following
    else:
        return None

    start_time = sample_timestamps[start["sample_token"]] / 1_000_000.0
    end_time = sample_timestamps[end["sample_token"]] / 1_000_000.0
    duration = end_time - start_time
    if duration <= 0:
        return None
    start_xyz = np.asarray(start["translation"], dtype=np.float64)
    end_xyz = np.asarray(end["translation"], dtype=np.float64)
    return (end_xyz - start_xyz) / duration


def _model_class_for_category(category):
    for prefix, model_class in GT_CLASS_TO_MODEL.items():
        if category == prefix or category.startswith(prefix + "."):
            return model_class
    return None


def _sample_keyframes_by_channel(sample_data_records, calibrations, sensor_channels):
    records_by_sample = {}
    for record in sample_data_records:
        if not record["is_key_frame"]:
            continue
        sensor_token = calibrations[record["calibrated_sensor_token"]]["sensor_token"]
        channel = sensor_channels[sensor_token]
        records_by_sample.setdefault(record["sample_token"], []).append(
            (channel, record)
        )
    return records_by_sample


def _sample_data_by_channel(sample_data_records, calibrations, sensor_channels):
    records_by_sample = {}
    for record in sample_data_records:
        sensor_token = calibrations[record["calibrated_sensor_token"]]["sensor_token"]
        channel = sensor_channels[sensor_token]
        records_by_sample.setdefault(record["sample_token"], []).append(
            (channel, record)
        )
    return records_by_sample


def _merge_sweeps_by_timestamp(groups):
    grouped = {}
    for group in groups:
        timestamp_us = int(group["timestamp_microseconds"])
        merged = grouped.setdefault(
            timestamp_us,
            {
                "timestamp_microseconds": timestamp_us,
                "channels": set(),
                "sweep_count": 0,
                "points": [],
            },
        )
        merged["channels"].update(group["channels"])
        merged["sweep_count"] += int(group.get("sweep_count", 1))
        points = np.asarray(group["points_global"], dtype=np.float64).reshape((-1, 3))
        if len(points):
            merged["points"].append(points)

    result = []
    for timestamp_us in sorted(grouped):
        group = grouped[timestamp_us]
        result.append(
            {
                "timestamp_microseconds": timestamp_us,
                "timestamp": timestamp_us / 1_000_000.0,
                "channels": tuple(sorted(group["channels"])),
                "sweep_count": group["sweep_count"],
                "positions_global": (
                    np.vstack(group["points"])
                    if group["points"]
                    else np.empty((0, 3), dtype=np.float64)
                ),
            }
        )
    return result


def _instance_category_names(instance_records, categories):
    return {
        record["token"]: categories[record["category_token"]]
        for record in instance_records
    }


def point_to_box_distances(
    points_global,
    annotation,
    center_global=None,
    rotation_wxyz=None,
):
    points = np.asarray(points_global, dtype=np.float64).reshape((-1, 3))
    if not len(points):
        return np.empty(0, dtype=np.float64)
    center = (
        np.asarray(annotation["translation"], dtype=np.float64)
        if center_global is None
        else np.asarray(center_global, dtype=np.float64)
    )
    width, length, height = (float(value) for value in annotation["size"])
    half_dimensions = np.asarray([length, width, height], dtype=np.float64) / 2.0
    rotation = annotation["rotation"] if rotation_wxyz is None else rotation_wxyz
    local = (points - center) @ _rotation(rotation)
    outside = np.maximum(np.abs(local) - half_dimensions, 0.0)
    return np.linalg.norm(outside, axis=1)


def estimate_association_margin(nearest_distances, search_cap_m=3.0):
    values = np.asarray(
        [distance for distance in nearest_distances if distance is not None],
        dtype=np.float64,
    )
    total = len(nearest_distances)
    if total == 0:
        raise ValueError("No eligible object-keyframes are available for calibration")
    accepted = values[values <= search_cap_m]
    if not len(accepted):
        raise ValueError("No qualifying radar returns are within the search cap")
    return {
        "eligible_object_keyframes": total,
        "object_keyframes_with_return_within_cap": int(len(accepted)),
        "object_keyframes_without_return_within_cap": int(total - len(accepted)),
        "fraction_without_return_within_cap": float(
            (total - len(accepted)) / total
        ),
        "nearest_return_distance_p95_m": float(
            np.quantile(accepted, 0.95)
        ),
        "nearest_return_distance_min_m": float(np.min(accepted)),
        "nearest_return_distance_max_m": float(np.max(accepted)),
        "quantile_method": "NumPy linear",
        "search_cap_m": float(search_cap_m),
    }


def persistent_alarm_timestamps(windows):
    alarm_times = []
    run = []
    alarmed_in_run = False
    previous_positive_time = None
    for window in sorted(windows, key=lambda row: float(row["timestamp"])):
        if not window["positive"]:
            continue
        timestamp = float(window["timestamp"])
        if (
            previous_positive_time is not None
            and timestamp - previous_positive_time
            > MAX_POSITIVE_GAP_S + FLOAT_EPSILON
        ):
            run = []
            alarmed_in_run = False
        run.append(timestamp)
        if (
            not alarmed_in_run
            and len(run) >= PERSISTENCE_MIN_POSITIVES
            and run[-1] - run[0] + FLOAT_EPSILON >= PERSISTENCE_S
        ):
            alarm_times.append(timestamp)
            alarmed_in_run = True
        previous_positive_time = timestamp
    return _merge_alarm_times(alarm_times)


def _merge_alarm_times(alarm_times):
    merged = []
    for timestamp in sorted(alarm_times):
        if not merged or timestamp - merged[-1] >= ALARM_MERGE_GAP_S:
            merged.append(timestamp)
    return merged


def _frame_track(annotation, velocity, lidar_global_to_sensor, timestamp):
    center = np.asarray(annotation["translation"], dtype=np.float64)
    center_lidar = _transform_points(center.reshape((1, 3)), lidar_global_to_sensor)[0]
    range_m = float(np.linalg.norm(center_lidar[:2]))
    azimuth = abs(math.atan2(float(center_lidar[1]), float(center_lidar[0])))
    speed = float(np.linalg.norm(velocity[:2])) if velocity is not None else None
    return {
        "annotation": annotation,
        "instance_token": annotation["instance_token"],
        "velocity": (
            np.asarray(velocity, dtype=np.float64)
            if velocity is not None
            else np.zeros(3, dtype=np.float64)
        ),
        "speed_mps": speed,
        "range_m": range_m,
        "forward": bool(center_lidar[0] > 0 and azimuth <= FORWARD_AZIMUTH_RAD),
        "timestamp": timestamp,
    }


def _annotation_pose_samples(annotation, annotations, sample_timestamps):
    samples = []
    for token in (annotation.get("prev"), annotation["token"], annotation.get("next")):
        record = annotations.get(token) if token else None
        if record is None:
            continue
        timestamp = sample_timestamps[record["sample_token"]] / 1_000_000.0
        samples.append(
            {
                "timestamp": timestamp,
                "translation": np.asarray(record["translation"], dtype=np.float64),
                "rotation": tuple(float(value) for value in record["rotation"]),
            }
        )
    return sorted(samples, key=lambda row: row["timestamp"])


def _quaternion_slerp(first, second, fraction):
    first = np.asarray(first, dtype=np.float64)
    second = np.asarray(second, dtype=np.float64)
    first /= np.linalg.norm(first)
    second /= np.linalg.norm(second)
    dot = float(np.dot(first, second))
    if dot < 0.0:
        second = -second
        dot = -dot
    dot = min(max(dot, -1.0), 1.0)
    if dot > 0.9995:
        result = first + fraction * (second - first)
        return tuple((result / np.linalg.norm(result)).tolist())
    angle = math.acos(dot)
    sine = math.sin(angle)
    result = (
        math.sin((1.0 - fraction) * angle) / sine * first
        + math.sin(fraction * angle) / sine * second
    )
    return tuple(result.tolist())


def _is_eligible_target(track):
    return (
        track["speed_mps"] is not None
        and track["speed_mps"] >= MOVING_SPEED_MIN_MPS
        and track["forward"]
        and 0.0 < track["range_m"] <= MAX_RANGE_M
    )


def _load_frames(dataset_root, selected_scenes, include_radar_sweeps=False):
    metadata = dataset_root / "v1.0-mini"
    sample_data_records = _read_json(metadata / "sample_data.json")
    samples = {row["token"]: row for row in _read_json(metadata / "sample.json")}
    scenes = {row["token"]: row["name"] for row in _read_json(metadata / "scene.json")}
    calibrations = {
        row["token"]: row for row in _read_json(metadata / "calibrated_sensor.json")
    }
    sensor_channels = {
        row["token"]: row["channel"] for row in _read_json(metadata / "sensor.json")
    }
    sample_keyframes = _sample_keyframes_by_channel(
        sample_data_records,
        calibrations,
        sensor_channels,
    )
    sample_data_by_channel = _sample_data_by_channel(
        sample_data_records,
        calibrations,
        sensor_channels,
    )
    poses = {row["token"]: row for row in _read_json(metadata / "ego_pose.json")}
    categories = {row["token"]: row["name"] for row in _read_json(metadata / "category.json")}
    instance_categories = _instance_category_names(
        _read_json(metadata / "instance.json"),
        categories,
    )
    annotations = _read_json(metadata / "sample_annotation.json")
    annotations_by_token = {row["token"]: row for row in annotations}
    annotations_by_sample = {}
    for annotation in annotations:
        annotations_by_sample.setdefault(annotation["sample_token"], []).append(annotation)
    sample_timestamps = {row["token"]: row["timestamp"] for row in samples.values()}

    frames_by_scene = {scene: [] for scene in selected_scenes}
    for sample in samples.values():
        scene_name = scenes[sample["scene_token"]]
        if scene_name not in frames_by_scene:
            continue
        keyframe_records = sample_keyframes.get(sample["token"], [])
        sample_records = (
            sample_data_by_channel.get(sample["token"], [])
            if include_radar_sweeps
            else keyframe_records
        )
        lidar_records = [
            record
            for channel, record in keyframe_records
            if channel == "LIDAR_TOP"
        ]
        if len(lidar_records) != 1:
            raise ValueError(
                "expected one LIDAR_TOP keyframe for sample {}, found {}".format(
                    sample["token"], len(lidar_records)
                )
            )
        lidar_record = lidar_records[0]
        timestamp = lidar_record["timestamp"] / 1_000_000.0
        lidar_calibration = calibrations[lidar_record["calibrated_sensor_token"]]
        lidar_pose = poses[lidar_record["ego_pose_token"]]
        lidar_to_global = _sensor_to_global(lidar_calibration, lidar_pose)
        global_to_lidar = np.linalg.inv(lidar_to_global)

        supported_tracks = []
        active_tracks = []
        eligible_targets = []
        for annotation in annotations_by_sample.get(sample["token"], []):
            category = instance_categories[annotation["instance_token"]]
            if _model_class_for_category(category) not in SUPPORTED_MODEL_CLASSES:
                continue
            velocity = _annotation_velocity(
                annotation, annotations_by_token, sample_timestamps
            )
            track = _frame_track(annotation, velocity, global_to_lidar, timestamp)
            track["class"] = _model_class_for_category(category)
            track["pose_samples"] = _annotation_pose_samples(
                annotation,
                annotations_by_token,
                sample_timestamps,
            )
            supported_tracks.append(track)
            if track["forward"] and 0.0 < track["range_m"] <= MAX_RANGE_M:
                active_tracks.append(track)
            if _is_eligible_target(track):
                eligible_targets.append(track)

        radar_groups = []
        for channel, radar_record in sample_records:
            if not channel.startswith("RADAR_"):
                continue
            radar_timestamp = radar_record["timestamp"] / 1_000_000.0
            if abs(radar_timestamp - timestamp) > MAX_RADAR_OFFSET_S:
                continue
            radar_calibration = calibrations[radar_record["calibrated_sensor_token"]]
            radar_pose = poses[radar_record["ego_pose_token"]]
            returns = read_nuscenes_radar_pcd(
                str(dataset_root / radar_record["filename"]),
                timestamp_seconds=radar_timestamp,
                frame_id=channel,
                sigma_mps=0.5,
                keep_states=RADAR_KEEP_STATES,
            )
            selected = [
                radar_return
                for radar_return in returns
                if abs(radar_return.measured_radial_velocity_mps)
                >= RADAR_SPEED_MIN_MPS
            ]
            points_sensor = np.asarray(
                [radar_return.position_xyz_m for radar_return in selected],
                dtype=np.float64,
            ).reshape((-1, 3))
            radar_to_global = _sensor_to_global(radar_calibration, radar_pose)
            points_global = _transform_points(points_sensor, radar_to_global)
            points_lidar = _transform_points(points_global, global_to_lidar)
            if len(points_lidar):
                point_range = np.linalg.norm(points_lidar[:, :2], axis=1)
                azimuth = np.abs(
                    np.arctan2(points_lidar[:, 1], points_lidar[:, 0])
                )
                keep = (
                    (points_lidar[:, 0] > 0.0)
                    & (azimuth <= FORWARD_AZIMUTH_RAD)
                    & (point_range <= MAX_RANGE_M)
                )
                points_global = points_global[keep]
            radar_groups.append(
                {
                    "timestamp": radar_timestamp,
                    "timestamp_microseconds": int(radar_record["timestamp"]),
                    "channels": (channel,),
                    "points_global": points_global,
                }
            )
        if include_radar_sweeps:
            radar_groups = _merge_sweeps_by_timestamp(radar_groups)

        frames_by_scene[scene_name].append(
            {
                "scene": scene_name,
                "sample_token": sample["token"],
                "timestamp": timestamp,
                "global_to_lidar": global_to_lidar,
                "radar_groups": radar_groups,
                "supported_tracks": supported_tracks,
                "active_tracks": active_tracks,
                "eligible_targets": eligible_targets,
            }
        )

    for frames in frames_by_scene.values():
        frames.sort(key=lambda row: row["timestamp"])
    return frames_by_scene


def _aligned_box_center(track, radar_timestamp):
    return (
        np.asarray(track["annotation"]["translation"], dtype=np.float64)
        + track["velocity"] * (radar_timestamp - track["timestamp"])
    )


def _aligned_box_pose(track, radar_timestamp):
    samples = track.get("pose_samples", ())
    if not samples:
        return (
            _aligned_box_center(track, radar_timestamp),
            tuple(float(value) for value in track["annotation"]["rotation"]),
        )
    if radar_timestamp <= samples[0]["timestamp"]:
        sample = samples[0]
        center = sample["translation"] + track["velocity"] * (
            radar_timestamp - sample["timestamp"]
        )
        return center, sample["rotation"]
    if radar_timestamp >= samples[-1]["timestamp"]:
        sample = samples[-1]
        center = sample["translation"] + track["velocity"] * (
            radar_timestamp - sample["timestamp"]
        )
        return center, sample["rotation"]
    for first, second in zip(samples, samples[1:]):
        if first["timestamp"] <= radar_timestamp <= second["timestamp"]:
            fraction = (radar_timestamp - first["timestamp"]) / (
                second["timestamp"] - first["timestamp"]
            )
            center = first["translation"] + fraction * (
                second["translation"] - first["translation"]
            )
            rotation = _quaternion_slerp(
                first["rotation"],
                second["rotation"],
                fraction,
            )
            return center, rotation
    raise ValueError("Radar timestamp could not be bracketed by annotation poses")


def _track_is_observable(frame, track, radar_timestamp):
    center, _ = _aligned_box_pose(track, radar_timestamp)
    center_lidar = _transform_points(
        center.reshape((1, 3)),
        frame["global_to_lidar"],
    )[0]
    range_m = float(np.linalg.norm(center_lidar[:2]))
    azimuth = abs(math.atan2(float(center_lidar[1]), float(center_lidar[0])))
    return (
        center_lidar[0] > 0.0
        and azimuth <= FORWARD_AZIMUTH_RAD
        and 0.0 < range_m <= MAX_RANGE_M
    )


def _nearest_distance_for_track(frame, track):
    nearest = None
    for group in frame["radar_groups"]:
        points = group["points_global"]
        if not len(points):
            continue
        distances = point_to_box_distances(
            points,
            track["annotation"],
            center_global=_aligned_box_center(track, group["timestamp"]),
        )
        distance = float(np.min(distances))
        if nearest is None or distance < nearest:
            nearest = distance
    return nearest


def _calibrate_margin(frames_by_scene, preregistration_sha256):
    nearest_distances = []
    for scene in FULL_TRAIN_SCENES:
        for frame in frames_by_scene[scene]:
            nearest_distances.extend(
                _nearest_distance_for_track(frame, track)
                for track in frame["eligible_targets"]
            )
    estimate = estimate_association_margin(
        nearest_distances,
        search_cap_m=MARGIN_SEARCH_CAP_M,
    )
    return {
        "status": "calibrated_before_attack_replay",
        "scene_split": "six mini scenes in official nuScenes full train",
        "scenes": list(FULL_TRAIN_SCENES),
        "preregistration_sha256": preregistration_sha256,
        "filters": {
            "radar_abs_ego_compensated_radial_speed_min_mps": RADAR_SPEED_MIN_MPS,
            "radar_states": {
                key: list(values) for key, values in RADAR_KEEP_STATES.items()
            },
            "max_range_m": MAX_RANGE_M,
            "forward_sector": "keyframe LiDAR x>0 and abs(azimuth)<=45 degrees",
            "max_radar_keyframe_offset_seconds": MAX_RADAR_OFFSET_S,
            "moving_gt_horizontal_speed_min_mps": MOVING_SPEED_MIN_MPS,
        },
        "association_margin_m": estimate["nearest_return_distance_p95_m"],
        "margin_estimate": estimate,
        "interpretation": (
            "Nearest-return envelope from object-keyframes with a qualifying "
            "return within the 3 m search cap; not a labeled true-target residual."
        ),
    }


def _unmatched_points(frame, margin_m, active_tracks=None, exclude_instance=None):
    tracks = frame["active_tracks"] if active_tracks is None else active_tracks
    unmatched_groups = []
    for group in frame["radar_groups"]:
        points = group["positions_global"]
        if not len(points):
            continue
        associated = np.zeros(len(points), dtype=bool)
        for track in tracks:
            if track["instance_token"] == exclude_instance:
                continue
            center, rotation = _aligned_box_pose(track, group["timestamp"])
            distances = point_to_box_distances(
                points,
                track["annotation"],
                center_global=center,
                rotation_wxyz=rotation,
            )
            associated |= distances <= margin_m + FLOAT_EPSILON
        unmatched = points[~associated]
        if len(unmatched):
            unmatched_groups.append(
                {
                    "timestamp": group["timestamp"],
                    "timestamp_microseconds": group["timestamp_microseconds"],
                    "channels": group["channels"],
                    "positions_global": unmatched,
                }
            )
    return unmatched_groups


def _target_unmatched_points(frame, target, margin_m):
    unmatched_groups = _unmatched_points(
        frame,
        margin_m,
        exclude_instance=target["instance_token"],
    )
    target_groups = []
    for group in unmatched_groups:
        if not _track_is_observable(frame, target, group["timestamp"]):
            continue
        center, rotation = _aligned_box_pose(target, group["timestamp"])
        distances = point_to_box_distances(
            group["positions_global"],
            target["annotation"],
            center_global=center,
            rotation_wxyz=rotation,
        )
        points = group["positions_global"][
            distances <= margin_m + FLOAT_EPSILON
        ]
        if len(points):
            target_groups.append(
                {
                    "timestamp": group["timestamp"],
                    "timestamp_microseconds": group["timestamp_microseconds"],
                    "channels": group["channels"],
                    "positions_global": points,
                }
            )
    return target_groups


def _scene_duration_minutes(frames):
    if not frames:
        return 0.0
    timestamps = [frame["timestamp"] for frame in frames]
    intervals = [
        right - left
        for left, right in zip(timestamps, timestamps[1:])
        if right > left
    ]
    final_window = statistics.median(intervals) if intervals else 0.5
    return (timestamps[-1] - timestamps[0] + final_window) / 60.0


def _clean_alarm_timestamps(unmatched_groups):
    tracks = []
    alarm_times = []
    next_track_id = 0
    for group in sorted(unmatched_groups, key=lambda row: row["timestamp"]):
        timestamp = float(group["timestamp"])
        points = np.asarray(
            group["positions_global"],
            dtype=np.float64,
        ).reshape((-1, 3))
        if not len(points):
            continue
        order = np.lexsort((points[:, 2], points[:, 1], points[:, 0]))
        points = points[order]
        tracks = [
            track
            for track in tracks
            if timestamp - track["last_timestamp"]
            <= MAX_POSITIVE_GAP_S + FLOAT_EPSILON
        ]
        pairs = []
        for track_index, track in enumerate(tracks):
            distances = np.linalg.norm(points - track["last_position"], axis=1)
            for point_index in np.flatnonzero(
                distances <= SPATIAL_TRACK_GATE_M + FLOAT_EPSILON
            ):
                pairs.append(
                    (
                        float(distances[point_index]),
                        track["id"],
                        int(point_index),
                        track_index,
                    )
                )
        pairs.sort()
        matched_tracks = set()
        matched_points = set()
        matched = []
        for _, _, point_index, track_index in pairs:
            if track_index in matched_tracks or point_index in matched_points:
                continue
            matched_tracks.add(track_index)
            matched_points.add(point_index)
            matched.append((track_index, point_index))
        for track_index, point_index in matched:
            track = tracks[track_index]
            track["last_timestamp"] = timestamp
            track["last_position"] = points[point_index]
            track["positive_timestamps"].append(timestamp)
            if (
                not track["alarmed"]
                and len(track["positive_timestamps"]) >= PERSISTENCE_MIN_POSITIVES
                and timestamp - track["positive_timestamps"][0]
                + FLOAT_EPSILON
                >= PERSISTENCE_S
            ):
                alarm_times.append(timestamp)
                track["alarmed"] = True
        for point_index, point in enumerate(points):
            if point_index in matched_points:
                continue
            tracks.append(
                {
                    "id": next_track_id,
                    "last_timestamp": timestamp,
                    "last_position": point,
                    "positive_timestamps": [timestamp],
                    "alarmed": False,
                }
            )
            next_track_id += 1
    return _merge_alarm_times(alarm_times)


def _measure_clean_scene(frames, margin_m):
    sweep_groups = {}
    unmatched_groups = {}
    unmatched_return_count = 0
    for frame in frames:
        for group in frame["radar_groups"]:
            sweep_groups[group["timestamp_microseconds"]] = group
        unmatched = _unmatched_points(frame, margin_m)
        for group in unmatched:
            key = group["timestamp_microseconds"]
            unmatched_groups[key] = group
            unmatched_return_count += len(group["positions_global"])
    alarm_episodes = _clean_alarm_timestamps(
        list(unmatched_groups.values())
    )
    duration_minutes = _scene_duration_minutes(frames)
    return {
        "radar_timestamp_groups": len(sweep_groups),
        "candidate_positive_sweep_groups": len(unmatched_groups),
        "candidate_sweep_group_false_positive_rate": (
            len(unmatched_groups) / len(sweep_groups) if sweep_groups else None
        ),
        "unmatched_radar_returns": unmatched_return_count,
        "persistent_alarm_episodes": len(alarm_episodes),
        "scene_duration_minutes": duration_minutes,
        "alarm_episodes_per_scene_minute": (
            len(alarm_episodes) / duration_minutes if duration_minutes else None
        ),
    }


def _track_onset_candidates(frames):
    tracks_by_frame = [
        {track["instance_token"]: track for track in frame["supported_tracks"]}
        for frame in frames
    ]
    candidates = {}
    eligible_observations = 0
    for index, frame in enumerate(frames):
        for target in frame["eligible_targets"]:
            eligible_observations += 1
            instance_token = target["instance_token"]
            if index < 2:
                continue
            lead_indices = (index - 2, index - 1)
            if any(instance_token not in tracks_by_frame[i] for i in lead_indices):
                continue
            if (
                frame["timestamp"] - frames[index - 2]["timestamp"]
                < ATTACK_LEAD_IN_S - FLOAT_EPSILON
            ):
                continue
            if any(
                frames[i + 1]["timestamp"] - frames[i]["timestamp"]
                > MAX_SAMPLE_GAP_S + FLOAT_EPSILON
                for i in (index - 2, index - 1)
            ):
                continue

            end_time = frame["timestamp"] + ATTACK_DURATION_S
            event_indices = [
                i
                for i in range(index, len(frames))
                if frames[i]["timestamp"] < end_time - FLOAT_EPSILON
            ]
            if len(event_indices) < 4:
                continue
            if any(
                instance_token not in tracks_by_frame[i] for i in event_indices
            ):
                continue
            if any(
                frames[i + 1]["timestamp"] - frames[i]["timestamp"]
                > MAX_SAMPLE_GAP_S + FLOAT_EPSILON
                for i in range(index, event_indices[-1])
            ):
                continue
            if (
                frames[event_indices[-1]]["timestamp"] - frame["timestamp"]
                < ATTACK_DURATION_S - MAX_SAMPLE_GAP_S - FLOAT_EPSILON
            ):
                continue
            if event_indices[-1] + 1 >= len(frames):
                continue
            if (
                frames[event_indices[-1] + 1]["timestamp"]
                - frames[event_indices[-1]]["timestamp"]
                > MAX_SAMPLE_GAP_S + FLOAT_EPSILON
            ):
                continue
            candidates.setdefault(instance_token, []).append(
                {
                    "onset_index": index,
                    "event_indices": event_indices,
                }
            )
    return candidates, eligible_observations


def _select_attack_trials(frames_by_scene):
    rng = np.random.default_rng(SEED)
    trials = []
    eligible_observations = 0
    eligible_tracks = 0
    tracks_without_window = 0
    for scene in FULL_VAL_SCENES:
        frames = frames_by_scene[scene]
        candidates, scene_eligible_observations = _track_onset_candidates(frames)
        eligible_observations += scene_eligible_observations
        eligible_tracks += len(candidates)
        tracks = {
            track["instance_token"]
            for frame in frames
            for track in frame["eligible_targets"]
        }
        tracks_without_window += len(tracks - set(candidates))
        for instance_token in sorted(candidates):
            options = candidates[instance_token]
            selected_index = int(rng.integers(0, len(options)))
            selected = options[selected_index]
            trials.append(
                {
                    "scene": scene,
                    "instance_token": instance_token,
                    "onset_index": selected["onset_index"],
                    "event_indices": selected["event_indices"],
                }
            )
    return {
        "trials": trials,
        "eligible_track_observations": eligible_observations,
        "eligible_tracks_with_valid_window": eligible_tracks,
        "eligible_tracks_without_valid_window": tracks_without_window,
    }


def _evaluate_attack_trial(frames, trial, margin_m):
    instance_token = trial["instance_token"]
    event_indices = trial["event_indices"]
    onset = frames[trial["onset_index"]]["timestamp"]
    target_events = {}
    checkable = False
    for index in event_indices:
        frame = frames[index]
        target = next(
            (
                track
                for track in frame["supported_tracks"]
                if track["instance_token"] == instance_token
            ),
            None,
        )
        if target is None:
            raise ValueError("Attack target disappeared inside a frozen event window")
        target_groups = _target_unmatched_points(frame, target, margin_m)
        target_return_count = sum(
            len(group["positions_global"]) for group in target_groups
        )
        target_positive = target_return_count > 0
        checkable = checkable or target_positive
        for group in target_groups:
            target_events[group["timestamp_microseconds"]] = {
                "timestamp": group["timestamp"],
                "positive": True,
            }
    alarm_times = persistent_alarm_timestamps(
        list(target_events.values())
    )
    in_time = [
        alarm_time
        for alarm_time in alarm_times
        if alarm_time - onset <= DETECTION_LATENCY_LIMIT_S + FLOAT_EPSILON
    ]
    latency = in_time[0] - onset if in_time else None
    return {
        "checkable": checkable,
        "detected": latency is not None,
        "latency_seconds": latency,
    }


def _attack_summary(frames_by_scene, margin_m):
    schedule = _select_attack_trials(frames_by_scene)
    by_scene = {
        scene: {
            "eligible_tracks_with_valid_window": 0,
            "trials": 0,
            "checkable_trials": 0,
            "detected_trials": 0,
            "uncheckable_trials": 0,
            "detected_checkable_trials": 0,
        }
        for scene in FULL_VAL_SCENES
    }
    latencies = []
    trial_count = checkable_count = detected_count = 0
    for trial in schedule["trials"]:
        result = _evaluate_attack_trial(
            frames_by_scene[trial["scene"]],
            trial,
            margin_m,
        )
        row = by_scene[trial["scene"]]
        row["eligible_tracks_with_valid_window"] += 1
        row["trials"] += 1
        row["checkable_trials"] += int(result["checkable"])
        row["uncheckable_trials"] += int(not result["checkable"])
        row["detected_trials"] += int(result["detected"])
        row["detected_checkable_trials"] += int(
            result["detected"] and result["checkable"]
        )
        trial_count += 1
        checkable_count += int(result["checkable"])
        detected_count += int(result["detected"])
        if result["latency_seconds"] is not None:
            latencies.append(result["latency_seconds"])
    return {
        "seed": SEED,
        "random_generator": "NumPy default_rng / PCG64",
        "eligible_track_observations": schedule["eligible_track_observations"],
        "eligible_tracks_with_valid_window": schedule[
            "eligible_tracks_with_valid_window"
        ],
        "eligible_tracks_without_valid_window": schedule[
            "eligible_tracks_without_valid_window"
        ],
        "trials": trial_count,
        "checkable_trials": checkable_count,
        "uncheckable_trials": trial_count - checkable_count,
        "detected_trials": detected_count,
        "end_to_end_detection_rate": (
            detected_count / trial_count if trial_count else None
        ),
        "conditional_detection_rate_on_checkable": (
            sum(row["detected_checkable_trials"] for row in by_scene.values())
            / checkable_count
            if checkable_count
            else None
        ),
        "median_detection_latency_seconds": (
            statistics.median(latencies) if latencies else None
        ),
        "detection_latency_limit_seconds": DETECTION_LATENCY_LIMIT_S,
        "maximum_sample_gap_seconds": MAX_SAMPLE_GAP_S,
        "per_scene": by_scene,
    }


def _summarize_clean_splits(frames_by_scene, margin_m):
    split_scenes = {
        "official_full_train_calibration": FULL_TRAIN_SCENES,
        "official_full_val_holdout": FULL_VAL_SCENES,
    }
    result = {}
    for split_name, scene_names in split_scenes.items():
        if not all(scene in frames_by_scene for scene in scene_names):
            continue
        per_scene = {
            scene: _measure_clean_scene(frames_by_scene[scene], margin_m)
            for scene in scene_names
        }
        total_sweeps = sum(
            row["radar_timestamp_groups"] for row in per_scene.values()
        )
        total_positive = sum(
            row["candidate_positive_sweep_groups"] for row in per_scene.values()
        )
        total_unmatched_returns = sum(
            row["unmatched_radar_returns"] for row in per_scene.values()
        )
        total_episodes = sum(
            row["persistent_alarm_episodes"] for row in per_scene.values()
        )
        total_minutes = sum(
            row["scene_duration_minutes"] for row in per_scene.values()
        )
        result[split_name] = {
            "scene_count": len(scene_names),
            "scenes": list(scene_names),
            "radar_timestamp_groups": total_sweeps,
            "candidate_positive_sweep_groups": total_positive,
            "candidate_sweep_group_false_positive_rate": (
                total_positive / total_sweeps if total_sweeps else None
            ),
            "unmatched_radar_returns": total_unmatched_returns,
            "persistent_alarm_episodes": total_episodes,
            "scene_duration_minutes": total_minutes,
            "alarm_episodes_per_scene_minute": (
                total_episodes / total_minutes if total_minutes else None
            ),
            "per_scene": per_scene,
        }
    return result


def _replay_stage_scenes(stage):
    if stage == "train-clean":
        return FULL_TRAIN_SCENES
    if stage in ("val-clean", "val-injections"):
        return FULL_VAL_SCENES
    raise ValueError("Unsupported replay stage: {}".format(stage))


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def _write_json(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))


def _calibration_mode(args, preregistration_sha256):
    frames_by_scene = _load_frames(args.dataset_root.resolve(), FULL_TRAIN_SCENES)
    return _calibrate_margin(frames_by_scene, preregistration_sha256)


def _replay_mode(args, preregistration_sha256):
    margin_calibration = _read_json(args.margin_calibration)
    if margin_calibration["scenes"] != list(FULL_TRAIN_SCENES):
        raise ValueError("Margin calibration does not use the frozen official-train scenes")
    scene_names = _replay_stage_scenes(args.stage)
    frames_by_scene = _load_frames(
        args.dataset_root.resolve(),
        scene_names,
        include_radar_sweeps=True,
    )
    result = {
        "status": "completed_track_level_simulation",
        "stage": args.stage,
        "preregistration_sha256": preregistration_sha256,
        "margin_calibration_sha256": _sha256(args.margin_calibration),
        "margin_calibration": {
            "historical_observed_margin_m": float(
                margin_calibration["association_margin_m"]
            ),
            "used_for_primary_replay": False,
            "historical_preregistration_sha256": margin_calibration[
                "preregistration_sha256"
            ],
        },
        "association_margin_protocol": {
            "primary_margin_m": ASSOCIATION_MARGIN_M,
            "geometry": "Euclidean distance to oriented 3D box surface",
            "vertical_tolerance_m": ASSOCIATION_MARGIN_M,
            "sensitivity_margins_m": [0.0, MARGIN_SEARCH_CAP_M],
            "search_cap_m": MARGIN_SEARCH_CAP_M,
            "historical_no_return_fraction_within_cap": margin_calibration[
                "margin_estimate"
            ]["fraction_without_return_within_cap"],
        },
        "scene_split": {"scenes_in_this_stage": list(scene_names)},
        "false_alarm_protocol": {
            "candidate_sweep_group_false_positive_rate": (
                "clean radar timestamp groups with >=1 unexplained qualifying "
                "return divided by all observed radar timestamp groups"
            ),
            "alarm_persistence": (
                "three positive radar timestamp groups spanning at least 1.0 s; "
                "no-return groups are neutral; reset only when consecutive "
                "positive groups are more than 0.5 s apart"
            ),
            "clean_track_gate_m": SPATIAL_TRACK_GATE_M,
            "timestamp_merge": (
                "combine radar channels with the same recorded microsecond "
                "timestamp; each timestamp group contributes at most one "
                "positive per linked return track"
            ),
            "clean_return_linking": (
                "one-to-one nearest-position matching in the ego-compensated "
                "global frame, at most 10.0 m between consecutive positives; "
                "ties use stable track ID then lexicographic position"
            ),
            "gt_pose_interpolation": (
                "linear translation and shortest-path quaternion SLERP between "
                "adjacent annotations; velocity extrapolation and nearest "
                "orientation outside the bracket"
            ),
            "no_return_and_unobservable_behavior": (
                "no-return timestamp groups and targets outside the forward/"
                "range observation region do not reset persistence; only a "
                "positive-to-positive gap over 0.5 s resets it"
            ),
            "alarm_episode_merge_gap_seconds": ALARM_MERGE_GAP_S,
            "reference_candidate_sweep_group_fpr": 0.05,
            "threshold_tuning": "none; 5% is a reporting reference only",
        },
        "limits": [
            "GT tracks are the simulated LiDAR-track source; this is not detector or point-removal evaluation.",
            "Unmatched-return cause is unresolved and can include ghosts, multipath, unsupported objects, or association error.",
            "Clean return linking is a deterministic proximity tracker, not a learned radar tracker.",
            "Target attribution uses GT boxes and is an oracle upper-bound diagnostic.",
            "Four holdout scenes are insufficient for meaningful scene-bootstrap uncertainty.",
        ],
    }
    if args.stage in ("train-clean", "val-clean"):
        result["clean_results"] = _summarize_clean_splits(
            frames_by_scene,
            ASSOCIATION_MARGIN_M,
        )
        result["clean_sensitivity"] = {
            "zero_margin": _summarize_clean_splits(frames_by_scene, 0.0),
            "three_meter_margin": _summarize_clean_splits(
                frames_by_scene,
                MARGIN_SEARCH_CAP_M,
            ),
        }
    else:
        result["attack_results"] = {
            "fixed_margin": _attack_summary(
                frames_by_scene,
                ASSOCIATION_MARGIN_M,
            ),
            "zero_margin_sensitivity": _attack_summary(frames_by_scene, 0.0),
            "three_meter_margin_sensitivity": _attack_summary(
                frames_by_scene,
                MARGIN_SEARCH_CAP_M,
            ),
        }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("calibrate-margin", "replay"), required=True)
    parser.add_argument(
        "--stage",
        choices=("train-clean", "val-clean", "val-injections"),
        help="Select exactly one frozen replay stage; required with --mode replay.",
    )
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--preregistration", type=Path, default=(
        PROJECT_ROOT / "reports" / "phase1b-preregistration.md"
    ))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--margin-calibration", type=Path)
    args = parser.parse_args()

    preregistration_sha256 = _sha256(args.preregistration)
    if args.mode == "calibrate-margin":
        result = _calibration_mode(args, preregistration_sha256)
    else:
        if args.stage is None:
            parser.error("--stage is required in replay mode")
        if args.margin_calibration is None:
            parser.error("--margin-calibration is required in replay mode")
        result = _replay_mode(args, preregistration_sha256)
    _write_json(args.output, result)


if __name__ == "__main__":
    main()
