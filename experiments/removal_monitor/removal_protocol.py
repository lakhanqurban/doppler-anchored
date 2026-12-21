"""Protocol helpers for the detector-level LiDAR removal experiment."""

import hashlib
import math

import numpy as np

SEED = 0
CALIBRATION_SCENE_COUNT = 6
CALIBRATION_HASH_PREFIX = "phase1c-calibration-v1:"
FROZEN_CALIBRATION_SCENES = (
    "scene-0015",
    "scene-0016",
    "scene-0035",
    "scene-0038",
    "scene-0098",
    "scene-0102",
)
FROZEN_HOLDOUT_SCENES = (
    "scene-0003",
    "scene-0012",
    "scene-0013",
    "scene-0014",
    "scene-0017",
    "scene-0018",
    "scene-0036",
    "scene-0039",
    "scene-0092",
    "scene-0093",
    "scene-0094",
    "scene-0095",
    "scene-0096",
    "scene-0097",
    "scene-0099",
    "scene-0100",
    "scene-0101",
)
MAX_CLEAN_FALSE_ALARM_RATE = 0.05
POINT_TIME_COLUMN = 4
ALARM_EPISODE_MERGE_GAP_S = 1.0
RADAR_ASSOCIATION_MARGIN_M = 1.0
MOVING_SPEED_MIN_MPS = 2.0
MAX_RANGE_M = 50.0
FORWARD_AZIMUTH_RAD = math.pi / 4.0
RADAR_SPEED_MIN_MPS = 1.0
MAX_RADAR_OFFSET_S = 0.75
PERSISTENT_ATTACK_DURATION_S = 2.0
DETECTION_LATENCY_LIMIT_S = 1.0
MIN_TARGET_KEYFRAMES = 3


def select_calibration_scenes(val_scenes, calibration_count=CALIBRATION_SCENE_COUNT):
    """Choose calibration scenes by a stable hash, independent of data outcomes."""
    names = tuple(sorted(set(val_scenes)))
    if calibration_count < 1 or calibration_count >= len(names):
        raise ValueError("calibration count must leave at least one holdout scene")
    ranked = sorted(
        names,
        key=lambda name: hashlib.sha256(
            (CALIBRATION_HASH_PREFIX + name).encode("utf-8")
        ).hexdigest(),
    )
    calibration = tuple(sorted(ranked[:calibration_count]))
    holdout = tuple(name for name in names if name not in calibration)
    return calibration, holdout


def calibrate_point_count_threshold(observations, max_false_alarm_rate=MAX_CLEAN_FALSE_ALARM_RATE):
    """Return the largest point-count cutoff meeting the fixed clean FPR budget."""
    checkable = [
        row
        for row in observations
        if bool(row["radar_supported"])
    ]
    if not checkable:
        raise ValueError("no radar-checkable clean calibration observations")
    if not 0.0 <= max_false_alarm_rate <= 1.0:
        raise ValueError("false-alarm rate must be between zero and one")
    if any(int(row["lidar_point_count"]) < 0 for row in checkable):
        raise ValueError("LiDAR point counts must be non-negative")

    max_count = max(int(row["lidar_point_count"]) for row in checkable)
    selected = -1
    for threshold in range(max_count + 1):
        false_alarms = sum(
            not bool(row["detector_matched"])
            and int(row["lidar_point_count"]) <= threshold
            for row in checkable
        )
        if false_alarms / len(checkable) <= max_false_alarm_rate:
            selected = threshold
    return {
        "point_count_threshold": selected,
        "false_alarm_count": sum(
            not bool(row["detector_matched"])
            and int(row["lidar_point_count"]) <= selected
            for row in checkable
        ),
        "checkable_object_keyframes": len(checkable),
        "false_alarm_rate": (
            sum(
                not bool(row["detector_matched"])
                and int(row["lidar_point_count"]) <= selected
                for row in checkable
            )
            / len(checkable)
        ),
        "budget": float(max_false_alarm_rate),
    }


def is_alert_condition(*, radar_supported, detector_matched, lidar_point_count, point_count_threshold):
    """Evaluate the GT-attributed radar-without-detection plus point-count cue."""
    if not radar_supported or detector_matched:
        return False
    return int(lidar_point_count) <= int(point_count_threshold)


def _quaternion_rotation(wxyz):
    w, x, y, z = (float(value) for value in wxyz)
    return np.asarray(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _quaternion_slerp(first, second, fraction):
    first = np.asarray(first, dtype=np.float64)
    second = np.asarray(second, dtype=np.float64)
    first /= np.linalg.norm(first)
    second /= np.linalg.norm(second)
    dot = float(np.dot(first, second))
    if dot < 0:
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


def box_pose_at(track, timestamp_s):
    samples = track.get("pose_samples", ())
    velocity = np.asarray(track.get("velocity", (0.0, 0.0, 0.0)), dtype=np.float64)
    if not samples:
        annotation = track["annotation"]
        center = np.asarray(annotation["translation"], dtype=np.float64)
        center += velocity * (timestamp_s - float(track["timestamp"]))
        return center, tuple(float(value) for value in annotation["rotation"])
    if timestamp_s <= samples[0]["timestamp"]:
        sample = samples[0]
        center = sample["translation"] + velocity * (
            timestamp_s - sample["timestamp"]
        )
        return center, sample["rotation"]
    if timestamp_s >= samples[-1]["timestamp"]:
        sample = samples[-1]
        center = sample["translation"] + velocity * (
            timestamp_s - sample["timestamp"]
        )
        return center, sample["rotation"]
    for first, second in zip(samples, samples[1:]):
        if first["timestamp"] <= timestamp_s <= second["timestamp"]:
            fraction = (timestamp_s - first["timestamp"]) / (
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
    raise ValueError("box pose could not be interpolated")


def points_inside_track_box(points, track, global_to_lidar, frame_timestamp_s):
    """Mask motion-compensated sweep points inside an interpolated GT box."""
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] < POINT_TIME_COLUMN + 1:
        raise ValueError("points must have XYZ and a sweep time-offset column")
    if not len(points):
        return np.zeros(0, dtype=bool)

    global_to_lidar = np.asarray(global_to_lidar, dtype=np.float64)
    linear = global_to_lidar[:3, :3]
    translation = global_to_lidar[:3, 3]
    width, length, height = (
        float(value) for value in track["annotation"]["size"]
    )
    half_dimensions = np.asarray([length, width, height], dtype=np.float64) / 2.0
    offsets = points[:, POINT_TIME_COLUMN]
    mask = np.zeros(len(points), dtype=bool)

    for offset in np.unique(offsets):
        indices = np.flatnonzero(offsets == offset)
        point_time = float(frame_timestamp_s) - float(offset)
        center_global, box_rotation = box_pose_at(track, point_time)
        center_lidar = linear @ center_global + translation
        rotation_lidar = linear @ _quaternion_rotation(box_rotation)
        local = (points[indices, :3] - center_lidar) @ rotation_lidar
        mask[indices] = np.all(
            np.abs(local) <= half_dimensions + 1e-9,
            axis=1,
        )
    return mask


def remove_target_points_from_sweeps(
    points,
    track,
    global_to_lidar,
    frame_timestamp_s,
    attack_start_timestamp_s,
):
    """Remove target points only from sweeps recorded after the attack starts."""
    points = np.asarray(points)
    if points.ndim != 2 or points.shape[1] < POINT_TIME_COLUMN + 1:
        raise ValueError("points must have XYZ and a sweep time-offset column")
    if not len(points):
        return points.copy(), 0
    point_times = float(frame_timestamp_s) - points[:, POINT_TIME_COLUMN]
    attacked = point_times >= float(attack_start_timestamp_s) - 1e-9
    inside = points_inside_track_box(
        points,
        track,
        global_to_lidar,
        frame_timestamp_s,
    )
    remove = attacked & inside
    return points[~remove].copy(), int(np.count_nonzero(remove))


def choose_attack_target(instance_frame_counts, minimum_keyframes=MIN_TARGET_KEYFRAMES):
    """Pick a scene target without consulting radar, detector, or attack results."""
    candidates = [
        (int(count), str(instance_token))
        for instance_token, count in instance_frame_counts.items()
        if int(count) >= minimum_keyframes
    ]
    if not candidates:
        return None
    return min(
        (instance_token for _, instance_token in candidates),
        key=lambda instance_token: hashlib.sha256(
            f"phase1c-target-v1:{instance_token}".encode("utf-8")
        ).hexdigest(),
    )


def summarize_attack_trials(trials):
    """Count every selected target as an end-to-end trial, including misses."""
    selected = [
        row
        for row in trials
        if row.get("status") != "no_track_with_minimum_keyframes"
    ]
    checkable = [
        row for row in selected if row.get("radar_checkable_by_deadline", False)
    ]
    end_to_end_count = sum(
        bool(row.get("amended_detected_by_deadline", False)) for row in selected
    )
    conditional_count = sum(
        bool(row.get("amended_detected_by_deadline", False)) for row in checkable
    )
    return {
        "selected_attack_targets": len(selected),
        "completed_attack_trials": sum(
            row.get("status") == "completed" for row in selected
        ),
        "radar_checkable_by_deadline": len(checkable),
        "end_to_end_detection_count": end_to_end_count,
        "end_to_end_detection_rate": (
            end_to_end_count / len(selected) if selected else None
        ),
        "conditional_detection_count": conditional_count,
        "conditional_detection_rate": (
            conditional_count / len(checkable) if checkable else None
        ),
    }


def merge_alarm_times(alarm_times, merge_gap_s=ALARM_EPISODE_MERGE_GAP_S):
    merged = []
    for timestamp in sorted(float(value) for value in alarm_times):
        if not merged or timestamp - merged[-1] > merge_gap_s:
            merged.append(timestamp)
    return merged


def scene_bootstrap_ratio(per_scene_counts, *, replicates=10000, seed=SEED):
    """Percentile interval for a pooled numerator/denominator over scenes."""
    scenes = sorted(per_scene_counts)
    if not scenes:
        return None
    rng = np.random.default_rng(seed)
    ratios = []
    for _ in range(replicates):
        selected = rng.choice(scenes, size=len(scenes), replace=True)
        numerator = sum(per_scene_counts[scene][0] for scene in selected)
        denominator = sum(per_scene_counts[scene][1] for scene in selected)
        if denominator:
            ratios.append(numerator / denominator)
    if not ratios:
        return None
    return {
        "lower_95": float(np.quantile(ratios, 0.025, interpolation="linear")),
        "upper_95": float(np.quantile(ratios, 0.975, interpolation="linear")),
        "replicates": int(replicates),
        "seed": int(seed),
        "scene_count": len(scenes),
    }
