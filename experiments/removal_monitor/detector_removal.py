"""Run the frozen clean-calibration and PointPillars removal experiment."""

import argparse
import hashlib
import json
import math
import random
import statistics
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "experiments" / "scene_mapping"))
sys.path.insert(0, str(PROJECT_ROOT / "experiments" / "detector_smoke"))
sys.path.insert(0, str(PROJECT_ROOT / "experiments" / "radar_coverage"))

from doppler_anchored.nuscenes import read_nuscenes_radar_pcd
from map_part_scenes import iter_json_array
from removal_protocol import (
    CALIBRATION_SCENE_COUNT,
    DETECTION_LATENCY_LIMIT_S,
    FROZEN_CALIBRATION_SCENES,
    FROZEN_HOLDOUT_SCENES,
    MAX_RADAR_OFFSET_S,
    MAX_RANGE_M,
    MIN_TARGET_KEYFRAMES,
    MOVING_SPEED_MIN_MPS,
    PERSISTENT_ATTACK_DURATION_S,
    RADAR_ASSOCIATION_MARGIN_M,
    RADAR_SPEED_MIN_MPS,
    box_pose_at,
    calibrate_point_count_threshold,
    choose_attack_target,
    is_alert_condition,
    merge_alarm_times,
    points_inside_track_box,
    remove_target_points_from_sweeps,
    scene_bootstrap_ratio,
    select_calibration_scenes,
    summarize_attack_trials,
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
RADAR_SIGMA_MPS = 0.5
DETECTOR_SCORE_THRESHOLD = 0.3
DETECTOR_MATCH_DISTANCE_M = 2.0
LIDAR_SWEEP_COUNT = 10
SEED = 0
OPENPCDET_VERSION = "0.5.2"
NUMPY_VERSION = "1.23.5"
PYTORCH_VERSION = "1.10.0+cu113"
DETECTOR_CHECKPOINT_SHA256 = (
    "0D241EDCFC089A1D1901C2747EA9CB8CB3EEC80C9E86A551727AC526E063E77D"
)
DETECTOR_CONFIG_SHA256 = (
    "1F628098208D1619D9373AB8FF90904A4E3582227D5676EA9EF5A94530848DAD"
)
LIDAR_ARCHIVE_BYTES = 13_753_425_271
LIDAR_ARCHIVE_SHA256 = (
    "637428ACA9716CD140A117645178799672B7A747CC997B27CA5FC9EAA6A9B8DB"
)


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def _read_json(path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _iter_json(path):
    with path.open("r", encoding="utf-8") as handle:
        yield from iter_json_array(handle)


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
    return (
        np.asarray(end["translation"], dtype=np.float64)
        - np.asarray(start["translation"], dtype=np.float64)
    ) / duration


def _annotation_pose_samples(annotation, annotations, sample_timestamps):
    samples = []
    for token in (annotation.get("prev"), annotation["token"], annotation.get("next")):
        record = annotations.get(token) if token else None
        if record is None:
            continue
        samples.append(
            {
                "timestamp": sample_timestamps[record["sample_token"]] / 1_000_000.0,
                "translation": np.asarray(record["translation"], dtype=np.float64),
                "rotation": tuple(float(value) for value in record["rotation"]),
            }
        )
    return sorted(samples, key=lambda row: row["timestamp"])


def _model_class(category_name):
    for prefix, model_name in GT_CLASS_TO_MODEL.items():
        if category_name == prefix or category_name.startswith(prefix + "."):
            return model_name
    return None


def _load_metadata(dataset_root, scene_names):
    metadata_root = dataset_root / "v1.0-trainval"
    if not metadata_root.is_dir():
        raise FileNotFoundError("missing v1.0-trainval metadata directory")

    scene_rows = _read_json(metadata_root / "scene.json")
    scene_tokens = {
        row["token"]: row["name"]
        for row in scene_rows
        if row["name"] in set(scene_names)
    }
    if set(scene_tokens.values()) != set(scene_names):
        missing = sorted(set(scene_names) - set(scene_tokens.values()))
        raise ValueError(f"official scene metadata is missing: {missing}")

    selected_samples = {}
    for row in _iter_json(metadata_root / "sample.json"):
        if row["scene_token"] in scene_tokens:
            selected_samples[row["token"]] = row
    sample_tokens = set(selected_samples)

    sample_data_by_token = {}
    sample_data_by_sample = {}
    calibration_tokens = set()
    pose_tokens = set()
    for row in _iter_json(metadata_root / "sample_data.json"):
        if row["sample_token"] not in sample_tokens:
            continue
        filename = row["filename"]
        if not (
            filename.startswith(("samples/LIDAR_TOP/", "sweeps/LIDAR_TOP/"))
            or filename.startswith(("samples/RADAR_", "sweeps/RADAR_"))
        ):
            continue
        sample_data_by_token[row["token"]] = row
        sample_data_by_sample.setdefault(row["sample_token"], []).append(row)
        calibration_tokens.add(row["calibrated_sensor_token"])
        pose_tokens.add(row["ego_pose_token"])

    calibrations = {
        row["token"]: row
        for row in _iter_json(metadata_root / "calibrated_sensor.json")
        if row["token"] in calibration_tokens
    }
    poses = {
        row["token"]: row
        for row in _iter_json(metadata_root / "ego_pose.json")
        if row["token"] in pose_tokens
    }
    sensors = {
        row["token"]: row["channel"]
        for row in _read_json(metadata_root / "sensor.json")
    }

    annotations_by_token = {}
    annotations_by_sample = {}
    instance_tokens = set()
    for row in _iter_json(metadata_root / "sample_annotation.json"):
        if row["sample_token"] in sample_tokens:
            annotations_by_token[row["token"]] = row
            annotations_by_sample.setdefault(row["sample_token"], []).append(row)
            instance_tokens.add(row["instance_token"])
    categories = {
        row["token"]: row["name"]
        for row in _read_json(metadata_root / "category.json")
    }
    instance_categories = {
        row["token"]: categories[row["category_token"]]
        for row in _iter_json(metadata_root / "instance.json")
        if row["token"] in instance_tokens
    }
    sample_timestamps = {
        token: row["timestamp"] for token, row in selected_samples.items()
    }

    return {
        "scene_tokens": scene_tokens,
        "samples": selected_samples,
        "sample_data_by_token": sample_data_by_token,
        "sample_data_by_sample": sample_data_by_sample,
        "calibrations": calibrations,
        "poses": poses,
        "sensors": sensors,
        "annotations_by_token": annotations_by_token,
        "annotations_by_sample": annotations_by_sample,
        "instance_categories": instance_categories,
        "sample_timestamps": sample_timestamps,
    }


def _load_radar_groups(dataset_root, records, metadata, lidar_timestamp, global_to_lidar):
    groups = []
    for record in records:
        filename = record["filename"]
        if not filename.startswith(("samples/RADAR_", "sweeps/RADAR_")):
            continue
        timestamp = int(record["timestamp"]) / 1_000_000.0
        if abs(timestamp - lidar_timestamp) > MAX_RADAR_OFFSET_S:
            continue
        calibration = metadata["calibrations"][record["calibrated_sensor_token"]]
        pose = metadata["poses"][record["ego_pose_token"]]
        channel = filename.split("/")[1]
        returns = read_nuscenes_radar_pcd(
            str(dataset_root / filename),
            timestamp_seconds=timestamp,
            frame_id=channel,
            sigma_mps=RADAR_SIGMA_MPS,
            keep_states=RADAR_KEEP_STATES,
        )
        returns = [
            radar_return
            for radar_return in returns
            if abs(radar_return.measured_radial_velocity_mps)
            >= RADAR_SPEED_MIN_MPS
        ]
        points_sensor = np.asarray(
            [radar_return.position_xyz_m for radar_return in returns],
            dtype=np.float64,
        ).reshape((-1, 3))
        radar_to_global = _sensor_to_global(calibration, pose)
        points_global = _transform_points(points_sensor, radar_to_global)
        points_lidar = _transform_points(points_global, global_to_lidar)
        if len(points_lidar):
            ranges = np.linalg.norm(points_lidar[:, :2], axis=1)
            azimuths = np.abs(np.arctan2(points_lidar[:, 1], points_lidar[:, 0]))
            keep = (
                (points_lidar[:, 0] > 0.0)
                & (azimuths <= math.pi / 4.0)
                & (ranges <= MAX_RANGE_M)
            )
            points_global = points_global[keep]
        groups.append(
            {
                "timestamp": timestamp,
                "points_global": points_global,
                "channel": channel,
            }
        )
    return groups


def _build_scene_frames(dataset_root, metadata, scene_names):
    from track_simulation import point_to_box_distances
    from detector_sanity import (
        _sensor_to_global as detector_sensor_to_global,
    )

    scene_names = set(scene_names)
    result = {scene: [] for scene in sorted(scene_names)}
    for sample_token, sample in metadata["samples"].items():
        scene_name = metadata["scene_tokens"][sample["scene_token"]]
        if scene_name not in scene_names:
            continue
        records = metadata["sample_data_by_sample"].get(sample_token, [])
        lidar_records = [
            row
            for row in records
            if row["is_key_frame"] and row["filename"].startswith("samples/LIDAR_TOP/")
        ]
        if len(lidar_records) != 1:
            raise ValueError(
                f"expected one LIDAR_TOP keyframe for sample {sample_token}, "
                f"found {len(lidar_records)}"
            )
        lidar_record = lidar_records[0]
        timestamp = int(lidar_record["timestamp"]) / 1_000_000.0
        calibration = metadata["calibrations"][lidar_record["calibrated_sensor_token"]]
        pose = metadata["poses"][lidar_record["ego_pose_token"]]
        lidar_to_global = detector_sensor_to_global(calibration, pose)
        global_to_lidar = np.linalg.inv(lidar_to_global)
        tracks = []
        for annotation in metadata["annotations_by_sample"].get(sample_token, []):
            category = metadata["instance_categories"][annotation["instance_token"]]
            model_name = _model_class(category)
            if model_name is None:
                continue
            velocity = _annotation_velocity(
                annotation,
                metadata["annotations_by_token"],
                metadata["sample_timestamps"],
            )
            velocity = (
                np.asarray(velocity, dtype=np.float64)
                if velocity is not None
                else np.zeros(3, dtype=np.float64)
            )
            center_lidar = _transform_points(
                np.asarray(annotation["translation"], dtype=np.float64).reshape(1, 3),
                global_to_lidar,
            )[0]
            range_m = float(np.linalg.norm(center_lidar[:2]))
            azimuth = abs(math.atan2(float(center_lidar[1]), float(center_lidar[0])))
            tracks.append(
                {
                    "annotation": annotation,
                    "instance_token": annotation["instance_token"],
                    "class": model_name,
                    "velocity": velocity,
                    "speed_mps": float(np.linalg.norm(velocity[:2])),
                    "range_m": range_m,
                    "forward": bool(
                        center_lidar[0] > 0.0
                        and azimuth <= math.pi / 4.0
                        and 0.0 < range_m <= MAX_RANGE_M
                    ),
                    "timestamp": timestamp,
                    "pose_samples": _annotation_pose_samples(
                        annotation,
                        metadata["annotations_by_token"],
                        metadata["sample_timestamps"],
                    ),
                }
            )
        radar_groups = _load_radar_groups(
            dataset_root,
            records,
            metadata,
            timestamp,
            global_to_lidar,
        )
        for track in tracks:
            track["radar_supported"] = False
            for group in radar_groups:
                center, rotation = box_pose_at(track, group["timestamp"])
                if np.any(
                    point_to_box_distances(
                        group["points_global"],
                        track["annotation"],
                        center_global=center,
                        rotation_wxyz=rotation,
                    )
                    <= RADAR_ASSOCIATION_MARGIN_M + 1e-9
                ):
                    track["radar_supported"] = True
                    break
        result[scene_name].append(
            {
                "scene": scene_name,
                "sample_token": sample_token,
                "timestamp": timestamp,
                "lidar_record": lidar_record,
                "global_to_lidar": global_to_lidar,
                "tracks": tracks,
                "radar_groups": radar_groups,
            }
        )
    for scene, frames in result.items():
        frames.sort(key=lambda row: row["timestamp"])
        if not frames:
            raise ValueError(f"scene {scene} has no LiDAR keyframes in the subset")
    return result


def _eligible(track):
    return (
        track["speed_mps"] >= MOVING_SPEED_MIN_MPS
        and track["forward"]
        and 0.0 < track["range_m"] <= MAX_RANGE_M
    )


def _match_predictions(prediction, tracks, class_names, score_threshold):
    boxes = prediction["pred_boxes"].detach().cpu().numpy()
    scores = prediction["pred_scores"].detach().cpu().numpy()
    labels = prediction["pred_labels"].detach().cpu().numpy()
    candidates = []
    for box, score, label in zip(boxes, scores, labels):
        class_index = int(label) - 1
        if class_index < 0 or class_index >= len(class_names):
            continue
        if float(score) >= score_threshold:
            candidates.append(
                (
                    float(score),
                    class_names[class_index],
                    np.asarray(box[:2], dtype=np.float64),
                )
            )
    candidates.sort(key=lambda item: item[0], reverse=True)

    matched_instances = set()
    matched_predictions = set()
    for prediction_index, (_, class_name, center_xy) in enumerate(candidates):
        nearest = None
        nearest_distance = None
        for track_index, track in enumerate(tracks):
            if track_index in matched_instances or track["class"] != class_name:
                continue
            if not (0.0 < track["range_m"] <= MAX_RANGE_M):
                continue
            center = np.asarray(track["center_lidar"][:2], dtype=np.float64)
            distance = float(np.linalg.norm(center_xy - center))
            if nearest_distance is None or distance < nearest_distance:
                nearest = track_index
                nearest_distance = distance
        if nearest is not None and nearest_distance <= DETECTOR_MATCH_DISTANCE_M:
            matched_instances.add(nearest)
            matched_predictions.add(prediction_index)
    return {
        track["instance_token"]: index in matched_instances
        for index, track in enumerate(tracks)
    }, len(candidates) - len(matched_predictions)


def _run_detector(model, dataset_class, cfg, logger, dataset_root, points, frame_id):
    from pcdet.models import load_data_to_gpu

    dataset = dataset_class(
        dataset_cfg=cfg.DATA_CONFIG,
        class_names=cfg.CLASS_NAMES,
        root_path=dataset_root,
        points=points,
        frame_id=frame_id,
        logger=logger,
    )
    batch = dataset.collate_batch([dataset[0]])
    load_data_to_gpu(batch)
    import torch

    with torch.no_grad():
        with torch.cuda.amp.autocast(enabled=True):
            predictions, _ = model(batch)
    return predictions[0]


def _frame_duration_minutes(frames):
    timestamps = [frame["timestamp"] for frame in frames]
    duration = max(timestamps) - min(timestamps) if len(timestamps) > 1 else 0.0
    return duration / 60.0


def _load_frozen_threshold(args, prereg_sha256, calibration_scenes):
    if args.threshold_file is None:
        raise ValueError("this stage requires --threshold-file from calibration")
    calibration = _read_json(args.threshold_file)
    if calibration.get("stage") != "calibration-clean":
        raise ValueError("threshold file is not a calibration-clean result")
    if calibration.get("preregistration_sha256") != prereg_sha256:
        raise ValueError("threshold file uses a different preregistration")
    if calibration.get("scenes") != list(calibration_scenes):
        raise ValueError("threshold file has a different calibration scene list")
    detector = calibration.get("detector", {})
    if detector.get("checkpoint_sha256") != _sha256(args.checkpoint):
        raise ValueError("threshold file uses a different detector checkpoint")
    if detector.get("config_sha256") != _sha256(args.config):
        raise ValueError("threshold file uses a different detector configuration")
    return calibration


def _alert_episode_count(observations, point_count_threshold):
    baseline_times = {}
    amended_times = {}
    for row in observations:
        if not row["radar_supported"]:
            continue
        if not row["detector_matched"]:
            baseline_times.setdefault(row["instance_token"], []).append(row["timestamp"])
        if is_alert_condition(
            radar_supported=row["radar_supported"],
            detector_matched=row["detector_matched"],
            lidar_point_count=row["lidar_point_count"],
            point_count_threshold=point_count_threshold,
        ):
            amended_times.setdefault(row["instance_token"], []).append(row["timestamp"])
    return (
        sum(len(merge_alarm_times(times)) for times in baseline_times.values()),
        sum(len(merge_alarm_times(times)) for times in amended_times.values()),
    )


def _attack_trial_breakdown(trials, key, bins):
    result = {}
    for low, high, label in bins:
        grouped = [
            row for row in trials
            if row["status"] != "no_track_with_minimum_keyframes"
            and row.get(key) is not None
            and low <= row[key] < high
        ]
        checkable = [row for row in grouped if row["radar_checkable_by_deadline"]]
        result[label] = {
            "trials": len(grouped),
            "checkable": len(checkable),
            "detections": sum(row["amended_detected_by_deadline"] for row in grouped),
            "conditional_detections": sum(
                row["amended_detected_by_deadline"] for row in checkable
            ),
            "end_to_end_rate": (
                sum(row["amended_detected_by_deadline"] for row in grouped)
                / len(grouped)
                if grouped else None
            ),
            "conditional_rate": (
                sum(row["amended_detected_by_deadline"] for row in checkable)
                / len(checkable)
                if checkable else None
            ),
        }
    return result


def _observation_row(scene, frame, track, detector_matched, point_count):
    return {
        "scene": scene,
        "sample_token": frame["sample_token"],
        "instance_token": track["instance_token"],
        "timestamp": frame["timestamp"],
        "radar_supported": bool(track["radar_supported"]),
        "detector_matched": bool(detector_matched),
        "lidar_point_count": int(point_count),
        "range_m": float(track["range_m"]),
        "speed_mps": float(track["speed_mps"]),
        "class": track["class"],
    }


def _find_target_tracks(frames_by_scene):
    selected = {}
    for scene, frames in frames_by_scene.items():
        counts = {}
        first_frame = {}
        for frame in frames:
            for track in frame["tracks"]:
                if not _eligible(track):
                    continue
                instance = track["instance_token"]
                counts[instance] = counts.get(instance, 0) + 1
                first_frame.setdefault(instance, frame["timestamp"])
        target = choose_attack_target(counts, MIN_TARGET_KEYFRAMES)
        if target is not None:
            selected[scene] = {
                "instance_token": target,
                "onset_timestamp": first_frame[target],
                "track_frames": [
                    frame for frame in frames
                    if any(
                        track["instance_token"] == target and _eligible(track)
                        for track in frame["tracks"]
                    )
                ],
            }
    return selected


def _stage_scene_split(scene_mapping_path):
    mapping = _read_json(scene_mapping_path)
    val_scenes = sorted(
        row["name"] for row in mapping["scenes"] if row["split"] == "val"
    )
    if len(val_scenes) != 23:
        raise ValueError(f"expected 23 Part 1 official-val scenes, found {len(val_scenes)}")
    calibration, holdout = select_calibration_scenes(
        val_scenes,
        CALIBRATION_SCENE_COUNT,
    )
    if calibration != FROZEN_CALIBRATION_SCENES:
        raise ValueError("calibration scene list differs from the frozen protocol")
    if holdout != FROZEN_HOLDOUT_SCENES:
        raise ValueError("holdout scene list differs from the frozen protocol")
    return calibration, holdout, mapping


def _initialize_detector(checkpoint, config_path, dataset_root):
    import torch
    from pcdet.config import cfg, cfg_from_yaml_file
    from pcdet.datasets import DatasetTemplate
    from pcdet.models import build_network
    from pcdet.utils import common_utils

    if torch.__version__ != PYTORCH_VERSION:
        raise RuntimeError(
            f"expected PyTorch {PYTORCH_VERSION}, found {torch.__version__}"
        )
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; the experiment requires the registered GPU")

    class SingleSweepDataset(DatasetTemplate):
        def __init__(self, dataset_cfg, class_names, root_path, points, frame_id, logger):
            super().__init__(
                dataset_cfg=dataset_cfg,
                class_names=class_names,
                training=False,
                root_path=root_path,
                logger=logger,
            )
            self.points = points
            self.frame_id = frame_id

        def __len__(self):
            return 1

        def __getitem__(self, index):
            if index != 0:
                raise IndexError(index)
            return self.prepare_data(
                data_dict={"points": self.points.copy(), "frame_id": self.frame_id}
            )

    cfg_from_yaml_file(str(config_path), cfg)
    logger = common_utils.create_logger()
    template = SingleSweepDataset(
        dataset_cfg=cfg.DATA_CONFIG,
        class_names=cfg.CLASS_NAMES,
        root_path=dataset_root,
        points=np.zeros((1, 5), dtype=np.float32),
        frame_id="phase1c-template",
        logger=logger,
    )
    model = build_network(
        model_cfg=cfg.MODEL,
        num_class=len(cfg.CLASS_NAMES),
        dataset=template,
    )
    model.load_params_from_file(filename=str(checkpoint), logger=logger, to_cpu=True)
    model.cuda()
    model.eval()
    return cfg, logger, model, SingleSweepDataset


def _run_clean_stage(args, scenes, stage, prereg_sha256, mapping):
    import torch
    from detector_sanity import _merge_sweeps

    dataset_root = args.dataset_root.resolve()
    calibration = None
    if stage == "holdout-clean":
        calibration_scenes, _ = _stage_scene_split(args.scene_mapping)[:2]
        calibration = _load_frozen_threshold(
            args,
            prereg_sha256,
            calibration_scenes,
        )
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    metadata = _load_metadata(dataset_root, scenes)
    frames_by_scene = _build_scene_frames(dataset_root, metadata, scenes)
    cfg, logger, model, dataset_class = _initialize_detector(
        args.checkpoint.resolve(),
        args.config.resolve(),
        dataset_root,
    )
    torch.cuda.reset_peak_memory_stats()
    observations = []
    per_scene = {}
    inference_seconds = []

    for scene in scenes:
        scene_observations = []
        frames = frames_by_scene[scene]
        processed_frames = 0
        for frame in frames:
            points = _merge_sweeps(
                dataset_root,
                frame["lidar_record"],
                metadata["sample_data_by_token"],
                metadata["calibrations"],
                metadata["poses"],
                count=LIDAR_SWEEP_COUNT,
            )
            if points is None:
                continue
            processed_frames += 1
            tracks = frame["tracks"]
            for track in tracks:
                track["center_lidar"] = (
                    frame["global_to_lidar"][:3, :3]
                    @ np.asarray(track["annotation"]["translation"], dtype=np.float64)
                    + frame["global_to_lidar"][:3, 3]
                )
            start = time.perf_counter()
            prediction = _run_detector(
                model,
                dataset_class,
                cfg,
                logger,
                dataset_root,
                points,
                frame["lidar_record"]["token"],
            )
            torch.cuda.synchronize()
            inference_seconds.append(time.perf_counter() - start)
            matched, _ = _match_predictions(
                prediction,
                tracks,
                cfg.CLASS_NAMES,
                DETECTOR_SCORE_THRESHOLD,
            )
            for track in tracks:
                if not _eligible(track):
                    continue
                point_count = int(
                    np.count_nonzero(
                        points_inside_track_box(
                            points,
                            track,
                            frame["global_to_lidar"],
                            frame["timestamp"],
                        )
                    )
                )
                row = _observation_row(
                    scene,
                    frame,
                    track,
                    matched.get(track["instance_token"], False),
                    point_count,
                )
                observations.append(row)
                scene_observations.append(row)
        checkable = [row for row in scene_observations if row["radar_supported"]]
        per_scene[scene] = {
            "frames_available": len(frames),
            "frames_with_ten_sweeps": processed_frames,
            "eligible_object_keyframes": len(scene_observations),
            "radar_checkable_object_keyframes": len(checkable),
            "detector_misses_on_checkable": sum(
                not row["detector_matched"] for row in checkable
            ),
            "duration_minutes": _frame_duration_minutes(frames),
        }

    result = {
        "status": "completed_clean_calibration" if stage == "calibration-clean"
        else "completed_clean_holdout",
        "stage": stage,
        "preregistration_sha256": prereg_sha256,
        "scene_mapping_sha256": _sha256(args.scene_mapping),
        "metadata_archive_sha256": mapping["metadata_archive"]["sha256"],
        "radar_archive_sha256": mapping["radar_archive"]["sha256"],
        "lidar_archive_bytes": LIDAR_ARCHIVE_BYTES,
        "lidar_archive_sha256": LIDAR_ARCHIVE_SHA256,
        "seed": SEED,
        "scenes": list(scenes),
        "detector": {
            "checkpoint": str(args.checkpoint.resolve()),
            "checkpoint_sha256": _sha256(args.checkpoint),
            "openpcdet_version": OPENPCDET_VERSION,
            "config": str(args.config.resolve()),
            "config_sha256": _sha256(args.config),
            "score_threshold": DETECTOR_SCORE_THRESHOLD,
            "sweeps": LIDAR_SWEEP_COUNT,
            "match_rule": (
                "same class; one-to-one greedy score order; horizontal center "
                "distance <=2.0m in LiDAR frame"
            ),
        },
        "eligible_population": (
            "supported vehicle annotations; horizontal GT speed >=2m/s; "
            "forward LiDAR frame x>0, abs azimuth<=45 degrees, 0<range<=50m"
        ),
        "clean_observations": observations,
        "per_scene": per_scene,
        "inference_median_seconds": (
            statistics.median(inference_seconds) if inference_seconds else None
        ),
        "gpu_name": torch.cuda.get_device_name(0),
        "environment": {
            "numpy": np.__version__,
            "pytorch": torch.__version__,
            "cuda": torch.version.cuda,
            "openpcdet": OPENPCDET_VERSION,
        },
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / (1024 ** 2),
        "peak_reserved_mib": torch.cuda.max_memory_reserved() / (1024 ** 2),
        "limits": [
            "object-level matching and radar attribution use GT and are offline diagnostics",
            "radar ghosts and multipath are not separately attributed",
            "this is not official nuScenes mAP/NDS",
        ],
    }
    if stage == "calibration-clean":
        threshold = calibrate_point_count_threshold(observations)
        checkable = [row for row in observations if row["radar_supported"]]
        result["calibration_alarm_rates"] = {
            "baseline_count": sum(not row["detector_matched"] for row in checkable),
            "baseline_rate": (
                sum(not row["detector_matched"] for row in checkable) / len(checkable)
                if checkable else None
            ),
            "amended_count": threshold["false_alarm_count"],
            "amended_rate": threshold["false_alarm_rate"],
            "denominator": len(checkable),
        }
        result["frozen_point_count_threshold"] = threshold
        result["threshold_selection"] = (
            "largest integer cutoff with <=5% clean alarms among radar-checkable "
            "eligible object-keyframes; -1 disables the amended alert"
        )
    else:
        threshold = calibration["frozen_point_count_threshold"]
        cutoff = int(threshold["point_count_threshold"])
        per_scene_counts = {}
        total_baseline_alarms = 0
        total_amended_episodes = 0
        total_baseline_episodes = 0
        total_scene_minutes = 0.0
        for scene in scenes:
            scene_rows = [row for row in observations if row["scene"] == scene]
            checkable = [row for row in scene_rows if row["radar_supported"]]
            baseline_alerts = sum(not row["detector_matched"] for row in checkable)
            amended_alerts = sum(
                is_alert_condition(
                    radar_supported=row["radar_supported"],
                    detector_matched=row["detector_matched"],
                    lidar_point_count=row["lidar_point_count"],
                    point_count_threshold=cutoff,
                )
                for row in checkable
            )
            per_scene_counts[scene] = (amended_alerts, len(checkable))
            baseline_episodes, amended_episodes = _alert_episode_count(
                scene_rows,
                cutoff,
            )
            total_baseline_alarms += baseline_alerts
            total_baseline_episodes += baseline_episodes
            total_amended_episodes += amended_episodes
            total_scene_minutes += per_scene[scene]["duration_minutes"]
            per_scene[scene]["baseline_clean_alerts"] = baseline_alerts
            per_scene[scene]["amended_clean_alerts"] = amended_alerts
            per_scene[scene]["baseline_clean_episodes"] = baseline_episodes
            per_scene[scene]["amended_clean_episodes"] = amended_episodes
            per_scene[scene]["baseline_episodes_per_scene_minute"] = (
                baseline_episodes / per_scene[scene]["duration_minutes"]
                if per_scene[scene]["duration_minutes"] else None
            )
            per_scene[scene]["amended_episodes_per_scene_minute"] = (
                amended_episodes / per_scene[scene]["duration_minutes"]
                if per_scene[scene]["duration_minutes"] else None
            )
            per_scene[scene]["baseline_clean_alert_rate"] = (
                baseline_alerts / len(checkable) if checkable else None
            )
            per_scene[scene]["amended_clean_alert_rate"] = (
                amended_alerts / len(checkable) if checkable else None
            )
        total_checkable = sum(row[1] for row in per_scene_counts.values())
        total_alerts = sum(row[0] for row in per_scene_counts.values())
        result["frozen_point_count_threshold"] = threshold
        result["threshold_file_sha256"] = _sha256(args.threshold_file)
        result["holdout_clean_alerts"] = {
            "amended_count": total_alerts,
            "checkable_object_keyframes": total_checkable,
            "rate": total_alerts / total_checkable if total_checkable else None,
            "scene_bootstrap_95": scene_bootstrap_ratio(per_scene_counts),
            "baseline_count": total_baseline_alarms,
            "baseline_episodes": total_baseline_episodes,
            "amended_episodes": total_amended_episodes,
            "scene_minutes": total_scene_minutes,
            "baseline_episodes_per_scene_minute": (
                total_baseline_episodes / total_scene_minutes
                if total_scene_minutes else None
            ),
            "amended_episodes_per_scene_minute": (
                total_amended_episodes / total_scene_minutes
                if total_scene_minutes else None
            ),
        }
    return result


def _run_removal_stage(args, scenes, prereg_sha256, mapping):
    import torch
    from detector_sanity import _merge_sweeps

    calibration_scenes, _ = _stage_scene_split(args.scene_mapping)[:2]
    calibration = _load_frozen_threshold(
        args,
        prereg_sha256,
        calibration_scenes,
    )
    clean_result = _read_json(args.clean_result)
    if clean_result.get("stage") != "holdout-clean":
        raise ValueError("paired clean result must be the holdout-clean stage")
    if clean_result.get("preregistration_sha256") != prereg_sha256:
        raise ValueError("paired clean result uses a different preregistration")
    if clean_result.get("scenes") != list(scenes):
        raise ValueError("paired clean result has a different holdout scene list")
    if clean_result.get("scene_mapping_sha256") != _sha256(args.scene_mapping):
        raise ValueError("paired clean result uses a different scene mapping")
    if clean_result.get("lidar_archive_sha256") != LIDAR_ARCHIVE_SHA256:
        raise ValueError("paired clean result uses a different LiDAR archive")
    if clean_result.get("threshold_file_sha256") != _sha256(args.threshold_file):
        raise ValueError("paired clean result uses a different frozen threshold file")
    if clean_result.get("detector", {}).get("checkpoint_sha256") != _sha256(
        args.checkpoint
    ):
        raise ValueError("paired clean result uses a different detector checkpoint")
    if clean_result.get("detector", {}).get("config_sha256") != _sha256(args.config):
        raise ValueError("paired clean result uses a different detector configuration")
    clean_observations = {
        (
            row["scene"],
            row["sample_token"],
            row["instance_token"],
        ): row
        for row in clean_result.get("clean_observations", [])
    }

    dataset_root = args.dataset_root.resolve()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    metadata = _load_metadata(dataset_root, scenes)
    frames_by_scene = _build_scene_frames(dataset_root, metadata, scenes)
    cfg, logger, model, dataset_class = _initialize_detector(
        args.checkpoint.resolve(),
        args.config.resolve(),
        dataset_root,
    )
    threshold = int(
        calibration["frozen_point_count_threshold"]["point_count_threshold"]
    )
    torch.cuda.reset_peak_memory_stats()
    targets = _find_target_tracks(frames_by_scene)
    trials = []
    attack_frame_rows = []
    inference_seconds = []

    for scene in scenes:
        target_info = targets.get(scene)
        if target_info is None:
            trials.append(
                {
                    "scene": scene,
                    "status": "no_track_with_minimum_keyframes",
                    "amended_detected_by_deadline": False,
                    "radar_checkable_by_deadline": False,
                }
            )
            continue
        instance = target_info["instance_token"]
        onset = float(target_info["onset_timestamp"])
        target_track_frames = []
        for frame in target_info["track_frames"]:
            track = next(
                row for row in frame["tracks"]
                if row["instance_token"] == instance and _eligible(row)
            )
            target_track_frames.append((frame, track))
        timely_target_tracks = [
            track
            for frame, track in target_track_frames
            if frame["timestamp"] <= onset + DETECTION_LATENCY_LIMIT_S + 1e-9
        ]
        attack_window_tracks = [
            track
            for frame, track in target_track_frames
            if frame["timestamp"] <= onset + PERSISTENT_ATTACK_DURATION_S + 1e-9
        ]
        radar_checkable_by_deadline = any(
            track["radar_supported"] for track in timely_target_tracks
        )
        target_rows = []
        total_removed = 0
        for frame in frames_by_scene[scene]:
            if not (onset <= frame["timestamp"] <= onset + PERSISTENT_ATTACK_DURATION_S):
                continue
            track = next(
                (
                    row for row in frame["tracks"]
                    if row["instance_token"] == instance and _eligible(row)
                ),
                None,
            )
            if track is None:
                continue
            points = _merge_sweeps(
                dataset_root,
                frame["lidar_record"],
                metadata["sample_data_by_token"],
                metadata["calibrations"],
                metadata["poses"],
                count=LIDAR_SWEEP_COUNT,
            )
            if points is None:
                continue
            clean_row = clean_observations.get(
                (scene, frame["sample_token"], instance)
            )
            if clean_row is None:
                raise ValueError(
                    "paired clean observation is missing for an attacked "
                    f"object-keyframe: {scene}/{frame['sample_token']}/{instance}"
                )
            for row in frame["tracks"]:
                row["center_lidar"] = (
                    frame["global_to_lidar"][:3, :3]
                    @ np.asarray(row["annotation"]["translation"], dtype=np.float64)
                    + frame["global_to_lidar"][:3, 3]
                )
            attacked_points, removed_count = remove_target_points_from_sweeps(
                points,
                track,
                frame["global_to_lidar"],
                frame["timestamp"],
                onset,
            )
            total_removed += removed_count
            start = time.perf_counter()
            prediction = _run_detector(
                model,
                dataset_class,
                cfg,
                logger,
                dataset_root,
                attacked_points,
                frame["lidar_record"]["token"] + "-removed",
            )
            torch.cuda.synchronize()
            inference_seconds.append(time.perf_counter() - start)
            matched, _ = _match_predictions(
                prediction,
                frame["tracks"],
                cfg.CLASS_NAMES,
                DETECTOR_SCORE_THRESHOLD,
            )
            count_after = int(
                np.count_nonzero(
                    points_inside_track_box(
                        attacked_points,
                        track,
                        frame["global_to_lidar"],
                        frame["timestamp"],
                    )
                )
            )
            alarm = is_alert_condition(
                radar_supported=track["radar_supported"],
                detector_matched=matched.get(instance, False),
                lidar_point_count=count_after,
                point_count_threshold=threshold,
            )
            row = {
                "scene": scene,
                "instance_token": instance,
                "timestamp": frame["timestamp"],
                "seconds_after_onset": frame["timestamp"] - onset,
                "radar_supported": bool(track["radar_supported"]),
                "detector_matched": bool(matched.get(instance, False)),
                "lidar_point_count_after": count_after,
                "removed_point_count": removed_count,
                "baseline_alert": bool(
                    track["radar_supported"]
                    and not matched.get(instance, False)
                ),
                "amended_alert": bool(alarm),
                "range_m": float(track["range_m"]),
                "speed_mps": float(track["speed_mps"]),
                "clean_detector_matched": bool(clean_row["detector_matched"]),
                "clean_lidar_point_count": int(clean_row["lidar_point_count"]),
                "clean_baseline_alert": bool(
                    clean_row["radar_supported"]
                    and not clean_row["detector_matched"]
                ),
                "clean_amended_alert": bool(
                    is_alert_condition(
                        radar_supported=clean_row["radar_supported"],
                        detector_matched=clean_row["detector_matched"],
                        lidar_point_count=clean_row["lidar_point_count"],
                        point_count_threshold=threshold,
                    )
                ),
            }
            target_rows.append(row)
            attack_frame_rows.append(row)

        if not target_rows:
            trials.append(
                {
                    "scene": scene,
                    "instance_token": instance,
                    "onset_timestamp": onset,
                    "status": "no_ten_sweep_attack_input",
                    "amended_detected_by_deadline": False,
                    "radar_checkable_by_deadline": radar_checkable_by_deadline,
                    "radar_checkable_anytime_in_attack": any(
                        track["radar_supported"] for track in attack_window_tracks
                    ),
                    "target_range_m_at_onset": float(
                        target_track_frames[0][1]["range_m"]
                    ),
                    "target_speed_mps_at_onset": float(
                        target_track_frames[0][1]["speed_mps"]
                    ),
                    "total_removed_points": total_removed,
                }
            )
            continue

        timely_rows = [
            row for row in target_rows
            if row["seconds_after_onset"] <= DETECTION_LATENCY_LIMIT_S + 1e-9
        ]
        alert_times = [
            row["seconds_after_onset"]
            for row in timely_rows
            if row["amended_alert"]
        ]
        clean_matches = sum(row["clean_detector_matched"] for row in target_rows)
        attacked_matches = sum(row["detector_matched"] for row in target_rows)
        trials.append(
            {
                "scene": scene,
                "instance_token": instance,
                "onset_timestamp": onset,
                "status": "completed",
                "target_range_m_at_onset": (
                    float(target_track_frames[0][1]["range_m"])
                ),
                "target_speed_mps_at_onset": (
                    float(target_track_frames[0][1]["speed_mps"])
                ),
                "eligible_attack_keyframes": len(target_rows),
                "radar_checkable_by_deadline": radar_checkable_by_deadline,
                "radar_checkable_anytime_in_attack": any(
                    track["radar_supported"] for track in attack_window_tracks
                ),
                "baseline_detected_by_deadline": any(
                    row["baseline_alert"] for row in timely_rows
                ),
                "amended_detected_by_deadline": any(
                    row["amended_alert"] for row in timely_rows
                ),
                "amended_alert_latency_seconds": (
                    min(alert_times) if alert_times else None
                ),
                "clean_detector_recall_during_attack_window": (
                    clean_matches / len(target_rows) if target_rows else None
                ),
                "attacked_detector_recall_during_attack_window": (
                    attacked_matches / len(target_rows) if target_rows else None
                ),
                "detector_recall_change": (
                    (attacked_matches - clean_matches) / len(target_rows)
                    if target_rows else None
                ),
                "total_removed_points": total_removed,
                "frame_results": target_rows,
            }
        )

    completed = [row for row in trials if row["status"] == "completed"]
    selected_trials = [
        row for row in trials
        if row["status"] != "no_track_with_minimum_keyframes"
    ]
    checkable = [
        row for row in selected_trials if row["radar_checkable_by_deadline"]
    ]
    rates = summarize_attack_trials(trials)
    trial_counts = {
        row["scene"]: (
            int(row["amended_detected_by_deadline"]),
            1,
        )
        for row in selected_trials
    }
    checkable_counts = {
        row["scene"]: (
            int(row["amended_detected_by_deadline"]),
            1,
        )
        for row in checkable
    }
    result = {
        "status": "completed_holdout_removal_pilot",
        "stage": "holdout-removal",
        "preregistration_sha256": prereg_sha256,
        "scene_mapping_sha256": _sha256(args.scene_mapping),
        "metadata_archive_sha256": mapping["metadata_archive"]["sha256"],
        "radar_archive_sha256": mapping["radar_archive"]["sha256"],
        "lidar_archive_bytes": LIDAR_ARCHIVE_BYTES,
        "lidar_archive_sha256": LIDAR_ARCHIVE_SHA256,
        "threshold_file_sha256": _sha256(args.threshold_file),
        "paired_clean_result_sha256": _sha256(args.clean_result),
        "scenes": list(scenes),
        "seed": SEED,
        "detector": clean_result["detector"],
        "frozen_point_count_threshold": threshold,
        "attack_protocol": {
            "duration_seconds": PERSISTENT_ATTACK_DURATION_S,
            "detection_latency_limit_seconds": DETECTION_LATENCY_LIMIT_S,
            "sweeps": LIDAR_SWEEP_COUNT,
            "selection": (
                "at most one eligible instance per scene, deterministic hash; "
                "selection does not use radar or detector outcomes"
            ),
            "point_removal": (
                "remove points inside the interpolated oriented GT box only "
                "for raw LiDAR sweep timestamps at or after attack onset"
            ),
        },
        "attack_trials": trials,
        "attack_frame_results": attack_frame_rows,
        "summary": {
            "completed_attack_trials": len(completed),
            "selected_attack_targets": rates["selected_attack_targets"],
            "trials_without_target": sum(
                row["status"] == "no_track_with_minimum_keyframes" for row in trials
            ),
            "targets_without_ten_sweep_input": sum(
                row["status"] == "no_ten_sweep_attack_input" for row in trials
            ),
            "radar_checkable_by_deadline": rates["radar_checkable_by_deadline"],
            "end_to_end_detection_count": rates["end_to_end_detection_count"],
            "end_to_end_detection_rate": rates["end_to_end_detection_rate"],
            "conditional_detection_count": rates["conditional_detection_count"],
            "conditional_detection_rate": rates["conditional_detection_rate"],
            "baseline_end_to_end_detection_count": sum(
                row["baseline_detected_by_deadline"] for row in completed
            ),
            "amended_alert_latencies_seconds": [
                row["amended_alert_latency_seconds"]
                for row in completed
                if row["amended_alert_latency_seconds"] is not None
            ],
            "mean_detector_recall_change": (
                float(np.mean([
                    row["detector_recall_change"]
                    for row in completed
                    if row["detector_recall_change"] is not None
                ]))
                if any(
                    row["detector_recall_change"] is not None
                    for row in completed
                )
                else None
            ),
            "scene_bootstrap_end_to_end_95": scene_bootstrap_ratio(trial_counts),
            "scene_bootstrap_conditional_95": scene_bootstrap_ratio(checkable_counts),
            "by_range_at_onset": _attack_trial_breakdown(
                selected_trials,
                "target_range_m_at_onset",
                ((0.0, 20.0, "0-20m"), (20.0, 30.0, "20-30m"), (30.0, 50.000001, "30-50m")),
            ),
            "by_speed_at_onset": _attack_trial_breakdown(
                selected_trials,
                "target_speed_mps_at_onset",
                ((2.0, 5.0, "2-5mps"), (5.0, 10.0, "5-10mps"), (10.0, float("inf"), "10mps-plus")),
            ),
        },
        "inference_median_seconds": (
            statistics.median(inference_seconds) if inference_seconds else None
        ),
        "gpu_name": torch.cuda.get_device_name(0),
        "environment": {
            "numpy": np.__version__,
            "pytorch": torch.__version__,
            "cuda": torch.version.cuda,
            "openpcdet": OPENPCDET_VERSION,
        },
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / (1024 ** 2),
        "peak_reserved_mib": torch.cuda.max_memory_reserved() / (1024 ** 2),
        "limits": [
            "one selected target per scene and a single 85-scene archive part",
            "radar attribution, target location, and point count use GT",
            "this is an oracle-attributed offline intervention, not an operational monitor",
            "radar ghosts and multipath are not separately attributed",
            "uncheckable attacks count as end-to-end misses",
        ],
    }
    return result


def _write_result(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"Saved {result['stage']} result: {path}")
    if "frozen_point_count_threshold" in result:
        threshold = result["frozen_point_count_threshold"]
        if isinstance(threshold, dict):
            threshold = threshold["point_count_threshold"]
        print(f"Frozen point-count threshold: {threshold}")
    if "holdout_clean_alerts" in result:
        print(json.dumps(result["holdout_clean_alerts"], sort_keys=True))
    if "summary" in result:
        print(json.dumps(result["summary"], sort_keys=True))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--scene-mapping", type=Path, default=(
        PROJECT_ROOT / "reports" / "phase3-part1-scene-mapping.json"
    ))
    parser.add_argument("--preregistration", type=Path, default=(
        PROJECT_ROOT / "reports" / "phase1c-preregistration.md"
    ))
    parser.add_argument("--stage", required=True, choices=(
        "calibration-clean",
        "holdout-clean",
        "holdout-removal",
    ))
    parser.add_argument("--threshold-file", type=Path)
    parser.add_argument("--clean-result", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    if not args.dataset_root.is_dir():
        raise FileNotFoundError(f"dataset root not found: {args.dataset_root}")
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"checkpoint not found: {args.checkpoint}")
    checkpoint_hash = _sha256(args.checkpoint)
    if checkpoint_hash != DETECTOR_CHECKPOINT_SHA256:
        raise ValueError(
            "checkpoint SHA-256 does not match the frozen detector checkpoint"
        )
    if not args.config.is_file():
        raise FileNotFoundError(f"OpenPCDet config not found: {args.config}")
    if np.__version__ != NUMPY_VERSION:
        raise RuntimeError(
            f"expected NumPy {NUMPY_VERSION}, found {np.__version__}"
        )
    if _sha256(args.config) != DETECTOR_CONFIG_SHA256:
        raise ValueError(
            "OpenPCDet config SHA-256 does not match the frozen experiment config"
        )
    if not args.preregistration.is_file():
        raise FileNotFoundError("frozen removal-experiment preregistration is missing")

    calibration_scenes, holdout_scenes, mapping = _stage_scene_split(
        args.scene_mapping
    )
    prereg_sha256 = _sha256(args.preregistration)
    if args.stage == "calibration-clean":
        scenes = calibration_scenes
        result = _run_clean_stage(
            args,
            scenes,
            args.stage,
            prereg_sha256,
            mapping,
        )
    elif args.stage == "holdout-clean":
        scenes = holdout_scenes
        result = _run_clean_stage(
            args,
            scenes,
            args.stage,
            prereg_sha256,
            mapping,
        )
    else:
        if args.threshold_file is None or args.clean_result is None:
            raise ValueError(
                "holdout-removal requires frozen --threshold-file and --clean-result"
            )
        scenes = holdout_scenes
        result = _run_removal_stage(
            args,
            scenes,
            prereg_sha256,
            mapping,
        )
    _write_result(args.output, result)


if __name__ == "__main__":
    main()
