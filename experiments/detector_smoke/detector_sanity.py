"""Run a pre-registered mini-val vehicle recall sanity check for OpenPCDet."""

import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.datasets import DatasetTemplate
from pcdet.models import build_network, load_data_to_gpu
from pcdet.utils import common_utils

PROJECT_SRC = Path(__file__).resolve().parents[2] / "src"
sys.path.insert(0, str(PROJECT_SRC))
from doppler_anchored.nuscenes import read_nuscenes_radar_pcd

GT_CLASS_TO_MODEL = {
    "vehicle.car": "car",
    "vehicle.truck": "truck",
    "vehicle.bus": "bus",
    "vehicle.trailer": "trailer",
    "vehicle.construction": "construction_vehicle",
}
RANGE_BINS = (
    (0.0, 10.0, "0-10m"),
    (10.0, 20.0, "10-20m"),
    (20.0, 30.0, "20-30m"),
    (30.0, 50.0, "30-50m"),
)


def _model_class_for_category(category):
    for category_prefix, model_class in GT_CLASS_TO_MODEL.items():
        if category == category_prefix or category.startswith(category_prefix + "."):
            return model_class
    return None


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
        return self.prepare_data(
            data_dict={"points": self.points.copy(), "frame_id": self.frame_id}
        )


def _read(path):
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
    sensor_to_ego = np.eye(4)
    sensor_to_ego[:3, :3] = _rotation(calibration["rotation"])
    sensor_to_ego[:3, 3] = np.asarray(calibration["translation"], dtype=np.float64)
    ego_to_global = np.eye(4)
    ego_to_global[:3, :3] = _rotation(ego_pose["rotation"])
    ego_to_global[:3, 3] = np.asarray(ego_pose["translation"], dtype=np.float64)
    return ego_to_global @ sensor_to_ego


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


def _annotation_speed(annotation, annotations, sample_timestamps):
    velocity = _annotation_velocity(annotation, annotations, sample_timestamps)
    return float(np.linalg.norm(velocity[:2])) if velocity is not None else None


def _inside_global_box(points_global, annotation, center_global=None, margin_m=0.0):
    center = (
        np.asarray(annotation["translation"], dtype=np.float64)
        if center_global is None
        else np.asarray(center_global, dtype=np.float64)
    )
    rotation = _rotation(annotation["rotation"])
    width, length, height = (float(value) for value in annotation["size"])
    dimensions = np.asarray([length, width, height], dtype=np.float64)
    local = (points_global - center) @ rotation
    return np.all(
        np.abs(local) <= (dimensions / 2.0 + margin_m),
        axis=1,
    )


def _metric_bucket():
    return {"ground_truth": 0, "matched": 0}


def _add_to_groups(metrics, group_names, matched):
    for group_name in group_names:
        bucket = metrics.setdefault(group_name, _metric_bucket())
        bucket["ground_truth"] += 1
        bucket["matched"] += int(matched)


def _merge_sweeps(root, keyframe, sample_data, calibrations, poses, count=10):
    key_to_global = _sensor_to_global(
        calibrations[keyframe["calibrated_sensor_token"]],
        poses[keyframe["ego_pose_token"]],
    )
    global_to_key = np.linalg.inv(key_to_global)
    key_timestamp = int(keyframe["timestamp"])
    points = []
    record = keyframe
    visited = set()
    for _ in range(count):
        if record["token"] in visited:
            break
        visited.add(record["token"])
        raw = np.fromfile(str(root / record["filename"]), dtype=np.float32)
        if raw.size % 5:
            raise ValueError("invalid five-float nuScenes LiDAR record")
        raw = raw.reshape((-1, 5))
        homogeneous = np.column_stack(
            (raw[:, :3].astype(np.float64), np.ones(raw.shape[0]))
        )
        sweep_to_global = _sensor_to_global(
            calibrations[record["calibrated_sensor_token"]],
            poses[record["ego_pose_token"]],
        )
        xyz = (global_to_key @ sweep_to_global @ homogeneous.T).T[:, :3]
        timestamp = (key_timestamp - int(record["timestamp"])) / 1_000_000.0
        points.append(
            np.column_stack(
                (
                    xyz.astype(np.float32),
                    raw[:, 3].astype(np.float32),
                    np.full(raw.shape[0], timestamp, dtype=np.float32),
                )
            )
        )
        previous = record.get("prev")
        if not previous:
            break
        record = sample_data[previous]
    depth = len(points)
    if depth < 10:
        return None
    return np.vstack(points).astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--scenes",
        nargs="+",
        choices=("scene-0103", "scene-0553", "scene-0796", "scene-0916"),
        default=("scene-0103", "scene-0553", "scene-0796", "scene-0916"),
    )
    args = parser.parse_args()

    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)

    root = args.dataset_root.resolve()
    metadata = root / "v1.0-mini"
    sample_data = {r["token"]: r for r in _read(metadata / "sample_data.json")}
    samples = {r["token"]: r for r in _read(metadata / "sample.json")}
    scenes = {r["token"]: r["name"] for r in _read(metadata / "scene.json")}
    calibrations = {r["token"]: r for r in _read(metadata / "calibrated_sensor.json")}
    poses = {r["token"]: r for r in _read(metadata / "ego_pose.json")}
    sensors = {r["token"]: r["channel"] for r in _read(metadata / "sensor.json")}
    categories = {r["token"]: r["name"] for r in _read(metadata / "category.json")}
    instances = {r["token"]: r for r in _read(metadata / "instance.json")}
    annotations = _read(metadata / "sample_annotation.json")
    annotations_by_token = {r["token"]: r for r in annotations}
    sample_timestamps = {r["token"]: r["timestamp"] for r in samples.values()}
    visibility = {
        r["token"]: r.get("description", r["token"])
        for r in _read(metadata / "visibility.json")
    }
    annotations_by_sample = {}
    for annotation in annotations:
        annotations_by_sample.setdefault(annotation["sample_token"], []).append(annotation)

    lidar_by_sample = {}
    radar_by_sample = {}
    for record in sample_data.values():
        calibration = calibrations[record["calibrated_sensor_token"]]
        channel = sensors[calibration["sensor_token"]]
        if record["is_key_frame"] and channel == "LIDAR_TOP":
            lidar_by_sample.setdefault(record["sample_token"], []).append(record)
        elif record["is_key_frame"] and channel.startswith("RADAR_"):
            radar_by_sample.setdefault(record["sample_token"], []).append((channel, record))

    cfg_from_yaml_file("cfgs/nuscenes_models/cbgs_pp_multihead.yaml", cfg)
    logger = common_utils.create_logger()
    dataset_template = SingleSweepDataset(
        dataset_cfg=cfg.DATA_CONFIG,
        class_names=cfg.CLASS_NAMES,
        root_path=root,
        points=np.zeros((1, 5), dtype=np.float32),
        frame_id="sanity",
        logger=logger,
    )
    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=dataset_template)
    model.load_params_from_file(filename=str(args.checkpoint), logger=logger, to_cpu=True)
    model.cuda()
    model.eval()

    selected_scenes = set(args.scenes)
    keyframes = []
    for sample_token, records in lidar_by_sample.items():
        scene_name = scenes[samples[sample_token]["scene_token"]]
        if scene_name in selected_scenes:
            keyframes.append((scene_name, samples[sample_token]["timestamp"], records[0]))
    keyframes.sort(key=lambda row: (row[0], row[1]))

    match_distance_m = 2.0
    score_threshold = 0.3
    gt_count = 0
    matched_count = 0
    unmatched_prediction_count = 0
    breakdown = {}
    condition_counts = {
        "moving_speed_ge_2mps": _metric_bucket(),
        "forward_region_x_positive_abs_azimuth_le_45deg": _metric_bucket(),
        "moving_forward": _metric_bucket(),
        "moving_forward_with_position_associated_radar_return": _metric_bucket(),
    }
    clean_point_counts = {
        "all_moving_forward": [],
        "moving_forward_radar_covered": [],
    }
    scene_results = {
        scene: {"frames": 0, "gt_supported_vehicle_classes": 0, "matched_at_2m": 0}
        for scene in sorted(selected_scenes)
    }
    durations = []
    torch.cuda.reset_peak_memory_stats()

    for scene_name, _, keyframe in keyframes:
        points = _merge_sweeps(root, keyframe, sample_data, calibrations, poses)
        if points is None:
            continue
        dataset = SingleSweepDataset(
            dataset_cfg=cfg.DATA_CONFIG,
            class_names=cfg.CLASS_NAMES,
            root_path=root,
            points=points,
            frame_id=keyframe["token"],
            logger=logger,
        )
        batch = dataset.collate_batch([dataset[0]])
        load_data_to_gpu(batch)

        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.no_grad():
            with torch.cuda.amp.autocast(enabled=True):
                predictions, _ = model(batch)
        torch.cuda.synchronize()
        durations.append(time.perf_counter() - start)

        lidar_to_global = _sensor_to_global(
            calibrations[keyframe["calibrated_sensor_token"]],
            poses[keyframe["ego_pose_token"]],
        )
        global_to_lidar = np.linalg.inv(lidar_to_global)
        raw_lidar = np.fromfile(str(root / keyframe["filename"]), dtype=np.float32)
        if raw_lidar.size % 5:
            raise ValueError("invalid five-float nuScenes LiDAR keyframe")
        raw_lidar = raw_lidar.reshape((-1, 5))
        lidar_homogeneous = np.column_stack(
            (raw_lidar[:, :3].astype(np.float64), np.ones(raw_lidar.shape[0]))
        )
        current_lidar_points_global = (
            lidar_to_global @ lidar_homogeneous.T
        ).T[:, :3]
        gt_records = []
        for annotation in annotations_by_sample.get(keyframe["sample_token"], []):
            instance = instances[annotation["instance_token"]]
            category = categories[instance["category_token"]]
            model_class = _model_class_for_category(category)
            if model_class is None:
                continue
            global_xyz = np.asarray([*annotation["translation"], 1.0], dtype=np.float64)
            xyz = (global_to_lidar @ global_xyz)[:3]
            distance = float(np.linalg.norm(xyz[:2]))
            if not (0 < distance <= 50.0):
                continue
            azimuth = abs(float(np.arctan2(xyz[1], xyz[0])))
            gt_records.append(
                {
                    "annotation": annotation,
                    "class": model_class,
                    "lidar_xy": xyz[:2],
                    "range_m": distance,
                    "visibility": visibility.get(
                        annotation.get("visibility_token"),
                        "unknown",
                    ),
                    "speed_mps": _annotation_speed(
                        annotation,
                        annotations_by_token,
                        sample_timestamps,
                    ),
                    "current_lidar_point_count": None,
                    "forward": bool(xyz[0] > 0 and azimuth <= np.pi / 4),
                }
            )
            gt_records[-1]["current_lidar_point_count"] = int(
                np.count_nonzero(
                    _inside_global_box(current_lidar_points_global, annotation)
                )
            )

        prediction = predictions[0]
        boxes = prediction["pred_boxes"].detach().cpu().numpy()
        scores = prediction["pred_scores"].detach().cpu().numpy()
        labels = prediction["pred_labels"].detach().cpu().numpy()
        candidates = []
        for box, score, label in zip(boxes, scores, labels):
            label_index = int(label) - 1
            if label_index < 0 or label_index >= len(cfg.CLASS_NAMES):
                continue
            class_name = cfg.CLASS_NAMES[label_index]
            if class_name not in set(GT_CLASS_TO_MODEL.values()):
                continue
            if float(score) >= score_threshold:
                candidates.append(
                    (
                        float(score),
                        class_name,
                        np.asarray(box[:2], dtype=np.float64),
                    )
                )
        candidates.sort(reverse=True, key=lambda row: row[0])

        # Match predictions to GT by class and position only; radar is not used.
        matched_gt = set()
        matched_predictions = set()
        for prediction_index, (_, pred_class, pred_xy) in enumerate(candidates):
            nearest_index = None
            nearest_distance = None
            for gt_index, gt in enumerate(gt_records):
                if gt_index in matched_gt or gt["class"] != pred_class:
                    continue
                distance = float(np.linalg.norm(pred_xy - gt["lidar_xy"]))
                if nearest_distance is None or distance < nearest_distance:
                    nearest_index = gt_index
                    nearest_distance = distance
            if nearest_index is not None and nearest_distance <= match_distance_m:
                matched_gt.add(nearest_index)
                matched_predictions.add(prediction_index)

        # Position-associate default-filtered radar returns inside each GT box.
        radar_points_global = []
        for channel, radar_record in radar_by_sample.get(keyframe["sample_token"], []):
            radar_timestamp = radar_record["timestamp"] / 1_000_000.0
            lidar_timestamp = keyframe["timestamp"] / 1_000_000.0
            if abs(radar_timestamp - lidar_timestamp) > 0.75:
                continue
            radar_calibration = calibrations[radar_record["calibrated_sensor_token"]]
            radar_pose = poses[radar_record["ego_pose_token"]]
            returns = read_nuscenes_radar_pcd(
                str(root / radar_record["filename"]),
                timestamp_seconds=radar_record["timestamp"] / 1_000_000.0,
                frame_id=channel,
                sigma_mps=0.5,
            )
            radar_to_global = _sensor_to_global(radar_calibration, radar_pose)
            points_sensor = np.asarray(
                [radar_return.position_xyz_m for radar_return in returns],
                dtype=np.float64,
            ).reshape((-1, 3))
            points_homogeneous = np.column_stack(
                (points_sensor, np.ones(points_sensor.shape[0], dtype=np.float64))
            )
            points_global = (
                radar_to_global @ points_homogeneous.T
            ).T[:, :3]
            radar_points_global.append(
                (radar_timestamp, points_global, channel)
            )

        frame_matches = len(matched_gt)
        gt_count += len(gt_records)
        matched_count += frame_matches
        unmatched_prediction_count += len(candidates) - len(matched_predictions)
        scene_results[scene_name]["frames"] += 1
        scene_results[scene_name]["gt_supported_vehicle_classes"] += len(gt_records)
        scene_results[scene_name]["matched_at_2m"] += frame_matches

        for gt_index, gt in enumerate(gt_records):
            annotation = gt["annotation"]
            velocity = _annotation_velocity(
                annotation,
                annotations_by_token,
                sample_timestamps,
            )
            if velocity is None:
                velocity = np.zeros(3, dtype=np.float64)
            sample_timestamp = (
                sample_timestamps[annotation["sample_token"]] / 1_000_000.0
            )
            radar_covered = False
            for radar_timestamp, radar_points, _ in radar_points_global:
                aligned_center = (
                    np.asarray(annotation["translation"], dtype=np.float64)
                    + velocity * (radar_timestamp - sample_timestamp)
                )
                if np.any(
                    _inside_global_box(
                        radar_points,
                        annotation,
                        center_global=aligned_center,
                    )
                ):
                    radar_covered = True
                    break
            speed = gt["speed_mps"]
            moving = speed is not None and speed >= 2.0
            forward = gt["forward"]
            was_matched = gt_index in matched_gt
            _add_to_groups(breakdown, ["all"], was_matched)
            _add_to_groups(breakdown, ["class:" + gt["class"]], was_matched)
            for low, high, label in RANGE_BINS:
                if low <= gt["range_m"] < high or (
                    high == 50.0 and gt["range_m"] == high
                ):
                    _add_to_groups(breakdown, ["range:" + label], was_matched)
                    break
            _add_to_groups(
                breakdown,
                ["visibility:" + gt["visibility"]],
                was_matched,
            )
            if moving:
                _add_to_groups(breakdown, ["moving_speed_ge_2mps"], was_matched)
            if forward:
                _add_to_groups(
                    breakdown,
                    ["forward_region_x_positive_abs_azimuth_le_45deg"],
                    was_matched,
                )
            if moving and forward:
                _add_to_groups(breakdown, ["moving_forward"], was_matched)
                if radar_covered:
                    _add_to_groups(
                        breakdown,
                        ["moving_forward_with_position_associated_radar_return"],
                        was_matched,
                    )
            if moving:
                condition_counts["moving_speed_ge_2mps"]["ground_truth"] += 1
                condition_counts["moving_speed_ge_2mps"]["matched"] += int(was_matched)
            if forward:
                condition_counts[
                    "forward_region_x_positive_abs_azimuth_le_45deg"
                ]["ground_truth"] += 1
                condition_counts[
                    "forward_region_x_positive_abs_azimuth_le_45deg"
                ]["matched"] += int(was_matched)
            if moving and forward:
                condition_counts["moving_forward"]["ground_truth"] += 1
                condition_counts["moving_forward"]["matched"] += int(was_matched)
                clean_point_counts["all_moving_forward"].append(
                    gt["current_lidar_point_count"]
                )
                if radar_covered:
                    condition_counts[
                        "moving_forward_with_position_associated_radar_return"
                    ]["ground_truth"] += 1
                    condition_counts[
                        "moving_forward_with_position_associated_radar_return"
                    ]["matched"] += int(was_matched)
                    clean_point_counts["moving_forward_radar_covered"].append(
                        gt["current_lidar_point_count"]
                    )

    breakdown_with_recall = {
        key: {
            **counts,
            "recall": (
                counts["matched"] / counts["ground_truth"]
                if counts["ground_truth"]
                else None
            ),
        }
        for key, counts in sorted(breakdown.items())
    }
    condition_recall = {
        key: {
            **counts,
            "recall": counts["matched"] / counts["ground_truth"]
            if counts["ground_truth"]
            else None,
        }
        for key, counts in condition_counts.items()
    }
    point_count_diagnostic = {}
    for group_name, counts in clean_point_counts.items():
        values = np.asarray(counts, dtype=np.float64)
        point_count_diagnostic[group_name] = {
            "count": int(values.size),
            "zero_count": int(np.count_nonzero(values == 0)),
            "zero_fraction": float(np.mean(values == 0)) if values.size else None,
            "minimum": int(np.min(values)) if values.size else None,
            "median": float(np.median(values)) if values.size else None,
            "p90": float(np.quantile(values, 0.9)) if values.size else None,
            "maximum": int(np.max(values)) if values.size else None,
        }

    result = {
        "status": "completed",
        "scope": "Gate D diagnostic breakdown; mini scenes in official full val",
        "scenes": sorted(selected_scenes),
        "split_rule": "official nuScenes devkit full val intersected with available mini scenes",
        "score_threshold": score_threshold,
        "seed": 0,
        "center_distance_threshold_m": match_distance_m,
        "vehicle_range_m": 50.0,
        "ground_truth_denominator": (
            "nuScenes annotations of vehicle.car, vehicle.truck, vehicle.bus, "
            "vehicle.trailer, vehicle.construction within 0<xy range<=50m; "
            "no num_lidar_pts, num_radar_pts, visibility, or speed filter"
        ),
        "prediction_matching": (
            "same detector class; one-to-one greedy score order; horizontal "
            "center distance in LiDAR XY only"
        ),
        "moving_definition": "annotation finite-difference horizontal speed >=2 m/s, global frame",
        "forward_region": "keyframe LiDAR x>0 and abs(azimuth)<=45 degrees",
        "radar_coverage_definition": (
            "at least one default-state-filtered nuScenes radar return from any "
            "keyframe radar channel inside the annotation 3D box; position only"
        ),
        "frames": sum(row["frames"] for row in scene_results.values()),
        "gt_vehicle_count": gt_count,
        "matched_gt": matched_count,
        "recall": matched_count / gt_count if gt_count else None,
        "unmatched_prediction_count": unmatched_prediction_count,
        "recall_breakdown": breakdown_with_recall,
        "condition_recall": condition_recall,
        "scene_results": scene_results,
        "median_seconds_per_inference": statistics.median(durations) if durations else None,
        "gpu_name": torch.cuda.get_device_name(0),
        "gpu_total_mib": torch.cuda.get_device_properties(0).total_memory / (1024 ** 2),
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / (1024 ** 2),
        "peak_reserved_mib": torch.cuda.max_memory_reserved() / (1024 ** 2),
        "clean_current_keyframe_lidar_point_count": point_count_diagnostic,
        "limits": (
            "not official nuScenes mAP/NDS; limited to the requested available "
            "official-val scenes in nuScenes mini"
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
