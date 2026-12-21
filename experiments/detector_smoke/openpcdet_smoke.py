"""Run a one-sample, runtime-only OpenPCDet PointPillar smoke test."""

import argparse
import json
import platform
import random
import statistics
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.datasets import DatasetTemplate
from pcdet.models import build_network, load_data_to_gpu
from pcdet.utils import common_utils


class SingleScanDataset(DatasetTemplate):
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


def _read_json(path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def _first_lidar_keyframe(dataset_root):
    metadata_root = dataset_root / "v1.0-mini"
    sample_data_rows = _read_json(metadata_root / "sample_data.json")
    sample_data_by_token = {
        row["token"]: row
        for row in sample_data_rows
    }
    samples = {
        row["token"]: row
        for row in _read_json(metadata_root / "sample.json")
    }
    scenes = {
        row["token"]: row["name"]
        for row in _read_json(metadata_root / "scene.json")
    }
    sensors = {
        row["token"]: row["channel"]
        for row in _read_json(metadata_root / "sensor.json")
    }
    calibrations = {
        row["token"]: row
        for row in _read_json(metadata_root / "calibrated_sensor.json")
    }
    candidates = []
    for row in _read_json(metadata_root / "sample_data.json"):
        if not row["is_key_frame"]:
            continue
        channel = sensors[calibrations[row["calibrated_sensor_token"]]["sensor_token"]]
        if channel != "LIDAR_TOP":
            continue
        sample = samples[row["sample_token"]]
        candidates.append(
            (
                scenes[sample["scene_token"]],
                row["timestamp"],
                dataset_root / row["filename"],
                row["token"],
            )
        )
    if not candidates:
        raise FileNotFoundError("No LIDAR_TOP keyframe was found in v1.0-mini")
    selected = None
    for scene_name, timestamp, path, sample_data_token in sorted(candidates):
        record = sample_data_by_token[sample_data_token]
        sweep_depth = 1
        visited = {record["token"]}
        while sweep_depth < 10:
            previous_token = record.get("prev")
            if not previous_token or previous_token in visited:
                break
            record = sample_data_by_token[previous_token]
            visited.add(record["token"])
            if sensors[calibrations[record["calibrated_sensor_token"]]["sensor_token"]] == "LIDAR_TOP":
                sweep_depth += 1
        if sweep_depth >= 10:
            selected = (scene_name, timestamp, path, sample_data_token)
            break
    if selected is None:
        raise FileNotFoundError(
            "No LIDAR_TOP keyframe has ten preceding LiDAR sample-data records"
        )
    scene_name, timestamp, path, sample_data_token = selected
    if not path.is_file():
        raise FileNotFoundError("Selected LiDAR keyframe does not exist: {}".format(path))
    return scene_name, timestamp, path, sample_data_token


def _load_points(path):
    raw = np.fromfile(str(path), dtype=np.float32)
    if raw.size % 5:
        raise ValueError("nuScenes LiDAR file does not contain complete five-float records")
    raw = raw.reshape((-1, 5))
    points = np.zeros((raw.shape[0], 5), dtype=np.float32)
    points[:, :4] = raw[:, :4]
    return points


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


def _sensor_to_global_matrix(calibration, ego_pose):
    sensor_rotation = _quaternion_rotation(calibration["rotation"])
    sensor_translation = np.asarray(calibration["translation"], dtype=np.float64)
    sensor_to_ego = np.eye(4, dtype=np.float64)
    sensor_to_ego[:3, :3] = sensor_rotation
    sensor_to_ego[:3, 3] = sensor_translation

    ego_rotation = _quaternion_rotation(ego_pose["rotation"])
    ego_translation = np.asarray(ego_pose["translation"], dtype=np.float64)
    ego_to_global = np.eye(4, dtype=np.float64)
    ego_to_global[:3, :3] = ego_rotation
    ego_to_global[:3, 3] = ego_translation
    return ego_to_global @ sensor_to_ego


def _load_sweep_points(dataset_root, sample_data_record, calibrations, poses):
    raw = np.fromfile(
        str(dataset_root / sample_data_record["filename"]),
        dtype=np.float32,
    )
    if raw.size % 5:
        raise ValueError(
            "nuScenes LiDAR sweep does not contain complete five-float records"
        )
    raw = raw.reshape((-1, 5))
    xyz = raw[:, :3].astype(np.float64)
    homogeneous = np.column_stack(
        (xyz, np.ones(xyz.shape[0], dtype=np.float64))
    )
    calibration = calibrations[sample_data_record["calibrated_sensor_token"]]
    ego_pose = poses[sample_data_record["ego_pose_token"]]
    sweep_to_global = _sensor_to_global_matrix(calibration, ego_pose)
    return homogeneous, raw[:, 3].astype(np.float32), sweep_to_global


def _load_ten_sweep_points(
    dataset_root,
    lidar_keyframe,
    sample_data_records,
    calibrations,
    poses,
    *,
    sweep_count,
):
    keyframe_calibration = calibrations[lidar_keyframe["calibrated_sensor_token"]]
    keyframe_pose = poses[lidar_keyframe["ego_pose_token"]]
    keyframe_to_global = _sensor_to_global_matrix(
        keyframe_calibration,
        keyframe_pose,
    )
    global_to_keyframe = np.linalg.inv(keyframe_to_global)
    keyframe_timestamp = int(lidar_keyframe["timestamp"])

    merged = []
    record = lidar_keyframe
    visited = set()
    for _ in range(sweep_count):
        if record["token"] in visited:
            break
        visited.add(record["token"])
        homogeneous, intensities, sweep_to_global = _load_sweep_points(
            dataset_root,
            record,
            calibrations,
            poses,
        )
        transformed = (global_to_keyframe @ sweep_to_global @ homogeneous.T).T[:, :3]
        time_lag = (keyframe_timestamp - int(record["timestamp"])) / 1_000_000.0
        points = np.column_stack(
            (
                transformed.astype(np.float32),
                intensities,
                np.full(intensities.shape[0], time_lag, dtype=np.float32),
            )
        )
        merged.append(points)
        previous_token = record.get("prev")
        if not previous_token:
            break
        record = sample_data_records[previous_token]

    return np.vstack(merged).astype(np.float32)


def _run_forward(model, batch, precision):
    with torch.no_grad():
        with torch.cuda.amp.autocast(enabled=(precision == "fp16")):
            predictions, _ = model(batch)
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--sweeps", type=int, choices=(1, 10), default=10)
    parser.add_argument("--config", type=Path, default=Path(
        "cfgs/nuscenes_models/cbgs_pp_multihead.yaml"
    ))
    parser.add_argument("--precision", choices=("fp16", "fp32"), required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable inside the detector container")
    if not args.checkpoint.is_file():
        raise FileNotFoundError("Checkpoint does not exist: {}".format(args.checkpoint))

    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)

    dataset_root = args.dataset_root.resolve()
    scene_name, timestamp, lidar_path, sample_data_token = _first_lidar_keyframe(
        dataset_root
    )
    if args.sweeps == 1:
        points = _load_points(lidar_path)
    else:
        metadata_root = dataset_root / "v1.0-mini"
        calibrations = {
            row["token"]: row
            for row in _read_json(metadata_root / "calibrated_sensor.json")
        }
        poses = {
            row["token"]: row
            for row in _read_json(metadata_root / "ego_pose.json")
        }
        sample_data_records = {
            row["token"]: row
            for row in _read_json(metadata_root / "sample_data.json")
        }
        lidar_keyframe = sample_data_records[sample_data_token]
        points = _load_ten_sweep_points(
            dataset_root,
            lidar_keyframe,
            sample_data_records,
            calibrations,
            poses,
            sweep_count=args.sweeps,
        )
    cfg_from_yaml_file(str(args.config), cfg)
    logger = common_utils.create_logger()
    dataset = SingleScanDataset(
        dataset_cfg=cfg.DATA_CONFIG,
        class_names=cfg.CLASS_NAMES,
        root_path=dataset_root,
        points=points,
        frame_id=0,
        logger=logger,
    )
    batch = dataset.collate_batch([dataset[0]])
    model = build_network(
        model_cfg=cfg.MODEL,
        num_class=len(cfg.CLASS_NAMES),
        dataset=dataset,
    )
    model.load_params_from_file(
        filename=str(args.checkpoint),
        logger=logger,
        to_cpu=True,
    )
    model.cuda()
    model.eval()
    load_data_to_gpu(batch)

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    _run_forward(model, batch, args.precision)
    torch.cuda.synchronize()

    durations = []
    predictions = None
    for _ in range(5):
        start = time.perf_counter()
        predictions = _run_forward(model, batch, args.precision)
        torch.cuda.synchronize()
        durations.append(time.perf_counter() - start)

    result = {
        "status": "completed",
        "scope": "runtime smoke test only; no accuracy or attack evaluation",
        "openpcdet_version": "v0.5.2",
        "sweep_count": args.sweeps,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "spconv": version("spconv-cu113"),
            "cumm": version("cumm-cu113"),
        },
        "config": str(args.config),
        "precision": args.precision,
        "batch_size": 1,
        "warmup_passes": 1,
        "timed_passes": len(durations),
        "median_seconds_per_inference": statistics.median(durations),
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / (1024 ** 2),
        "peak_reserved_mib": torch.cuda.max_memory_reserved() / (1024 ** 2),
        "gpu_name": torch.cuda.get_device_name(0),
        "gpu_total_mib": torch.cuda.get_device_properties(0).total_memory / (1024 ** 2),
        "scene_name": scene_name,
        "sample_data_token": sample_data_token,
        "lidar_timestamp_us": timestamp,
        "input_points": int(points.shape[0]),
        "prediction_count_diagnostic_only": int(
            predictions[0]["pred_boxes"].shape[0]
        ),
        "input_protocol": (
            "{} sweep(s); x,y,z,intensity,relative timestamp; ring discarded".format(
                args.sweeps
            )
        ),
        "seed": 0,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
