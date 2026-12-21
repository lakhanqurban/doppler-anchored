"""Exploratory planar LiDAR scan registration for K-Radar OS2 scans."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree


def _read_ascii_pcd_xyz(path: Path) -> np.ndarray:
    fields = None
    with path.open("r", encoding="ascii", errors="replace") as stream:
        while True:
            line = stream.readline()
            if not line:
                raise ValueError("PCD file has no DATA declaration: {}".format(path))
            parts = line.strip().split()
            if parts and parts[0].upper() == "FIELDS":
                fields = parts[1:]
            if parts and parts[0].upper() == "DATA":
                if len(parts) != 2 or parts[1].lower() != "ascii":
                    raise ValueError("only ASCII PCD files are supported: {}".format(path))
                break
        if fields is None:
            raise ValueError("PCD file has no FIELDS declaration: {}".format(path))
        try:
            columns = tuple(fields.index(name) for name in ("x", "y", "z"))
        except ValueError as error:
            raise ValueError("PCD file must contain x, y, and z fields") from error
        points = np.loadtxt(stream, dtype=float, usecols=columns)
    if points.ndim == 1:
        points = points.reshape(1, -1)
    finite = np.all(np.isfinite(points), axis=1)
    points = points[finite]
    distance = np.linalg.norm(points[:, :2], axis=1)
    points = points[
        (distance >= 2.0)
        & (distance <= 70.0)
        & (points[:, 2] >= -3.0)
        & (points[:, 2] <= 5.0)
    ]
    return points[:, :2]


def _voxel_downsample(
    points: np.ndarray,
    *,
    voxel_size_m: float,
    maximum_points: int,
) -> np.ndarray:
    if not math.isfinite(voxel_size_m) or voxel_size_m <= 0:
        raise ValueError("voxel_size_m must be finite and positive")
    if maximum_points < 100:
        raise ValueError("maximum_points must be at least 100")
    if points.size == 0:
        return np.empty((0, 2), dtype=float)
    voxel_indices = np.floor(points / voxel_size_m).astype(np.int32)
    _, first_indices = np.unique(voxel_indices, axis=0, return_index=True)
    downsampled = points[np.sort(first_indices)]
    if downsampled.shape[0] > maximum_points:
        stride = int(math.ceil(downsampled.shape[0] / maximum_points))
        downsampled = downsampled[::stride]
    return downsampled


def _estimate_planar_transform(
    source_xy: np.ndarray,
    target_xy: np.ndarray,
    *,
    maximum_correspondence_m: float = 1.5,
    maximum_iterations: int = 30,
    minimum_correspondences: int = 200,
) -> dict:
    """Estimate source-to-target planar motion using trimmed point-to-point ICP."""
    source = np.asarray(source_xy, dtype=float)
    target = np.asarray(target_xy, dtype=float)
    if source.ndim != 2 or source.shape[1] != 2:
        raise ValueError("source_xy must have shape (N, 2)")
    if target.ndim != 2 or target.shape[1] != 2:
        raise ValueError("target_xy must have shape (N, 2)")
    if source.shape[0] < minimum_correspondences or target.shape[0] < minimum_correspondences:
        return {
            "status": "insufficient_points",
            "source_point_count": int(source.shape[0]),
            "target_point_count": int(target.shape[0]),
        }
    if not math.isfinite(maximum_correspondence_m) or maximum_correspondence_m <= 0:
        raise ValueError("maximum_correspondence_m must be finite and positive")
    if maximum_iterations < 1:
        raise ValueError("maximum_iterations must be positive")

    tree = cKDTree(target)
    transformed = source.copy()
    rotation = np.eye(2)
    translation = np.zeros(2)
    converged = False
    final_correspondences = 0
    final_inlier_fraction = 0.0
    final_median_residual = None

    for iteration in range(maximum_iterations):
        distances, indices = tree.query(transformed, k=1)
        eligible = np.flatnonzero(distances <= maximum_correspondence_m)
        if eligible.size < minimum_correspondences:
            return {
                "status": "insufficient_correspondences",
                "source_point_count": int(source.shape[0]),
                "target_point_count": int(target.shape[0]),
                "correspondence_count": int(eligible.size),
                "iteration": iteration,
            }
        trim_count = max(
            minimum_correspondences,
            int(math.floor(eligible.size * 0.8)),
        )
        if trim_count < eligible.size:
            ordered = eligible[np.argsort(distances[eligible])]
            selected = ordered[:trim_count]
        else:
            selected = eligible
        moving = transformed[selected]
        fixed = target[indices[selected]]
        moving_center = np.mean(moving, axis=0)
        fixed_center = np.mean(fixed, axis=0)
        covariance = (moving - moving_center).T.dot(fixed - fixed_center)
        left, _, right_transpose = np.linalg.svd(covariance)
        correction = np.eye(2)
        correction[-1, -1] = np.linalg.det(left.dot(right_transpose))
        delta_rotation = left.dot(correction).dot(right_transpose)
        delta_translation = fixed_center - moving_center.dot(delta_rotation)
        transformed = transformed.dot(delta_rotation) + delta_translation
        rotation = rotation.dot(delta_rotation)
        translation = translation.dot(delta_rotation) + delta_translation
        final_correspondences = int(selected.size)
        final_inlier_fraction = float(eligible.size / source.shape[0])
        final_median_residual = float(np.median(distances[selected]))
        delta_angle = abs(math.atan2(delta_rotation[1, 0], delta_rotation[0, 0]))
        if np.linalg.norm(delta_translation) < 0.01 and delta_angle < math.radians(0.05):
            converged = True
            break

    distances, _ = tree.query(transformed, k=1)
    eligible = np.flatnonzero(distances <= maximum_correspondence_m)
    if eligible.size < minimum_correspondences:
        return {
            "status": "insufficient_final_correspondences",
            "source_point_count": int(source.shape[0]),
            "target_point_count": int(target.shape[0]),
            "correspondence_count": int(eligible.size),
            "inlier_fraction": float(eligible.size / source.shape[0]),
            "median_correspondence_residual_m": (
                float(np.median(distances[eligible])) if eligible.size else None
            ),
            "iterations": iteration + 1,
            "converged": False,
        }
    trim_count = max(
        minimum_correspondences,
        int(math.floor(eligible.size * 0.8)),
    )
    if trim_count < eligible.size:
        eligible = eligible[np.argsort(distances[eligible])[:trim_count]]
    final_correspondences = int(eligible.size)
    final_inlier_fraction = float(
        np.count_nonzero(distances <= maximum_correspondence_m) / source.shape[0]
    )
    final_median_residual = float(np.median(distances[eligible]))

    return {
        "status": "converged" if converged else "max_iterations",
        "source_point_count": int(source.shape[0]),
        "target_point_count": int(target.shape[0]),
        "correspondence_count": final_correspondences,
        "inlier_fraction": final_inlier_fraction,
        "median_correspondence_residual_m": final_median_residual,
        "translation_source_to_target_m": translation.tolist(),
        "translation_magnitude_m": float(np.linalg.norm(translation)),
        "yaw_source_to_target_rad": float(
            math.atan2(rotation[1, 0], rotation[0, 0])
        ),
        "iterations": iteration + 1,
        "converged": converged,
    }


def _timestamp_map(sequence_root: Path) -> Dict[int, float]:
    path = sequence_root / "time_info" / "os2-64.txt"
    if not path.is_file():
        raise FileNotFoundError("OS2 timestamp file not found: {}".format(path))
    timestamps = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        fields = [part.strip() for part in line.split(",", 1)]
        if len(fields) != 2:
            raise ValueError("invalid OS2 timestamp row: {}".format(line))
        stem = Path(fields[0]).stem
        try:
            frame_index = int(stem.rsplit("_", 1)[1])
            timestamp = float(fields[1])
        except (IndexError, ValueError) as error:
            raise ValueError("invalid OS2 timestamp row: {}".format(line)) from error
        if not math.isfinite(timestamp):
            raise ValueError("OS2 timestamp must be finite: {}".format(line))
        timestamps[frame_index] = timestamp
    return timestamps


def _stop_candidates(
    pair_results: Sequence[dict],
    *,
    speed_threshold_mps: float,
    minimum_duration_seconds: float,
    minimum_inlier_fraction: float,
    maximum_median_residual_m: float,
) -> List[dict]:
    runs = []
    current = []
    for row in pair_results:
        eligible = (
            row.get("status") == "converged"
            and row["speed_mps"] <= speed_threshold_mps
            and row["inlier_fraction"] >= minimum_inlier_fraction
            and row["median_correspondence_residual_m"]
            <= maximum_median_residual_m
        )
        if not eligible:
            _append_stop_candidate(
                runs, current, minimum_duration_seconds=minimum_duration_seconds
            )
            current = []
            continue
        if current and row["source_lidar_index"] != current[-1]["target_lidar_index"]:
            _append_stop_candidate(
                runs, current, minimum_duration_seconds=minimum_duration_seconds
            )
            current = []
        current.append(row)
    _append_stop_candidate(
        runs, current, minimum_duration_seconds=minimum_duration_seconds
    )
    return runs


def _append_stop_candidate(
    runs: List[dict],
    current: Sequence[dict],
    *,
    minimum_duration_seconds: float,
) -> None:
    if not current:
        return
    duration = (
        current[-1]["target_timestamp_seconds"]
        - current[0]["source_timestamp_seconds"]
    )
    if duration < minimum_duration_seconds:
        return
    runs.append(
        {
            "source_lidar_index": current[0]["source_lidar_index"],
            "target_lidar_index": current[-1]["target_lidar_index"],
            "duration_seconds": duration,
            "pair_count": len(current),
            "median_speed_mps": float(
                np.median([item["speed_mps"] for item in current])
            ),
            "median_inlier_fraction": float(
                np.median([item["inlier_fraction"] for item in current])
            ),
            "median_registration_residual_m": float(
                np.median(
                    [item["median_correspondence_residual_m"] for item in current]
                )
            ),
        }
    )


def run_kradar_lidar_odometry(
    root: str,
    *,
    sequence: str = "1",
    maximum_pairs: Optional[int] = None,
    frame_stride: int = 1,
    maximum_points_per_scan: int = 6000,
    voxel_size_m: float = 0.35,
    maximum_correspondence_m: float = 1.5,
) -> dict:
    if maximum_pairs is not None and maximum_pairs < 1:
        raise ValueError("maximum_pairs must be positive")
    if frame_stride < 1:
        raise ValueError("frame_stride must be positive")
    dataset_root = Path(root)
    sequence_root = dataset_root / sequence
    if not sequence_root.is_dir():
        raise FileNotFoundError("K-Radar sequence directory not found: {}".format(sequence_root))
    timestamps = _timestamp_map(sequence_root)
    indices = sorted(
        index
        for index in timestamps
        if (sequence_root / "os2-64" / "os2-64_{:05d}.pcd".format(index)).is_file()
    )[::frame_stride]
    if len(indices) < 2:
        raise ValueError("fewer than two timestamped OS2 scans are available")
    pair_indices = list(zip(indices, indices[1:]))
    if maximum_pairs is not None:
        pair_indices = pair_indices[:maximum_pairs]

    point_cache: Dict[int, np.ndarray] = {}
    pair_results = []
    total_bytes_read = 0
    for source_index, target_index in pair_indices:
        source_path = sequence_root / "os2-64" / "os2-64_{:05d}.pcd".format(source_index)
        target_path = sequence_root / "os2-64" / "os2-64_{:05d}.pcd".format(target_index)
        if source_index not in point_cache:
            source_points = _voxel_downsample(
                _read_ascii_pcd_xyz(source_path),
                voxel_size_m=voxel_size_m,
                maximum_points=maximum_points_per_scan,
            )
            point_cache[source_index] = source_points
            total_bytes_read += source_path.stat().st_size
        if target_index not in point_cache:
            target_points = _voxel_downsample(
                _read_ascii_pcd_xyz(target_path),
                voxel_size_m=voxel_size_m,
                maximum_points=maximum_points_per_scan,
            )
            point_cache[target_index] = target_points
            total_bytes_read += target_path.stat().st_size
        registration = _estimate_planar_transform(
            point_cache[source_index],
            point_cache[target_index],
            maximum_correspondence_m=maximum_correspondence_m,
        )
        elapsed = timestamps[target_index] - timestamps[source_index]
        if elapsed <= 0:
            raise ValueError("OS2 timestamps must increase across scan pairs")
        result = {
            "source_lidar_index": source_index,
            "target_lidar_index": target_index,
            "source_timestamp_seconds": timestamps[source_index],
            "target_timestamp_seconds": timestamps[target_index],
            "elapsed_seconds": elapsed,
            **registration,
        }
        result["speed_mps"] = (
            registration["translation_magnitude_m"] / elapsed
            if registration.get("translation_magnitude_m") is not None
            else None
        )
        pair_results.append(result)
        point_cache.pop(source_index, None)

    successful = [row for row in pair_results if row.get("status") == "converged"]
    stop_thresholds = {
        "speed_threshold_mps": 0.3,
        "minimum_duration_seconds": 1.0,
        "minimum_inlier_fraction": 0.25,
        "maximum_median_residual_m": 0.5,
    }
    return {
        "status": "diagnostic_only",
        "dataset": "K-Radar",
        "sequence": sequence,
        "registration_method": (
            "2D XY trimmed point-to-point ICP on voxel-downsampled ASCII OS2-64 scans"
        ),
        "ego_speed_interpretation": (
            "Translation magnitude between consecutive scan coordinate frames "
            "divided by OS2 timestamp interval; registration quality is reported "
            "and these are not ground-truth odometry."
        ),
        "frames_considered": len(indices),
        "pairs_requested": len(pair_indices),
        "pairs_converged": len(successful),
        "raw_lidar_bytes_read": total_bytes_read,
        "radar_tensors_read": 0,
        "raw_files_deleted": False,
        "stop_candidate_thresholds": stop_thresholds,
        "stop_candidate_intervals": _stop_candidates(
            pair_results, **stop_thresholds
        ),
        "pair_results": pair_results,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, help="K-Radar root containing sequence folders")
    parser.add_argument("--sequence", default="1")
    parser.add_argument("--maximum-pairs", type=int)
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument("--maximum-points-per-scan", type=int, default=6000)
    parser.add_argument("--voxel-size-m", type=float, default=0.35)
    parser.add_argument("--maximum-correspondence-m", type=float, default=1.5)
    parser.add_argument("--output")
    arguments = parser.parse_args(argv)
    report = run_kradar_lidar_odometry(
        arguments.root,
        sequence=arguments.sequence,
        maximum_pairs=arguments.maximum_pairs,
        frame_stride=arguments.frame_stride,
        maximum_points_per_scan=arguments.maximum_points_per_scan,
        voxel_size_m=arguments.voxel_size_m,
        maximum_correspondence_m=arguments.maximum_correspondence_m,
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
