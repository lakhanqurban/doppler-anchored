"""Bounded K-Radar Gate 1 diagnostic using labels and raw DRAE tensors."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.io import loadmat


_TIMESTAMP = re.compile(r"timestamp=([0-9.eE+-]+)")
_NEGATIVE_CANDIDATES = ((30.0, -20.0), (30.0, 20.0), (50.0, -25.0), (50.0, 25.0))


def _read_calibration(sequence_root: Path) -> Tuple[int, float, float]:
    path = sequence_root / "info_calib" / "calib_radar_lidar.txt"
    lines = path.read_text(encoding="utf-8").splitlines()
    if len(lines) < 2:
        raise ValueError("calib_radar_lidar.txt must contain a header and values")
    values = [float(value.strip()) for value in lines[1].split(",")]
    if len(values) < 3 or not all(math.isfinite(value) for value in values[:3]):
        raise ValueError("calib_radar_lidar.txt must provide finite frame, X, Y offsets")
    frame_difference = int(values[0])
    if values[0] != frame_difference:
        raise ValueError("radar/LiDAR frame difference must be an integer")
    return frame_difference, values[1], values[2]


def _read_label(path: Path, offset_x: float, offset_y: float) -> dict:
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines:
        raise ValueError("empty K-Radar label file: {}".format(path))
    timestamp_match = _TIMESTAMP.search(lines[0])
    if timestamp_match is None:
        raise ValueError("label header has no timestamp: {}".format(path))
    timestamp = float(timestamp_match.group(1))
    if not math.isfinite(timestamp):
        raise ValueError("label timestamp must be finite: {}".format(path))
    radar_index, lidar_index = (int(value) for value in path.stem.split("_", 1))
    objects = []
    for line_number, line in enumerate(lines[1:], start=2):
        fields = [field.strip() for field in line.split(",")]
        if not fields or fields[0] != "*":
            continue
        if len(fields) != 11:
            raise ValueError(
                "expected 11 comma-separated fields at {}:{}".format(
                    path, line_number
                )
            )
        try:
            objects.append(
                {
                    "track_id": int(fields[2]),
                    "class": fields[3],
                    "x": float(fields[4]) + offset_x,
                    "y": float(fields[5]) + offset_y,
                    "z": float(fields[6]),
                    "heading_rad": float(fields[7]),
                    "length_m": 2.0 * float(fields[8]),
                    "width_m": 2.0 * float(fields[9]),
                    "height_m": 2.0 * float(fields[10]),
                }
            )
        except ValueError as error:
            raise ValueError(
                "invalid object fields at {}:{}".format(path, line_number)
            ) from error
    return {
        "radar_index": radar_index,
        "lidar_index": lidar_index,
        "timestamp": timestamp,
        "objects": objects,
    }


def _read_os2_timestamps(sequence_root: Path) -> Dict[int, float]:
    path = sequence_root / "time_info" / "os2-64.txt"
    if not path.is_file():
        return {}
    timestamps = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        fields = [field.strip() for field in line.split(",", 1)]
        if len(fields) != 2:
            raise ValueError("invalid os2-64 time_info row: {}".format(line))
        match = re.search(r"_(\d+)\.pcd$", fields[0])
        if match is None:
            raise ValueError("invalid os2-64 filename in time_info: {}".format(line))
        timestamps[int(match.group(1))] = float(fields[1])
    return timestamps


def _box_mask(
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    center_x: float,
    center_y: float,
    heading_rad: float,
    length_m: float,
    width_m: float,
    margin_m: float,
) -> np.ndarray:
    delta_x = x_grid - center_x
    delta_y = y_grid - center_y
    cosine = math.cos(heading_rad)
    sine = math.sin(heading_rad)
    along = cosine * delta_x + sine * delta_y
    across = -sine * delta_x + cosine * delta_y
    return (np.abs(along) <= length_m / 2.0 + margin_m) & (
        np.abs(across) <= width_m / 2.0 + margin_m
    )


def _box_observation(
    peak_power: np.ndarray,
    doppler_indices: np.ndarray,
    doppler_axis: np.ndarray,
    mask: np.ndarray,
    global_power_threshold: float,
) -> Optional[dict]:
    selected_power = peak_power[mask]
    if selected_power.size == 0:
        return None
    selected_indices = doppler_indices[mask]
    strongest = int(np.argmax(selected_power))
    top_count = min(20, selected_power.size)
    top = np.argpartition(selected_power, -top_count)[-top_count:]
    return {
        "cell_count": int(selected_power.size),
        "maximum_power": float(selected_power[strongest]),
        "power_ratio_to_global_q999": float(
            selected_power[strongest] / max(global_power_threshold, 1e-30)
        ),
        "strongest_cell_doppler_axis_value": float(
            doppler_axis[selected_indices[strongest]]
        ),
        "top_cells_median_doppler_axis_value": float(
            np.median(doppler_axis[selected_indices[top]])
        ),
        "cells_above_global_q999": int(
            np.count_nonzero(selected_power >= global_power_threshold)
        ),
    }


def _auc(positive: Sequence[float], negative: Sequence[float]) -> Optional[float]:
    if len(positive) == 0 or len(negative) == 0:
        return None
    positives = np.asarray(positive, dtype=float)
    negatives = np.asarray(negative, dtype=float)
    comparisons = positives[:, None] - negatives[None, :]
    return float((np.count_nonzero(comparisons > 0) + 0.5 * np.count_nonzero(
        comparisons == 0
    )) / comparisons.size)


def _velocity_fit(
    rows: Sequence[dict],
    split_lidar_index: int,
    *,
    doppler_key: str = "doppler_axis_value",
) -> dict:
    training = [
        row
        for row in rows
        if row["lidar_index"] < split_lidar_index
        and abs(row["range_rate_mps"]) <= 35.0
    ]
    holdout = [
        row
        for row in rows
        if row["lidar_index"] >= split_lidar_index
        and abs(row["range_rate_mps"]) <= 35.0
    ]
    result = {
        "training_pairs": len(training),
        "holdout_pairs": len(holdout),
        "interpretation": (
            "Exploratory temporal split within one sequence; not an independent "
            "sequence-level validation."
        ),
    }
    if len(training) < 5 or len(holdout) < 5:
        result["status"] = "insufficient_matched_pairs"
        return result

    x_train = np.asarray(
        [row[doppler_key] for row in training], dtype=float
    )
    y_train = np.asarray(
        [row["range_rate_mps"] for row in training], dtype=float
    )
    denominator = float(np.dot(x_train, x_train))
    if denominator <= 1e-12:
        result["status"] = "degenerate_doppler_values"
        return result
    scale = float(np.dot(x_train, y_train) / denominator)
    x_holdout = np.asarray(
        [row[doppler_key] for row in holdout], dtype=float
    )
    y_holdout = np.asarray(
        [row["range_rate_mps"] for row in holdout], dtype=float
    )
    prediction = scale * x_holdout
    zero_prediction = np.zeros_like(y_holdout)
    result.update(
        {
            "status": "evaluated",
            "fitted_scale_mps_per_axis_unit": scale,
            "holdout_median_absolute_residual_mps": float(
                np.median(np.abs(y_holdout - prediction))
            ),
            "holdout_zero_doppler_baseline_median_absolute_error_mps": float(
                np.median(np.abs(y_holdout - zero_prediction))
            ),
            "holdout_correlation": (
                float(np.corrcoef(x_holdout, y_holdout)[0, 1])
                if np.std(x_holdout) > 0 and np.std(y_holdout) > 0
                else None
            ),
            "holdout_range_rate_quantiles_mps": np.quantile(
                y_holdout, [0.1, 0.5, 0.9]
            ).tolist(),
            "holdout_doppler_axis_quantiles": np.quantile(
                x_holdout, [0.1, 0.5, 0.9]
            ).tolist(),
        }
    )
    return result


def _presence_temporal_split(frame_summaries: Sequence[dict]) -> dict:
    split = int(len(frame_summaries) * 0.6)
    calibration = frame_summaries[:split]
    holdout = frame_summaries[split:]

    def scores(frames: Sequence[dict], key: str) -> np.ndarray:
        return np.asarray(
            [frame[key] for frame in frames if frame[key] is not None],
            dtype=float,
        )

    calibration_negative = scores(
        calibration, "negative_score_max_ratio_to_q999"
    )
    calibration_positive = scores(
        calibration, "positive_score_max_ratio_to_q999"
    )
    holdout_negative = scores(holdout, "negative_score_max_ratio_to_q999")
    holdout_positive = scores(holdout, "positive_score_max_ratio_to_q999")
    result = {
        "calibration_frames": len(calibration),
        "holdout_frames": len(holdout),
        "calibration_positive_frames": int(calibration_positive.size),
        "calibration_negative_frames": int(calibration_negative.size),
        "holdout_positive_frames": int(holdout_positive.size),
        "holdout_negative_frames": int(holdout_negative.size),
        "interpretation": (
            "Temporal split within Sequence 1 only; not independent "
            "sequence-level validation."
        ),
    }
    if calibration_negative.size == 0:
        result["status"] = "no_calibration_negative_rois"
        return result
    threshold = float(np.quantile(calibration_negative, 0.95))
    result.update(
        {
            "status": "evaluated",
            "calibration_negative_q95_threshold": threshold,
            "calibration_negative_alarm_fraction": float(
                np.mean(calibration_negative >= threshold)
            ),
            "holdout_negative_false_alarm_fraction": (
                float(np.mean(holdout_negative >= threshold))
                if holdout_negative.size
                else None
            ),
            "holdout_positive_alarm_fraction": (
                float(np.mean(holdout_positive >= threshold))
                if holdout_positive.size
                else None
            ),
            "holdout_frame_auc": _auc(holdout_positive, holdout_negative),
        }
    )
    return result


def _presence_blocked_cv(
    frame_summaries: Sequence[dict],
    *,
    folds: int = 5,
    purge_frames: int = 5,
    range_edges_m: Sequence[float] = (0.0, 20.0, 40.0, 60.0, 80.0, 120.0),
) -> dict:
    """Evaluate per-range presence thresholds on contiguous held-out blocks."""
    if folds < 2:
        raise ValueError("folds must be at least two")
    if purge_frames < 0:
        raise ValueError("purge_frames must be non-negative")
    edges = np.asarray(range_edges_m, dtype=float)
    if edges.ndim != 1 or edges.size < 2 or not np.all(np.diff(edges) > 0):
        raise ValueError("range_edges_m must be a strictly increasing sequence")
    if len(frame_summaries) < folds:
        return {
            "status": "insufficient_frames",
            "frame_count": len(frame_summaries),
            "fold_count_requested": folds,
        }

    frame_blocks = np.array_split(np.arange(len(frame_summaries)), folds)
    range_results = []
    for range_index, (lower, upper) in enumerate(zip(edges[:-1], edges[1:])):
        heldout_positive = []
        heldout_negative = []
        heldout_positive_alarms = []
        heldout_negative_alarms = []
        fold_results = []
        for fold_index, test_indices in enumerate(frame_blocks):
            test_start = int(test_indices[0])
            test_end = int(test_indices[-1]) + 1
            calibration_start = max(0, test_start - purge_frames)
            calibration_end = min(len(frame_summaries), test_end + purge_frames)
            calibration_indices = [
                index
                for index in range(len(frame_summaries))
                if index < calibration_start or index >= calibration_end
            ]

            def roi_scores(indices: Sequence[int], key: str) -> np.ndarray:
                values = [
                    roi["score"]
                    for frame_index in indices
                    for roi in frame_summaries[frame_index].get(key, [])
                    if lower <= roi["range_m"] < upper
                ]
                return np.asarray(values, dtype=float)

            calibration_negative = roi_scores(
                calibration_indices, "negative_rois"
            )
            test_negative = roi_scores(test_indices, "negative_rois")
            test_positive = roi_scores(test_indices, "positive_rois")
            fold_result = {
                "fold": fold_index,
                "test_frame_start": int(frame_summaries[test_start]["lidar_index"]),
                "test_frame_end": int(frame_summaries[test_end - 1]["lidar_index"]),
                "calibration_frame_count": len(calibration_indices),
                "purged_frame_count": calibration_end - calibration_start,
                "calibration_negative_count": int(calibration_negative.size),
                "test_negative_count": int(test_negative.size),
                "test_positive_count": int(test_positive.size),
            }
            if calibration_negative.size == 0:
                fold_result["status"] = "no_calibration_negative_rois"
            else:
                threshold = float(np.quantile(calibration_negative, 0.95))
                negative_alarm = test_negative >= threshold
                positive_alarm = test_positive >= threshold
                fold_result.update(
                    {
                        "status": "evaluated",
                        "calibration_negative_q95_threshold": threshold,
                        "test_negative_false_alarm_fraction": (
                            float(np.mean(negative_alarm))
                            if negative_alarm.size
                            else None
                        ),
                        "test_positive_alarm_fraction": (
                            float(np.mean(positive_alarm))
                            if positive_alarm.size
                            else None
                        ),
                        "test_roi_auc": _auc(test_positive, test_negative),
                    }
                )
                heldout_negative.extend(test_negative.tolist())
                heldout_positive.extend(test_positive.tolist())
                heldout_negative_alarms.extend(negative_alarm.tolist())
                heldout_positive_alarms.extend(positive_alarm.tolist())
            fold_results.append(fold_result)

        valid_folds = [
            fold_result
            for fold_result in fold_results
            if fold_result["status"] == "evaluated"
        ]
        range_results.append(
            {
                "range_bin_m": [float(lower), float(upper)],
                "status": "evaluated" if valid_folds else "insufficient_calibration_data",
                "heldout_positive_roi_count": len(heldout_positive),
                "heldout_negative_roi_count": len(heldout_negative),
                "heldout_positive_alarm_fraction": (
                    float(np.mean(heldout_positive_alarms))
                    if heldout_positive_alarms
                    else None
                ),
                "heldout_negative_false_alarm_fraction": (
                    float(np.mean(heldout_negative_alarms))
                    if heldout_negative_alarms
                    else None
                ),
                "heldout_roi_auc": _auc(heldout_positive, heldout_negative),
                "folds": fold_results,
            }
        )
    return {
        "status": "evaluated",
        "method": "contiguous blocked cross-validation with per-range q95 thresholds",
        "fold_count": folds,
        "purge_frames_each_side_of_test_block": purge_frames,
        "frame_count": len(frame_summaries),
        "range_bins_m": edges.tolist(),
        "independence_caveat": (
            "All folds are from the same drive; this is temporal robustness "
            "analysis, not scene-level or weather generalization."
        ),
        "range_results": range_results,
    }


def run_kradar_gate1(
    root: str,
    *,
    sequence: str = "1",
    start_lidar_index: int = 1,
    maximum_frames: int = 40,
    roi_margin_m: float = 0.5,
) -> dict:
    """Run a bounded, streaming diagnostic; raw tensors are never copied."""
    if start_lidar_index < 1:
        raise ValueError("start_lidar_index must be positive")
    if maximum_frames < 2:
        raise ValueError("maximum_frames must be at least two")
    if not math.isfinite(roi_margin_m) or roi_margin_m < 0:
        raise ValueError("roi_margin_m must be finite and non-negative")

    dataset_root = Path(root)
    sequence_root = dataset_root / sequence
    if not sequence_root.is_dir():
        raise FileNotFoundError("K-Radar sequence directory not found: {}".format(sequence_root))
    frame_difference, offset_x, offset_y = _read_calibration(sequence_root)
    resources = dataset_root / "resources"
    info = loadmat(str(resources / "info_arr.mat"))
    doppler = loadmat(str(resources / "arr_doppler.mat"))
    range_axis = np.asarray(info["arrRange"], dtype=float).reshape(-1)
    azimuth_axis = np.deg2rad(
        np.asarray(info["arrAzimuth"], dtype=float).reshape(-1)
    )
    elevation_axis = np.deg2rad(
        np.asarray(info["arrElevation"], dtype=float).reshape(-1)
    )
    doppler_axis = np.asarray(doppler["arr_doppler"], dtype=float).reshape(-1)
    expected_shape = (
        doppler_axis.size,
        range_axis.size,
        elevation_axis.size,
        azimuth_axis.size,
    )
    horizontal_range = range_axis[:, None, None] * np.cos(
        elevation_axis[None, :, None]
    )
    x_grid = horizontal_range * np.cos(azimuth_axis)[None, None, :]
    y_grid = -horizontal_range * np.sin(azimuth_axis)[None, None, :]

    label_paths = sorted(
        sequence_root.joinpath("info_label").glob("*_*.txt"),
        key=lambda path: int(path.stem.split("_", 1)[1]),
    )
    labels = []
    for path in label_paths:
        try:
            frame = _read_label(path, offset_x, offset_y)
        except ValueError:
            raise
        if frame["lidar_index"] >= start_lidar_index:
            labels.append(frame)
    labels = labels[:maximum_frames]
    if len(labels) < 2:
        raise ValueError("fewer than two label frames are available in the requested interval")

    previous_by_track: Dict[int, dict] = {}
    motion_rows = []
    positive_scores = []
    negative_scores = []
    frame_summaries = []
    missing_tensors = []
    processed_tensor_bytes = 0
    os2_timestamps = _read_os2_timestamps(sequence_root)
    timestamp_differences = []
    timestamp_metadata_missing = 0
    for frame in labels:
        expected_radar_index = frame["lidar_index"] + frame_difference
        if frame["radar_index"] != expected_radar_index:
            raise ValueError(
                "label frame mapping disagrees with calibration: {}".format(
                    frame["radar_index"]
                )
            )
        tensor_path = sequence_root / "radar_tesseract" / (
            "tesseract_{:05d}.mat".format(frame["radar_index"])
        )
        if not tensor_path.is_file():
            missing_tensors.append(frame["radar_index"])
            continue
        os2_timestamp = os2_timestamps.get(frame["lidar_index"])
        if os2_timestamp is None:
            timestamp_metadata_missing += 1
        else:
            timestamp_difference = abs(frame["timestamp"] - os2_timestamp)
            if timestamp_difference > 1e-6:
                raise ValueError(
                    "label and os2-64 timestamps differ by {:.9f}s at lidar "
                    "frame {}".format(timestamp_difference, frame["lidar_index"])
                )
            timestamp_differences.append(timestamp_difference)
        mat = loadmat(str(tensor_path), variable_names=["arrDREA"])
        if "arrDREA" not in mat:
            raise ValueError("tensor has no arrDREA variable: {}".format(tensor_path))
        tensor = np.asarray(mat["arrDREA"])
        if tensor.shape != expected_shape:
            raise ValueError(
                "arrDREA shape {} does not match expected {}".format(
                    tensor.shape, expected_shape
                )
            )
        if not np.all(np.isfinite(tensor)):
            raise ValueError("arrDREA contains non-finite power values: {}".format(tensor_path))
        peak_power = np.max(tensor, axis=0)
        doppler_indices = np.argmax(tensor, axis=0)
        global_power_threshold = float(np.quantile(peak_power, 0.999))
        annotated = []
        frame_positive_scores = []
        frame_positive_rois = []
        for obj in frame["objects"]:
            mask = _box_mask(
                x_grid,
                y_grid,
                obj["x"],
                obj["y"],
                obj["heading_rad"],
                obj["length_m"],
                obj["width_m"],
                roi_margin_m,
            )
            observation = _box_observation(
                peak_power,
                doppler_indices,
                doppler_axis,
                mask,
                global_power_threshold,
            )
            if observation is None:
                continue
            record = {
                "track_id": obj["track_id"],
                "class": obj["class"],
                "lidar_index": frame["lidar_index"],
                "radar_index": frame["radar_index"],
                "timestamp": frame["timestamp"],
                "x_radar_m": obj["x"],
                "y_radar_m": obj["y"],
                "range_m": math.hypot(obj["x"], obj["y"]),
                "observation": observation,
            }
            annotated.append(record)
            frame_positive_scores.append(observation["power_ratio_to_global_q999"])
            frame_positive_rois.append(
                {
                    "range_m": record["range_m"],
                    "score": observation["power_ratio_to_global_q999"],
                    "track_id": obj["track_id"],
                    "class": obj["class"],
                }
            )
            if obj["track_id"] >= 0:
                previous = previous_by_track.get(obj["track_id"])
                if previous is not None and previous["class"] == obj["class"]:
                    delta_time = frame["timestamp"] - previous["timestamp"]
                    range_rate = (
                        record["range_m"] - previous["range_m"]
                    ) / delta_time if 0.05 <= delta_time <= 0.2 else None
                    if range_rate is not None:
                        motion_rows.append(
                            {
                                "lidar_index": frame["lidar_index"],
                                "radar_index": frame["radar_index"],
                                "track_id": obj["track_id"],
                                "range_rate_mps": range_rate,
                                "doppler_axis_value": observation[
                                    "top_cells_median_doppler_axis_value"
                                ],
                                "strongest_cell_doppler_axis_value": observation[
                                    "strongest_cell_doppler_axis_value"
                                ],
                                "cell_count": observation["cell_count"],
                                "power_ratio_to_global_q999": observation[
                                    "power_ratio_to_global_q999"
                                ],
                            }
                        )
                previous_by_track[obj["track_id"]] = {
                    "class": obj["class"],
                    "range_m": record["range_m"],
                    "timestamp": frame["timestamp"],
                }

        frame_negative_scores = []
        frame_negative_rois = []
        for center_x, center_y in _NEGATIVE_CANDIDATES:
            if any(
                math.hypot(center_x - obj["x"], center_y - obj["y"])
                < math.hypot(obj["length_m"], obj["width_m"]) / 2.0 + 4.0
                for obj in frame["objects"]
            ):
                continue
            negative_mask = _box_mask(
                x_grid,
                y_grid,
                center_x,
                center_y,
                0.0,
                4.6,
                2.3,
                roi_margin_m,
            )
            negative = _box_observation(
                peak_power,
                doppler_indices,
                doppler_axis,
                negative_mask,
                global_power_threshold,
            )
            if negative is not None:
                candidate_range = math.hypot(center_x, center_y)
                frame_negative_scores.append(
                    negative["power_ratio_to_global_q999"]
                )
                frame_negative_rois.append(
                    {
                        "range_m": candidate_range,
                        "score": negative["power_ratio_to_global_q999"],
                    }
                )
        positive_scores.extend(frame_positive_scores)
        negative_scores.extend(frame_negative_scores)
        frame_summaries.append(
            {
                "lidar_index": frame["lidar_index"],
                "radar_index": frame["radar_index"],
                "timestamp": frame["timestamp"],
                "annotated_object_count": len(annotated),
                "negative_candidate_count": len(frame_negative_scores),
                "positive_score_max_ratio_to_q999": (
                    max(frame_positive_scores) if frame_positive_scores else None
                ),
                "negative_score_max_ratio_to_q999": (
                    max(frame_negative_scores) if frame_negative_scores else None
                ),
                "positive_rois": frame_positive_rois,
                "negative_rois": frame_negative_rois,
            }
        )
        processed_tensor_bytes += tensor_path.stat().st_size
        del tensor, mat, peak_power, doppler_indices

    first_index = labels[0]["lidar_index"]
    last_index = labels[-1]["lidar_index"]
    split_index = first_index + int((last_index - first_index + 1) * 0.6)
    motion_fit = _velocity_fit(motion_rows, split_index)
    strongest_cell_motion_fit = _velocity_fit(
        motion_rows,
        split_index,
        doppler_key="strongest_cell_doppler_axis_value",
    )
    presence_temporal_split = _presence_temporal_split(frame_summaries)
    presence_blocked_cv = _presence_blocked_cv(frame_summaries)
    presence = {
        "positive_object_roi_count": len(positive_scores),
        "negative_candidate_roi_count": len(negative_scores),
        "all_interval_auc": _auc(positive_scores, negative_scores),
        "score_definition": (
            "Maximum peak power in the annotation/phantom footprint divided by "
            "the per-frame 99.9th percentile of peak-power cells; uncalibrated "
            "exploratory score."
        ),
        "positive_score_quantiles": (
            np.quantile(positive_scores, [0.1, 0.5, 0.9]).tolist()
            if positive_scores
            else None
        ),
        "negative_score_quantiles": (
            np.quantile(negative_scores, [0.1, 0.5, 0.9]).tolist()
            if negative_scores
            else None
        ),
        "temporal_split": presence_temporal_split,
        "range_conditioned_blocked_cv": presence_blocked_cv,
    }
    motion_residual = motion_fit.get(
        "holdout_median_absolute_residual_mps"
    )
    zero_baseline = motion_fit.get(
        "holdout_zero_doppler_baseline_median_absolute_error_mps"
    )
    holdout_false_alarm = presence_temporal_split.get(
        "holdout_negative_false_alarm_fraction"
    )
    gate_findings = [
        "This is a single normal-weather sequence, not independent sequence-level validation."
    ]
    if motion_residual is not None and zero_baseline is not None:
        if motion_residual >= zero_baseline:
            gate_findings.append(
                "The fitted Doppler mapping did not improve held-out median "
                "absolute error over a zero-Doppler baseline."
            )
    if holdout_false_alarm is not None and holdout_false_alarm > 0.05:
        gate_findings.append(
            "The exploratory presence threshold exceeded 5% false alarms on "
            "the temporal holdout."
        )
    gate_findings.append(
        "No preregistered Gate 1 acceptance thresholds or independent "
        "adverse-weather sequence are available."
    )
    return {
        "status": "diagnostic_only",
        "gate1_assessment": {
            "result": "not_cleared",
            "scope": "K-Radar Sequence 1 physics/readiness sub-gate only",
            "findings": gate_findings,
            "interpretation": (
                "This is not a formal rejection of the research idea: Doppler "
                "units, target visibility, and full sensor extrinsics remain "
                "unverified, and the box-local peak statistic is not a "
                "validated radar detector."
            ),
        },
        "sequence": sequence,
        "description": (
            (sequence_root / "description.txt").read_text(encoding="utf-8").strip()
            if (sequence_root / "description.txt").is_file()
            else None
        ),
        "requested_lidar_index_interval": [first_index, last_index],
        "frames_requested": maximum_frames,
        "frames_processed": len(frame_summaries),
        "missing_radar_tensor_indices": missing_tensors,
        "raw_tensor_bytes_read": processed_tensor_bytes,
        "per_frame_tensor_loading": True,
        "raw_tensors_deleted": False,
        "os2_label_timestamp_check": {
            "timestamps_checked": len(timestamp_differences),
            "timestamps_missing": timestamp_metadata_missing,
            "maximum_absolute_difference_seconds": (
                max(timestamp_differences) if timestamp_differences else None
            ),
            "tolerance_seconds": 1e-6,
        },
        "axis_bins": {
            "doppler": int(doppler_axis.size),
            "range": int(range_axis.size),
            "elevation": int(elevation_axis.size),
            "azimuth": int(azimuth_axis.size),
            "doppler_axis_min": float(doppler_axis.min()),
            "doppler_axis_max": float(doppler_axis.max()),
            "doppler_units": "unverified; values reported in native axis units",
        },
        "calibration": {
            "radar_minus_lidar_frame_index": frame_difference,
            "label_xy_offset_to_radar_m": [offset_x, offset_y],
            "z_offset_applied_m": 0.0,
            "caveat": (
                "Uses the official loader's per-sequence XY label offsets for "
                "ROI matching; this is not a complete sensor extrinsic."
            ),
        },
        "motion_check": {
            "track_range_rate_pairs": len(motion_rows),
            "scale_fit": motion_fit,
            "strongest_cell_scale_fit": strongest_cell_motion_fit,
            "raw_pairs": motion_rows,
        },
        "object_motion_split": {
            "ground_truth_speed_above_1_mps_count": None,
            "status": "unavailable",
            "reason": (
                "The Sequence 1 labels provide object centers but not object "
                "velocity. Center finite differences in sensor coordinates "
                "mix target motion with ego motion, so they cannot define a "
                "ground-truth moving-object split."
            ),
        },
        "presence_check": presence,
        "frame_summaries": frame_summaries,
        "limitations": [
            "Sequence 1 is urban, night, normal weather; this is not a weather evaluation.",
            "Ground-truth LiDAR boxes are used as oracle object candidates, not as detector output.",
            "Label-derived range rates are relative to the moving sensor; temporal split is within one sequence.",
            "Radar-visible labels and calibrated CFAR/visibility are unavailable; presence scores are exploratory.",
            "Doppler scale/sign and ego-motion compensation are not inferred.",
            "Negative ROIs are simple unannotated scene regions, not physical attack replays.",
            "This K-Radar diagnostic does not clear the overall cross-dataset Gate 1 or the weak nuScenes track-source gate.",
        ],
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, help="K-Radar root containing resources and sequence folders")
    parser.add_argument("--sequence", default="1")
    parser.add_argument("--start-lidar-index", type=int, default=1)
    parser.add_argument("--max-frames", type=int, default=40)
    parser.add_argument("--roi-margin-m", type=float, default=0.5)
    parser.add_argument("--output", help="Optional JSON report path")
    arguments = parser.parse_args(argv)
    report = run_kradar_gate1(
        arguments.root,
        sequence=arguments.sequence,
        start_lidar_index=arguments.start_lidar_index,
        maximum_frames=arguments.max_frames,
        roi_margin_m=arguments.roi_margin_m,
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
