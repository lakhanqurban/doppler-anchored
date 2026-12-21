"""Exploratory radar-association audit for the nuScenes mini split."""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
from bisect import bisect_right
from collections import defaultdict
from pathlib import Path
from typing import List, Mapping, Optional, Sequence, Tuple

from .association import RadarReturn, Track, associate_radar_returns
from .geometry import RigidTransform
from .monitor import AlwaysMonitor, NofMMonitor
from .nuscenes import read_nuscenes_radar_pcd_with_diagnostics
from .presence import PresenceObservation, RangeBinnedPresenceModel
from .radial_velocity import Vector3, predict_radial_velocity

QuaternionWXYZ = Tuple[float, float, float, float]

_RADAR_CHANNELS = (
    "RADAR_FRONT",
    "RADAR_FRONT_LEFT",
    "RADAR_FRONT_RIGHT",
    "RADAR_BACK_LEFT",
    "RADAR_BACK_RIGHT",
)
_ZERO_VECTOR: Vector3 = (0.0, 0.0, 0.0)
_MAX_ANNOTATION_AGE_SECONDS = 0.75
_DEFAULT_RADAR_STATES = {
    "invalid_state": (0,),
    "dyn_prop": tuple(range(7)),
    "ambig_state": (3,),
}


def _presence_number(value: object, field: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError("{} must be numeric".format(field))
    return float(value)


def _presence_vehicle_class(category: str) -> str:
    if category == "vehicle.car":
        return "car"
    if category in {
        "vehicle.truck",
        "vehicle.bus",
        "vehicle.trailer",
        "vehicle.construction",
    }:
        return "large_vehicle"
    if category in {"vehicle.bicycle", "vehicle.motorcycle"}:
        return "two_wheeler"
    return "other_vehicle"


def _record_vector3(record: Mapping[str, object], field: str) -> Vector3:
    value = record.get(field)
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError("annotation field {!r} must contain three values".format(field))
    converted = tuple(float(component) for component in value)
    if not all(math.isfinite(component) for component in converted):
        raise ValueError("annotation field {!r} must contain finite values".format(field))
    return converted[0], converted[1], converted[2]


def _record_quaternion(record: Mapping[str, object]) -> QuaternionWXYZ:
    value = record.get("rotation")
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise ValueError("annotation rotation must contain four values")
    converted = tuple(float(component) for component in value)
    if not all(math.isfinite(component) for component in converted):
        raise ValueError("annotation rotation must contain finite values")
    return converted[0], converted[1], converted[2], converted[3]


def _read_records(metadata_root: Path, name: str) -> List[dict]:
    path = metadata_root / "{}.json".format(name)
    with path.open(encoding="utf-8") as stream:
        records = json.load(stream)
    if not isinstance(records, list):
        raise ValueError("{} must contain a JSON array".format(path))
    return records


def _estimate_annotation_velocity(
    annotation: Mapping[str, object],
    annotations_by_token: Mapping[str, Mapping[str, object]],
    sample_times: Mapping[str, float],
) -> Optional[Vector3]:
    """Estimate causal global velocity from the current and previous boxes."""
    current_time = sample_times[str(annotation["sample_token"])]
    previous = annotations_by_token.get(str(annotation.get("prev", "")))
    if previous is None:
        return None

    previous_time = sample_times[str(previous["sample_token"])]
    if previous_time >= current_time:
        return None
    start_time, start_position = previous_time, previous["translation"]
    end_time, end_position = current_time, annotation["translation"]
    elapsed = end_time - start_time
    if elapsed <= 0:
        return None
    start = _record_vector3({"translation": start_position}, "translation")
    end = _record_vector3({"translation": end_position}, "translation")
    velocity = tuple((end[axis] - start[axis]) / elapsed for axis in range(3))
    if not all(math.isfinite(value) for value in velocity):
        return None
    return velocity[0], velocity[1], velocity[2]


def _causal_annotations_at_time(
    histories: Mapping[
        str, Sequence[Tuple[float, Mapping[str, object], str]]
    ],
    timestamp_seconds: float,
    *,
    max_age_seconds: float,
) -> List[Tuple[Mapping[str, object], str, float]]:
    """Return each track's latest annotation available at the radar timestamp."""
    active = []
    for history in histories.values():
        timestamps = [entry[0] for entry in history]
        index = bisect_right(timestamps, timestamp_seconds) - 1
        if index < 0:
            continue
        annotation_time, annotation, category = history[index]
        if timestamp_seconds - annotation_time > max_age_seconds:
            continue
        active.append((annotation, category, annotation_time))
    return active


def _percentile(values: Sequence[float], percentile: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def _cadence_summary(timestamps_by_group: Mapping[str, Sequence[float]]) -> dict:
    intervals = sorted(
        later - earlier
        for timestamps in timestamps_by_group.values()
        for earlier, later in zip(sorted(timestamps), sorted(timestamps)[1:])
    )
    return {
        "interval_count": len(intervals),
        "median_seconds": statistics.median(intervals) if intervals else None,
        "p95_seconds": _percentile(intervals, 0.95),
        "maximum_seconds": max(intervals) if intervals else None,
    }


def _pearson_correlation(left: Sequence[float], right: Sequence[float]) -> Optional[float]:
    if len(left) != len(right) or len(left) < 2:
        return None
    mean_left = statistics.mean(left)
    mean_right = statistics.mean(right)
    centered_left = [value - mean_left for value in left]
    centered_right = [value - mean_right for value in right]
    left_sum_squares = sum(value * value for value in centered_left)
    right_sum_squares = sum(value * value for value in centered_right)
    if left_sum_squares <= 0 or right_sum_squares <= 0:
        return None
    covariance = sum(
        first * second for first, second in zip(centered_left, centered_right)
    )
    return covariance / math.sqrt(left_sum_squares * right_sum_squares)


def _motion_stratum(speed_mps: float, radial_speed_mps: float) -> str:
    if speed_mps <= 0.5:
        return "stationary_le_0_5mps"
    if speed_mps <= 2.0:
        return "intermediate_0_5_to_2mps"
    if abs(radial_speed_mps) < 1.0:
        return "moving_gt_2_low_radial_lt_1mps"
    return "moving_gt_2_radial_ge_1mps"


def _motion_stratified_metrics(observations: Sequence[dict]) -> dict:
    in_scope = [
        item
        for item in observations
        if item.get("forward_hemisphere") and item.get("range_m", math.inf) <= 50.0
    ]
    strata = defaultdict(list)
    for item in in_scope:
        if not item.get("has_velocity") or "gt_speed_mps" not in item:
            continue
        radial_speed = item.get("gt_radial_velocity_mps")
        if radial_speed is None:
            radial_values = item.get("predicted_radial_velocity_mps", [])
            radial_speed = (
                statistics.median(radial_values) if radial_values else 0.0
            )
        strata[_motion_stratum(float(item["gt_speed_mps"]), radial_speed)].append(item)

    metrics = {}
    for name in (
        "stationary_le_0_5mps",
        "intermediate_0_5_to_2mps",
        "moving_gt_2_low_radial_lt_1mps",
        "moving_gt_2_radial_ge_1mps",
    ):
        candidates = strata[name]
        checkable = [item for item in candidates if item["associated_returns"] > 0]
        scored = [
            item
            for item in checkable
            if item.get("measured_radial_velocity_mps")
            and item.get("predicted_radial_velocity_mps")
        ]
        zero_object_errors = []
        model_object_errors = []
        measured = []
        predicted = []
        scenes = set()
        for item in scored:
            measured_values = item["measured_radial_velocity_mps"]
            predicted_values = item["predicted_radial_velocity_mps"]
            pair_count = min(len(measured_values), len(predicted_values))
            if not pair_count:
                continue
            measured_values = measured_values[:pair_count]
            predicted_values = predicted_values[:pair_count]
            zero_object_errors.append(
                statistics.median(abs(value) for value in measured_values)
            )
            model_object_errors.append(
                statistics.median(
                    abs(value - prediction)
                    for value, prediction in zip(measured_values, predicted_values)
                )
            )
            measured.extend(measured_values)
            predicted.extend(predicted_values)
            scenes.add(item["scene_name"])
        zero_error = (
            statistics.median(zero_object_errors) if zero_object_errors else None
        )
        model_error = (
            statistics.median(model_object_errors) if model_object_errors else None
        )
        metrics[name] = {
            "annotated_object_scans_in_scope": len(candidates),
            "raw_return_checkable_object_scans": len(checkable),
            "raw_return_checkability_rate": (
                len(checkable) / len(candidates) if candidates else None
            ),
            "scored_object_scans_with_gt_velocity": len(scored),
            "unique_scenes_scored": len(scenes),
            "associated_radar_returns": len(measured),
            "zero_velocity_baseline_median_per_object_abs_residual_mps": zero_error,
            "gt_radial_model_median_per_object_abs_residual_mps": model_error,
            "relative_median_abs_residual_reduction_vs_zero": (
                1.0 - model_error / zero_error
                if model_error is not None and zero_error is not None and zero_error > 0
                else None
            ),
            "pearson_measured_vs_gt_radial_velocity": _pearson_correlation(
                measured, predicted
            ),
        }
    return metrics


def _apply_default_state_filters(
    radar_returns: Sequence[RadarReturn],
) -> Tuple[Tuple[RadarReturn, ...], dict]:
    state_counts = {
        "raw_return_count": len(radar_returns),
        "invalid_state_counts": {},
        "dyn_prop_counts": {},
        "ambig_state_counts": {},
    }
    valid_invalid: List[RadarReturn] = []
    for radar_return in radar_returns:
        invalid_state = radar_return.invalid_state
        dyn_prop = radar_return.dyn_prop
        ambig_state = radar_return.ambig_state
        if invalid_state is None or dyn_prop is None or ambig_state is None:
            raise ValueError(
                "nuScenes radar PCD must contain invalid_state, dyn_prop, and ambig_state"
            )
        for field, value in (
            ("invalid_state_counts", invalid_state),
            ("dyn_prop_counts", dyn_prop),
            ("ambig_state_counts", ambig_state),
        ):
            counts = state_counts[field]
            counts[str(value)] = counts.get(str(value), 0) + 1
        if invalid_state in _DEFAULT_RADAR_STATES["invalid_state"]:
            valid_invalid.append(radar_return)

    valid_dynamic = [
        radar_return
        for radar_return in valid_invalid
        if radar_return.dyn_prop in _DEFAULT_RADAR_STATES["dyn_prop"]
    ]
    filtered = tuple(
        radar_return
        for radar_return in valid_dynamic
        if radar_return.ambig_state in _DEFAULT_RADAR_STATES["ambig_state"]
    )
    state_counts.update(
        {
            "after_invalid_state_filter": len(valid_invalid),
            "after_dyn_prop_filter": len(valid_dynamic),
            "after_ambiguity_filter": len(filtered),
            "removed_by_invalid_state": len(radar_returns) - len(valid_invalid),
            "removed_by_dyn_prop": len(valid_invalid) - len(valid_dynamic),
            "removed_by_ambiguity": len(valid_dynamic) - len(filtered),
            "default_filter_retained_fraction": (
                len(filtered) / len(radar_returns) if radar_returns else None
            ),
            "default_state_policy": _DEFAULT_RADAR_STATES,
        }
    )
    return filtered, state_counts


def _new_coverage_bucket() -> dict:
    return {"object_scans": 0, "checkable_object_scans": 0}


def _finalize_coverage_bucket(bucket: Mapping[str, int]) -> dict:
    total = bucket["object_scans"]
    checkable = bucket["checkable_object_scans"]
    return {
        "object_scans": total,
        "checkable_object_scans": checkable,
        "uncheckable_object_scans": total - checkable,
        "checkable_fraction": checkable / total if total else None,
        "uncheckable_fraction": 1.0 - checkable / total if total else None,
    }


def _bootstrap_scene_intervals(
    observations: Sequence[dict],
    *,
    iterations: int = 2000,
    seed: int = 20261216,
) -> dict:
    grouped = defaultdict(list)
    for item in observations:
        if item.get("forward_hemisphere") and item.get("range_m", math.inf) <= 50.0:
            grouped[item["scene_name"]].append(item)
    scenes = sorted(grouped)
    if len(scenes) < 2:
        return {"status": "insufficient_scenes", "scene_count": len(scenes)}

    scene_values = {}
    for scene in scenes:
        scene_observations = grouped[scene]
        in_scope_count = len(scene_observations)
        checkable_count = sum(
            item["associated_returns"] > 0 for item in scene_observations
        )
        baseline_errors = []
        model_errors = []
        correlation_summaries = []
        radial_bin_values = {
            "0-2mps": ([], [], []),
            "2-5mps": ([], [], []),
            "5-10mps": ([], [], []),
            "10mps_and_above": ([], [], []),
        }
        for item in scene_observations:
            if (
                item.get("has_velocity")
                and item.get("gt_speed_mps", 0.0) > 2.0
                and item.get("gt_radial_velocity_mps") is not None
                and item.get("associated_returns", 0) > 0
            ):
                radial_speed = abs(float(item["gt_radial_velocity_mps"]))
                bin_name = (
                    "0-2mps"
                    if radial_speed < 2.0
                    else "2-5mps"
                    if radial_speed < 5.0
                    else "5-10mps"
                    if radial_speed < 10.0
                    else "10mps_and_above"
                )
                measured_values = item.get("measured_radial_velocity_mps", [])
                predicted_values = item.get("predicted_radial_velocity_mps", [])
                pair_count = min(len(measured_values), len(predicted_values))
                if pair_count:
                    measured_values = measured_values[:pair_count]
                    predicted_values = predicted_values[:pair_count]
                    bin_baselines, bin_models, bin_pairs = radial_bin_values[bin_name]
                    bin_baselines.append(
                        statistics.median(abs(value) for value in measured_values)
                    )
                    bin_models.append(
                        statistics.median(
                            abs(value - prediction)
                            for value, prediction in zip(
                                measured_values, predicted_values
                            )
                        )
                    )
                    bin_pairs.append((measured_values, predicted_values))
            if (
                not item.get("has_velocity")
                or "gt_speed_mps" not in item
                or item["associated_returns"] <= 0
                or _motion_stratum(
                    float(item["gt_speed_mps"]),
                    item.get("gt_radial_velocity_mps")
                    if item.get("gt_radial_velocity_mps") is not None
                    else statistics.median(
                        item.get("predicted_radial_velocity_mps") or [0.0]
                    ),
                )
                != "moving_gt_2_radial_ge_1mps"
            ):
                continue
            measured_values = item.get("measured_radial_velocity_mps", [])
            predicted_values = item.get("predicted_radial_velocity_mps", [])
            pair_count = min(len(measured_values), len(predicted_values))
            if not pair_count:
                continue
            measured_values = measured_values[:pair_count]
            predicted_values = predicted_values[:pair_count]
            baseline_errors.append(
                statistics.median(abs(value) for value in measured_values)
            )
            model_errors.append(
                statistics.median(
                    abs(value - prediction)
                    for value, prediction in zip(measured_values, predicted_values)
                )
            )
            correlation_summaries.append((measured_values, predicted_values))
        scene_values[scene] = (
            in_scope_count,
            checkable_count,
            baseline_errors,
            model_errors,
            correlation_summaries,
            radial_bin_values,
        )

    rng = random.Random(seed)
    samples = {
        "checkability_rate": [],
        "moving_zero_baseline_median_abs_residual_mps": [],
        "moving_model_median_abs_residual_mps": [],
        "moving_relative_residual_reduction_vs_zero": [],
        "moving_pearson_correlation": [],
    }
    radial_bin_samples = {
        name: {
            "zero_baseline_median_abs_residual_mps": [],
            "model_median_abs_residual_mps": [],
            "relative_residual_reduction_vs_zero": [],
            "pearson_correlation": [],
        }
        for name in (
            "0-2mps",
            "2-5mps",
            "5-10mps",
            "10mps_and_above",
        )
    }
    for _ in range(iterations):
        chosen = [rng.choice(scenes) for _ in scenes]
        denominator = sum(scene_values[scene][0] for scene in chosen)
        numerator = sum(scene_values[scene][1] for scene in chosen)
        if denominator:
            samples["checkability_rate"].append(numerator / denominator)
        baseline_errors = [
            value
            for scene in chosen
            for value in scene_values[scene][2]
        ]
        model_errors = [
            value
            for scene in chosen
            for value in scene_values[scene][3]
        ]
        measured = [
            value
            for scene in chosen
            for pairs in scene_values[scene][4]
            for value in pairs[0]
        ]
        predicted = [
            value
            for scene in chosen
            for pairs in scene_values[scene][4]
            for value in pairs[1]
        ]
        baseline = (
            statistics.median(baseline_errors) if baseline_errors else None
        )
        modeled = statistics.median(model_errors) if model_errors else None
        correlation = _pearson_correlation(measured, predicted)
        for key, value in (
            ("moving_zero_baseline_median_abs_residual_mps", baseline),
            ("moving_model_median_abs_residual_mps", modeled),
            (
                "moving_relative_residual_reduction_vs_zero",
                1.0 - modeled / baseline
                if modeled is not None and baseline is not None and baseline > 0
                else None,
            ),
            ("moving_pearson_correlation", correlation),
        ):
            if value is not None and math.isfinite(value):
                samples[key].append(value)
        for bin_name, bin_samples in radial_bin_samples.items():
            baseline_values = [
                value
                for scene in chosen
                for value in scene_values[scene][5][bin_name][0]
            ]
            model_values = [
                value
                for scene in chosen
                for value in scene_values[scene][5][bin_name][1]
            ]
            pairs = [
                pair
                for scene in chosen
                for pair in scene_values[scene][5][bin_name][2]
            ]
            baseline = (
                statistics.median(baseline_values) if baseline_values else None
            )
            modeled = statistics.median(model_values) if model_values else None
            if baseline is not None:
                bin_samples["zero_baseline_median_abs_residual_mps"].append(
                    baseline
                )
            if modeled is not None:
                bin_samples["model_median_abs_residual_mps"].append(modeled)
            if baseline is not None and baseline > 0 and modeled is not None:
                bin_samples["relative_residual_reduction_vs_zero"].append(
                    1.0 - modeled / baseline
                )
            bin_correlation = _pearson_correlation(
                [value for pair in pairs for value in pair[0]],
                [value for pair in pairs for value in pair[1]],
            )
            if bin_correlation is not None and math.isfinite(bin_correlation):
                bin_samples["pearson_correlation"].append(bin_correlation)

    def interval(values: Sequence[float]) -> Optional[List[float]]:
        if not values:
            return None
        return [_percentile(values, 0.025), _percentile(values, 0.975)]

    return {
        "status": "ok",
        "method": "scene bootstrap with replacement; percentile 95% interval",
        "iterations": iterations,
        "seed": seed,
        "scene_count": len(scenes),
        "intervals": {
            key: interval(values) for key, values in samples.items()
        },
        "valid_replicates": {key: len(values) for key, values in samples.items()},
        "radial_speed_bin_intervals": {
            name: {
                metric: interval(values)
                for metric, values in bin_samples.items()
            }
            for name, bin_samples in radial_bin_samples.items()
        },
        "radial_speed_bin_valid_replicates": {
            name: {
                metric: len(values) for metric, values in bin_samples.items()
            }
            for name, bin_samples in radial_bin_samples.items()
        },
    }


def _radial_speed_bin_metrics(observations: Sequence[dict]) -> dict:
    bins = {
        "0-2mps": (0.0, 2.0),
        "2-5mps": (2.0, 5.0),
        "5-10mps": (5.0, 10.0),
        "10mps_and_above": (10.0, math.inf),
    }
    grouped = {name: [] for name in bins}
    for item in observations:
        if (
            not item.get("forward_hemisphere")
            or item.get("range_m", math.inf) > 50.0
            or not item.get("has_velocity")
            or item.get("gt_speed_mps", 0.0) <= 2.0
        ):
            continue
        gt_radial = item.get("gt_radial_velocity_mps")
        if gt_radial is None:
            continue
        absolute_radial = abs(float(gt_radial))
        for name, (lower, upper) in bins.items():
            if lower <= absolute_radial < upper:
                grouped[name].append(item)
                break

    metrics = {}
    for name, candidates in grouped.items():
        baseline_errors = []
        model_errors = []
        measured = []
        predicted = []
        scenes = set()
        checkable_count = 0
        for item in candidates:
            measured_values = item.get("measured_radial_velocity_mps", [])
            predicted_values = item.get("predicted_radial_velocity_mps", [])
            pair_count = min(len(measured_values), len(predicted_values))
            if item.get("associated_returns", 0) > 0:
                checkable_count += 1
            if not pair_count:
                continue
            measured_values = measured_values[:pair_count]
            predicted_values = predicted_values[:pair_count]
            baseline_errors.append(
                statistics.median(abs(value) for value in measured_values)
            )
            model_errors.append(
                statistics.median(
                    abs(value - prediction)
                    for value, prediction in zip(measured_values, predicted_values)
                )
            )
            measured.extend(measured_values)
            predicted.extend(predicted_values)
            scenes.add(item["scene_name"])
        baseline = (
            statistics.median(baseline_errors) if baseline_errors else None
        )
        modeled = statistics.median(model_errors) if model_errors else None
        metrics[name] = {
            "absolute_gt_radial_speed_interval_mps": [
                bins[name][0],
                None if math.isinf(bins[name][1]) else bins[name][1],
            ],
            "annotated_object_scans": len(candidates),
            "checkable_object_scans": checkable_count,
            "checkability_rate": (
                checkable_count / len(candidates) if candidates else None
            ),
            "scored_object_scans": len(model_errors),
            "associated_radar_returns": len(measured),
            "unique_scenes_scored": len(scenes),
            "zero_velocity_baseline_median_per_object_abs_residual_mps": baseline,
            "gt_radial_model_median_per_object_abs_residual_mps": modeled,
            "relative_median_abs_residual_reduction_vs_zero": (
                1.0 - modeled / baseline
                if modeled is not None and baseline is not None and baseline > 0
                else None
            ),
            "gt_radial_model_p90_per_object_abs_residual_mps": (
                _percentile(model_errors, 0.90) if model_errors else None
            ),
            "pearson_measured_vs_gt_radial_velocity": _pearson_correlation(
                measured, predicted
            ),
        }
    return metrics


def _summarize_observations(observations: Sequence[dict]) -> dict:
    associated = [item for item in observations if item["associated_returns"] > 0]
    with_velocity = [item for item in associated if item["has_velocity"]]
    forward_hemisphere = [item for item in observations if item["forward_hemisphere"]]
    forward_within_50m = [
        item
        for item in forward_hemisphere
        if item["range_m"] <= 50.0
    ]
    in_scope = forward_within_50m
    checkable_in_scope = [
        item for item in in_scope if item["associated_returns"] > 0
    ]
    result = {
        "vehicle_object_scans": len(observations),
        "associated_object_scans": len(associated),
        "association_coverage": (
            len(associated) / len(observations) if observations else 0.0
        ),
        "forward_hemisphere_object_scans": len(forward_hemisphere),
        "forward_hemisphere_associated_object_scans": sum(
            item["associated_returns"] > 0 for item in forward_hemisphere
        ),
        "forward_hemisphere_association_coverage": (
            sum(item["associated_returns"] > 0 for item in forward_hemisphere)
            / len(forward_hemisphere)
            if forward_hemisphere
            else 0.0
        ),
        "forward_hemisphere_within_50m_object_scans": len(forward_within_50m),
        "forward_hemisphere_within_50m_associated_object_scans": sum(
            item["associated_returns"] > 0 for item in forward_within_50m
        ),
        "forward_hemisphere_within_50m_association_coverage": (
            sum(item["associated_returns"] > 0 for item in forward_within_50m)
            / len(forward_within_50m)
            if forward_within_50m
            else 0.0
        ),
        "associated_with_velocity": len(with_velocity),
        "median_associated_returns": (
            statistics.median(item["associated_returns"] for item in associated)
            if associated
            else None
        ),
        "median_object_range_m": (
            statistics.median(item["range_m"] for item in observations)
            if observations
            else None
        ),
        "within_50m_object_scans": sum(
            item["range_m"] <= 50.0 for item in observations
        ),
        "forward_hemisphere_within_50m_checkability": {
            "object_scans": len(in_scope),
            "checkable_object_scans": len(checkable_in_scope),
            "uncheckable_object_scans": len(in_scope) - len(checkable_in_scope),
            "checkable_fraction": (
                len(checkable_in_scope) / len(in_scope) if in_scope else None
            ),
            "uncheckable_fraction": (
                1.0 - len(checkable_in_scope) / len(in_scope)
                if in_scope
                else None
            ),
        },
        "doppler_signs": {},
    }

    for sign in (-1, 1):
        residuals = [
            residual
            for item in with_velocity
            for residual in item["residuals_mps"][str(sign)]
        ]
        per_object_medians = [
            item["median_signed_residual_mps"][str(sign)]
            for item in with_velocity
            if item["median_signed_residual_mps"][str(sign)] is not None
        ]
        per_object_absolute_medians = [
            statistics.median(abs(value) for value in item["residuals_mps"][str(sign)])
            for item in with_velocity
            if item["residuals_mps"][str(sign)]
        ]
        result["doppler_signs"][str(sign)] = {
            "associated_returns": len(residuals),
            "median_absolute_residual_mps": (
                statistics.median(abs(value) for value in residuals)
                if residuals
                else None
            ),
            "p95_absolute_residual_mps": _percentile(
                [abs(value) for value in residuals], 0.95
            ),
            "median_object_median_absolute_residual_mps": (
                statistics.median(per_object_absolute_medians)
                if per_object_absolute_medians
                else None
            ),
            "p95_object_median_absolute_residual_mps": _percentile(
                per_object_absolute_medians, 0.95
            ),
            "median_object_signed_residual_mps": (
                statistics.median(per_object_medians)
                if per_object_medians
                else None
            ),
        }
    return_zero_baseline = [
        statistics.median(
            abs(value)
            for value in item.get("measured_radial_velocity_mps", [])
        )
        for item in with_velocity
        if item.get("measured_radial_velocity_mps")
    ]
    result["zero_velocity_baseline"] = {
        "associated_object_scans_with_gt_velocity": len(return_zero_baseline),
        "median_per_object_abs_measured_radial_velocity_mps": (
            statistics.median(return_zero_baseline)
            if return_zero_baseline
            else None
        ),
    }
    result["motion_strata"] = _motion_stratified_metrics(observations)
    return result


def _scene_disjoint_residual_calibration(
    observations_by_scene: Mapping[str, Sequence[dict]],
    *,
    sign: int,
    minimum_range_m: float,
    maximum_range_m: float,
) -> dict:
    scene_names = sorted(observations_by_scene)
    if len(scene_names) < 2:
        return {
            "status": "insufficient_scenes",
            "scene_count": len(scene_names),
        }

    calibration_scene_count = max(1, int(len(scene_names) * 0.6))
    calibration_scenes = scene_names[:calibration_scene_count]
    holdout_scenes = scene_names[calibration_scene_count:]

    def residuals_for(scenes: Sequence[str]) -> List[float]:
        residuals = []
        for scene_name in scenes:
            for observation in observations_by_scene[scene_name]:
                if (
                    not observation["forward_hemisphere"]
                    or observation["range_m"] < minimum_range_m
                    or observation["range_m"] > maximum_range_m
                    or not observation["has_velocity"]
                ):
                    continue
                per_return = observation["residuals_mps"][str(sign)]
                if per_return:
                    residuals.append(
                        statistics.median(abs(value) for value in per_return)
                    )
        return residuals

    scene_residuals = {
        scene_name: residuals_for([scene_name]) for scene_name in scene_names
    }
    calibration_residuals = residuals_for(calibration_scenes)
    holdout_residuals = residuals_for(holdout_scenes)
    if not calibration_residuals or not holdout_residuals:
        return {
            "status": "insufficient_observations",
            "calibration_scenes": calibration_scenes,
            "holdout_scenes": holdout_scenes,
            "calibration_object_scans": len(calibration_residuals),
            "holdout_object_scans": len(holdout_residuals),
        }

    thresholds = {}
    for label, percentile in (("p95", 0.95), ("p99", 0.99)):
        threshold = _percentile(calibration_residuals, percentile)
        if threshold is None:
            continue
        bootstrap_seed = 20261216 + int(percentile * 100)
        rng = random.Random(bootstrap_seed)
        bootstrap_rates = {"calibration": [], "holdout": [], "threshold": []}
        for _ in range(2000):
            sampled_calibration = [
                rng.choice(calibration_scenes) for _ in calibration_scenes
            ]
            sampled_holdout = [rng.choice(holdout_scenes) for _ in holdout_scenes]
            calibration_values = [
                value
                for scene_name in sampled_calibration
                for value in scene_residuals[scene_name]
            ]
            holdout_values = [
                value
                for scene_name in sampled_holdout
                for value in scene_residuals[scene_name]
            ]
            bootstrap_threshold = _percentile(
                calibration_values, percentile
            )
            if bootstrap_threshold is None or not calibration_values or not holdout_values:
                continue
            bootstrap_rates["threshold"].append(bootstrap_threshold)
            bootstrap_rates["calibration"].append(
                sum(value > bootstrap_threshold for value in calibration_values)
                / len(calibration_values)
            )
            bootstrap_rates["holdout"].append(
                sum(value > bootstrap_threshold for value in holdout_values)
                / len(holdout_values)
            )

        def confidence_interval(values: Sequence[float]) -> Optional[List[float]]:
            if not values:
                return None
            return [_percentile(values, 0.025), _percentile(values, 0.975)]

        thresholds[label] = {
            "threshold_mps": threshold,
            "calibration_exceedance_rate": sum(
                value > threshold for value in calibration_residuals
            )
            / len(calibration_residuals),
            "holdout_exceedance_rate": sum(
                value > threshold for value in holdout_residuals
            )
            / len(holdout_residuals),
            "scene_bootstrap_95pct_intervals": {
                name + "_exceedance_rate": confidence_interval(
                    bootstrap_rates[name]
                )
                for name in ("calibration", "holdout")
            },
            "scene_bootstrap_threshold_95pct_interval_mps": confidence_interval(
                bootstrap_rates["threshold"]
            ),
            "scene_bootstrap_iterations": 2000,
            "scene_bootstrap_seed": bootstrap_seed,
        }
    return {
        "status": "ok",
        "scope": (
            "Per-associated vehicle scan median absolute Doppler residual, "
            "radar-local forward hemisphere, configured range interval; "
            "not a detector false-positive rate."
        ),
        "doppler_sign": sign,
        "range_interval_m": [minimum_range_m, maximum_range_m],
        "calibration_scenes": calibration_scenes,
        "holdout_scenes": holdout_scenes,
        "calibration_object_scans": len(calibration_residuals),
        "holdout_object_scans": len(holdout_residuals),
        "thresholds": thresholds,
    }


def _replay_clean_temporal_monitors(
    observations_by_scene_channel: Mapping[str, Mapping[str, Sequence[dict]]],
    calibration: Mapping[str, object],
    *,
    duration_seconds: float,
    max_sample_gap_seconds: float,
) -> dict:
    if not math.isfinite(duration_seconds) or duration_seconds <= 0:
        raise ValueError("duration_seconds must be finite and greater than zero")
    if not math.isfinite(max_sample_gap_seconds) or max_sample_gap_seconds <= 0:
        raise ValueError(
            "max_sample_gap_seconds must be finite and greater than zero"
        )
    if calibration.get("status") != "ok":
        return {"status": "calibration_unavailable"}
    holdout_scenes = calibration.get("holdout_scenes")
    thresholds = calibration.get("thresholds")
    if not isinstance(holdout_scenes, list) or not isinstance(thresholds, dict):
        raise ValueError("calibration report is missing holdout scenes or thresholds")

    scene_sequences = []
    for scene_name in holdout_scenes:
        for channel, observations in observations_by_scene_channel.get(
            scene_name, {}
        ).items():
            groups = defaultdict(list)
            for observation in observations:
                groups[observation["instance_token"]].append(observation)
            scene_sequences.extend(
                (scene_name, channel, sequence)
                for sequence in groups.values()
            )

    results = {}
    for threshold_name, threshold_info in thresholds.items():
        if not isinstance(threshold_info, dict):
            raise ValueError("calibration threshold must be a mapping")
        threshold = threshold_info.get("threshold_mps")
        if not isinstance(threshold, (int, float)) or not math.isfinite(threshold):
            raise ValueError("calibration threshold_mps must be finite")
        always_alarm_count = 0
        nofm_alarm_count = 0
        eligible_scans = 0
        exposed_object_channel_seconds = 0.0
        evaluable_sequences = 0

        for _, _, sequence in scene_sequences:
            ordered = sorted(sequence, key=lambda item: item["timestamp_seconds"])
            exposure_times = [
                item["timestamp_seconds"]
                for item in ordered
                if item["forward_hemisphere"] and item["range_m"] <= 50.0
            ]
            if len(exposure_times) > 1:
                exposed_object_channel_seconds += (
                    exposure_times[-1] - exposure_times[0]
                )

            always_monitor = AlwaysMonitor(
                duration_seconds=duration_seconds,
                max_sample_gap_seconds=max_sample_gap_seconds,
            )
            nofm_monitor = NofMMonitor(required_violations=2, window_size=3)
            always_active = False
            nofm_active = False
            sequence_evaluable = False
            last_eligible_timestamp = None
            for observation in ordered:
                eligible = (
                    observation["forward_hemisphere"]
                    and observation["range_m"] <= 50.0
                    and observation["has_velocity"]
                    and observation["associated_returns"] > 0
                    and observation["residuals_mps"]["1"]
                )
                timestamp = observation["timestamp_seconds"]
                if not eligible:
                    always_monitor.reset()
                    nofm_monitor.reset()
                    always_active = False
                    nofm_active = False
                    last_eligible_timestamp = None
                    continue

                if (
                    last_eligible_timestamp is not None
                    and timestamp - last_eligible_timestamp > max_sample_gap_seconds
                ):
                    always_monitor.reset()
                    nofm_monitor.reset()
                    always_active = False
                    nofm_active = False
                residual = statistics.median(
                    abs(value) for value in observation["residuals_mps"]["1"]
                )
                robustness = residual - float(threshold)
                always_alarm, _ = always_monitor.update(timestamp, robustness)
                nofm_alarm = nofm_monitor.update(robustness)
                always_alarm_count += int(always_alarm and not always_active)
                nofm_alarm_count += int(nofm_alarm and not nofm_active)
                always_active = always_alarm
                nofm_active = nofm_alarm
                eligible_scans += 1
                sequence_evaluable = True
                last_eligible_timestamp = timestamp
            evaluable_sequences += int(sequence_evaluable)

        exposure_hours = exposed_object_channel_seconds / 3600.0
        results[threshold_name] = {
            "threshold_mps": float(threshold),
            "eligible_associated_object_scans": eligible_scans,
            "evaluable_track_channel_sequences": evaluable_sequences,
            "track_channel_exposure_hours_forward_hemisphere_50m": exposure_hours,
            "always_duration_seconds": duration_seconds,
            "maximum_sample_gap_seconds": max_sample_gap_seconds,
            "always_alarm_episodes": always_alarm_count,
            "always_episodes_per_track_channel_hour": (
                always_alarm_count / exposure_hours if exposure_hours else None
            ),
            "nofm_required_violations": 2,
            "nofm_window_size": 3,
            "nofm_alarm_episodes": nofm_alarm_count,
            "nofm_episodes_per_track_channel_hour": (
                nofm_alarm_count / exposure_hours if exposure_hours else None
            ),
        }
    return {
        "status": "ok",
        "holdout_scenes": holdout_scenes,
        "scope": (
            "Clean-data motion-residual alarm episode proxy on ground-truth "
            "instance tracks, conditional on radar association and causal "
            "annotation velocity; not detector false-alarm performance."
        ),
        "signal": (
            "median absolute positive-sign Doppler residual per associated "
            "object scan minus calibration-scene threshold"
        ),
        "unobservable_observation_policy": "reset monitor continuity",
        "monitor_results_by_calibration_percentile": results,
    }


def _scene_disjoint_presence_calibration(
    observations_by_scene: Mapping[str, Sequence[dict]],
    *,
    max_false_positive_rate: float,
    max_false_alarm_episodes_per_hour: float,
    max_sample_gap_seconds: float,
) -> Tuple[dict, Optional[RangeBinnedPresenceModel]]:
    if not math.isfinite(max_false_positive_rate) or not 0 <= max_false_positive_rate < 1:
        raise ValueError("max_false_positive_rate must be in [0, 1)")
    if (
        not math.isfinite(max_false_alarm_episodes_per_hour)
        or max_false_alarm_episodes_per_hour < 0
    ):
        raise ValueError("max_false_alarm_episodes_per_hour must be finite and non-negative")
    if not math.isfinite(max_sample_gap_seconds) or max_sample_gap_seconds <= 0:
        raise ValueError("max_sample_gap_seconds must be finite and greater than zero")
    scene_names = sorted(observations_by_scene)
    if len(scene_names) < 2:
        return (
            {"status": "insufficient_scenes", "scene_count": len(scene_names)},
            None,
        )
    split_index = max(1, int(len(scene_names) * 0.6))
    calibration_scenes = scene_names[:split_index]
    holdout_scenes = scene_names[split_index:]
    calibration_observations = [
        observation
        for scene_name in calibration_scenes
        for observation in observations_by_scene[scene_name]
        if observation["forward_hemisphere"] and observation["range_m"] <= 50.0
    ]
    holdout_observations = [
        observation
        for scene_name in holdout_scenes
        for observation in observations_by_scene[scene_name]
        if observation["forward_hemisphere"] and observation["range_m"] <= 50.0
    ]
    if not calibration_observations or not holdout_observations:
        return (
            {
                "status": "insufficient_observations",
                "calibration_scenes": calibration_scenes,
                "holdout_scenes": holdout_scenes,
                "calibration_observations": len(calibration_observations),
                "holdout_observations": len(holdout_observations),
            },
            None,
        )

    def as_presence_observation(
        observation: Mapping[str, object]
    ) -> PresenceObservation:
        associated_returns = _presence_number(
            observation["associated_returns"], "associated_returns"
        )
        return PresenceObservation(
            range_m=_presence_number(observation["range_m"], "range_m"),
            has_return=associated_returns > 0,
            vehicle_class=str(observation.get("presence_class", "unknown")),
            projected_width_m=_presence_number(
                observation.get("projected_width_m", 2.0), "projected_width_m"
            ),
            radar_azimuth_rad=_presence_number(
                observation.get("radar_azimuth_rad", 0.0), "radar_azimuth_rad"
            ),
        )

    def predict(
        model: RangeBinnedPresenceModel, observation: Mapping[str, object]
    ) -> Optional[float]:
        return model.absence_probability(
            _presence_number(observation["range_m"], "range_m"),
            vehicle_class=str(observation.get("presence_class", "unknown")),
            projected_width_m=_presence_number(
                observation.get("projected_width_m", 2.0), "projected_width_m"
            ),
            radar_azimuth_rad=_presence_number(
                observation.get("radar_azimuth_rad", 0.0), "radar_azimuth_rad"
            ),
        )

    def evaluate(
        predictions: Sequence[Tuple[float, bool]], threshold: Optional[float]
    ) -> dict:
        if not predictions:
            return {"observations": 0, "brier_score": None, "log_loss": None}
        brier_sum = 0.0
        log_loss_sum = 0.0
        confusion = {
            "true_positive": 0,
            "false_positive": 0,
            "true_negative": 0,
            "false_negative": 0,
        }
        for probability, actual_absence in predictions:
            brier_sum += (probability - float(actual_absence)) ** 2
            clipped = min(max(probability, 1e-12), 1.0 - 1e-12)
            log_loss_sum -= math.log(
                clipped if actual_absence else 1.0 - clipped
            )
            if threshold is None:
                continue
            predicted_absence = probability >= threshold
            if actual_absence and predicted_absence:
                confusion["true_positive"] += 1
            elif actual_absence:
                confusion["false_negative"] += 1
            elif predicted_absence:
                confusion["false_positive"] += 1
            else:
                confusion["true_negative"] += 1
        result = {
            "observations": len(predictions),
            "brier_score": brier_sum / len(predictions),
            "log_loss": log_loss_sum / len(predictions),
        }
        if threshold is not None:
            result["classifier"] = {
                **confusion,
                "precision": (
                    confusion["true_positive"]
                    / (confusion["true_positive"] + confusion["false_positive"])
                    if confusion["true_positive"] + confusion["false_positive"]
                    else None
                ),
                "recall": (
                    confusion["true_positive"]
                    / (confusion["true_positive"] + confusion["false_negative"])
                    if confusion["true_positive"] + confusion["false_negative"]
                    else None
                ),
                "false_positive_rate": (
                    confusion["false_positive"]
                    / (confusion["false_positive"] + confusion["true_negative"])
                    if confusion["false_positive"] + confusion["true_negative"]
                    else None
                ),
            }
        return result

    def temporal_metrics(
        sequences_by_scene: Mapping[str, Sequence[dict]],
        *,
        threshold: float,
        rule: str,
        duration_seconds: float,
        required_violations: int = 2,
        window_size: int = 3,
    ) -> dict:
        alarm_episodes = 0
        episodes_containing_no_return = 0
        exposure_seconds = 0.0
        evaluated_sequences = 0
        for records in sequences_by_scene.values():
            grouped = defaultdict(list)
            for record in records:
                grouped[
                    (record["channel"], record["instance_token"])
                ].append(record)
            for sequence in grouped.values():
                ordered = sorted(sequence, key=lambda item: item["timestamp_seconds"])
                timestamps = [float(item["timestamp_seconds"]) for item in ordered]
                if len(timestamps) > 1:
                    exposure_seconds += timestamps[-1] - timestamps[0]
                always = AlwaysMonitor(
                    duration_seconds=duration_seconds,
                    max_sample_gap_seconds=max_sample_gap_seconds,
                )
                nofm = NofMMonitor(
                    required_violations=required_violations,
                    window_size=window_size,
                )
                was_alarming = False
                alarm_episode_has_absence = False
                last_timestamp = None
                sequence_evaluable = False

                def close_alarm_episode() -> None:
                    nonlocal episodes_containing_no_return
                    if alarm_episode_has_absence:
                        episodes_containing_no_return += 1

                for record in ordered:
                    timestamp = float(record["timestamp_seconds"])
                    probability = record["probability"]
                    if probability is None:
                        if was_alarming:
                            close_alarm_episode()
                            was_alarming = False
                        always.reset()
                        nofm.reset()
                        alarm_episode_has_absence = False
                        last_timestamp = None
                        continue
                    if (
                        last_timestamp is not None
                        and timestamp - last_timestamp > max_sample_gap_seconds
                    ):
                        if was_alarming:
                            close_alarm_episode()
                        always.reset()
                        nofm.reset()
                        was_alarming = False
                        alarm_episode_has_absence = False
                    robustness = float(probability) - threshold
                    if rule == "always":
                        is_alarming, _ = always.update(timestamp, robustness)
                    else:
                        is_alarming = nofm.update(robustness)
                    if is_alarming and not was_alarming:
                        alarm_episodes += 1
                        alarm_episode_has_absence = False
                    if is_alarming:
                        alarm_episode_has_absence = (
                            alarm_episode_has_absence or record["actual_absence"]
                        )
                    elif was_alarming:
                        close_alarm_episode()
                        alarm_episode_has_absence = False
                    was_alarming = is_alarming
                    last_timestamp = timestamp
                    sequence_evaluable = True
                if was_alarming:
                    close_alarm_episode()
                evaluated_sequences += int(sequence_evaluable)
        exposure_hours = exposure_seconds / 3600.0
        return {
            "rule": rule,
            "threshold": threshold,
            "duration_seconds": duration_seconds,
            "required_violations": required_violations if rule == "nofm" else None,
            "window_size": window_size if rule == "nofm" else None,
            "alarm_episodes": alarm_episodes,
            "episodes_containing_no_return": episodes_containing_no_return,
            "false_alarm_episodes": alarm_episodes,
            "false_alarm_episodes_per_hour": (
                alarm_episodes / exposure_hours if exposure_hours else None
            ),
            "attack_detection_claim": False,
            "exposure_hours": exposure_hours,
            "evaluated_sequences": evaluated_sequences,
        }

    cross_validated_predictions = []
    cross_validated_sequences = defaultdict(list)
    for validation_scene in calibration_scenes:
        training_observations = [
            observation
            for scene_name in calibration_scenes
            if scene_name != validation_scene
            for observation in observations_by_scene[scene_name]
            if observation["forward_hemisphere"] and observation["range_m"] <= 50.0
        ]
        validation_observations = [
            observation
            for observation in observations_by_scene[validation_scene]
            if observation["forward_hemisphere"] and observation["range_m"] <= 50.0
        ]
        cross_validation_model = RangeBinnedPresenceModel(
            minimum_cell_observations=50
        )
        cross_validation_model.fit(
            as_presence_observation(observation)
            for observation in training_observations
        )
        for observation in validation_observations:
            probability = predict(cross_validation_model, observation)
            cross_validated_sequences[validation_scene].append(
                {
                    "channel": observation.get("channel", "unknown"),
                    "instance_token": observation.get("instance_token", "unknown"),
                    "timestamp_seconds": observation.get("timestamp_seconds", 0.0),
                    "probability": probability,
                    "actual_absence": observation["associated_returns"] == 0,
                }
            )
            if probability is not None:
                cross_validated_predictions.append(
                    (probability, observation["associated_returns"] == 0)
                )

    present_scores = [
        probability
        for probability, actual_absence in cross_validated_predictions
        if not actual_absence
    ]
    if not present_scores:
        return (
            {
                "status": "no_cross_validated_present_observations",
                "calibration_scenes": calibration_scenes,
                "holdout_scenes": holdout_scenes,
                "cross_validated_observations": len(cross_validated_predictions),
            },
            None,
        )
    threshold_candidates = sorted(set(present_scores) | {1.0})
    policy_candidates = []
    temporal_rules = (
        ("always", 0.3, 2, 3),
        ("always", 0.5, 2, 3),
        ("always", 0.75, 2, 3),
        ("always", 1.0, 2, 3),
        ("always", 1.5, 2, 3),
        ("always", 2.0, 2, 3),
        ("nofm", 0.3, 2, 3),
        ("nofm", 0.3, 3, 5),
        ("nofm", 0.3, 4, 5),
    )
    for candidate_threshold in threshold_candidates:
        observation_metrics = evaluate(
            cross_validated_predictions, candidate_threshold
        )
        false_positive_rate = observation_metrics["classifier"][
            "false_positive_rate"
        ]
        if (
            false_positive_rate is None
            or false_positive_rate > max_false_positive_rate
        ):
            continue
        for rule, duration, required, window in temporal_rules:
            metrics = temporal_metrics(
                cross_validated_sequences,
                threshold=candidate_threshold,
                rule=rule,
                duration_seconds=duration,
                required_violations=required,
                window_size=window,
            )
            policy_candidates.append(
                {
                    "metrics": metrics,
                    "observation_metrics": observation_metrics,
                }
            )

    def select_temporal_candidate(
        false_alarm_budget: float,
    ) -> Optional[dict]:
        eligible_candidates = [
            candidate
            for candidate in policy_candidates
            if candidate["metrics"]["false_alarm_episodes_per_hour"]
            is not None
            and candidate["metrics"]["false_alarm_episodes_per_hour"]
            <= false_alarm_budget
        ]
        if not eligible_candidates:
            return None
        return max(
            eligible_candidates,
            key=lambda candidate: (
                candidate["metrics"]["alarm_episodes"],
                -candidate["observation_metrics"]["classifier"][
                    "false_positive"
                ],
                candidate["metrics"]["duration_seconds"]
                if candidate["metrics"]["rule"] == "always"
                else 0.0,
                -candidate["metrics"]["threshold"],
            ),
        )

    selected_candidate = select_temporal_candidate(
        max_false_alarm_episodes_per_hour
    )
    if selected_candidate is not None:
        selected_metrics = selected_candidate["metrics"]
        selected_observation_metrics = selected_candidate["observation_metrics"]
        selected_temporal_policy = {
            key: selected_metrics[key]
            for key in (
                "rule",
                "threshold",
                "duration_seconds",
                "required_violations",
                "window_size",
            )
        }
        selected_temporal_policy["calibration_metrics"] = selected_metrics
        selected_temporal_policy[
            "calibration_observation_metrics"
        ] = selected_observation_metrics
        temporal_calibration_status = (
            "target_met"
            if selected_metrics["alarm_episodes"] > 0
            else "no_nonzero_alarm_policy_meets_target"
        )
    else:
        fallback_threshold = 1.0
        fallback_metrics = temporal_metrics(
            cross_validated_sequences,
            threshold=fallback_threshold,
            rule="always",
            duration_seconds=2.0,
        )
        selected_observation_metrics = evaluate(
            cross_validated_predictions, fallback_threshold
        )
        selected_temporal_policy = {
            "rule": "always",
            "threshold": fallback_threshold,
            "duration_seconds": 2.0,
            "required_violations": None,
            "window_size": None,
            "calibration_metrics": fallback_metrics,
            "calibration_observation_metrics": selected_observation_metrics,
        }
        temporal_calibration_status = "target_not_met"
    absence_threshold = selected_temporal_policy["threshold"]

    model = RangeBinnedPresenceModel(minimum_cell_observations=50)
    model.fit(as_presence_observation(item) for item in calibration_observations)
    holdout_predictions = [
        (probability, item["associated_returns"] == 0)
        for item in holdout_observations
        if (probability := predict(model, item)) is not None
    ]
    holdout_sequences = defaultdict(list)
    for item in holdout_observations:
        holdout_sequences[item["scene_name"]].append(
            {
                "channel": item.get("channel", "unknown"),
                "instance_token": item.get("instance_token", "unknown"),
                "timestamp_seconds": item.get("timestamp_seconds", 0.0),
                "probability": predict(model, item),
                "actual_absence": item["associated_returns"] == 0,
            }
        )
    selected_policy_metrics = selected_temporal_policy
    holdout_temporal_metrics = temporal_metrics(
        holdout_sequences,
        threshold=float(selected_policy_metrics["threshold"]),
        rule=str(selected_policy_metrics["rule"]),
        duration_seconds=float(selected_policy_metrics["duration_seconds"]),
        required_violations=int(
            selected_policy_metrics["required_violations"] or 2
        ),
        window_size=int(selected_policy_metrics["window_size"] or 3),
    )
    temporal_operating_budgets = sorted(
        {
            0.0,
            0.1,
            0.5,
            1.0,
            2.0,
            5.0,
            10.0,
            25.0,
            50.0,
            max_false_alarm_episodes_per_hour,
        }
    )
    temporal_operating_curve = []
    for budget in temporal_operating_budgets:
        candidate = select_temporal_candidate(budget)
        if candidate is None:
            temporal_operating_curve.append(
                {
                    "calibration_false_alarm_budget_per_hour": budget,
                    "status": "no_feasible_policy",
                    "selected_policy": None,
                    "calibration_metrics": None,
                    "holdout_metrics": None,
                }
            )
            continue
        metrics = candidate["metrics"]
        temporal_operating_curve.append(
            {
                "calibration_false_alarm_budget_per_hour": budget,
                "status": "ok",
                "selection_objective": (
                    "maximize clean calibration alarm episodes under the "
                    "per-observation false-positive and temporal false-alarm "
                    "budgets for operating-envelope exploration; clean data has "
                    "no attack labels, so this is not attack-recall optimization "
                    "or a deployable policy"
                ),
                "selected_policy": {
                    key: metrics[key]
                    for key in (
                        "rule",
                        "threshold",
                        "duration_seconds",
                        "required_violations",
                        "window_size",
                    )
                },
                "calibration_metrics": metrics,
                "holdout_metrics": temporal_metrics(
                    holdout_sequences,
                    threshold=float(metrics["threshold"]),
                    rule=str(metrics["rule"]),
                    duration_seconds=float(metrics["duration_seconds"]),
                    required_violations=int(metrics["required_violations"] or 2),
                    window_size=int(metrics["window_size"] or 3),
                ),
            }
        )
    range_only_model = RangeBinnedPresenceModel(
        minimum_cell_observations=1,
        use_geometry=False,
    )
    range_only_model.fit(
        PresenceObservation(
            range_m=float(item["range_m"]),
            has_return=item["associated_returns"] > 0,
        )
        for item in calibration_observations
    )
    range_only_predictions = [
        (probability, item["associated_returns"] == 0)
        for item in holdout_observations
        if (
            probability := range_only_model.absence_probability(
                float(item["range_m"])
            )
        )
        is not None
    ]
    holdout_metrics = evaluate(holdout_predictions, absence_threshold)
    range_only_metrics = evaluate(range_only_predictions, None)

    result = {
        "status": "ok" if holdout_predictions else "unseen_holdout_cells",
        "method": (
            "hierarchical Beta(1,1)-smoothed absence estimates over range, "
            "vehicle class, projected object width, and radar-relative azimuth"
        ),
        "scope": "vehicle annotation tracks, radar-local forward hemisphere, <=50 m",
        "calibration_scenes": calibration_scenes,
        "holdout_scenes": holdout_scenes,
        "maximum_calibration_false_positive_rate": max_false_positive_rate,
        "maximum_calibration_false_alarm_episodes_per_hour": (
            max_false_alarm_episodes_per_hour
        ),
        "absence_alarm_threshold": absence_threshold,
        "selected_temporal_policy": selected_temporal_policy,
        "temporal_operating_curve": temporal_operating_curve,
        "temporal_calibration_status": temporal_calibration_status,
        "minimum_cell_observations": 50,
        "cross_validation": {
            "method": "leave-one-calibration-scene-out",
            "metrics": selected_observation_metrics,
            "scenes": calibration_scenes,
        },
        "calibration_range_summary": model.bin_summary(),
        "calibration_conditioning_summary": model.conditioning_summary(),
        "holdout_metrics": holdout_metrics,
        "holdout_temporal_metrics": holdout_temporal_metrics,
        "range_only_holdout_baseline": range_only_metrics,
        "limitations": [
            "Projected width and radar-local azimuth are coarse geometric proxies, not measured radar cross-section, visibility, or calibrated sensor field of view.",
            "The calibration uses oracle annotation boxes and is not detector false-alarm performance.",
            "A mini-split calibration is exploratory and requires independent trainval/K-Radar validation.",
        ],
    }
    return result, model


def _replay_presence_temporal_monitors(
    observations_by_scene_channel: Mapping[str, Mapping[str, Sequence[dict]]],
    calibration: Mapping[str, object],
    model: Optional[RangeBinnedPresenceModel],
    *,
    duration_seconds: float,
    max_sample_gap_seconds: float,
) -> dict:
    if model is None or calibration.get("status") != "ok":
        return {"status": "calibration_unavailable"}
    holdout_scenes = calibration.get("holdout_scenes")
    absence_threshold = calibration.get("absence_alarm_threshold")
    selected_policy = calibration.get("selected_temporal_policy")
    if not isinstance(holdout_scenes, list):
        raise ValueError("presence calibration is missing holdout scenes")
    if not isinstance(absence_threshold, (int, float)):
        raise ValueError("presence calibration is missing its alarm threshold")
    if not isinstance(selected_policy, dict):
        selected_policy = {
            "rule": "always",
            "threshold": absence_threshold,
            "duration_seconds": duration_seconds,
            "required_violations": 2,
            "window_size": 3,
        }

    results = {}
    for monitor_name in ("always", "nofm", "calibrated_policy"):
        alarm_episodes = 0
        eligible_observations = 0
        exposure_seconds = 0.0
        sequences_evaluated = 0
        for scene_name in holdout_scenes:
            for observations in observations_by_scene_channel.get(
                scene_name, {}
            ).values():
                grouped = defaultdict(list)
                for observation in observations:
                    grouped[observation["instance_token"]].append(observation)
                for sequence in grouped.values():
                    ordered = sorted(sequence, key=lambda item: item["timestamp_seconds"])
                    in_scope_times = [
                        float(item["timestamp_seconds"])
                        for item in ordered
                        if item["forward_hemisphere"] and item["range_m"] <= 50.0
                    ]
                    if len(in_scope_times) > 1:
                        exposure_seconds += in_scope_times[-1] - in_scope_times[0]
                    policy_rule = (
                        str(selected_policy["rule"])
                        if monitor_name == "calibrated_policy"
                        else monitor_name
                    )
                    policy_duration = (
                        float(selected_policy["duration_seconds"])
                        if monitor_name == "calibrated_policy"
                        else duration_seconds
                    )
                    policy_required = (
                        int(selected_policy["required_violations"] or 2)
                        if monitor_name == "calibrated_policy"
                        else 2
                    )
                    policy_window = (
                        int(selected_policy["window_size"] or 3)
                        if monitor_name == "calibrated_policy"
                        else 3
                    )
                    always = AlwaysMonitor(
                        duration_seconds=policy_duration,
                        max_sample_gap_seconds=max_sample_gap_seconds,
                    )
                    nofm = NofMMonitor(
                        required_violations=policy_required,
                        window_size=policy_window,
                    )
                    was_alarming = False
                    sequence_had_eligible = False
                    last_timestamp = None
                    for observation in ordered:
                        timestamp = float(observation["timestamp_seconds"])
                        eligible = (
                            observation["forward_hemisphere"]
                            and observation["range_m"] <= 50.0
                        )
                        probability = (
                            model.absence_probability(
                                float(observation["range_m"]),
                                vehicle_class=str(
                                    observation.get("presence_class", "unknown")
                                ),
                                projected_width_m=float(
                                    observation.get("projected_width_m", 2.0)
                                ),
                                radar_azimuth_rad=float(
                                    observation.get("radar_azimuth_rad", 0.0)
                                ),
                            )
                            if eligible
                            else None
                        )
                        if probability is None:
                            always.reset()
                            nofm.reset()
                            was_alarming = False
                            last_timestamp = None
                            continue
                        if (
                            last_timestamp is not None
                            and timestamp - last_timestamp > max_sample_gap_seconds
                        ):
                            always.reset()
                            nofm.reset()
                            was_alarming = False
                        active_threshold = (
                            float(selected_policy["threshold"])
                            if monitor_name == "calibrated_policy"
                            else float(absence_threshold)
                        )
                        robustness = probability - active_threshold
                        if policy_rule == "always":
                            is_alarming, _ = always.update(timestamp, robustness)
                        else:
                            is_alarming = nofm.update(robustness)
                        alarm_episodes += int(is_alarming and not was_alarming)
                        was_alarming = is_alarming
                        eligible_observations += 1
                        sequence_had_eligible = True
                        last_timestamp = timestamp
                    sequences_evaluated += int(sequence_had_eligible)
        exposure_hours = exposure_seconds / 3600.0
        results[monitor_name] = {
            "eligible_object_channel_observations": eligible_observations,
            "evaluated_object_channel_sequences": sequences_evaluated,
            "forward_hemisphere_50m_exposure_hours": exposure_hours,
            "alarm_episodes": alarm_episodes,
            "alarm_episodes_per_exposure_hour": (
                alarm_episodes / exposure_hours if exposure_hours else None
            ),
            "rule": (
                selected_policy["rule"]
                if monitor_name == "calibrated_policy"
                else monitor_name
            ),
            "threshold": (
                selected_policy["threshold"]
                if monitor_name == "calibrated_policy"
                else absence_threshold
            ),
            "duration_seconds": (
                selected_policy["duration_seconds"]
                if monitor_name == "calibrated_policy"
                else duration_seconds
            ),
        }
    return {
        "status": "ok",
        "holdout_scenes": holdout_scenes,
        "signal": "calibration-scene predicted radar-return absence probability minus alarm threshold",
        "duration_seconds": duration_seconds,
        "maximum_sample_gap_seconds": max_sample_gap_seconds,
        "selected_temporal_policy": selected_policy,
        "unobservable_policy": "reset monitor continuity",
        "scope": "clean-data oracle annotation tracks; not detector false-alarm rates",
        "results": results,
    }


def _margin_sensitivity_summary(report: Mapping[str, object]) -> dict:
    overall = report.get("overall")
    range_bins = report.get("by_range_bin")
    channels = report.get("by_radar_channel")
    if not isinstance(overall, dict):
        raise ValueError("audit report is missing its overall summary")
    if not isinstance(range_bins, dict) or not isinstance(channels, dict):
        raise ValueError("audit report is missing category summaries")
    return {
        "association_margin_m": report.get("association_margin_m"),
        "overall": {
            key: overall[key]
            for key in (
                "vehicle_object_scans",
                "associated_object_scans",
                "association_coverage",
                "forward_hemisphere_within_50m_object_scans",
                "forward_hemisphere_within_50m_associated_object_scans",
                "forward_hemisphere_within_50m_association_coverage",
                "median_associated_returns",
                "associated_with_velocity",
            )
        },
        "by_range_bin": {
            name: {
                key: values[key]
                for key in (
                    "vehicle_object_scans",
                    "associated_object_scans",
                    "association_coverage",
                    "median_associated_returns",
                )
            }
            for name, values in range_bins.items()
        },
        "by_radar_channel": {
            name: {
                key: values[key]
                for key in (
                    "vehicle_object_scans",
                    "associated_object_scans",
                    "association_coverage",
                    "forward_hemisphere_within_50m_object_scans",
                    "forward_hemisphere_within_50m_association_coverage",
                )
            }
            for name, values in channels.items()
        },
        "doppler_signs": overall["doppler_signs"],
    }


def audit_nuscenes_mini(
    root: str,
    *,
    max_samples: Optional[int] = None,
    margin_m: float = 0.0,
    monitor_duration_seconds: float = 0.3,
    max_sample_gap_seconds: float = 0.3,
    max_presence_false_positive_rate: float = 0.05,
    max_presence_false_alarm_episodes_per_hour: float = 1.0,
) -> dict:
    """Measure exploratory vehicle/radar association and Doppler residuals.

    The audit uses all available radar sweeps and the latest causal vehicle
    annotations in all five radar channels. Annotation velocities use only
    previous and current linked annotation centers (no future frames) and are
    not detector/tracker outputs. Residuals are raw m/s; no calibrated
    uncertainty or detection-performance claim is implied.
    """
    if max_samples is not None and max_samples < 1:
        raise ValueError("max_samples must be positive when supplied")
    if not math.isfinite(margin_m) or margin_m < 0:
        raise ValueError("margin_m must be finite and non-negative")
    if not math.isfinite(monitor_duration_seconds) or monitor_duration_seconds <= 0:
        raise ValueError("monitor_duration_seconds must be finite and greater than zero")
    if not math.isfinite(max_sample_gap_seconds) or max_sample_gap_seconds <= 0:
        raise ValueError("max_sample_gap_seconds must be finite and greater than zero")
    if (
        not math.isfinite(max_presence_false_positive_rate)
        or not 0 <= max_presence_false_positive_rate < 1
    ):
        raise ValueError("max_presence_false_positive_rate must be in [0, 1)")
    if (
        not math.isfinite(max_presence_false_alarm_episodes_per_hour)
        or max_presence_false_alarm_episodes_per_hour < 0
    ):
        raise ValueError(
            "max_presence_false_alarm_episodes_per_hour must be finite and non-negative"
        )
    dataset_root = Path(root)
    metadata_root = dataset_root / "v1.0-mini"
    if not metadata_root.is_dir() or not (dataset_root / "samples").is_dir():
        raise FileNotFoundError(
            "root must contain v1.0-mini metadata and samples directories"
        )

    samples = _read_records(metadata_root, "sample")
    scenes = _read_records(metadata_root, "scene")
    scene_names = {record["token"]: record["name"] for record in scenes}
    sample_scene_tokens = {
        record["token"]: record["scene_token"] for record in samples
    }
    sample_data_records = _read_records(metadata_root, "sample_data")
    sample_data_by_sample = defaultdict(list)
    for record in sample_data_records:
        sample_data_by_sample[record["sample_token"]].append(record)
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
    annotations_by_token = {record["token"]: record for record in annotations}
    instances = {
        record["token"]: record["category_token"]
        for record in _read_records(metadata_root, "instance")
    }
    categories = {
        record["token"]: record["name"]
        for record in _read_records(metadata_root, "category")
    }
    sample_times = {
        record["token"]: record["timestamp"] / 1_000_000.0 for record in samples
    }
    annotation_histories_by_scene = defaultdict(lambda: defaultdict(list))
    for annotation in annotations:
        scene_token = sample_scene_tokens[annotation["sample_token"]]
        category = categories[instances[annotation["instance_token"]]]
        if category.startswith("vehicle."):
            annotation_histories_by_scene[scene_token][
                annotation["instance_token"]
            ].append(
                (
                    sample_times[annotation["sample_token"]],
                    annotation,
                    category,
                )
            )
    for histories in annotation_histories_by_scene.values():
        for history in histories.values():
            history.sort(key=lambda entry: entry[0])

    chosen_samples = samples if max_samples is None else samples[:max_samples]
    observations_by_channel = defaultdict(list)
    observations_by_category = defaultdict(list)
    observations_by_range_bin = defaultdict(list)
    observations_by_scene = defaultdict(list)
    observations_by_scene_channel = defaultdict(lambda: defaultdict(list))
    radar_sweep_timestamps = defaultdict(list)
    radar_keyframe_timestamps = defaultdict(list)
    radar_filter_audit_by_channel = defaultdict(
        lambda: {
            "radar_scans": 0,
            "raw_pcd_point_count": 0,
            "non_finite_point_count": 0,
            "zero_range_point_count": 0,
            "raw_return_count": 0,
            "after_invalid_state_filter": 0,
            "after_dyn_prop_filter": 0,
            "after_ambiguity_filter": 0,
            "removed_by_invalid_state": 0,
            "removed_by_dyn_prop": 0,
            "removed_by_ambiguity": 0,
            "invalid_state_counts": {},
            "dyn_prop_counts": {},
            "ambig_state_counts": {},
        }
    )
    coverage_margin_values = sorted({0.0, 0.5, 1.0, margin_m})
    association_coverage_by_margin = {
        str(value): {
            "overall": _new_coverage_bucket(),
            "by_radar_channel": defaultdict(_new_coverage_bucket),
            "by_range_bin": defaultdict(_new_coverage_bucket),
            "by_motion_state": defaultdict(_new_coverage_bucket),
        }
        for value in coverage_margin_values
    }
    radar_scans = 0
    missing_velocity = 0

    for sample in chosen_samples:
        radar_records = [
            record
            for record in sample_data_by_sample[sample["token"]]
            if sensor_channels[
                calibrations[record["calibrated_sensor_token"]]["sensor_token"]
            ]
            in _RADAR_CHANNELS
        ]
        radar_records.sort(key=lambda record: record["timestamp"])
        for radar_record in radar_records:
            channel = sensor_channels[
                calibrations[radar_record["calibrated_sensor_token"]]["sensor_token"]
            ]
            timestamp_seconds = radar_record["timestamp"] / 1_000_000.0
            scene_name = scene_names[sample["scene_token"]]
            cadence_key = "{}:{}".format(scene_name, channel)
            radar_sweep_timestamps[cadence_key].append(timestamp_seconds)
            if radar_record["is_key_frame"]:
                radar_keyframe_timestamps[cadence_key].append(timestamp_seconds)
            vehicles = _causal_annotations_at_time(
                annotation_histories_by_scene[sample["scene_token"]],
                timestamp_seconds,
                max_age_seconds=_MAX_ANNOTATION_AGE_SECONDS,
            )
            if not vehicles:
                continue

            radar_scans += 1
            radar_path = dataset_root / radar_record["filename"]
            unfiltered_radar_returns, pcd_diagnostics = (
                read_nuscenes_radar_pcd_with_diagnostics(
                    str(radar_path),
                    timestamp_seconds=timestamp_seconds,
                    frame_id=channel,
                    sigma_mps=1.0,
                    keep_states=None,
                )
            )
            radar_returns, state_audit = _apply_default_state_filters(
                unfiltered_radar_returns
            )
            channel_filter_audit = radar_filter_audit_by_channel[channel]
            channel_filter_audit["radar_scans"] += 1
            for field in (
                "raw_pcd_point_count",
                "non_finite_point_count",
                "zero_range_point_count",
            ):
                channel_filter_audit[field] += pcd_diagnostics[field]
            for field in (
                "raw_return_count",
                "after_invalid_state_filter",
                "after_dyn_prop_filter",
                "after_ambiguity_filter",
                "removed_by_invalid_state",
                "removed_by_dyn_prop",
                "removed_by_ambiguity",
            ):
                channel_filter_audit[field] += state_audit[field]
            for field in (
                "invalid_state_counts",
                "dyn_prop_counts",
                "ambig_state_counts",
            ):
                counts = channel_filter_audit[field]
                for state, count in state_audit[field].items():
                    counts[state] = counts.get(state, 0) + count
            radar_to_global = RigidTransform.from_nuscenes_records(
                calibrations[radar_record["calibrated_sensor_token"]],
                poses[radar_record["ego_pose_token"]],
                sensor_frame=channel,
            )
            global_to_radar = radar_to_global.inverse()

            for annotation, category, annotation_time in vehicles:
                velocity_global = _estimate_annotation_velocity(
                    annotation, annotations_by_token, sample_times
                )
                has_velocity = velocity_global is not None
                if velocity_global is None:
                    missing_velocity += 1
                    velocity_global = _ZERO_VECTOR
                time_offset = timestamp_seconds - annotation_time
                velocity = velocity_global
                center = _record_vector3(annotation, "translation")
                aligned_center = tuple(
                    center[axis] + velocity[axis] * time_offset for axis in range(3)
                )
                orientation = RigidTransform.from_quaternion_translation(
                    _record_quaternion(annotation),
                    _ZERO_VECTOR,
                    source_frame="box",
                    target_frame="global",
                ).rotation
                width, length, height = _record_vector3(annotation, "size")
                global_track = Track(
                    track_id=str(annotation["token"]),
                    center_xyz_m=aligned_center,
                    dimensions_xyz_m=(length, width, height),
                    yaw_rad=0.0,
                    velocity_xyz_mps=velocity,
                    timestamp_seconds=timestamp_seconds,
                    frame_id="global",
                    orientation_matrix=orientation,
                )
                radar_track = global_to_radar.transform_track(global_track)
                associated = associate_radar_returns(
                    radar_track,
                    radar_returns,
                    margin_m=margin_m,
                )
                range_m = math.sqrt(
                    sum(value * value for value in radar_track.center_xyz_m)
                )
                forward_hemisphere = radar_track.center_xyz_m[0] > 0.0
                gt_speed_mps = math.sqrt(
                    sum(component * component for component in velocity_global)
                )
                gt_radial_velocity_mps = (
                    predict_radial_velocity(
                        radar_track.center_xyz_m,
                        radar_track.velocity_xyz_mps,
                        _ZERO_VECTOR,
                    )
                    if has_velocity
                    else None
                )
                if has_velocity and gt_speed_mps <= 0.5:
                    motion_state = "stationary_le_0_5mps"
                elif has_velocity and gt_speed_mps > 2.0:
                    motion_state = "moving_gt_2mps"
                elif has_velocity:
                    motion_state = "intermediate_0_5_to_2mps"
                else:
                    motion_state = "gt_velocity_unavailable"
                if forward_hemisphere and range_m <= 50.0:
                    range_state = "0-30m" if range_m <= 30.0 else "30-50m"
                    for margin in coverage_margin_values:
                        matched = (
                            associated
                            if margin == margin_m
                            else associate_radar_returns(
                                radar_track, radar_returns, margin_m=margin
                            )
                        )
                        buckets = association_coverage_by_margin[str(margin)]
                        for bucket in (
                            buckets["overall"],
                            buckets["by_radar_channel"][channel],
                            buckets["by_range_bin"][range_state],
                            buckets["by_motion_state"][motion_state],
                        ):
                            bucket["object_scans"] += 1
                            bucket["checkable_object_scans"] += int(bool(matched))
                radar_azimuth = math.atan2(
                    radar_track.center_xyz_m[1], radar_track.center_xyz_m[0]
                )
                orientation_matrix = radar_track.orientation_matrix
                if orientation_matrix is None:
                    raise ValueError("transformed annotation track has no orientation")
                heading_rad = math.atan2(
                    orientation_matrix[1][0], orientation_matrix[0][0]
                )
                relative_aspect_rad = (
                    radar_azimuth - heading_rad + math.pi / 2.0
                ) % math.pi - math.pi / 2.0
                projected_width_m = math.sqrt(
                    (length * math.sin(relative_aspect_rad)) ** 2
                    + (width * math.cos(relative_aspect_rad)) ** 2
                )
                residuals_by_sign = {"-1": [], "1": []}
                measured_radial_velocity_values = []
                predicted_radial_velocity_values = []
                if associated and has_velocity:
                    for radar_return in associated:
                        predicted_positive = predict_radial_velocity(
                            radar_return.position_xyz_m,
                            radar_track.velocity_xyz_mps,
                            _ZERO_VECTOR,
                            doppler_sign=1,
                        )
                        measured_radial_velocity_values.append(
                            radar_return.measured_radial_velocity_mps
                        )
                        predicted_radial_velocity_values.append(predicted_positive)
                        for sign in (-1, 1):
                            predicted = predict_radial_velocity(
                                radar_return.position_xyz_m,
                                radar_track.velocity_xyz_mps,
                                _ZERO_VECTOR,
                                doppler_sign=sign,
                            )
                            residuals_by_sign[str(sign)].append(
                                radar_return.measured_radial_velocity_mps - predicted
                            )
                medians = {
                    sign: (
                        statistics.median(values) if values else None
                    )
                    for sign, values in residuals_by_sign.items()
                }
                observation = {
                    "scene_name": scene_name,
                    "channel": channel,
                    "instance_token": annotation["instance_token"],
                    "timestamp_seconds": timestamp_seconds,
                    "associated_returns": len(associated),
                    "has_velocity": has_velocity,
                    "gt_speed_mps": gt_speed_mps,
                    "gt_radial_velocity_mps": gt_radial_velocity_mps,
                    "range_m": range_m,
                    "forward_hemisphere": forward_hemisphere,
                    "presence_class": _presence_vehicle_class(category),
                    "projected_width_m": projected_width_m,
                    "radar_azimuth_rad": radar_azimuth,
                    "residuals_mps": residuals_by_sign,
                    "median_signed_residual_mps": medians,
                    "measured_radial_velocity_mps": measured_radial_velocity_values,
                    "predicted_radial_velocity_mps": predicted_radial_velocity_values,
                }
                observations_by_channel[channel].append(observation)
                observations_by_category[category].append(observation)
                observations_by_scene[observation["scene_name"]].append(observation)
                observations_by_scene_channel[observation["scene_name"]][channel].append(
                    observation
                )
                range_bin = (
                    "0-30m"
                    if range_m <= 30.0
                    else "30-50m"
                    if range_m <= 50.0
                    else ">50m"
                )
                if observation["forward_hemisphere"]:
                    observations_by_range_bin[range_bin].append(observation)

    channel_results = {
        channel: _summarize_observations(observations)
        for channel, observations in sorted(observations_by_channel.items())
    }
    all_observations = [
        observation
        for observations in observations_by_channel.values()
        for observation in observations
    ]
    filter_totals = {
        "radar_scans": 0,
        "raw_pcd_point_count": 0,
        "non_finite_point_count": 0,
        "zero_range_point_count": 0,
        "raw_return_count": 0,
        "after_invalid_state_filter": 0,
        "after_dyn_prop_filter": 0,
        "after_ambiguity_filter": 0,
        "removed_by_invalid_state": 0,
        "removed_by_dyn_prop": 0,
        "removed_by_ambiguity": 0,
        "invalid_state_counts": {},
        "dyn_prop_counts": {},
        "ambig_state_counts": {},
    }
    for channel_audit in radar_filter_audit_by_channel.values():
        for field in (
            "radar_scans",
            "raw_pcd_point_count",
            "non_finite_point_count",
            "zero_range_point_count",
            "raw_return_count",
            "after_invalid_state_filter",
            "after_dyn_prop_filter",
            "after_ambiguity_filter",
            "removed_by_invalid_state",
            "removed_by_dyn_prop",
            "removed_by_ambiguity",
        ):
            filter_totals[field] += channel_audit[field]
        for field in (
            "invalid_state_counts",
            "dyn_prop_counts",
            "ambig_state_counts",
        ):
            for state, count in channel_audit[field].items():
                filter_totals[field][state] = (
                    filter_totals[field].get(state, 0) + count
                )
    for audit in list(radar_filter_audit_by_channel.values()) + [filter_totals]:
        audit["default_filter_retained_fraction"] = (
            audit["after_ambiguity_filter"] / audit["raw_return_count"]
            if audit["raw_return_count"]
            else None
        )
    association_margin_summary = {}
    for margin, buckets in association_coverage_by_margin.items():
        association_margin_summary[margin] = {
            "overall": _finalize_coverage_bucket(buckets["overall"]),
            "by_radar_channel": {
                name: _finalize_coverage_bucket(value)
                for name, value in sorted(buckets["by_radar_channel"].items())
            },
            "by_range_bin": {
                name: _finalize_coverage_bucket(value)
                for name, value in sorted(buckets["by_range_bin"].items())
            },
            "by_motion_state": {
                name: _finalize_coverage_bucket(value)
                for name, value in sorted(buckets["by_motion_state"].items())
            },
        }
    sensor_consistency = {}
    channels_with_directional_improvement = []
    for channel, summary in channel_results.items():
        moving = summary["motion_strata"]["moving_gt_2_radial_ge_1mps"]
        enough_support = (
            moving["scored_object_scans_with_gt_velocity"] >= 100
            and moving["unique_scenes_scored"] >= 3
        )
        improves_zero = (
            moving["relative_median_abs_residual_reduction_vs_zero"] is not None
            and moving["relative_median_abs_residual_reduction_vs_zero"] > 0
        )
        if enough_support and improves_zero:
            channels_with_directional_improvement.append(channel)
        sensor_consistency[channel] = {
            "scored_moving_object_scans": moving[
                "scored_object_scans_with_gt_velocity"
            ],
            "unique_scenes_scored": moving["unique_scenes_scored"],
            "sufficient_support_for_registered_channel_check": enough_support,
            "model_improves_over_zero_baseline": improves_zero if enough_support else None,
            "zero_velocity_baseline_median_per_object_abs_residual_mps": moving[
                "zero_velocity_baseline_median_per_object_abs_residual_mps"
            ],
            "gt_radial_model_median_per_object_abs_residual_mps": moving[
                "gt_radial_model_median_per_object_abs_residual_mps"
            ],
            "moving_relative_residual_reduction_vs_zero": moving[
                "relative_median_abs_residual_reduction_vs_zero"
            ],
            "moving_pearson_correlation": moving[
                "pearson_measured_vs_gt_radial_velocity"
            ],
        }
    clean_residual_holdout = _scene_disjoint_residual_calibration(
        observations_by_scene,
        sign=1,
        minimum_range_m=0.0,
        maximum_range_m=50.0,
    )
    clean_presence_calibration, presence_model = _scene_disjoint_presence_calibration(
        observations_by_scene,
        max_false_positive_rate=max_presence_false_positive_rate,
        max_false_alarm_episodes_per_hour=(
            max_presence_false_alarm_episodes_per_hour
        ),
        max_sample_gap_seconds=max_sample_gap_seconds,
    )
    return {
        "dataset": "nuScenes mini",
        "association_margin_m": margin_m,
        "samples_processed": len(chosen_samples),
        "radar_scans_processed": radar_scans,
        "radar_sweep_cadence_seconds": _cadence_summary(radar_sweep_timestamps),
        "radar_keyframe_cadence_seconds": _cadence_summary(
            radar_keyframe_timestamps
        ),
        "vehicle_object_scans_missing_velocity": missing_velocity,
        "velocity_source": (
            "causal backward differences of linked ground-truth annotation centers"
        ),
        "timestamp_alignment": (
            "latest causal annotation, extrapolated by backward-difference "
            "velocity; annotations older than {:.2f} s are excluded".format(
                _MAX_ANNOTATION_AGE_SECONDS
            )
        ),
        "box_association": "oriented 3D annotation boxes, all five radar channels",
        "coverage_denominators": (
            "All annotated vehicles, plus radar-local forward hemisphere and "
            "within-50m subsets; the hemisphere is not a calibrated sensor FOV."
        ),
        "range_bin_scope": (
            "Range-bin summaries contain only objects in each radar-local "
            "forward hemisphere; they are not calibrated field-of-view estimates."
        ),
        "residual_units": "m/s (raw; uncertainty not calibrated)",
        "motion_strata_definition": {
            "stationary": "GT speed <= 0.5 m/s",
            "intermediate": "0.5 < GT speed <= 2.0 m/s",
            "moving_low_radial": (
                "GT speed > 2.0 m/s and absolute median GT radial component < 1.0 m/s"
            ),
            "moving_evaluation": (
                "GT speed > 2.0 m/s and absolute median GT radial component >= 1.0 m/s"
            ),
            "moving_gate": (
                ">=20% reduction in median per-object-scan absolute residual "
                "against paired zero-velocity baseline and Pearson correlation "
                ">=0.50; require directional improvement with >=100 samples "
                "from >=3 scenes on at least 3 radar channels"
            ),
        },
        "checkability_definition": (
            "A track-channel observation is raw-return-checkable only when at "
            "least one state-filtered radar return falls inside its oriented "
            "3D annotation box. Unassociated tracks are not phantom evidence."
        ),
        "association_margin_sensitivity": association_margin_summary,
        "doppler_sign_note": (
            "Both signs are reported because mini-data annotation velocities are "
            "an exploratory reference, not a calibrated sign-validation set."
        ),
        "overall": _summarize_observations(all_observations),
        "radial_speed_bins": _radial_speed_bin_metrics(all_observations),
        "motion_scene_bootstrap": _bootstrap_scene_intervals(all_observations),
        "sensor_consistency": {
            "channels_with_registered_directional_improvement": (
                channels_with_directional_improvement
            ),
            "required_channel_count": 3,
            "channel_results": sensor_consistency,
        },
        "radar_state_filter_audit": {
            "default_policy": _DEFAULT_RADAR_STATES,
            "policy_note": (
                "This audit reproduces the reader's defaults: invalid_state=0, "
                "dyn_prop=0..6 (all defined states), ambig_state=3. Thus the "
                "default dyn_prop policy does not remove any of the defined "
                "dynamic-property classes; invalid and ambiguous flags may "
                "still reduce returns. Raw PCD row counts are separate from "
                "finite, nonzero-range return counts; parser-skipped rows are "
                "reported explicitly."
            ),
            "all_channels": filter_totals,
            "by_radar_channel": dict(sorted(radar_filter_audit_by_channel.items())),
        },
        "by_radar_channel": channel_results,
        "by_vehicle_category": {
            category: _summarize_observations(observations)
            for category, observations in sorted(observations_by_category.items())
        },
        "by_range_bin": {
            range_bin: _summarize_observations(observations)
            for range_bin, observations in sorted(observations_by_range_bin.items())
        },
        "by_scene": {
            scene_name: _summarize_observations(observations)
            for scene_name, observations in sorted(observations_by_scene.items())
        },
        "clean_residual_holdout": clean_residual_holdout,
        "clean_residual_holdout_by_radar_channel": {
            channel: _scene_disjoint_residual_calibration(
                {
                    scene_name: scene_observations.get(channel, ())
                    for scene_name, scene_observations in observations_by_scene_channel.items()
                },
                sign=1,
                minimum_range_m=0.0,
                maximum_range_m=50.0,
            )
            for channel in _RADAR_CHANNELS
        },
        "clean_temporal_monitor_holdout": _replay_clean_temporal_monitors(
            observations_by_scene_channel,
            clean_residual_holdout,
            duration_seconds=monitor_duration_seconds,
            max_sample_gap_seconds=max_sample_gap_seconds,
        ),
        "clean_presence_calibration_holdout": clean_presence_calibration,
        "clean_presence_temporal_monitor_holdout": _replay_presence_temporal_monitors(
            observations_by_scene_channel,
            clean_presence_calibration,
            presence_model,
            duration_seconds=monitor_duration_seconds,
            max_sample_gap_seconds=max_sample_gap_seconds,
        ),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, help="nuScenes mini dataset root")
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--margin-m", type=float, default=0.0)
    parser.add_argument("--monitor-duration-seconds", type=float, default=0.3)
    parser.add_argument("--max-sample-gap-seconds", type=float, default=0.3)
    parser.add_argument(
        "--max-presence-false-positive-rate",
        type=float,
        default=0.05,
        help="Maximum per-observation false-positive rate in calibration folds",
    )
    parser.add_argument(
        "--max-presence-false-alarm-episodes-per-hour",
        type=float,
        default=1.0,
        help="Maximum calibration temporal false-alarm episodes per track-channel hour",
    )
    parser.add_argument(
        "--margin-sweep",
        action="store_true",
        help="Also report box-margin sensitivity at 0, 0.5, and 1.0 m",
    )
    parser.add_argument("--output", help="Write JSON report to this path")
    arguments = parser.parse_args(argv)
    report = audit_nuscenes_mini(
        arguments.root,
        max_samples=arguments.max_samples,
        margin_m=arguments.margin_m,
        monitor_duration_seconds=arguments.monitor_duration_seconds,
        max_sample_gap_seconds=arguments.max_sample_gap_seconds,
        max_presence_false_positive_rate=(
            arguments.max_presence_false_positive_rate
        ),
        max_presence_false_alarm_episodes_per_hour=(
            arguments.max_presence_false_alarm_episodes_per_hour
        ),
    )
    if arguments.margin_sweep:
        margins = sorted({0.0, 0.5, 1.0, arguments.margin_m})
        sensitivity = {}
        for margin in margins:
            result = (
                report
                if margin == arguments.margin_m
                else audit_nuscenes_mini(
                    arguments.root,
                    max_samples=arguments.max_samples,
                    margin_m=margin,
                    monitor_duration_seconds=arguments.monitor_duration_seconds,
                    max_sample_gap_seconds=arguments.max_sample_gap_seconds,
                    max_presence_false_positive_rate=(
                        arguments.max_presence_false_positive_rate
                    ),
                    max_presence_false_alarm_episodes_per_hour=(
                        arguments.max_presence_false_alarm_episodes_per_hour
                    ),
                )
            )
            sensitivity[str(margin)] = _margin_sensitivity_summary(result)
        report["margin_sensitivity"] = sensitivity
    serialized = json.dumps(report, indent=2, sort_keys=True)
    if arguments.output:
        output_path = Path(arguments.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
