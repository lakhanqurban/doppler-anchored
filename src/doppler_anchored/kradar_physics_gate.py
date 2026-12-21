"""Physics-first K-Radar static-background diagnostic (Gate 0)."""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.io import loadmat

from .kradar_gate1 import (
    _box_mask,
    _read_calibration,
    _read_label,
    _read_os2_timestamps,
)


def _fit_static_doppler(
    azimuth_rad: np.ndarray,
    doppler_values: np.ndarray,
    *,
    residual_threshold: float,
    seed: int,
    iterations: int = 96,
) -> dict:
    """RANSAC-fit a first-harmonic Doppler-vs-azimuth model."""
    azimuth = np.asarray(azimuth_rad, dtype=float).reshape(-1)
    observed = np.asarray(doppler_values, dtype=float).reshape(-1)
    if azimuth.size != observed.size:
        raise ValueError("azimuth and Doppler arrays must have equal lengths")
    if not math.isfinite(residual_threshold) or residual_threshold <= 0:
        raise ValueError("residual_threshold must be finite and positive")
    if azimuth.size < 30:
        return {
            "status": "insufficient_background_cells",
            "candidate_count": int(azimuth.size),
        }

    design = np.column_stack(
        (np.ones(azimuth.size), np.cos(azimuth), np.sin(azimuth))
    )
    rng = random.Random(seed)
    azimuth_min = float(np.min(azimuth))
    azimuth_span = float(np.max(azimuth) - azimuth_min)
    if azimuth_span < 0.5:
        return {
            "status": "insufficient_azimuth_coverage",
            "candidate_count": int(azimuth.size),
            "azimuth_span_rad": azimuth_span,
        }
    sector_edges = (
        azimuth_min + azimuth_span / 3.0,
        azimuth_min + 2.0 * azimuth_span / 3.0,
    )
    sector_indices = [
        np.flatnonzero(azimuth < sector_edges[0]),
        np.flatnonzero(
            (azimuth >= sector_edges[0]) & (azimuth < sector_edges[1])
        ),
        np.flatnonzero(azimuth >= sector_edges[1]),
    ]
    best_inliers = None
    best_key = (-1, float("inf"))
    valid_trials = 0
    rejected_conditioned_samples = 0
    for _ in range(iterations):
        if all(indices.size for indices in sector_indices):
            sample = [
                int(rng.choice(indices.tolist())) for indices in sector_indices
            ]
        else:
            sample = rng.sample(range(azimuth.size), 3)
        sample_design = design[sample]
        if (
            np.ptp(azimuth[sample]) < 0.5
            or np.linalg.matrix_rank(sample_design) < 3
            or np.linalg.cond(sample_design) > 100.0
        ):
            rejected_conditioned_samples += 1
            continue
        valid_trials += 1
        coefficients, _, _, _ = np.linalg.lstsq(
            sample_design, observed[sample], rcond=None
        )
        residuals = np.abs(observed - design.dot(coefficients))
        inliers = residuals <= residual_threshold
        count = int(np.count_nonzero(inliers))
        median_residual = (
            float(np.median(residuals[inliers]))
            if count
            else float("inf")
        )
        key = (count, -median_residual)
        if key > best_key:
            best_key = key
            best_inliers = inliers

    if best_inliers is None or np.count_nonzero(best_inliers) < 3:
        return {
            "status": "ransac_no_consensus",
            "candidate_count": int(azimuth.size),
            "valid_ransac_trials": valid_trials,
            "rejected_conditioned_samples": rejected_conditioned_samples,
        }

    inliers = best_inliers
    coefficients, _, _, _ = np.linalg.lstsq(
        design[inliers], observed[inliers], rcond=None
    )
    for _ in range(3):
        coefficients, _, _, _ = np.linalg.lstsq(
            design[inliers], observed[inliers], rcond=None
        )
        residuals = np.abs(observed - design.dot(coefficients))
        refined = residuals <= residual_threshold
        if np.array_equal(refined, inliers) or np.count_nonzero(refined) < 3:
            break
        inliers = refined

    coefficients, _, _, _ = np.linalg.lstsq(
        design[inliers], observed[inliers], rcond=None
    )
    residuals = np.abs(observed - design.dot(coefficients))
    cosine_coefficient = float(coefficients[1])
    sine_coefficient = float(coefficients[2])
    return {
        "status": "evaluated",
        "candidate_count": int(azimuth.size),
        "azimuth_bin_count": int(np.unique(azimuth).size),
        "azimuth_span_rad": azimuth_span,
        "design_condition_number": float(np.linalg.cond(design)),
        "valid_ransac_trials": valid_trials,
        "rejected_conditioned_samples": rejected_conditioned_samples,
        "inlier_count": int(np.count_nonzero(inliers)),
        "inlier_fraction": float(np.mean(inliers)),
        "median_absolute_residual_native_units": float(
            np.median(residuals[inliers])
        ),
        "residual_threshold_native_units": residual_threshold,
        "intercept_native_units": float(coefficients[0]),
        "cosine_coefficient_native_units": cosine_coefficient,
        "sine_coefficient_native_units": sine_coefficient,
        "ego_speed_amplitude_native_units": math.hypot(
            cosine_coefficient, sine_coefficient
        ),
        "ego_direction_phase_rad": math.atan2(
            sine_coefficient, cosine_coefficient
        ),
    }


def _azimuth_balanced_sample(
    candidate_mask: np.ndarray,
    *,
    maximum_per_azimuth: int,
    seed: int,
) -> np.ndarray:
    """Uniformly sample eligible spatial cells while preserving angular coverage."""
    candidate_indices = np.flatnonzero(candidate_mask)
    if candidate_indices.size == 0:
        return candidate_indices
    azimuth_indices = np.unravel_index(
        candidate_indices, candidate_mask.shape
    )[2]
    rng = random.Random(seed)
    selected: List[np.ndarray] = []
    for azimuth_index in np.unique(azimuth_indices):
        in_sector = np.flatnonzero(azimuth_indices == azimuth_index)
        sector_candidates = candidate_indices[in_sector]
        if sector_candidates.size > maximum_per_azimuth:
            chosen = rng.sample(
                range(sector_candidates.size), maximum_per_azimuth
            )
            sector_candidates = sector_candidates[chosen]
        selected.append(sector_candidates)
    if not selected:
        return np.empty(0, dtype=int)
    return np.concatenate(selected)


def _strongest_per_azimuth(
    candidate_mask: np.ndarray,
    peak_power: np.ndarray,
    doppler_indices: np.ndarray,
    doppler_axis: np.ndarray,
    azimuth_axis_deg: np.ndarray,
) -> List[dict]:
    """Return one noise-filtered strongest spatial cell for each azimuth."""
    points = []
    for azimuth_index, azimuth_deg in enumerate(azimuth_axis_deg):
        eligible = candidate_mask[:, :, azimuth_index]
        if not np.any(eligible):
            continue
        eligible_power = np.where(eligible, peak_power[:, :, azimuth_index], -np.inf)
        range_index, elevation_index = np.unravel_index(
            int(np.argmax(eligible_power)), eligible_power.shape
        )
        doppler_index = int(
            doppler_indices[range_index, elevation_index, azimuth_index]
        )
        points.append(
            {
                "azimuth_deg": float(azimuth_deg),
                "doppler_bin": doppler_index,
                "doppler_native_units": float(doppler_axis[doppler_index]),
                "peak_power": float(
                    peak_power[range_index, elevation_index, azimuth_index]
                ),
                "range_index": int(range_index),
                "elevation_index": int(elevation_index),
            }
        )
    return points


def _write_doppler_azimuth_svg(
    points: Sequence[dict],
    output_path: Path,
    *,
    power_threshold: float,
) -> dict:
    if not points:
        raise ValueError("cannot plot an empty strongest-per-azimuth selection")
    azimuth = np.asarray([point["azimuth_deg"] for point in points], dtype=float)
    observed = np.asarray(
        [point["doppler_native_units"] for point in points], dtype=float
    )
    design = np.column_stack(
        (
            np.ones(azimuth.size),
            np.cos(np.deg2rad(azimuth)),
            np.sin(np.deg2rad(azimuth)),
        )
    )
    coefficients, _, _, _ = np.linalg.lstsq(design, observed, rcond=None)
    fitted = design.dot(coefficients)
    total_sum_squares = float(np.sum((observed - np.mean(observed)) ** 2))
    residual_sum_squares = float(np.sum((observed - fitted) ** 2))
    width, height = 1000, 620
    left, top, plot_width, plot_height = 100, 70, 820, 420
    x_min, x_max = float(np.min(azimuth)), float(np.max(azimuth))
    y_min, y_max = float(np.min(observed)), float(np.max(observed))
    y_span = max(y_max - y_min, 1e-6)
    y_min -= 0.1 * y_span
    y_max += 0.1 * y_span

    def project_x(value: float) -> float:
        return left + (value - x_min) / max(x_max - x_min, 1e-9) * plot_width

    def project_y(value: float) -> float:
        return top + (y_max - value) / max(y_max - y_min, 1e-9) * plot_height

    curve_azimuth = np.linspace(x_min, x_max, 240)
    curve_design = np.column_stack(
        (
            np.ones(curve_azimuth.size),
            np.cos(np.deg2rad(curve_azimuth)),
            np.sin(np.deg2rad(curve_azimuth)),
        )
    )
    curve_values = curve_design.dot(coefficients)
    curve = " ".join(
        "{}{:.1f},{:.1f}".format("M" if index == 0 else "L", project_x(x), project_y(y))
        for index, (x, y) in enumerate(zip(curve_azimuth, curve_values))
    )
    circles = "\n".join(
        '<circle cx="{:.2f}" cy="{:.2f}" r="4" fill="#1464a5" />'.format(
            project_x(float(x)), project_y(float(y))
        )
        for x, y in zip(azimuth, observed)
    )
    ticks = []
    for fraction in (0.0, 0.25, 0.5, 0.75, 1.0):
        x_value = x_min + fraction * (x_max - x_min)
        y_value = y_min + fraction * (y_max - y_min)
        ticks.append(
            '<text x="{:.1f}" y="{}" text-anchor="middle">{:.0f}</text>'.format(
                project_x(x_value), top + plot_height + 24, x_value
            )
        )
        ticks.append(
            '<text x="{}" y="{:.1f}" text-anchor="end">{:.3f}</text>'.format(
                left - 12, project_y(y_value) + 4, y_value
            )
        )
        ticks.append(
            '<line x1="{}" y1="{:.1f}" x2="{}" y2="{:.1f}" '
            'stroke="#e0e0e0"/>'.format(
                left, project_y(y_value), left + plot_width, project_y(y_value)
            )
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="{}" height="{}" '
        'viewBox="0 0 {} {}">'
        '<rect width="100%" height="100%" fill="white"/>'
        '<text x="{}" y="32" text-anchor="middle" font-size="19">'
        'K-Radar strongest background cell per azimuth</text>'
        '<text x="{}" y="54" text-anchor="middle" font-size="12">'
        '{} cells; peak power threshold {:.4g} (empirical q90)</text>'
        '<g font-family="sans-serif" font-size="12" fill="#222">{}</g>'
        '<path d="{}" fill="none" stroke="#d2691e" stroke-width="2" '
        'stroke-dasharray="7 5"/>'
        '{}'
        '<line x1="{}" y1="{}" x2="{}" y2="{}" stroke="#222"/>'
        '<line x1="{}" y1="{}" x2="{}" y2="{}" stroke="#222"/>'
        '<text x="{}" y="{}" text-anchor="middle">Azimuth (degrees; dataset axis)</text>'
        '<text x="25" y="{}" transform="rotate(-90 25 {})" '
        'text-anchor="middle">Doppler axis (native units; unverified)</text>'
        '<text x="{}" y="{}" font-size="12" fill="#555">'
        'Dashed line: least-squares first harmonic; diagnostic only, no m/s conversion.</text>'
        '</svg>'.format(
            width,
            height,
            width,
            height,
            width / 2,
            width / 2,
            len(points),
            power_threshold,
            "".join(ticks),
            curve,
            circles,
            left,
            top,
            left,
            top + plot_height,
            left,
            top + plot_height,
            left + plot_width,
            top + plot_height,
            left + plot_width / 2,
            top + plot_height + 52,
            top + plot_height / 2,
            top + plot_height / 2,
            left,
            height - 20,
        ),
        encoding="utf-8",
    )
    return {
        "intercept_native_units": float(coefficients[0]),
        "cosine_coefficient_native_units": float(coefficients[1]),
        "sine_coefficient_native_units": float(coefficients[2]),
        "amplitude_native_units": float(np.hypot(coefficients[1], coefficients[2])),
        "r_squared": (
            1.0 - residual_sum_squares / total_sum_squares
            if total_sum_squares > 0
            else None
        ),
        "median_absolute_residual_native_units": float(
            np.median(np.abs(observed - fitted))
        ),
    }


def _read_ascii_pcd_xy(path: Path, maximum_points: int = 12000) -> np.ndarray:
    with path.open("r", encoding="ascii", errors="replace") as stream:
        while True:
            line = stream.readline()
            if not line:
                raise ValueError("PCD file has no DATA declaration: {}".format(path))
            if line.strip().lower() == "data ascii":
                break
        points = np.loadtxt(stream, dtype=float, usecols=(0, 1))
    if points.ndim == 1:
        points = points.reshape(1, -1)
    finite = np.all(np.isfinite(points), axis=1)
    points = points[finite]
    points = points[
        (points[:, 0] > 1.0)
        & (points[:, 0] < 100.0)
        & (np.abs(points[:, 1]) < 60.0)
    ]
    if points.shape[0] > maximum_points:
        points = points[:: int(math.ceil(points.shape[0] / maximum_points))]
    return points


def _write_overlay_svg(
    lidar_xy: np.ndarray,
    radar_xy: np.ndarray,
    output_path: Path,
    *,
    label_offset_xy: Tuple[float, float],
) -> None:
    width, height = 1200, 620
    panel_width, panel_height = 360, 500
    panel_origins = ((40, 70), (420, 70), (800, 70))
    all_points = [lidar_xy, radar_xy]
    transformed_radar = radar_xy + np.asarray(label_offset_xy, dtype=float)
    all_points.append(transformed_radar)
    bounds = np.vstack([points for points in all_points if points.size])
    min_x = min(-5.0, float(np.quantile(bounds[:, 0], 0.01)))
    max_x = max(50.0, float(np.quantile(bounds[:, 0], 0.99)))
    max_abs_y = max(30.0, float(np.quantile(np.abs(bounds[:, 1]), 0.99)))

    def project(points: np.ndarray, origin: Tuple[int, int]) -> str:
        if points.size == 0:
            return ""
        x0, y0 = origin
        x = x0 + (points[:, 0] - min_x) / (max_x - min_x) * panel_width
        y = y0 + (max_abs_y - points[:, 1]) / (2 * max_abs_y) * panel_height
        return " ".join(
            '<circle cx="{:.2f}" cy="{:.2f}" r="1.25"/>'.format(px, py)
            for px, py in zip(x, y)
        )

    panels = [
        ("OS2 LiDAR (native axes)", lidar_xy, (), "#466b85"),
        ("Radar candidates outside boxes (native axes)", radar_xy, (), "#d34c3c"),
        (
            "Overlay using label XY offset only",
            lidar_xy,
            ((transformed_radar, "#d34c3c"),),
            "#466b85",
        ),
    ]
    pieces = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="{}" height="{}" '
        'viewBox="0 0 {} {}">'.format(width, height, width, height),
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="40" y="24" font-size="17" font-family="sans-serif">'
        "Gate 0 top-down diagnostic — overlay is not calibrated</text>",
    ]
    for index, (title, base_points, overlays, base_color) in enumerate(panels):
        x0, y0 = panel_origins[index]
        pieces.append(
            '<text x="{}" y="{}" font-size="13" font-family="sans-serif">{}</text>'.format(
                x0, y0 - 12, title
            )
        )
        pieces.append(
            '<rect x="{}" y="{}" width="{}" height="{}" fill="#fafafa" '
            'stroke="#aaa"/>'.format(x0, y0, panel_width, panel_height)
        )
        pieces.append(
            '<g fill="{}" opacity="0.62">{}</g>'.format(
                base_color, project(base_points, (x0, y0))
            )
        )
        for points, color in overlays:
            pieces.append(
                '<g fill="{}" opacity="0.68">{}</g>'.format(
                    color, project(points, (x0, y0))
                )
            )
    pieces.append(
        '<text x="40" y="600" font-size="12" font-family="sans-serif">'
        "Third panel applies only the sequence label XY offset; sensor yaw, "
        "translation, and point-frame conventions are unverified.</text>"
    )
    pieces.append("</svg>")
    output_path.write_text("\n".join(pieces), encoding="utf-8")


def run_kradar_physics_gate(
    root: str,
    *,
    sequence: str = "1",
    start_lidar_index: int = 1,
    maximum_frames: int = 40,
    roi_margin_m: float = 1.0,
    background_min_range_m: float = 5.0,
    maximum_candidates_per_frame: int = 5000,
    overlay_path: Optional[str] = None,
    doppler_plot_path: Optional[str] = None,
) -> dict:
    """Check static-scene Doppler structure without interpreting units as m/s."""
    if start_lidar_index < 1:
        raise ValueError("start_lidar_index must be positive")
    if maximum_frames < 2:
        raise ValueError("maximum_frames must be at least two")
    if not math.isfinite(roi_margin_m) or roi_margin_m < 0:
        raise ValueError("roi_margin_m must be finite and non-negative")
    if not math.isfinite(background_min_range_m) or background_min_range_m < 0:
        raise ValueError("background_min_range_m must be finite and non-negative")
    if maximum_candidates_per_frame < 30:
        raise ValueError("maximum_candidates_per_frame must be at least 30")

    dataset_root = Path(root)
    sequence_root = dataset_root / sequence
    if not sequence_root.is_dir():
        raise FileNotFoundError(
            "K-Radar sequence directory not found: {}".format(sequence_root)
        )
    frame_difference, offset_x, offset_y = _read_calibration(sequence_root)
    resources = dataset_root / "resources"
    info = loadmat(str(resources / "info_arr.mat"))
    doppler_data = loadmat(str(resources / "arr_doppler.mat"))
    range_axis = np.asarray(info["arrRange"], dtype=float).reshape(-1)
    azimuth_axis_deg = np.asarray(info["arrAzimuth"], dtype=float).reshape(-1)
    azimuth_axis = np.deg2rad(azimuth_axis_deg)
    elevation_axis = np.deg2rad(
        np.asarray(info["arrElevation"], dtype=float).reshape(-1)
    )
    doppler_axis = np.asarray(
        doppler_data["arr_doppler"], dtype=float
    ).reshape(-1)
    if doppler_axis.size < 2:
        raise ValueError("Doppler axis must contain at least two bins")
    bin_spacing = float(np.median(np.diff(doppler_axis)))
    residual_threshold = 2.0 * bin_spacing
    expected_shape = (
        doppler_axis.size,
        range_axis.size,
        elevation_axis.size,
        azimuth_axis.size,
    )

    label_paths = sorted(
        sequence_root.joinpath("info_label").glob("*_*.txt"),
        key=lambda path: int(path.stem.split("_", 1)[1]),
    )
    labels = [
        _read_label(path, offset_x, offset_y)
        for path in label_paths
        if int(path.stem.split("_", 1)[1]) >= start_lidar_index
    ][:maximum_frames]
    if len(labels) < 2:
        raise ValueError("fewer than two label frames are available")

    horizontal_range = (
        range_axis[:, None, None] * np.cos(elevation_axis)[None, :, None]
    )
    x_grid = horizontal_range * np.cos(azimuth_axis)[None, None, :]
    y_grid = -horizontal_range * np.sin(azimuth_axis)[None, None, :]
    range_mask = np.broadcast_to(
        range_axis[:, None, None] >= background_min_range_m,
        (range_axis.size, elevation_axis.size, azimuth_axis.size),
    ).copy()
    os2_timestamps = _read_os2_timestamps(sequence_root)
    frame_results: List[dict] = []
    total_bytes_read = 0
    timestamp_differences: List[float] = []
    timestamp_missing = 0
    overlay_lidar = np.empty((0, 2), dtype=float)
    overlay_radar = np.empty((0, 2), dtype=float)

    for frame_position, frame in enumerate(labels):
        expected_radar_index = frame["lidar_index"] + frame_difference
        if frame["radar_index"] != expected_radar_index:
            raise ValueError(
                "label frame mapping disagrees with calibration at LiDAR "
                "frame {}".format(frame["lidar_index"])
            )
        tensor_path = sequence_root / "radar_tesseract" / (
            "tesseract_{:05d}.mat".format(frame["radar_index"])
        )
        if not tensor_path.is_file():
            frame_results.append(
                {
                    "lidar_index": frame["lidar_index"],
                    "status": "missing_tensor",
                }
            )
            continue
        os2_timestamp = os2_timestamps.get(frame["lidar_index"])
        if os2_timestamp is None:
            timestamp_missing += 1
        else:
            difference = abs(frame["timestamp"] - os2_timestamp)
            if difference > 1e-6:
                raise ValueError(
                    "label and OS2 timestamps differ by {:.9f}s at LiDAR "
                    "frame {}".format(difference, frame["lidar_index"])
                )
            timestamp_differences.append(difference)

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
        minimum_power = np.min(tensor, axis=0)
        flat_spectrum_mask = peak_power == minimum_power
        doppler_indices = np.argmax(tensor, axis=0)
        maximum_tie_count = np.zeros(peak_power.shape, dtype=np.uint8)
        for doppler_slice in tensor:
            maximum_tie_count += doppler_slice == peak_power
        doppler_values = doppler_axis[doppler_indices]
        background_mask = range_mask.copy()
        for obj in frame["objects"]:
            object_mask = _box_mask(
                x_grid,
                y_grid,
                obj["x"],
                obj["y"],
                obj["heading_rad"],
                obj["length_m"],
                obj["width_m"],
                roi_margin_m,
            )
            background_mask &= ~object_mask

        background_flat = background_mask & flat_spectrum_mask
        valid_background_mask = (
            background_mask & ~flat_spectrum_mask & (peak_power > 0)
        )
        background_power = peak_power[valid_background_mask]
        background_first_bin = background_mask & (doppler_indices == 0)
        first_bin_count = int(np.count_nonzero(background_first_bin))
        flat_first_bin_count = int(
            np.count_nonzero(background_first_bin & flat_spectrum_mask)
        )
        flat_cell_count = int(np.count_nonzero(background_flat))
        background_cell_count = int(np.count_nonzero(background_mask))
        tied_maxima = background_mask & (maximum_tie_count > 1)
        first_bin_tied_maxima = tied_maxima & (doppler_indices == 0)
        if background_power.size:
            empirical_q90 = float(np.quantile(background_power, 0.90))
            empirical_q99 = float(np.quantile(background_power, 0.99))
            q90_mask = valid_background_mask & (peak_power >= empirical_q90)
            q99_mask = valid_background_mask & (peak_power >= empirical_q99)
        else:
            empirical_q90 = None
            empirical_q99 = None
            q90_mask = np.zeros_like(background_mask)
            q99_mask = np.zeros_like(background_mask)
        frame_result = {
            "lidar_index": frame["lidar_index"],
            "radar_index": frame["radar_index"],
            "labelled_object_count": len(frame["objects"]),
            "background_cell_count": background_cell_count,
            "spectrum_quality": {
                "flat_spectrum_cell_count": flat_cell_count,
                "flat_spectrum_fraction": (
                    float(flat_cell_count / background_cell_count)
                    if background_cell_count
                    else None
                ),
                "zero_power_flat_cell_count": int(
                    np.count_nonzero(background_flat & (peak_power == 0))
                ),
                "nonzero_flat_cell_count": int(
                    np.count_nonzero(background_flat & (peak_power != 0))
                ),
                "multi_bin_maximum_tie_cell_count": int(
                    np.count_nonzero(tied_maxima)
                ),
                "multi_bin_maximum_tie_fraction": (
                    float(np.count_nonzero(tied_maxima) / background_cell_count)
                    if background_cell_count
                    else None
                ),
                "first_bin_cell_count": first_bin_count,
                "first_bin_fraction": (
                    float(first_bin_count / background_cell_count)
                    if background_cell_count
                    else None
                ),
                "first_bin_cells_that_are_flat": flat_first_bin_count,
                "first_bin_cells_with_tied_maximum": int(
                    np.count_nonzero(first_bin_tied_maxima)
                ),
                "first_bin_fraction_explained_by_flat_spectra": (
                    float(flat_first_bin_count / first_bin_count)
                    if first_bin_count
                    else None
                ),
                "first_bin_fraction_explained_by_maximum_ties": (
                    float(
                        np.count_nonzero(first_bin_tied_maxima) / first_bin_count
                    )
                    if first_bin_count
                    else None
                ),
                "first_bin_fraction_after_excluding_flat_and_zero_power": (
                    float(
                        np.count_nonzero(
                            valid_background_mask & (doppler_indices == 0)
                        )
                        / np.count_nonzero(valid_background_mask)
                    )
                    if np.count_nonzero(valid_background_mask)
                    else None
                ),
                "first_bin_fraction_above_empirical_q90": (
                    float(np.count_nonzero(q90_mask & (doppler_indices == 0)) / np.count_nonzero(q90_mask))
                    if np.count_nonzero(q90_mask)
                    else None
                ),
                "empirical_peak_power_q90_nonflat": empirical_q90,
                "empirical_peak_power_q99_nonflat": empirical_q99,
                "power_threshold_note": (
                    "Empirical peak-power quantiles are selection diagnostics, "
                    "not a calibrated radar noise floor."
                ),
            },
            "selection_fits": {},
        }
        radar_xy_for_overlay = np.empty((0, 2), dtype=float)
        if (
            frame_position == 0
            and doppler_plot_path is not None
            and empirical_q90 is not None
        ):
            plot_points = _strongest_per_azimuth(
                q90_mask,
                peak_power,
                doppler_indices,
                doppler_axis,
                azimuth_axis_deg,
            )
            if plot_points:
                plot_path = Path(doppler_plot_path)
                harmonic_fit = _write_doppler_azimuth_svg(
                    plot_points, plot_path, power_threshold=empirical_q90
                )
                frame_result["strongest_per_azimuth_plot"] = {
                    "status": "written",
                    "path": str(plot_path),
                    "power_threshold": empirical_q90,
                    "selected_cell_count": len(plot_points),
                    "first_harmonic_least_squares": harmonic_fit,
                    "points": plot_points,
                }
            else:
                frame_result["strongest_per_azimuth_plot"] = {
                    "status": "no_cells_above_empirical_q90",
                    "path": None,
                    "power_threshold": empirical_q90,
                    "selected_cell_count": 0,
                    "points": [],
                }
        if background_power.size >= 30:
            for selection_name, quantile in (
                ("azimuth_balanced_top_10_percent", 0.90),
                ("azimuth_balanced_top_1_percent", 0.99),
            ):
                power_threshold = float(np.quantile(background_power, quantile))
                candidate_mask = (
                    valid_background_mask
                    & (peak_power >= power_threshold)
                )
                maximum_per_azimuth = max(
                    1,
                    maximum_candidates_per_frame // azimuth_axis.size,
                )
                candidate_indices = _azimuth_balanced_sample(
                    candidate_mask,
                    maximum_per_azimuth=maximum_per_azimuth,
                    seed=frame["lidar_index"] * 31 + int(quantile * 100),
                )

                range_indices, elevation_indices, azimuth_indices = np.unravel_index(
                    candidate_indices, peak_power.shape
                )
                if selection_name == "azimuth_balanced_top_1_percent":
                    x = (
                        range_axis[range_indices]
                        * np.cos(elevation_axis[elevation_indices])
                        * np.cos(azimuth_axis[azimuth_indices])
                    )
                    y = (
                        -range_axis[range_indices]
                        * np.cos(elevation_axis[elevation_indices])
                        * np.sin(azimuth_axis[azimuth_indices])
                    )
                    keep = np.arange(candidate_indices.size)
                    if keep.size > 2000:
                        keep = keep[:: int(math.ceil(keep.size / 2000))]
                    radar_xy_for_overlay = np.column_stack((x[keep], y[keep]))
                fit = _fit_static_doppler(
                    azimuth_axis[azimuth_indices],
                    doppler_values.ravel()[candidate_indices],
                    residual_threshold=residual_threshold,
                    seed=frame["lidar_index"] * 31 + int(quantile * 100),
                )
                fit["power_threshold"] = power_threshold
                fit["selection_quantile"] = quantile
                if candidate_indices.size:
                    selected_doppler_bins = doppler_indices.ravel()[
                        candidate_indices
                    ]
                    selected_histogram = np.bincount(
                        selected_doppler_bins, minlength=doppler_axis.size
                    )
                    fit["first_bin_fraction"] = float(
                        selected_histogram[0] / candidate_indices.size
                    )
                    fit["last_bin_fraction"] = float(
                        selected_histogram[-1] / candidate_indices.size
                    )
                    fit["outer_two_bin_fraction"] = float(
                        (
                            selected_histogram[:2].sum()
                            + selected_histogram[-2:].sum()
                        )
                        / candidate_indices.size
                    )
                else:
                    fit["first_bin_fraction"] = None
                    fit["last_bin_fraction"] = None
                    fit["outer_two_bin_fraction"] = None
                frame_result["selection_fits"][selection_name] = fit
                if (
                    selection_name == "azimuth_balanced_top_1_percent"
                    and fit.get("status") == "evaluated"
                ):
                    fit["overlay_candidate_count"] = int(radar_xy_for_overlay.shape[0])
                    fit["visual_inlier_fraction"] = fit["inlier_fraction"]

        frame_results.append(frame_result)
        if frame_position == 0 and overlay_path is not None:
            lidar_path = sequence_root / "os2-64" / (
                "os2-64_{:05d}.pcd".format(frame["lidar_index"])
            )
            if lidar_path.is_file():
                overlay_lidar = _read_ascii_pcd_xy(lidar_path)
                overlay_radar = radar_xy_for_overlay
        total_bytes_read += tensor_path.stat().st_size
        del tensor, mat, peak_power, doppler_indices, doppler_values

    summaries = {}
    for selection_name in (
        "azimuth_balanced_top_10_percent",
        "azimuth_balanced_top_1_percent",
    ):
        fits = [
            frame["selection_fits"][selection_name]
            for frame in frame_results
            if selection_name in frame.get("selection_fits", {})
            and frame["selection_fits"][selection_name].get("status") == "evaluated"
        ]
        if fits:
            summaries[selection_name] = {
                "valid_frame_count": len(fits),
                "median_inlier_fraction": float(
                    np.median([fit["inlier_fraction"] for fit in fits])
                ),
                "median_absolute_residual_native_units": float(
                    np.median(
                        [
                            fit["median_absolute_residual_native_units"]
                            for fit in fits
                        ]
                    )
                ),
                "median_ego_speed_amplitude_native_units": float(
                    np.median(
                        [fit["ego_speed_amplitude_native_units"] for fit in fits]
                    )
                ),
                "median_intercept_native_units": float(
                    np.median([fit["intercept_native_units"] for fit in fits])
                ),
                "doppler_edge_bin_fraction_quantiles": {
                    key: np.quantile(
                        [fit[key] for fit in fits], [0.1, 0.5, 0.9]
                    ).tolist()
                    for key in (
                        "first_bin_fraction",
                        "last_bin_fraction",
                        "outer_two_bin_fraction",
                    )
                },
                "inlier_fraction_quantiles": np.quantile(
                    [fit["inlier_fraction"] for fit in fits], [0.1, 0.5, 0.9]
                ).tolist(),
            }
        else:
            summaries[selection_name] = {"valid_frame_count": 0}

    calibration_path = sequence_root / "info_calib" / "calib_radar_lidar.txt"
    calibration_lines = calibration_path.read_text(encoding="utf-8").splitlines()
    calibration_fields = [
        field.strip().lower() for field in calibration_lines[0].split(",")
    ]
    has_rotation = any(
        token in " ".join(calibration_fields)
        for token in ("yaw", "rotation", "quaternion", "extrinsic", "matrix")
    )
    any_usable_fit = (
        summaries["azimuth_balanced_top_10_percent"]["valid_frame_count"] > 0
    )
    median_inlier_fraction = summaries[
        "azimuth_balanced_top_10_percent"
    ].get(
        "median_inlier_fraction"
    )
    partial_shape_pass = (
        any_usable_fit
        and median_inlier_fraction is not None
        and median_inlier_fraction >= 0.5
    )
    gate_result = (
        "static_pattern_partial_pass_absolute_check_blocked"
        if partial_shape_pass
        else "static_pattern_not_validated"
    )
    svg_path = None
    if overlay_path is not None:
        target = Path(overlay_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        if overlay_lidar.size and overlay_radar.size:
            _write_overlay_svg(
                overlay_lidar,
                overlay_radar,
                target,
                label_offset_xy=(offset_x, offset_y),
            )
            svg_path = str(target)

    return {
        "status": "diagnostic_only",
        "gate0_assessment": {
            "result": gate_result,
            "interpretation": (
                "A sinusoidal fit in native Doppler-axis units tests static-scene "
                "structure, but does not establish m/s scale or sign without an "
                "independent ego-motion reference."
                if partial_shape_pass
                else "The static-background Doppler pattern did not meet the "
                "exploratory shape-fit threshold; check point selection, axis "
                "convention, aliasing, and the sensor data before object scoring."
            ),
            "absolute_velocity_validation": "blocked_no_independent_ego_velocity_source_found",
            "moving_object_ground_truth": "unavailable_labels_contain_positions_not_velocity",
            "weather_generalization": "not_tested_single_normal_weather_sequence",
        },
        "sequence": sequence,
        "description": (
            (sequence_root / "description.txt").read_text(encoding="utf-8").strip()
            if (sequence_root / "description.txt").is_file()
            else None
        ),
        "requested_lidar_index_interval": [
            labels[0]["lidar_index"],
            labels[-1]["lidar_index"],
        ],
        "frames_requested": maximum_frames,
        "frames_processed": sum(
            frame.get("status") != "missing_tensor" for frame in frame_results
        ),
        "raw_tensor_bytes_read": total_bytes_read,
        "raw_tensors_deleted": False,
        "os2_label_timestamp_check": {
            "timestamps_checked": len(timestamp_differences),
            "timestamps_missing": timestamp_missing,
            "maximum_absolute_difference_seconds": (
                max(timestamp_differences) if timestamp_differences else None
            ),
            "tolerance_seconds": 1e-6,
        },
        "doppler_axis": {
            "bin_count": int(doppler_axis.size),
            "minimum_native_units": float(doppler_axis.min()),
            "maximum_native_units": float(doppler_axis.max()),
            "median_bin_spacing_native_units": bin_spacing,
            "units": "unverified; do not treat as m/s without independent confirmation",
            "aliasing": (
                "unresolved: local axis metadata supplies bin centers only; "
                "no PRF, chirp timing, carrier frequency, or unambiguous-speed "
                "configuration was found in the local sequence metadata."
            ),
        },
        "static_background_model": {
            "equation": "d_native = b0 + b_cos*cos(azimuth) + b_sin*sin(azimuth)",
            "estimator": "deterministic-seed RANSAC, 2 Doppler-bin residual threshold",
            "ransac_sampling": (
                "one point from each of three azimuth sectors; reject "
                "ill-conditioned samples (condition number > 100)"
            ),
            "candidate_policy": (
                "one peak Doppler value per range/elevation/azimuth cell; "
                "all labelled boxes expanded by the configured margin are excluded; "
                "eligible cells are sampled uniformly within azimuth bins to avoid "
                "global strongest-cell angular bias"
            ),
            "selection_comparison": summaries,
            "threshold_pass_rule": (
                "exploratory static-pattern pass requires median top-10%-power "
                "inlier fraction >= 0.50; this does not establish absolute m/s "
                "scale, sign, or correct ego-motion compensation"
            ),
        },
        "object_motion_assessment": {
            "ground_truth_moving_object_count": None,
            "reason_unavailable": (
                "Sequence labels contain box positions but no object velocity; "
                "finite differences of sensor-relative box centers mix object "
                "motion with ego motion. No independent ego-velocity reference "
                "was found locally."
            ),
            "gate1_object_results_should_be_deferred": True,
            "top_power_selection_note": (
                "The existing Gate 1 statistic is the median Doppler of up to "
                "20 strongest spatial cells inside each box, not a global top-1% "
                "selection and not the strongest single cell. The Gate 1 rerun "
                "should report both strongest-cell and top-20-cell estimates."
            ),
        },
        "calibration": {
            "file": str(calibration_path),
            "header_fields": calibration_fields,
            "radar_minus_lidar_frame_index": frame_difference,
            "label_xy_offset_m": [offset_x, offset_y],
            "full_rotation_or_extrinsic_found": has_rotation,
            "status": (
                "full_extrinsic_not_present_in_sequence_calibration_file"
                if not has_rotation
                else "rotation_terms_present_review_required"
            ),
            "overlay_path": svg_path,
            "overlay_caveat": (
                "The overlay applies only the label XY offset and assumes axis "
                "compatibility; it is a visual diagnostic, not a calibrated transform."
            ),
        },
        "frame_results": frame_results,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, help="K-Radar root containing resources and sequence folders")
    parser.add_argument("--sequence", default="1")
    parser.add_argument("--start-lidar-index", type=int, default=1)
    parser.add_argument("--max-frames", type=int, default=40)
    parser.add_argument("--roi-margin-m", type=float, default=1.0)
    parser.add_argument("--background-min-range-m", type=float, default=5.0)
    parser.add_argument("--maximum-candidates-per-frame", type=int, default=5000)
    parser.add_argument("--overlay", help="Optional SVG path for a first-frame top-down diagnostic")
    parser.add_argument(
        "--doppler-plot",
        help="Optional SVG Doppler-versus-azimuth plot for strongest cells in the first frame",
    )
    parser.add_argument("--output", help="Optional JSON report path")
    arguments = parser.parse_args(argv)
    report = run_kradar_physics_gate(
        arguments.root,
        sequence=arguments.sequence,
        start_lidar_index=arguments.start_lidar_index,
        maximum_frames=arguments.max_frames,
        roi_margin_m=arguments.roi_margin_m,
        background_min_range_m=arguments.background_min_range_m,
        maximum_candidates_per_frame=arguments.maximum_candidates_per_frame,
        overlay_path=arguments.overlay,
        doppler_plot_path=arguments.doppler_plot,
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
