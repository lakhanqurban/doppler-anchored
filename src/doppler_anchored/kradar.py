"""K-Radar DRAE tensor reader and Doppler-preserving sparse extraction."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from scipy.io import loadmat

from .association import RadarReturn


@dataclass(frozen=True)
class KRadarAxes:
    """Physical bin centers from K-Radar's distributed metadata files."""

    range_m: np.ndarray
    azimuth_rad: np.ndarray
    elevation_rad: np.ndarray
    doppler_mps: np.ndarray

    def __post_init__(self) -> None:
        for name, values in (
            ("range_m", self.range_m),
            ("azimuth_rad", self.azimuth_rad),
            ("elevation_rad", self.elevation_rad),
            ("doppler_mps", self.doppler_mps),
        ):
            array = np.asarray(values)
            if array.ndim != 1 or array.size == 0:
                raise ValueError("{} must be a non-empty 1D array".format(name))
            if not np.all(np.isfinite(array)):
                raise ValueError("{} must contain only finite values".format(name))
            if array.size > 1 and not np.all(np.diff(array) > 0):
                raise ValueError("{} must be strictly increasing".format(name))
        if np.any(np.asarray(self.range_m) < 0):
            raise ValueError("range_m values must be non-negative")


def load_kradar_axes(
    info_arr_path: str,
    doppler_path: str,
    *,
    doppler_scale_to_mps: float,
) -> KRadarAxes:
    """Load K-Radar bin centers, explicitly converting Doppler values to m/s.

    The scale is required because the public source identifies ``arr_doppler``
    as physical Doppler values but does not state its unit in the loader code.
    """
    if not math.isfinite(doppler_scale_to_mps) or doppler_scale_to_mps <= 0:
        raise ValueError("doppler_scale_to_mps must be finite and greater than zero")
    info = loadmat(info_arr_path)
    doppler = loadmat(doppler_path)
    required_info = ("arrRange", "arrAzimuth", "arrElevation")
    missing = [key for key in required_info if key not in info]
    if missing:
        raise ValueError(
            "K-Radar info_arr.mat is missing: {}".format(", ".join(missing))
        )
    if "arr_doppler" not in doppler:
        raise ValueError("K-Radar arr_doppler.mat is missing arr_doppler")

    return KRadarAxes(
        range_m=np.asarray(info["arrRange"], dtype=float).reshape(-1),
        azimuth_rad=np.deg2rad(
            np.asarray(info["arrAzimuth"], dtype=float).reshape(-1)
        ),
        elevation_rad=np.deg2rad(
            np.asarray(info["arrElevation"], dtype=float).reshape(-1)
        ),
        doppler_mps=(
            np.asarray(doppler["arr_doppler"], dtype=float).reshape(-1)
            * doppler_scale_to_mps
        ),
    )


def read_kradar_tensor_mat(
    tensor_path: str,
    axes: KRadarAxes,
    *,
    timestamp_seconds: float,
    frame_id: str,
    sigma_mps: float,
    min_power: float,
    doppler_sign: int = 1,
    ego_motion_compensated: bool = False,
    max_returns: Optional[int] = None,
) -> Tuple[RadarReturn, ...]:
    """Extract one strongest Doppler cell per range/elevation/azimuth cell.

    The official K-Radar MATLAB data stores the tensor as ``arrDREA`` with
    dimensions (Doppler, range, elevation, azimuth). A return is retained only
    when its strongest-Doppler power is strictly greater than ``min_power``.
    ``max_returns`` optionally keeps only the highest-power retained cells.

    Positions are returned in K-Radar radar coordinates: x forward, y right,
    z up; positive azimuth follows the official convention
    ``azimuth = atan2(-y, x)``. Doppler sign is explicit because it must match
    the sign convention chosen by the consuming pipeline.
    """
    if not math.isfinite(timestamp_seconds):
        raise ValueError("timestamp_seconds must be finite")
    if not frame_id.strip():
        raise ValueError("frame_id must not be empty")
    if not math.isfinite(sigma_mps) or sigma_mps <= 0:
        raise ValueError("sigma_mps must be finite and greater than zero")
    if not math.isfinite(min_power):
        raise ValueError("min_power must be finite")
    if doppler_sign not in (-1, 1):
        raise ValueError("doppler_sign must be either -1 or 1")
    if not isinstance(ego_motion_compensated, bool):
        raise ValueError("ego_motion_compensated must be a bool")
    if max_returns is not None and max_returns < 1:
        raise ValueError("max_returns must be at least one when provided")

    mat = loadmat(tensor_path)
    if "arrDREA" not in mat:
        raise ValueError(
            "K-Radar tensor MAT file is missing arrDREA: {}".format(tensor_path)
        )

    tensor = np.asarray(mat["arrDREA"])
    expected_shape = (
        len(axes.doppler_mps),
        len(axes.range_m),
        len(axes.elevation_rad),
        len(axes.azimuth_rad),
    )
    if tensor.shape != expected_shape:
        raise ValueError(
            "arrDREA shape {} does not match expected DREA axes {}".format(
                tensor.shape, expected_shape
            )
        )
    for doppler_slice in tensor:
        if not np.all(np.isfinite(doppler_slice)):
            raise ValueError("arrDREA must contain only finite power values")

    doppler_indices = np.argmax(tensor, axis=0)
    peak_power = np.max(tensor, axis=0)
    usable_range = np.asarray(axes.range_m) > 0
    retained = np.argwhere((peak_power > min_power) & usable_range[:, None, None])
    if max_returns is not None and retained.shape[0] > max_returns:
        retained_power = peak_power[tuple(retained.T)]
        selected = np.argpartition(retained_power, -max_returns)[-max_returns:]
        retained = retained[selected]

    output = []
    for range_index, elevation_index, azimuth_index in retained:
        range_m = float(axes.range_m[range_index])
        elevation = float(axes.elevation_rad[elevation_index])
        azimuth = float(axes.azimuth_rad[azimuth_index])
        doppler_index = int(
            doppler_indices[range_index, elevation_index, azimuth_index]
        )
        radial_velocity = doppler_sign * float(axes.doppler_mps[doppler_index])
        horizontal_range = range_m * math.cos(elevation)
        output.append(
            RadarReturn(
                position_xyz_m=(
                    horizontal_range * math.cos(azimuth),
                    -horizontal_range * math.sin(azimuth),
                    range_m * math.sin(elevation),
                ),
                measured_radial_velocity_mps=radial_velocity,
                sigma_mps=sigma_mps,
                timestamp_seconds=timestamp_seconds,
                frame_id=frame_id,
                ego_motion_compensated=ego_motion_compensated,
            )
        )

    return tuple(output)
