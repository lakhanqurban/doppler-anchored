"""Frame-agnostic 3D box association and track-level Doppler evidence."""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import median
from typing import Optional, Tuple

from .radial_velocity import Vector3, normalized_residual, predict_radial_velocity

_TIMESTAMP_TOLERANCE_SECONDS = 1e-6


def _validate_vector(name: str, vector: Vector3) -> None:
    if len(vector) != 3 or not all(math.isfinite(value) for value in vector):
        raise ValueError("{} must contain exactly three finite values".format(name))


@dataclass(frozen=True)
class Track:
    """Oriented 3D track box and velocity in one documented sensor frame."""

    track_id: str
    center_xyz_m: Vector3
    dimensions_xyz_m: Vector3
    yaw_rad: float
    velocity_xyz_mps: Vector3
    timestamp_seconds: float
    frame_id: str
    orientation_matrix: Optional[Tuple[Vector3, Vector3, Vector3]] = None

    def __post_init__(self) -> None:
        if not self.track_id.strip():
            raise ValueError("track_id must not be empty")
        if not self.frame_id.strip():
            raise ValueError("frame_id must not be empty")
        _validate_vector("center_xyz_m", self.center_xyz_m)
        _validate_vector("dimensions_xyz_m", self.dimensions_xyz_m)
        _validate_vector("velocity_xyz_mps", self.velocity_xyz_mps)
        if any(size <= 0 for size in self.dimensions_xyz_m):
            raise ValueError("track dimensions must be greater than zero")
        if not math.isfinite(self.yaw_rad):
            raise ValueError("yaw_rad must be finite")
        if not math.isfinite(self.timestamp_seconds):
            raise ValueError("timestamp_seconds must be finite")
        if self.orientation_matrix is not None:
            _validate_rotation_matrix(self.orientation_matrix)


@dataclass(frozen=True)
class RadarReturn:
    """One radar return with signed radial velocity and its uncertainty.

    If ``ego_motion_compensated`` is true, the measured radial speed is in the
    object/ground-motion reference and the monitor does not subtract ego
    velocity again. Otherwise it is relative to the moving radar sensor.
    """

    position_xyz_m: Vector3
    measured_radial_velocity_mps: float
    sigma_mps: float
    timestamp_seconds: float
    frame_id: str
    ego_motion_compensated: bool = False
    invalid_state: Optional[int] = None
    dyn_prop: Optional[int] = None
    ambig_state: Optional[int] = None

    def __post_init__(self) -> None:
        if not self.frame_id.strip():
            raise ValueError("frame_id must not be empty")
        _validate_vector("position_xyz_m", self.position_xyz_m)
        if not math.isfinite(self.measured_radial_velocity_mps):
            raise ValueError("measured_radial_velocity_mps must be finite")
        if not math.isfinite(self.sigma_mps) or self.sigma_mps <= 0:
            raise ValueError("sigma_mps must be finite and greater than zero")
        if not math.isfinite(self.timestamp_seconds):
            raise ValueError("timestamp_seconds must be finite")
        if not isinstance(self.ego_motion_compensated, bool):
            raise ValueError("ego_motion_compensated must be a bool")


@dataclass(frozen=True)
class TrackMotionEvidence:
    """Associated return count and robust normalized Doppler residual."""

    track_id: str
    associated_return_count: int
    median_normalized_residual: Optional[float]


def associate_radar_returns(
    track: Track,
    radar_returns: Tuple[RadarReturn, ...],
    *,
    margin_m: float = 0.0,
) -> Tuple[RadarReturn, ...]:
    """Select returns inside a track's yaw-oriented 3D box.

    Inputs must already be transformed into the same named frame and synchronized
    to within one microsecond. ``margin_m`` expands each half-dimension
    symmetrically.
    """
    if not math.isfinite(margin_m) or margin_m < 0:
        raise ValueError("margin_m must be finite and non-negative")
    for radar_return in radar_returns:
        if radar_return.frame_id != track.frame_id:
            raise ValueError("track and radar return must use the same frame_id")
        if (
            abs(radar_return.timestamp_seconds - track.timestamp_seconds)
            > _TIMESTAMP_TOLERANCE_SECONDS
        ):
            raise ValueError(
                "track and radar return timestamps must be synchronized; "
                "transform or predict the track to the radar timestamp first"
            )

    if track.orientation_matrix is None:
        cosine = math.cos(track.yaw_rad)
        sine = math.sin(track.yaw_rad)
        rotation = (
            (cosine, sine, 0.0),
            (-sine, cosine, 0.0),
            (0.0, 0.0, 1.0),
        )
    else:
        rotation = tuple(
            tuple(track.orientation_matrix[column][row] for column in range(3))
            for row in range(3)
        )
    half_x, half_y, half_z = (size / 2 + margin_m for size in track.dimensions_xyz_m)
    associated = []

    for radar_return in radar_returns:
        dx = radar_return.position_xyz_m[0] - track.center_xyz_m[0]
        dy = radar_return.position_xyz_m[1] - track.center_xyz_m[1]
        dz = radar_return.position_xyz_m[2] - track.center_xyz_m[2]
        local_x, local_y, local_z = tuple(
            sum(rotation[row][axis] * (dx, dy, dz)[axis] for axis in range(3))
            for row in range(3)
        )
        if abs(local_x) <= half_x and abs(local_y) <= half_y and abs(local_z) <= half_z:
            associated.append(radar_return)

    return tuple(associated)


def evaluate_track_motion(
    track: Track,
    ego_velocity_xyz_mps: Vector3,
    radar_returns: Tuple[RadarReturn, ...],
    *,
    margin_m: float = 0.0,
    doppler_sign: int = 1,
) -> TrackMotionEvidence:
    """Associate radar returns and summarize their normalized Doppler residuals.

    A track with no associated returns is explicitly marked unobservable by
    returning ``median_normalized_residual=None``; this is not itself an alarm.
    Track and ego velocities must be expressed in the same radar-frame axes as
    each return. Ego velocity is subtracted only for uncompensated returns.
    """
    _validate_vector("ego_velocity_xyz_mps", ego_velocity_xyz_mps)
    associated = associate_radar_returns(track, radar_returns, margin_m=margin_m)
    residuals = []
    for radar_return in associated:
        ego_velocity = (
            (0.0, 0.0, 0.0)
            if radar_return.ego_motion_compensated
            else ego_velocity_xyz_mps
        )
        predicted = predict_radial_velocity(
            radar_return.position_xyz_m,
            track.velocity_xyz_mps,
            ego_velocity,
            doppler_sign=doppler_sign,
        )
        residuals.append(
            normalized_residual(
                radar_return.measured_radial_velocity_mps,
                predicted,
                radar_return.sigma_mps,
            )
        )

    return TrackMotionEvidence(
        track_id=track.track_id,
        associated_return_count=len(associated),
        median_normalized_residual=median(residuals) if residuals else None,
    )


def _validate_rotation_matrix(matrix: Tuple[Vector3, Vector3, Vector3]) -> None:
    if len(matrix) != 3 or any(len(row) != 3 for row in matrix):
        raise ValueError("orientation_matrix must be a 3 by 3 matrix")
    if any(not math.isfinite(value) for row in matrix for value in row):
        raise ValueError("orientation_matrix must contain only finite values")
    tolerance = 1e-6
    for row_index in range(3):
        for column_index in range(3):
            dot = sum(
                matrix[row_index][axis] * matrix[column_index][axis]
                for axis in range(3)
            )
            expected = 1.0 if row_index == column_index else 0.0
            if abs(dot - expected) > tolerance:
                raise ValueError("orientation_matrix must be orthonormal")
    determinant = (
        matrix[0][0] * (matrix[1][1] * matrix[2][2] - matrix[1][2] * matrix[2][1])
        - matrix[0][1] * (matrix[1][0] * matrix[2][2] - matrix[1][2] * matrix[2][0])
        + matrix[0][2] * (matrix[1][0] * matrix[2][1] - matrix[1][1] * matrix[2][0])
    )
    if abs(determinant - 1.0) > tolerance:
        raise ValueError("orientation_matrix must be right-handed")
