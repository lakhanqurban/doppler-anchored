"""Rigid sensor-frame transforms for tracks and radar returns."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple

from .association import RadarReturn, Track
from .radial_velocity import Vector3

Matrix3 = Tuple[Vector3, Vector3, Vector3]
QuaternionWXYZ = Tuple[float, float, float, float]


def _validate_rotation(rotation: Matrix3) -> None:
    if len(rotation) != 3 or any(len(row) != 3 for row in rotation):
        raise ValueError("rotation must be a 3 by 3 matrix")
    if any(not math.isfinite(value) for row in rotation for value in row):
        raise ValueError("rotation must contain only finite values")
    tolerance = 1e-6
    for row_index in range(3):
        for column_index in range(3):
            dot = sum(
                rotation[row_index][axis] * rotation[column_index][axis]
                for axis in range(3)
            )
            expected = 1.0 if row_index == column_index else 0.0
            if abs(dot - expected) > tolerance:
                raise ValueError("rotation must be orthonormal")
    determinant = (
        rotation[0][0]
        * (rotation[1][1] * rotation[2][2] - rotation[1][2] * rotation[2][1])
        - rotation[0][1]
        * (rotation[1][0] * rotation[2][2] - rotation[1][2] * rotation[2][0])
        + rotation[0][2]
        * (rotation[1][0] * rotation[2][1] - rotation[1][1] * rotation[2][0])
    )
    if abs(determinant - 1.0) > tolerance:
        raise ValueError("rotation must be right-handed with determinant +1")


def _rotate(rotation: Matrix3, vector: Vector3) -> Vector3:
    return (
        sum(rotation[0][column] * vector[column] for column in range(3)),
        sum(rotation[1][column] * vector[column] for column in range(3)),
        sum(rotation[2][column] * vector[column] for column in range(3)),
    )


def _transpose(rotation: Matrix3) -> Matrix3:
    return (
        (rotation[0][0], rotation[1][0], rotation[2][0]),
        (rotation[0][1], rotation[1][1], rotation[2][1]),
        (rotation[0][2], rotation[1][2], rotation[2][2]),
    )


def _multiply(first: Matrix3, second: Matrix3) -> Matrix3:
    return (
        (
            _dot_row_column(first, 0, second, 0),
            _dot_row_column(first, 0, second, 1),
            _dot_row_column(first, 0, second, 2),
        ),
        (
            _dot_row_column(first, 1, second, 0),
            _dot_row_column(first, 1, second, 1),
            _dot_row_column(first, 1, second, 2),
        ),
        (
            _dot_row_column(first, 2, second, 0),
            _dot_row_column(first, 2, second, 1),
            _dot_row_column(first, 2, second, 2),
        ),
    )


def _dot_row_column(
    first: Matrix3, row: int, second: Matrix3, column: int
) -> float:
    return sum(first[row][axis] * second[axis][column] for axis in range(3))


def _track_orientation(track: Track) -> Matrix3:
    if track.orientation_matrix is not None:
        return track.orientation_matrix
    cosine = math.cos(track.yaw_rad)
    sine = math.sin(track.yaw_rad)
    return (
        (cosine, -sine, 0.0),
        (sine, cosine, 0.0),
        (0.0, 0.0, 1.0),
    )


@dataclass(frozen=True)
class RigidTransform:
    """Transform coordinates from ``source_frame`` into ``target_frame``."""

    rotation: Matrix3
    translation_m: Vector3
    source_frame: str
    target_frame: str

    def __post_init__(self) -> None:
        _validate_rotation(self.rotation)
        if len(self.translation_m) != 3 or any(
            not math.isfinite(value) for value in self.translation_m
        ):
            raise ValueError("translation_m must contain three finite values")
        if not self.source_frame.strip() or not self.target_frame.strip():
            raise ValueError("source_frame and target_frame must not be empty")

    @classmethod
    def identity(cls, frame_id: str) -> "RigidTransform":
        return cls(
            rotation=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
            translation_m=(0.0, 0.0, 0.0),
            source_frame=frame_id,
            target_frame=frame_id,
        )

    @classmethod
    def from_quaternion_translation(
        cls,
        quaternion_wxyz: QuaternionWXYZ,
        translation_m: Vector3,
        *,
        source_frame: str,
        target_frame: str,
    ) -> "RigidTransform":
        """Create a transform from a normalized w,x,y,z quaternion."""
        if len(quaternion_wxyz) != 4 or any(
            not math.isfinite(value) for value in quaternion_wxyz
        ):
            raise ValueError("quaternion_wxyz must contain four finite values")
        norm = math.sqrt(sum(value * value for value in quaternion_wxyz))
        if norm == 0:
            raise ValueError("quaternion_wxyz must be non-zero")
        w, x, y, z = (value / norm for value in quaternion_wxyz)
        rotation = (
            (
                1 - 2 * (y * y + z * z),
                2 * (x * y - z * w),
                2 * (x * z + y * w),
            ),
            (
                2 * (x * y + z * w),
                1 - 2 * (x * x + z * z),
                2 * (y * z - x * w),
            ),
            (
                2 * (x * z - y * w),
                2 * (y * z + x * w),
                1 - 2 * (x * x + y * y),
            ),
        )
        return cls(
            rotation=rotation,
            translation_m=translation_m,
            source_frame=source_frame,
            target_frame=target_frame,
        )

    @classmethod
    def from_nuscenes_records(
        cls,
        calibrated_sensor: Dict[str, object],
        ego_pose: Dict[str, object],
        *,
        sensor_frame: str,
        ego_frame: str = "ego",
        global_frame: str = "global",
    ) -> "RigidTransform":
        """Build sensor-to-global transform from nuScenes metadata records."""
        sensor_to_ego = cls.from_quaternion_translation(
            _record_quaternion(calibrated_sensor),
            _record_translation(calibrated_sensor),
            source_frame=sensor_frame,
            target_frame=ego_frame,
        )
        ego_to_global = cls.from_quaternion_translation(
            _record_quaternion(ego_pose),
            _record_translation(ego_pose),
            source_frame=ego_frame,
            target_frame=global_frame,
        )
        return sensor_to_ego.then(ego_to_global)

    def transform_vector(self, vector: Vector3) -> Vector3:
        """Rotate a vector without applying translation."""
        return _rotate(self.rotation, vector)

    def transform_point(self, point: Vector3) -> Vector3:
        """Rotate and translate a point."""
        rotated = self.transform_vector(point)
        return (
            rotated[0] + self.translation_m[0],
            rotated[1] + self.translation_m[1],
            rotated[2] + self.translation_m[2],
        )

    def inverse(self) -> "RigidTransform":
        """Return the inverse transform."""
        inverse_rotation = _transpose(self.rotation)
        inverse_translation = _rotate(
            inverse_rotation,
            (
                -self.translation_m[0],
                -self.translation_m[1],
                -self.translation_m[2],
            ),
        )
        return RigidTransform(
            rotation=inverse_rotation,
            translation_m=inverse_translation,
            source_frame=self.target_frame,
            target_frame=self.source_frame,
        )

    def then(self, next_transform: "RigidTransform") -> "RigidTransform":
        """Compose with a transform whose source is this transform's target."""
        if self.target_frame != next_transform.source_frame:
            raise ValueError(
                "cannot compose {}->{} with {}->{}".format(
                    self.source_frame,
                    self.target_frame,
                    next_transform.source_frame,
                    next_transform.target_frame,
                )
            )
        rotation = _multiply(next_transform.rotation, self.rotation)
        rotated_translation = _rotate(
            next_transform.rotation, self.translation_m
        )
        translation = (
            rotated_translation[0] + next_transform.translation_m[0],
            rotated_translation[1] + next_transform.translation_m[1],
            rotated_translation[2] + next_transform.translation_m[2],
        )
        return RigidTransform(
            rotation=rotation,
            translation_m=translation,
            source_frame=self.source_frame,
            target_frame=next_transform.target_frame,
        )

    def transform_track(self, track: Track) -> Track:
        """Transform track position, velocity, and complete box orientation."""
        if track.frame_id != self.source_frame:
            raise ValueError(
                "track frame {} does not match transform source {}".format(
                    track.frame_id, self.source_frame
                )
            )
        orientation = _multiply(self.rotation, _track_orientation(track))
        forward = (orientation[0][0], orientation[1][0], orientation[2][0])
        yaw = math.atan2(forward[1], forward[0])
        return Track(
            track_id=track.track_id,
            center_xyz_m=self.transform_point(track.center_xyz_m),
            dimensions_xyz_m=track.dimensions_xyz_m,
            yaw_rad=yaw,
            velocity_xyz_mps=self.transform_vector(track.velocity_xyz_mps),
            timestamp_seconds=track.timestamp_seconds,
            frame_id=self.target_frame,
            orientation_matrix=orientation,
        )

    def transform_radar_return(self, radar_return: RadarReturn) -> RadarReturn:
        """Transform radar return position; radial speed is rotation invariant."""
        if radar_return.frame_id != self.source_frame:
            raise ValueError(
                "radar-return frame {} does not match transform source {}".format(
                    radar_return.frame_id, self.source_frame
                )
            )
        return RadarReturn(
            position_xyz_m=self.transform_point(radar_return.position_xyz_m),
            measured_radial_velocity_mps=radar_return.measured_radial_velocity_mps,
            sigma_mps=radar_return.sigma_mps,
            timestamp_seconds=radar_return.timestamp_seconds,
            frame_id=self.target_frame,
            ego_motion_compensated=radar_return.ego_motion_compensated,
        )


def _record_quaternion(record: Dict[str, object]) -> QuaternionWXYZ:
    value = _record_values(record, "rotation", 4)
    return value[0], value[1], value[2], value[3]


def _record_translation(record: Dict[str, object]) -> Vector3:
    value = _record_values(record, "translation", 3)
    return value[0], value[1], value[2]


def _record_values(record: Dict[str, object], key: str, expected_length: int):
    value = record.get(key)
    if not isinstance(value, (list, tuple)) or len(value) != expected_length:
        raise ValueError(
            "nuScenes record field {!r} must contain {} values".format(
                key, expected_length
            )
        )
    converted = tuple(float(component) for component in value)
    if any(not math.isfinite(component) for component in converted):
        raise ValueError(
            "nuScenes record field {!r} must contain finite values".format(key)
        )
    return converted
