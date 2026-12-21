"""Frame-explicit radial-velocity predictions and normalized residuals."""

from __future__ import annotations

import math
from typing import Tuple

Vector3 = Tuple[float, float, float]


def _validate_vector(name: str, vector: Vector3) -> None:
    if len(vector) != 3 or not all(math.isfinite(value) for value in vector):
        raise ValueError(f"{name} must contain exactly three finite values")


def predict_radial_velocity(
    position_radar_m: Vector3,
    object_velocity_radar_mps: Vector3,
    ego_velocity_radar_mps: Vector3,
    *,
    doppler_sign: int = 1,
) -> float:
    """Predict signed radial velocity from vectors expressed in the radar frame.

    ``position_radar_m`` points from the radar origin to the object. Both
    velocities must use the same radar-frame axes and timestamp. The default
    sign is positive for a receding object; set ``doppler_sign=-1`` if the
    measurement source uses the opposite convention.
    """
    _validate_vector("position_radar_m", position_radar_m)
    _validate_vector("object_velocity_radar_mps", object_velocity_radar_mps)
    _validate_vector("ego_velocity_radar_mps", ego_velocity_radar_mps)
    if doppler_sign not in (-1, 1):
        raise ValueError("doppler_sign must be either -1 or 1")

    distance = math.sqrt(sum(component * component for component in position_radar_m))
    if distance == 0:
        raise ValueError("position_radar_m must be non-zero")

    relative_velocity = tuple(
        object_component - ego_component
        for object_component, ego_component in zip(
            object_velocity_radar_mps, ego_velocity_radar_mps
        )
    )
    return doppler_sign * sum(
        velocity * position / distance
        for velocity, position in zip(relative_velocity, position_radar_m)
    )


def normalized_residual(
    measured_radial_velocity_mps: float,
    predicted_radial_velocity_mps: float,
    sigma_mps: float,
) -> float:
    """Return measured-minus-predicted radial velocity in standard deviations."""
    values = (
        measured_radial_velocity_mps,
        predicted_radial_velocity_mps,
        sigma_mps,
    )
    if not all(math.isfinite(value) for value in values):
        raise ValueError("velocities and sigma must be finite")
    if sigma_mps <= 0:
        raise ValueError("sigma_mps must be greater than zero")
    return (
        measured_radial_velocity_mps - predicted_radial_velocity_mps
    ) / sigma_mps
