"""Per-track orchestration for the sensor-independent integrity monitor."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

from .association import RadarReturn, Track, TrackMotionEvidence, evaluate_track_motion
from .monitor import combine_integrity_robustness
from .radial_velocity import Vector3


@dataclass(frozen=True)
class TrackIntegrityEvidence:
    """Per-frame evidence before temporal filtering."""

    motion: TrackMotionEvidence
    absence_probability: Optional[float]
    robustness: float


def evaluate_track_integrity(
    track: Track,
    ego_velocity_xyz_mps: Vector3,
    radar_returns: Tuple[RadarReturn, ...],
    *,
    doppler_threshold: float,
    absence_probability: Optional[float],
    absence_threshold: float,
    margin_m: float = 0.0,
    doppler_sign: int = 1,
) -> TrackIntegrityEvidence:
    """Compute one track's motion evidence and combined per-frame score.

    The caller supplies the calibrated probability that no radar return would
    be observed for this track. Estimating that probability is dataset-specific
    and must account for visibility and radar coverage.
    """
    motion = evaluate_track_motion(
        track,
        ego_velocity_xyz_mps,
        radar_returns,
        margin_m=margin_m,
        doppler_sign=doppler_sign,
    )
    robustness = combine_integrity_robustness(
        normalized_doppler_residual=motion.median_normalized_residual,
        doppler_threshold=doppler_threshold,
        absence_probability=absence_probability,
        absence_threshold=absence_threshold,
    )
    return TrackIntegrityEvidence(
        motion=motion,
        absence_probability=absence_probability,
        robustness=robustness,
    )
