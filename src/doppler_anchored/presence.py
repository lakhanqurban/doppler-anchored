"""Empirical radar-presence calibration with observable track geometry."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple


_RANGE_BINS: Tuple[Tuple[str, float, Optional[float]], ...] = (
    ("0-30m", 0.0, 30.0),
    ("30-50m", 30.0, 50.0),
    (">50m", 50.0, None),
)

_WIDTH_BINS: Tuple[Tuple[str, float, Optional[float]], ...] = (
    ("narrow", 0.0, 2.0),
    ("wide", 2.0, None),
)

_AZIMUTH_BINS: Tuple[Tuple[str, float, Optional[float]], ...] = (
    ("near_boresight", 0.0, math.radians(20.0)),
    ("off_axis", math.radians(20.0), None),
)

_CountKey = Tuple[str, ...]


@dataclass(frozen=True)
class PresenceObservation:
    """Whether an annotated object had any associated radar return."""

    range_m: float
    has_return: bool
    vehicle_class: str = "unknown"
    projected_width_m: float = 2.0
    radar_azimuth_rad: float = 0.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.range_m) or self.range_m < 0:
            raise ValueError("range_m must be finite and non-negative")
        if not isinstance(self.has_return, bool):
            raise ValueError("has_return must be a bool")
        if not self.vehicle_class.strip():
            raise ValueError("vehicle_class must not be empty")
        if not math.isfinite(self.projected_width_m) or self.projected_width_m <= 0:
            raise ValueError("projected_width_m must be finite and positive")
        if not math.isfinite(self.radar_azimuth_rad) or abs(self.radar_azimuth_rad) > math.pi:
            raise ValueError("radar_azimuth_rad must be finite and within [-pi, pi]")


class RangeBinnedPresenceModel:
    """Hierarchical Beta-binomial absence estimates over range and geometry.

    The model backs off from range/class/projected-width/azimuth cells to
    coarser observed cells when calibration data are sparse. Unseen cells with
    no supported range-level estimate remain unavailable.
    """

    def __init__(
        self,
        *,
        prior_alpha: float = 1.0,
        prior_beta: float = 1.0,
        minimum_cell_observations: int = 1,
        use_geometry: bool = True,
    ) -> None:
        if not math.isfinite(prior_alpha) or prior_alpha <= 0:
            raise ValueError("prior_alpha must be finite and positive")
        if not math.isfinite(prior_beta) or prior_beta <= 0:
            raise ValueError("prior_beta must be finite and positive")
        if minimum_cell_observations < 1:
            raise ValueError("minimum_cell_observations must be positive")
        self._prior_alpha = prior_alpha
        self._prior_beta = prior_beta
        self._minimum_cell_observations = minimum_cell_observations
        self._use_geometry = use_geometry
        self._counts: Dict[_CountKey, Tuple[int, int]] = {}

    @staticmethod
    def range_bin(range_m: float) -> str:
        if not math.isfinite(range_m) or range_m < 0:
            raise ValueError("range_m must be finite and non-negative")
        for name, lower, upper in _RANGE_BINS:
            if range_m >= lower and (upper is None or range_m <= upper):
                return name
        raise ValueError("range_m does not fall into a configured range bin")

    @staticmethod
    def projected_width_bin(projected_width_m: float) -> str:
        if not math.isfinite(projected_width_m) or projected_width_m <= 0:
            raise ValueError("projected_width_m must be finite and positive")
        for name, lower, upper in _WIDTH_BINS:
            if projected_width_m >= lower and (
                upper is None or projected_width_m <= upper
            ):
                return name
        raise ValueError("projected_width_m does not fall into a configured bin")

    @staticmethod
    def azimuth_bin(radar_azimuth_rad: float) -> str:
        if not math.isfinite(radar_azimuth_rad) or abs(radar_azimuth_rad) > math.pi:
            raise ValueError("radar_azimuth_rad must be finite and within [-pi, pi]")
        absolute_azimuth = abs(radar_azimuth_rad)
        for name, lower, upper in _AZIMUTH_BINS:
            if absolute_azimuth >= lower and (
                upper is None or absolute_azimuth <= upper
            ):
                return name
        raise ValueError("radar_azimuth_rad does not fall into a configured bin")

    def _keys(
        self,
        range_m: float,
        vehicle_class: str,
        projected_width_m: float,
        radar_azimuth_rad: float,
    ) -> Tuple[_CountKey, ...]:
        range_key = self.range_bin(range_m)
        keys: List[_CountKey] = [("range", range_key)]
        if not self._use_geometry:
            return tuple(keys)
        class_key = vehicle_class.strip()
        width_key = self.projected_width_bin(projected_width_m)
        azimuth_key = self.azimuth_bin(radar_azimuth_rad)
        keys.extend(
            (
                ("range_class", range_key, class_key),
                ("range_class_width", range_key, class_key, width_key),
                (
                    "range_class_width_azimuth",
                    range_key,
                    class_key,
                    width_key,
                    azimuth_key,
                ),
            )
        )
        return tuple(reversed(keys))

    def fit(self, observations: Iterable[PresenceObservation]) -> None:
        """Fit counts from calibration observations, replacing prior counts."""
        counts: Dict[_CountKey, Tuple[int, int]] = {}
        for observation in observations:
            if not isinstance(observation, PresenceObservation):
                raise ValueError("observations must contain PresenceObservation values")
            for key in self._keys(
                observation.range_m,
                observation.vehicle_class,
                observation.projected_width_m,
                observation.radar_azimuth_rad,
            ):
                total, absent = counts.get(key, (0, 0))
                counts[key] = (total + 1, absent + int(not observation.has_return))
        self._counts = counts

    def absence_probability(
        self,
        range_m: float,
        *,
        vehicle_class: str = "unknown",
        projected_width_m: float = 2.0,
        radar_azimuth_rad: float = 0.0,
    ) -> Optional[float]:
        """Return the best-supported smoothed absence estimate, if available."""
        for key in self._keys(
            range_m, vehicle_class, projected_width_m, radar_azimuth_rad
        ):
            total, absent = self._counts.get(key, (0, 0))
            if total < self._minimum_cell_observations:
                continue
            return (absent + self._prior_alpha) / (
                total + self._prior_alpha + self._prior_beta
            )
        return None

    def bin_summary(self) -> dict:
        """Return range-level counts as a baseline calibration summary."""
        result = {}
        for name, _, _ in _RANGE_BINS:
            total, absent = self._counts.get(("range", name), (0, 0))
            probability = (
                (absent + self._prior_alpha)
                / (total + self._prior_alpha + self._prior_beta)
                if total
                else None
            )
            result[name] = {
                "observations": total,
                "no_return_observations": absent,
                "observed_absence_rate": absent / total if total else None,
                "posterior_absence_probability": probability,
            }
        return result

    def conditioning_summary(self) -> dict:
        """Summarize how much data support each geometry-conditioned level."""
        levels = (
            "range",
            "range_class",
            "range_class_width",
            "range_class_width_azimuth",
        )
        result = {}
        for level in levels:
            counts = [
                total
                for key, (total, _) in self._counts.items()
                if key[0] == level
            ]
            result[level] = {
                "cells": len(counts),
                "cells_meeting_minimum": sum(
                    count >= self._minimum_cell_observations for count in counts
                ),
                "minimum_observations": min(counts) if counts else None,
                "median_observations": (
                    sorted(counts)[len(counts) // 2] if counts else None
                ),
                "maximum_observations": max(counts) if counts else None,
            }
        return result
