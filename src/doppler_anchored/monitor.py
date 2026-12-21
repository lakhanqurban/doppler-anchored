"""Streaming temporal monitors over scalar robustness values."""

from __future__ import annotations

import math
from collections import deque
from typing import Deque, List, Optional, Tuple


def combine_integrity_robustness(
    *,
    normalized_doppler_residual: Optional[float],
    doppler_threshold: float,
    absence_probability: Optional[float],
    absence_threshold: float,
) -> float:
    """Combine motion/presence violation margins; positive means a violation.

    An unavailable measurement contributes no term. At least one check must be
    available. The max implements the plan's motion-OR-presence condition.
    """
    if not math.isfinite(doppler_threshold) or doppler_threshold < 0:
        raise ValueError("doppler_threshold must be finite and non-negative")
    if not math.isfinite(absence_threshold) or not 0 <= absence_threshold <= 1:
        raise ValueError("absence_threshold must be between zero and one")

    margins: List[float] = []
    if normalized_doppler_residual is not None:
        if not math.isfinite(normalized_doppler_residual):
            raise ValueError("normalized_doppler_residual must be finite")
        margins.append(abs(normalized_doppler_residual) - doppler_threshold)
    if absence_probability is not None:
        if not math.isfinite(absence_probability) or not 0 <= absence_probability <= 1:
            raise ValueError("absence_probability must be between zero and one")
        margins.append(absence_probability - absence_threshold)
    if not margins:
        raise ValueError("at least one integrity check must be available")
    return max(margins)


class NofMMonitor:
    """Baseline monitor that alarms when at least N of the last M scores are > 0."""

    def __init__(self, *, required_violations: int, window_size: int) -> None:
        if window_size < 1:
            raise ValueError("window_size must be at least one")
        if not 1 <= required_violations <= window_size:
            raise ValueError("required_violations must be between 1 and window_size")
        self._required_violations = required_violations
        self._scores: Deque[bool] = deque(maxlen=window_size)

    def update(self, robustness: float) -> bool:
        """Add one score and return whether the N-of-M rule currently alarms."""
        if not math.isfinite(robustness):
            raise ValueError("robustness must be finite")
        self._scores.append(robustness > 0)
        return sum(self._scores) >= self._required_violations

    def reset(self) -> None:
        self._scores.clear()


class AlwaysMonitor:
    """Causal discrete-time monitor for a condition holding over a duration.

    Positive robustness means the condition is true. An alarm is returned once
    positive robustness has been observed across the whole requested duration.
    Samples separated by more than ``max_sample_gap_seconds`` break continuity;
    no claim is made about unobserved intervals larger than that bound.
    """

    def __init__(
        self, *, duration_seconds: float, max_sample_gap_seconds: float
    ) -> None:
        if not math.isfinite(duration_seconds) or duration_seconds <= 0:
            raise ValueError("duration_seconds must be finite and greater than zero")
        if (
            not math.isfinite(max_sample_gap_seconds)
            or max_sample_gap_seconds <= 0
        ):
            raise ValueError(
                "max_sample_gap_seconds must be finite and greater than zero"
            )
        self._duration = duration_seconds
        self._max_gap = max_sample_gap_seconds
        self._samples: Deque[Tuple[float, float]] = deque()
        self._last_timestamp: Optional[float] = None

    def update(
        self, timestamp_seconds: float, robustness: float
    ) -> Tuple[bool, Optional[float]]:
        """Add a timestamped score; return (alarm, window robustness)."""
        if not math.isfinite(timestamp_seconds) or not math.isfinite(robustness):
            raise ValueError("timestamp and robustness must be finite")
        if (
            self._last_timestamp is not None
            and timestamp_seconds <= self._last_timestamp
        ):
            raise ValueError("timestamps must be strictly increasing")

        if (
            self._last_timestamp is not None
            and timestamp_seconds - self._last_timestamp > self._max_gap
        ):
            self._samples.clear()

        self._last_timestamp = timestamp_seconds
        self._samples.append((timestamp_seconds, robustness))
        window_start = timestamp_seconds - self._duration

        while len(self._samples) > 1 and self._samples[1][0] <= window_start:
            self._samples.popleft()

        if self._samples[0][0] > window_start:
            return False, None

        window_robustness = min(score for _, score in self._samples)
        return window_robustness > 0, window_robustness

    def reset(self) -> None:
        self._samples.clear()
        self._last_timestamp = None
