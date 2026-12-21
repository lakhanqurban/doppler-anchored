"""Lightweight LiDAR clustering detector and constant-velocity tracker."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from scipy.optimize import linear_sum_assignment

from .association import Track
from .radial_velocity import Vector3

Matrix3 = Tuple[Vector3, Vector3, Vector3]
_IDENTITY: Tuple[Vector3, Vector3, Vector3] = (
    (1.0, 0.0, 0.0),
    (0.0, 1.0, 0.0),
    (0.0, 0.0, 1.0),
)


@dataclass(frozen=True)
class _Cluster:
    center: Vector3
    dimensions: Vector3
    point_count: int


@dataclass
class _TrackState:
    track_id: str
    center: Vector3
    dimensions: Vector3
    orientation: Matrix3
    velocity: Vector3
    timestamp_seconds: float
    hits: int
    missed_frames: int = 0


def _validate_point_cloud(points: Sequence[Sequence[float]]) -> List[Vector3]:
    if any(len(point) < 3 for point in points):
        raise ValueError("points must be a two-dimensional array with x, y, z")
    xyz = [(float(point[0]), float(point[1]), float(point[2])) for point in points]
    if any(not math.isfinite(value) for point in xyz for value in point):
        raise ValueError("point coordinates must be finite")
    return xyz


def detect_lidar_clusters(
    points: Sequence[Sequence[float]],
    *,
    timestamp_seconds: float,
    frame_id: str,
    minimum_points: int = 8,
    cluster_radius_m: float = 0.6,
    voxel_size_m: float = 0.15,
    minimum_height_m: float = -1.35,
    maximum_height_m: float = 3.0,
    maximum_range_m: float = 70.0,
) -> Tuple[Track, ...]:
    """Create axis-aligned cluster boxes without using annotation labels.

    This deliberately simple ground-height filter plus Euclidean clustering is
    a reproducible baseline, not a production 3D object detector.
    """
    if not math.isfinite(timestamp_seconds):
        raise ValueError("timestamp_seconds must be finite")
    if not frame_id.strip():
        raise ValueError("frame_id must not be empty")
    if minimum_points < 1:
        raise ValueError("minimum_points must be positive")
    for name, value in (
        ("cluster_radius_m", cluster_radius_m),
        ("voxel_size_m", voxel_size_m),
        ("maximum_range_m", maximum_range_m),
    ):
        if not math.isfinite(value) or value <= 0:
            raise ValueError("{} must be finite and positive".format(name))
    if (
        not math.isfinite(minimum_height_m)
        or not math.isfinite(maximum_height_m)
        or minimum_height_m >= maximum_height_m
    ):
        raise ValueError("height limits must be finite and increasing")

    if len(points) == 0:
        return ()
    xyz = _validate_point_cloud(points)
    filtered = [
        point
        for point in xyz
        if minimum_height_m <= point[2] <= maximum_height_m
        and math.hypot(point[0], point[1]) <= maximum_range_m
    ]
    if not filtered:
        return ()

    seen_voxels = set()
    downsampled = []
    for point in filtered:
        voxel = tuple(math.floor(value / voxel_size_m) for value in point)
        if voxel not in seen_voxels:
            seen_voxels.add(voxel)
            downsampled.append(point)
    if len(downsampled) < minimum_points:
        return ()

    parents = list(range(len(downsampled)))
    sizes = [1] * len(downsampled)

    def find(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def union(first: int, second: int) -> None:
        first_root = find(first)
        second_root = find(second)
        if first_root == second_root:
            return
        if sizes[first_root] < sizes[second_root]:
            first_root, second_root = second_root, first_root
        parents[second_root] = first_root
        sizes[first_root] += sizes[second_root]

    cell_size = cluster_radius_m
    neighbor_cells: Dict[Tuple[int, int, int], List[int]] = {}
    radius_squared = cluster_radius_m * cluster_radius_m
    cell_offsets = tuple(
        (x, y, z)
        for x in (-1, 0, 1)
        for y in (-1, 0, 1)
        for z in (-1, 0, 1)
    )
    for index, point in enumerate(downsampled):
        cell = tuple(math.floor(value / cell_size) for value in point)
        for offset in cell_offsets:
            neighbor_cell = tuple(cell[axis] + offset[axis] for axis in range(3))
            for neighbor_index in neighbor_cells.get(neighbor_cell, ()):
                neighbor = downsampled[neighbor_index]
                distance_squared = sum(
                    (point[axis] - neighbor[axis]) ** 2 for axis in range(3)
                )
                if distance_squared <= radius_squared:
                    union(index, neighbor_index)
        neighbor_cells.setdefault(cell, []).append(index)

    components: Dict[int, List[int]] = {}
    for index in range(len(downsampled)):
        components.setdefault(find(index), []).append(index)

    clusters = []
    for indices in components.values():
        if len(indices) < minimum_points:
            continue
        cluster = [downsampled[index] for index in indices]
        minimum = tuple(min(point[axis] for point in cluster) for axis in range(3))
        maximum = tuple(max(point[axis] for point in cluster) for axis in range(3))
        dimensions = tuple(maximum[axis] - minimum[axis] for axis in range(3))
        if (
            dimensions[0] < 0.35
            or dimensions[1] < 0.35
            or dimensions[2] < 0.3
            or dimensions[0] > 8.0
            or dimensions[1] > 8.0
            or dimensions[2] > 4.0
        ):
            continue
        dimensions = tuple(max(value, 0.3) for value in dimensions)
        center = tuple((minimum[axis] + maximum[axis]) / 2.0 for axis in range(3))
        clusters.append(
            _Cluster(
                center=(center[0], center[1], center[2]),
                dimensions=(dimensions[0], dimensions[1], dimensions[2]),
                point_count=len(indices),
            )
        )

    clusters.sort(key=lambda cluster: (cluster.center[0], cluster.center[1]))
    return tuple(
        Track(
            track_id="cluster-{}".format(index),
            center_xyz_m=cluster.center,
            dimensions_xyz_m=cluster.dimensions,
            yaw_rad=0.0,
            velocity_xyz_mps=(0.0, 0.0, 0.0),
            timestamp_seconds=timestamp_seconds,
            frame_id=frame_id,
            orientation_matrix=_IDENTITY,
        )
        for index, cluster in enumerate(clusters)
    )


def _assignment(
    tracks: Sequence[_TrackState],
    detections: Sequence[Track],
    timestamp_seconds: float,
    maximum_distance_m: float,
) -> List[Tuple[int, int]]:
    if not tracks or not detections:
        return []
    costs = [
        [maximum_distance_m] * (len(detections) + len(tracks))
        for _ in tracks
    ]
    for track_index, track in enumerate(tracks):
        elapsed = timestamp_seconds - track.timestamp_seconds
        predicted = tuple(
            track.center[axis] + track.velocity[axis] * elapsed for axis in range(3)
        )
        for detection_index, detection in enumerate(detections):
            distance = math.sqrt(
                sum(
                    (detection.center_xyz_m[axis] - predicted[axis]) ** 2
                    for axis in range(3)
                )
            )
            costs[track_index][detection_index] = (
                distance if distance <= maximum_distance_m else 1e6
            )
    rows, columns = linear_sum_assignment(costs)
    return [
        (int(row), int(column))
        for row, column in zip(rows, columns)
        if column < len(detections)
        and costs[row][column] < maximum_distance_m
    ]


class ConstantVelocityTracker:
    """Greedy-scope global nearest-neighbor tracker with tentative confirmation."""

    def __init__(
        self,
        *,
        confirmation_hits: int = 2,
        maximum_missed_frames: int = 2,
        maximum_distance_m: float = 5.0,
        velocity_smoothing: float = 0.5,
    ) -> None:
        if confirmation_hits < 1:
            raise ValueError("confirmation_hits must be positive")
        if maximum_missed_frames < 0:
            raise ValueError("maximum_missed_frames must be non-negative")
        if not math.isfinite(maximum_distance_m) or maximum_distance_m <= 0:
            raise ValueError("maximum_distance_m must be finite and positive")
        if not math.isfinite(velocity_smoothing) or not 0 <= velocity_smoothing <= 1:
            raise ValueError("velocity_smoothing must be between zero and one")
        self._confirmation_hits = confirmation_hits
        self._maximum_missed_frames = maximum_missed_frames
        self._maximum_distance_m = maximum_distance_m
        self._velocity_smoothing = velocity_smoothing
        self._tracks: List[_TrackState] = []
        self._next_track_id = 1
        self._last_timestamp: Optional[float] = None
        self._frame_id: Optional[str] = None

    def update(
        self, detections: Sequence[Track], timestamp_seconds: float
    ) -> Tuple[Track, ...]:
        if not math.isfinite(timestamp_seconds):
            raise ValueError("timestamp_seconds must be finite")
        if self._last_timestamp is not None and timestamp_seconds <= self._last_timestamp:
            raise ValueError("timestamps must be strictly increasing")
        if detections:
            frame_id = detections[0].frame_id
            if any(detection.frame_id != frame_id for detection in detections):
                raise ValueError("all detections must use the same frame")
            if any(
                abs(detection.timestamp_seconds - timestamp_seconds) > 1e-6
                for detection in detections
            ):
                raise ValueError("detection and tracker timestamps must match")
            if self._frame_id is not None and frame_id != self._frame_id:
                raise ValueError("all detections must use the tracker's coordinate frame")
            self._frame_id = frame_id

        matched = _assignment(
            self._tracks, detections, timestamp_seconds, self._maximum_distance_m
        )
        matched_tracks = {track_index for track_index, _ in matched}
        matched_detections = {detection_index for _, detection_index in matched}
        for track_index, detection_index in matched:
            state = self._tracks[track_index]
            detection = detections[detection_index]
            elapsed = timestamp_seconds - state.timestamp_seconds
            measured_velocity: Vector3 = (
                (detection.center_xyz_m[0] - state.center[0]) / elapsed,
                (detection.center_xyz_m[1] - state.center[1]) / elapsed,
                (detection.center_xyz_m[2] - state.center[2]) / elapsed,
            )
            alpha = self._velocity_smoothing
            state.velocity = (
                alpha * measured_velocity[0] + (1.0 - alpha) * state.velocity[0],
                alpha * measured_velocity[1] + (1.0 - alpha) * state.velocity[1],
                alpha * measured_velocity[2] + (1.0 - alpha) * state.velocity[2],
            )
            state.center = detection.center_xyz_m
            state.dimensions = detection.dimensions_xyz_m
            state.orientation = detection.orientation_matrix or _IDENTITY
            state.timestamp_seconds = timestamp_seconds
            state.hits += 1
            state.missed_frames = 0

        for track_index, state in enumerate(self._tracks):
            if track_index not in matched_tracks:
                state.missed_frames += 1

        self._tracks = [
            state
            for state in self._tracks
            if state.missed_frames <= self._maximum_missed_frames
        ]
        for detection_index, detection in enumerate(detections):
            if detection_index in matched_detections:
                continue
            track_id = "lidar-track-{}".format(self._next_track_id)
            self._next_track_id += 1
            self._tracks.append(
                _TrackState(
                    track_id=track_id,
                    center=detection.center_xyz_m,
                    dimensions=detection.dimensions_xyz_m,
                    orientation=detection.orientation_matrix or _IDENTITY,
                    velocity=(0.0, 0.0, 0.0),
                    timestamp_seconds=timestamp_seconds,
                    hits=1,
                )
            )

        self._last_timestamp = timestamp_seconds
        return tuple(
            Track(
                track_id=state.track_id,
                center_xyz_m=state.center,
                dimensions_xyz_m=state.dimensions,
                yaw_rad=0.0,
                velocity_xyz_mps=state.velocity,
                timestamp_seconds=timestamp_seconds,
                frame_id=self._frame_id or "global",
                orientation_matrix=state.orientation,
            )
            for state in self._tracks
            if state.hits >= self._confirmation_hits and state.missed_frames == 0
        )

    def reset(self) -> None:
        self._tracks.clear()
        self._next_track_id = 1
        self._last_timestamp = None
        self._frame_id = None


def match_centers(
    predicted: Sequence[Vector3],
    reference: Sequence[Vector3],
    *,
    maximum_distance_m: float,
) -> Tuple[Tuple[int, int, float], ...]:
    """One-to-one center matching with explicit unmatched predictions."""
    if not math.isfinite(maximum_distance_m) or maximum_distance_m <= 0:
        raise ValueError("maximum_distance_m must be finite and positive")
    if not predicted or not reference:
        return ()
    costs = [
        [maximum_distance_m] * (len(predicted) + len(reference))
        for _ in reference
    ]
    for reference_index, reference_center in enumerate(reference):
        for predicted_index, predicted_center in enumerate(predicted):
            distance = math.sqrt(
                sum(
                    (reference_center[axis] - predicted_center[axis]) ** 2
                    for axis in range(3)
                )
            )
            costs[reference_index][predicted_index] = (
                distance if distance <= maximum_distance_m else 1e6
            )
    rows, columns = linear_sum_assignment(costs)
    return tuple(
        (int(row), int(column), float(costs[row][column]))
        for row, column in zip(rows, columns)
        if column < len(predicted) and costs[row][column] <= maximum_distance_m
    )
