"""Data-level LiDAR attack simulation for nuScenes-style point clouds."""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import dataclass
from typing import Literal, Optional, Sequence, Tuple

from .radial_velocity import Vector3


@dataclass(frozen=True)
class LidarAttackResult:
    """Point cloud after one reproducible LiDAR attack."""

    points: Tuple[Tuple[float, ...], ...]
    removed_count: int
    injected_count: int


def _validate_points(
    points: Sequence[Sequence[float]],
) -> Tuple[Tuple[float, ...], ...]:
    result = []
    for point in points:
        if len(point) < 3:
            raise ValueError("each LiDAR point must contain at least x, y, z")
        converted = tuple(float(value) for value in point)
        if not all(math.isfinite(value) for value in converted):
            raise ValueError("LiDAR point values must be finite")
        result.append(converted)
    return tuple(result)


def _validate_vector(name: str, value: Vector3) -> None:
    if len(value) != 3 or not all(math.isfinite(component) for component in value):
        raise ValueError("{} must contain three finite values".format(name))


def _validate_box(
    center_xyz_m: Vector3,
    dimensions_xyz_m: Vector3,
) -> None:
    _validate_vector("center_xyz_m", center_xyz_m)
    _validate_vector("dimensions_xyz_m", dimensions_xyz_m)
    if any(size <= 0 for size in dimensions_xyz_m):
        raise ValueError("box dimensions must be greater than zero")


def _inside_box(
    point: Sequence[float],
    center_xyz_m: Vector3,
    dimensions_xyz_m: Vector3,
    margin_m: float,
    yaw_rad: float,
) -> bool:
    cosine = math.cos(yaw_rad)
    sine = math.sin(yaw_rad)
    delta_x = point[0] - center_xyz_m[0]
    delta_y = point[1] - center_xyz_m[1]
    local_x = cosine * delta_x + sine * delta_y
    local_y = -sine * delta_x + cosine * delta_y
    return all(
        (
            abs(local_x) <= dimensions_xyz_m[0] / 2.0 + margin_m,
            abs(local_y) <= dimensions_xyz_m[1] / 2.0 + margin_m,
            abs(point[2] - center_xyz_m[2])
            <= dimensions_xyz_m[2] / 2.0 + margin_m,
        )
    )


def inject_lidar_phantom(
    points: Sequence[Sequence[float]],
    *,
    center_xyz_m: Vector3,
    dimensions_xyz_m: Vector3 = (4.0, 2.0, 1.5),
    point_count: int = 100,
    intensity: float = 0.5,
    ring: int = 32,
    seed: int = 0,
    yaw_rad: float = 0.0,
) -> LidarAttackResult:
    """A1 naive injection: append a deterministic synthetic box of LiDAR points.

    The generated points remain in the caller's LiDAR coordinate frame. The
    point width follows the input cloud's width when it is 4 or 5 fields.
    """
    if point_count < 1:
        raise ValueError("point_count must be positive")
    if not math.isfinite(intensity) or intensity < 0:
        raise ValueError("intensity must be finite and non-negative")
    if ring < 0:
        raise ValueError("ring must be non-negative")
    if not math.isfinite(yaw_rad):
        raise ValueError("yaw_rad must be finite")
    _validate_box(center_xyz_m, dimensions_xyz_m)
    original = _validate_points(points)
    rng = random.Random(seed)
    width = 3
    if original:
        width = len(original[0])
        if width not in (3, 4, 5):
            raise ValueError("LiDAR points must contain 3, 4, or 5 fields")

    injected = []
    for _ in range(point_count):
        local_point = tuple(
            center_xyz_m[axis]
            + rng.uniform(-0.5, 0.5) * dimensions_xyz_m[axis]
            for axis in range(3)
        )
        delta_x = local_point[0] - center_xyz_m[0]
        delta_y = local_point[1] - center_xyz_m[1]
        cosine = math.cos(yaw_rad)
        sine = math.sin(yaw_rad)
        injected_point = (
            center_xyz_m[0] + cosine * delta_x - sine * delta_y,
            center_xyz_m[1] + sine * delta_x + cosine * delta_y,
            local_point[2],
        )
        if width == 3:
            injected.append(injected_point)
        elif width == 4:
            injected.append(injected_point + (intensity,))
        else:
            injected.append(injected_point + (intensity, float(ring)))

    return LidarAttackResult(
        points=original + tuple(injected),
        removed_count=0,
        injected_count=len(injected),
    )


def remove_lidar_points(
    points: Sequence[Sequence[float]],
    *,
    center_xyz_m: Vector3,
    dimensions_xyz_m: Vector3,
    margin_m: float = 0.0,
    yaw_rad: float = 0.0,
) -> LidarAttackResult:
    """A2 removal: remove all points inside a yaw-oriented 3D box."""
    if not math.isfinite(margin_m) or margin_m < 0:
        raise ValueError("margin_m must be finite and non-negative")
    if not math.isfinite(yaw_rad):
        raise ValueError("yaw_rad must be finite")
    _validate_box(center_xyz_m, dimensions_xyz_m)
    original = _validate_points(points)
    retained = tuple(
        point
        for point in original
        if not _inside_box(
            point, center_xyz_m, dimensions_xyz_m, margin_m, yaw_rad
        )
    )
    return LidarAttackResult(
        points=retained,
        removed_count=len(original) - len(retained),
        injected_count=0,
    )


def relocate_lidar_points(
    points: Sequence[Sequence[float]],
    *,
    source_center_xyz_m: Vector3,
    source_dimensions_xyz_m: Vector3,
    target_center_xyz_m: Vector3,
    margin_m: float = 0.0,
    source_yaw_rad: float = 0.0,
) -> LidarAttackResult:
    """A2 relocation: copy points from a source box to a target box.

    This is a conservative point-cloud relay model: source points are removed
    and identical-width copies are translated by the source-to-target offset.
    """
    if not math.isfinite(margin_m) or margin_m < 0:
        raise ValueError("margin_m must be finite and non-negative")
    if not math.isfinite(source_yaw_rad):
        raise ValueError("source_yaw_rad must be finite")
    _validate_box(source_center_xyz_m, source_dimensions_xyz_m)
    _validate_vector("target_center_xyz_m", target_center_xyz_m)
    original = _validate_points(points)
    offset = tuple(
        target_center_xyz_m[axis] - source_center_xyz_m[axis]
        for axis in range(3)
    )
    retained = []
    relocated = []
    for point in original:
        if _inside_box(
            point,
            source_center_xyz_m,
            source_dimensions_xyz_m,
            margin_m,
            source_yaw_rad,
        ):
            relocated.append(
                tuple(
                    point[axis] + offset[axis] if axis < 3 else point[axis]
                    for axis in range(len(point))
                )
            )
        else:
            retained.append(point)
    return LidarAttackResult(
        points=tuple(retained) + tuple(relocated),
        removed_count=len(original) - len(retained),
        injected_count=len(relocated),
    )


AttackLevel = Literal["A1", "A2"]


def apply_lidar_attack(
    points: Sequence[Sequence[float]],
    *,
    level: AttackLevel,
    mode: Literal["inject", "remove", "relocate"],
    center_xyz_m: Vector3,
    dimensions_xyz_m: Vector3 = (4.0, 2.0, 1.5),
    target_center_xyz_m: Vector3 = (0.0, 0.0, 0.0),
    point_count: int = 100,
    seed: int = 0,
    margin_m: float = 0.0,
    yaw_rad: float = 0.0,
) -> LidarAttackResult:
    """Apply an A1/A2 point-cloud attack with a small explicit protocol."""
    if level not in ("A1", "A2"):
        raise ValueError("level must be A1 or A2")
    if level == "A1" and mode != "inject":
        raise ValueError("A1 supports only naive phantom injection")
    if level == "A2" and mode not in ("remove", "relocate"):
        raise ValueError("A2 supports removal or relocation")
    if mode == "inject":
        return inject_lidar_phantom(
            points,
            center_xyz_m=center_xyz_m,
            dimensions_xyz_m=dimensions_xyz_m,
            point_count=point_count,
            seed=seed,
            yaw_rad=yaw_rad,
        )
    if mode == "remove":
        return remove_lidar_points(
            points,
            center_xyz_m=center_xyz_m,
            dimensions_xyz_m=dimensions_xyz_m,
            margin_m=margin_m,
            yaw_rad=yaw_rad,
        )
    return relocate_lidar_points(
        points,
        source_center_xyz_m=center_xyz_m,
        source_dimensions_xyz_m=dimensions_xyz_m,
        target_center_xyz_m=target_center_xyz_m,
        margin_m=margin_m,
        source_yaw_rad=yaw_rad,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run a synthetic A1/A2 attack from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--level", choices=("A1", "A2"), required=True)
    parser.add_argument("--mode", choices=("inject", "remove", "relocate"), required=True)
    parser.add_argument("--point-count", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--margin-m", type=float, default=0.0)
    parser.add_argument("--yaw-rad", type=float, default=0.0)
    parser.add_argument("--center", type=float, nargs=3, default=(20.0, 0.0, -0.5))
    parser.add_argument("--dimensions", type=float, nargs=3, default=(4.0, 2.0, 1.5))
    parser.add_argument("--target", type=float, nargs=3, default=(10.0, 0.0, -0.5))
    parser.add_argument("--output")
    arguments = parser.parse_args(argv)
    result = apply_lidar_attack(
        (),
        level=arguments.level,
        mode=arguments.mode,
        center_xyz_m=tuple(arguments.center),
        dimensions_xyz_m=tuple(arguments.dimensions),
        target_center_xyz_m=tuple(arguments.target),
        point_count=arguments.point_count,
        seed=arguments.seed,
        margin_m=arguments.margin_m,
        yaw_rad=arguments.yaw_rad,
    )
    report = {
        "level": arguments.level,
        "mode": arguments.mode,
        "removed_count": result.removed_count,
        "injected_count": result.injected_count,
        "points": [list(point) for point in result.points],
    }
    serialized = json.dumps(report, indent=2)
    if arguments.output:
        with open(arguments.output, "w", encoding="utf-8") as stream:
            stream.write(serialized + "\n")
    print(serialized)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
