"""Standard-library reader for nuScenes binary radar PCD files."""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from typing import Dict, Iterable, Mapping, Optional, Tuple, Union
from pathlib import Path

from .association import RadarReturn

_PCD_TYPE_FORMATS = {
    ("F", 4): "f",
    ("F", 8): "d",
    ("I", 1): "b",
    ("I", 2): "h",
    ("I", 4): "i",
    ("I", 8): "q",
    ("U", 1): "B",
    ("U", 2): "H",
    ("U", 4): "I",
    ("U", 8): "Q",
}

_DEFAULT_KEEP_STATES = {
    "invalid_state": (0,),
    "dyn_prop": tuple(range(7)),
    "ambig_state": (3,),
}
_NUSCENES_LIDAR_POINT = struct.Struct("<fffff")

LidarPoint = Tuple[float, float, float, float, float]


@dataclass(frozen=True)
class _BinaryPcdHeader:
    fields: Tuple[str, ...]
    sizes: Tuple[int, ...]
    types: Tuple[str, ...]
    points: int


class _UseDefaultFilters:
    pass


_USE_DEFAULT_FILTERS = _UseDefaultFilters()
KeepStates = Optional[Mapping[str, Iterable[int]]]
FilterArgument = Union[KeepStates, _UseDefaultFilters]


def read_nuscenes_lidar_bin(path: str) -> Tuple[LidarPoint, ...]:
    """Read nuScenes LiDAR points as x, y, z, intensity, and ring tuples."""
    payload = Path(path).read_bytes()
    if len(payload) % _NUSCENES_LIDAR_POINT.size:
        raise ValueError("LiDAR payload must contain complete five-float points")
    return tuple(_NUSCENES_LIDAR_POINT.iter_unpack(payload))


def read_nuscenes_radar_pcd(
    path: str,
    *,
    timestamp_seconds: float,
    frame_id: str,
    sigma_mps: float,
    doppler_sign: int = 1,
    keep_states: FilterArgument = _USE_DEFAULT_FILTERS,
) -> Tuple[RadarReturn, ...]:
    """Read nuScenes radar returns, omitting records that cannot form valid returns."""
    returns, _ = read_nuscenes_radar_pcd_with_diagnostics(
        path,
        timestamp_seconds=timestamp_seconds,
        frame_id=frame_id,
        sigma_mps=sigma_mps,
        doppler_sign=doppler_sign,
        keep_states=keep_states,
    )
    return returns


def read_nuscenes_radar_pcd_with_diagnostics(
    path: str,
    *,
    timestamp_seconds: float,
    frame_id: str,
    sigma_mps: float,
    doppler_sign: int = 1,
    keep_states: FilterArgument = _USE_DEFAULT_FILTERS,
) -> Tuple[Tuple[RadarReturn, ...], Dict[str, int]]:
    """Read nuScenes radar returns and project compensated velocity radially.

    The parser accepts binary PCD files with scalar fields and the standard
    nuScenes radar fields. Returned positions and radial velocities remain in
    the radar sensor frame. The caller must transform the track into that same
    frame and timestamp before association.

    By default this applies the nuScenes devkit's standard state filters:
    ``invalid_state=0``, ``dyn_prop=0..6``, and ``ambig_state=3``. Supply a
    ``keep_states`` mapping to override filters, or ``None`` to disable them.
    The diagnostics count raw PCD rows and rows skipped for non-finite motion/
    position values or zero horizontal range.
    """
    if not math.isfinite(timestamp_seconds):
        raise ValueError("timestamp_seconds must be finite")
    if not frame_id.strip():
        raise ValueError("frame_id must not be empty")
    if not math.isfinite(sigma_mps) or sigma_mps <= 0:
        raise ValueError("sigma_mps must be finite and greater than zero")
    if doppler_sign not in (-1, 1):
        raise ValueError("doppler_sign must be either -1 or 1")

    header, payload = _read_binary_pcd(path)
    fields = header.fields
    required = ("x", "y", "z", "vx_comp", "vy_comp")
    missing = [field for field in required if field not in fields]
    if missing:
        raise ValueError("PCD is missing required fields: {}".format(", ".join(missing)))

    record_format = "<" + "".join(
        _PCD_TYPE_FORMATS[(field_type, size)]
        for field_type, size in zip(header.types, header.sizes)
    )
    record = struct.Struct(record_format)
    expected_payload_size = record.size * header.points
    if len(payload) < expected_payload_size or any(
        payload[expected_payload_size:]
    ):
        raise ValueError(
            "PCD payload size does not match header point count and field layout"
        )

    filter_values = _normalize_filters(keep_states)
    indices = {field: fields.index(field) for field in fields}
    output = []
    diagnostics = {
        "raw_pcd_point_count": header.points,
        "non_finite_point_count": 0,
        "zero_range_point_count": 0,
    }

    for point_index in range(header.points):
        values = record.unpack_from(payload, point_index * record.size)
        x = float(values[indices["x"]])
        y = float(values[indices["y"]])
        z = float(values[indices["z"]])
        vx_comp = float(values[indices["vx_comp"]])
        vy_comp = float(values[indices["vy_comp"]])
        if not all(math.isfinite(value) for value in (x, y, z, vx_comp, vy_comp)):
            diagnostics["non_finite_point_count"] += 1
            continue
        horizontal_range = math.hypot(x, y)
        if horizontal_range == 0:
            diagnostics["zero_range_point_count"] += 1
            continue
        if filter_values is not None and not _matches_filters(
            values, indices, filter_values
        ):
            continue
        invalid_state = (
            int(values[indices["invalid_state"]])
            if "invalid_state" in indices
            else None
        )
        dyn_prop = int(values[indices["dyn_prop"]]) if "dyn_prop" in indices else None
        ambig_state = (
            int(values[indices["ambig_state"]])
            if "ambig_state" in indices
            else None
        )
        measured_radial_velocity = doppler_sign * (
            vx_comp * x + vy_comp * y
        ) / horizontal_range
        output.append(
            RadarReturn(
                position_xyz_m=(x, y, z),
                measured_radial_velocity_mps=measured_radial_velocity,
                sigma_mps=sigma_mps,
                timestamp_seconds=timestamp_seconds,
                frame_id=frame_id,
                ego_motion_compensated=True,
                invalid_state=invalid_state,
                dyn_prop=dyn_prop,
                ambig_state=ambig_state,
            )
        )

    return tuple(output), diagnostics


def _read_binary_pcd(path: str) -> Tuple[_BinaryPcdHeader, bytes]:
    header_lines = []
    with Path(path).open("rb") as stream:
        while True:
            line = stream.readline()
            if not line:
                raise ValueError("PCD ended before its DATA header")
            try:
                decoded = line.decode("ascii").strip()
            except UnicodeDecodeError as error:
                raise ValueError("PCD header must be ASCII") from error
            header_lines.append(decoded)
            if decoded.startswith("DATA "):
                break
        payload = stream.read()

    entries = {}
    for line in header_lines:
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        entries[parts[0]] = parts[1:]

    required = ("FIELDS", "SIZE", "TYPE", "COUNT", "WIDTH", "HEIGHT", "DATA")
    missing = [name for name in required if name not in entries]
    if missing:
        raise ValueError("PCD header is missing: {}".format(", ".join(missing)))
    if entries["DATA"] != ["binary"]:
        raise ValueError("only binary PCD payloads are supported")

    fields = entries["FIELDS"]
    sizes = [int(value) for value in entries["SIZE"]]
    types = entries["TYPE"]
    counts = [int(value) for value in entries["COUNT"]]
    width = int(entries["WIDTH"][0])
    height = int(entries["HEIGHT"][0])
    points = int(entries.get("POINTS", [str(width * height)])[0])

    if not (len(fields) == len(sizes) == len(types) == len(counts)):
        raise ValueError("PCD FIELDS, SIZE, TYPE, and COUNT lengths must match")
    if len(fields) != len(set(fields)):
        raise ValueError("PCD field names must be unique")
    if width < 0 or height < 1 or points != width * height:
        raise ValueError("PCD point count must equal WIDTH * HEIGHT")
    if any(count != 1 for count in counts):
        raise ValueError("only scalar PCD fields are supported")
    for field_type, size in zip(types, sizes):
        if (field_type, size) not in _PCD_TYPE_FORMATS:
            raise ValueError(
                "unsupported PCD field type/size: {} {}".format(field_type, size)
            )

    return (
        _BinaryPcdHeader(
            fields=tuple(fields),
            sizes=tuple(sizes),
            types=tuple(types),
            points=points,
        ),
        payload,
    )


def _normalize_filters(
    keep_states: FilterArgument
) -> Optional[Dict[str, Tuple[int, ...]]]:
    if keep_states is None:
        return None
    if keep_states is _USE_DEFAULT_FILTERS:
        source = _DEFAULT_KEEP_STATES
    elif isinstance(keep_states, Mapping):
        source = keep_states
    else:
        raise ValueError("keep_states must be a mapping or None")
    normalized = {}
    for field, allowed in source.items():
        normalized[field] = tuple(allowed)
    return normalized


def _matches_filters(
    values: Tuple[Union[int, float], ...],
    indices: Dict[str, int],
    filters: Dict[str, Tuple[int, ...]],
) -> bool:
    for field, allowed in filters.items():
        if field not in indices:
            raise ValueError("PCD is missing filter field: {}".format(field))
        if values[indices[field]] not in allowed:
            return False
    return True
