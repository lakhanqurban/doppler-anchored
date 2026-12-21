"""Read-only readiness audit for a bounded K-Radar dataset directory."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
from scipy.io import loadmat, whosmat

_AXIS_FIELDS = ("arrRange", "arrAzimuth", "arrElevation")
_DOPPLER_FIELD = "arr_doppler"


def _find_global_asset(root: Path, filename: str) -> Optional[Path]:
    candidates = (root / "resources" / filename, root / filename)
    return next((candidate for candidate in candidates if candidate.is_file()), None)


def _axis_summary(root: Path, metadata_root: Optional[Path] = None) -> dict:
    roots = (root, metadata_root) if metadata_root is not None else (root,)
    info_path = next(
        (
            candidate
            for candidate in (
                _find_global_asset(candidate_root, "info_arr.mat")
                for candidate_root in roots
            )
            if candidate is not None
        ),
        None,
    )
    doppler_path = next(
        (
            candidate
            for candidate in (
                _find_global_asset(candidate_root, "arr_doppler.mat")
                for candidate_root in roots
            )
            if candidate is not None
        ),
        None,
    )
    result = {
        "info_arr_path": str(info_path) if info_path else None,
        "doppler_path": str(doppler_path) if doppler_path else None,
        "valid": False,
        "axes": {},
        "errors": [],
    }
    if info_path is None:
        result["errors"].append("missing info_arr.mat")
    if doppler_path is None:
        result["errors"].append("missing arr_doppler.mat")
    if info_path is None or doppler_path is None:
        return result

    info = loadmat(str(info_path))
    doppler = loadmat(str(doppler_path))
    for field in _AXIS_FIELDS:
        if field not in info:
            result["errors"].append("info_arr.mat missing {}".format(field))
            continue
        values = np.asarray(info[field], dtype=float).reshape(-1)
        if values.size == 0 or not np.all(np.isfinite(values)):
            result["errors"].append("{} must be non-empty and finite".format(field))
            continue
        if field == "arrRange" and np.any(values < 0):
            result["errors"].append("arrRange must be non-negative")
            continue
        if values.size > 1 and not np.all(np.diff(values) > 0):
            result["errors"].append("{} must be strictly increasing".format(field))
            continue
        result["axes"][field] = {
            "bins": int(values.size),
            "minimum": float(values.min()),
            "maximum": float(values.max()),
            "units": "degrees" if field != "arrRange" else "m",
        }

    if _DOPPLER_FIELD not in doppler:
        result["errors"].append("arr_doppler.mat missing {}".format(_DOPPLER_FIELD))
    else:
        values = np.asarray(doppler[_DOPPLER_FIELD], dtype=float).reshape(-1)
        if values.size == 0 or not np.all(np.isfinite(values)):
            result["errors"].append("arr_doppler must be non-empty and finite")
        elif values.size > 1 and not np.all(np.diff(values) > 0):
            result["errors"].append("arr_doppler must be strictly increasing")
        else:
            result["axes"][_DOPPLER_FIELD] = {
                "bins": int(values.size),
                "minimum": float(values.min()),
                "maximum": float(values.max()),
                "units": "unverified; conversion to m/s must be established",
            }
    result["valid"] = not result["errors"]
    if result["valid"]:
        result["expected_arrDREA_shape"] = [
            result["axes"][_DOPPLER_FIELD]["bins"],
            result["axes"]["arrRange"]["bins"],
            result["axes"]["arrElevation"]["bins"],
            result["axes"]["arrAzimuth"]["bins"],
        ]
    return result


def _sequence_directories(root: Path) -> List[Path]:
    tensor_roots = {
        directory.parent
        for directory in root.rglob("radar_tesseract")
        if directory.is_dir()
    }
    label_roots = {
        directory.parent
        for directory in root.rglob("info_label")
        if directory.is_dir()
    }
    standalone_label_roots = {
        label_root
        for label_root in label_roots
        if not any(parent in label_root.parents for parent in tensor_roots)
    }
    return sorted(tensor_roots | standalone_label_roots)


def _inspect_tensor(
    path: Path, expected_shape: Optional[Sequence[int]]
) -> dict:
    try:
        variables = whosmat(str(path))
    except (OSError, ValueError, NotImplementedError) as error:
        return {
            "path": str(path),
            "status": "unreadable_mat_header",
            "error": str(error),
        }
    tensor = next((item for item in variables if item[0] == "arrDREA"), None)
    if tensor is None:
        return {
            "path": str(path),
            "status": "missing_arrDREA",
            "variables": [item[0] for item in variables],
        }
    shape = [int(size) for size in tensor[1]]
    if expected_shape is None:
        return {
            "path": str(path),
            "status": "arrDREA_present_axes_unavailable",
            "arrDREA_shape": shape,
            "dtype": tensor[2],
        }
    return {
        "path": str(path),
        "status": "ok" if shape == list(expected_shape) else "shape_mismatch",
        "arrDREA_shape": shape,
        "expected_shape": list(expected_shape),
        "dtype": tensor[2],
    }


def _tensor_paths(sequence_root: Path) -> List[Path]:
    tensor_directory = sequence_root / "radar_tesseract"
    if not tensor_directory.is_dir():
        return []
    return sorted(tensor_directory.glob("*.mat"))


def audit_kradar_dataset(
    root: str,
    *,
    metadata_root: Optional[str] = None,
    inspect_tensor_headers: bool = False,
    maximum_tensor_headers: int = 5,
) -> dict:
    """Inventory raw-Doppler assets without loading large tensor payloads."""
    if maximum_tensor_headers < 1:
        raise ValueError("maximum_tensor_headers must be positive")
    dataset_root = Path(root)
    if not dataset_root.is_dir():
        return {
            "status": "dataset_root_missing",
            "root": str(dataset_root.resolve()),
            "radar_tesseract_mat_file_count": 0,
            "sampled_arrDREA_present_count": 0,
            "sampled_arrDREA_shape_match_count": 0,
            "unchecked_tensor_file_count": 0,
            "sequence_count": 0,
            "next_requirement": (
                "Obtain the authorized bounded K-Radar subset and rerun this "
                "read-only audit before monitor scoring."
            ),
        }

    axes = _axis_summary(
        dataset_root, Path(metadata_root) if metadata_root is not None else None
    )
    sequence_directories = _sequence_directories(dataset_root)
    sequences = []
    tensor_paths = []
    reduced_doppler_files = []
    total_tensor_bytes = 0
    for sequence_root in sequence_directories:
        tensors = _tensor_paths(sequence_root)
        tensor_paths.extend(tensors)
        total_tensor_bytes += sum(path.stat().st_size for path in tensors)
        label_directory = sequence_root / "info_label"
        calibration_directory = sequence_root / "info_calib"
        calibration_files = (
            tuple(calibration_directory.iterdir())
            if calibration_directory.is_dir()
            else ()
        )
        calibration_file_count = sum(path.is_file() for path in calibration_files)
        if (sequence_root / "info_calib.txt").is_file():
            calibration_file_count += 1
        description_path = sequence_root / "description.txt"
        description_paths = tuple(sequence_root.glob("description*"))
        description = (
            description_path.read_text(encoding="utf-8").strip()
            if description_path.is_file()
            else None
        )
        reduced_directory = sequence_root / "radar_cube_doppler"
        reduced_files = (
            sorted(reduced_directory.glob("*.mat"))
            if reduced_directory.is_dir()
            else []
        )
        reduced_doppler_files.extend(reduced_files)
        sequences.append(
            {
                "name": sequence_root.name,
                "root": str(sequence_root),
                "radar_tesseract_mat_file_count": len(tensors),
                "radar_tesseract_mat_bytes": sum(
                    path.stat().st_size for path in tensors
                ),
                "label_file_count": (
                    len(tuple(label_directory.glob("*.txt")))
                    if label_directory.is_dir()
                    else 0
                ),
                "calibration_file_count": calibration_file_count,
                "description_file_count": len(description_paths),
                "description": description,
                "reduced_doppler_bev_file_count": len(reduced_files),
                "lidar_frame_file_counts": {
                    name: len(tuple((sequence_root / name).glob("*.pcd")))
                    for name in ("os1-128", "os2-64")
                    if (sequence_root / name).is_dir()
                },
            }
        )

    tensor_checks = []
    if inspect_tensor_headers:
        expected_shape = (
            axes.get("expected_arrDREA_shape") if axes["valid"] else None
        )
        tensor_checks = [
            _inspect_tensor(path, expected_shape)
            for path in tensor_paths[:maximum_tensor_headers]
        ]
    sampled_drea_count = sum(
        check["status"]
        in ("ok", "arrDREA_present_axes_unavailable", "shape_mismatch")
        for check in tensor_checks
    )
    sampled_shape_match_count = sum(
        check["status"] == "ok" for check in tensor_checks
    )
    if not axes["valid"]:
        if sampled_drea_count:
            status = "raw_drae_sample_found_axes_missing"
        elif tensor_paths:
            status = "tensor_files_unverified_axes_missing"
        else:
            status = "invalid_or_missing_global_axes"
    elif tensor_paths and not tensor_checks:
        status = "tensor_files_unverified"
    elif tensor_paths and any(check["status"] != "ok" for check in tensor_checks):
        status = "raw_drae_tensors_need_review"
    elif len(tensor_checks) < len(tensor_paths):
        status = "raw_drae_sample_valid_more_unchecked"
    elif tensor_paths and sampled_drea_count:
        status = "raw_drae_tensors_verified"
    elif reduced_doppler_files:
        status = "reduced_doppler_products_only"
    elif tensor_paths:
        status = "raw_drae_tensors_need_review"
    else:
        status = "no_doppler_products_found"

    return {
        "status": status,
        "root": str(dataset_root.resolve()),
        "global_axes": axes,
        "sequence_count": len(sequences),
        "radar_tesseract_mat_file_count": len(tensor_paths),
        "radar_tesseract_mat_bytes": total_tensor_bytes,
        "sampled_arrDREA_present_count": sampled_drea_count,
        "sampled_arrDREA_shape_match_count": sampled_shape_match_count,
        "reduced_doppler_bev_file_count": len(reduced_doppler_files),
        "sequence_summaries": sequences,
        "tensor_header_checks": tensor_checks,
        "tensor_headers_checked": len(tensor_checks),
        "unchecked_tensor_file_count": len(tensor_paths) - len(tensor_checks),
        "doppler_unit_status": (
            "unverified; confirm scale and sign against authorized sequence "
            "metadata before converting or scoring"
        ),
        "extrinsic_status": (
            "not inferred from info_calib.txt; verify a true radar-to-LiDAR "
            "transform independently before cross-sensor association"
        ),
        "next_requirement": (
            "Use only an authorized bounded raw-Doppler subset. Verify Doppler "
            "units/sign, ego-motion treatment, and sensor extrinsics before "
            "real-sequence monitor scoring."
        ),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, help="K-Radar dataset root")
    parser.add_argument(
        "--metadata-root",
        help="Optional K-Radar source/resources root containing the two axis MAT files",
    )
    parser.add_argument(
        "--inspect-tensor-headers",
        action="store_true",
        help="Inspect MAT variable names/shapes without loading tensor payloads",
    )
    parser.add_argument("--maximum-tensor-headers", type=int, default=5)
    parser.add_argument("--output", help="Write JSON report to this path")
    arguments = parser.parse_args(argv)
    report = audit_kradar_dataset(
        arguments.root,
        metadata_root=arguments.metadata_root,
        inspect_tensor_headers=arguments.inspect_tensor_headers,
        maximum_tensor_headers=arguments.maximum_tensor_headers,
    )
    serialized = json.dumps(report, indent=2, sort_keys=True)
    if arguments.output:
        output_path = Path(arguments.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
