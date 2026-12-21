import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.io import savemat

from doppler_anchored.kradar_dataset_audit import audit_kradar_dataset


class KRadarDatasetAuditTests(unittest.TestCase):
    def _write_axes(self, root):
        resources = root / "resources"
        resources.mkdir(parents=True)
        savemat(
            str(resources / "info_arr.mat"),
            {
                "arrRange": np.array([[1.0, 2.0]]),
                "arrAzimuth": np.array([[-90.0, 0.0, 90.0]]),
                "arrElevation": np.array([[-10.0, 10.0]]),
            },
        )
        savemat(
            str(resources / "arr_doppler.mat"),
            {"arr_doppler": np.array([[-2.0, 0.0, 2.0]])},
        )

    def test_missing_dataset_root_is_reported_without_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "missing"
            report = audit_kradar_dataset(str(root))

        self.assertEqual(report["status"], "dataset_root_missing")
        self.assertEqual(report["sampled_arrDREA_present_count"], 0)

    def test_reports_raw_tensor_shape_without_loading_tensor_payload(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._write_axes(root)
            sequence = root / "sequences" / "sequence_001"
            (sequence / "radar_tesseract").mkdir(parents=True)
            (sequence / "info_label").mkdir()
            (sequence / "info_label" / "000001.txt").write_text("", encoding="utf-8")
            (sequence / "info_calib").mkdir()
            (sequence / "info_calib" / "calib_radar_lidar.txt").write_text(
                "", encoding="utf-8"
            )
            (sequence / "description.txt").write_text(
                "urban,night,normal", encoding="utf-8"
            )
            (sequence / "os2-64").mkdir()
            (sequence / "os2-64" / "os2-64_000001.pcd").write_bytes(b"")
            backup_labels = sequence / "info_label_rev" / "001_backup" / "info_label"
            backup_labels.mkdir(parents=True)
            (backup_labels / "000001.txt").write_text("", encoding="utf-8")
            savemat(
                str(sequence / "radar_tesseract" / "000001.mat"),
                {"arrDREA": np.zeros((3, 2, 2, 3), dtype=np.float32)},
            )

            report = audit_kradar_dataset(
                str(root), inspect_tensor_headers=True, maximum_tensor_headers=1
            )

        self.assertEqual(report["status"], "raw_drae_tensors_verified")
        self.assertEqual(report["sequence_count"], 1)
        self.assertEqual(report["sampled_arrDREA_present_count"], 1)
        self.assertEqual(report["radar_tesseract_mat_file_count"], 1)
        self.assertEqual(report["tensor_headers_checked"], 1)
        self.assertEqual(report["tensor_header_checks"][0]["status"], "ok")
        self.assertEqual(
            report["tensor_header_checks"][0]["arrDREA_shape"], [3, 2, 2, 3]
        )
        self.assertEqual(report["sequence_summaries"][0]["calibration_file_count"], 1)
        self.assertEqual(
            report["sequence_summaries"][0]["description"], "urban,night,normal"
        )
        self.assertEqual(
            report["sequence_summaries"][0]["lidar_frame_file_counts"]["os2-64"], 1
        )
        self.assertIn("unverified", report["doppler_unit_status"])
        self.assertIn("not inferred", report["extrinsic_status"])

    def test_distinguishes_reduced_only_products_from_raw_drea(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._write_axes(root)
            sequence = root / "sequence_001"
            (sequence / "info_label").mkdir(parents=True)
            (sequence / "radar_cube_doppler").mkdir()
            savemat(
                str(sequence / "radar_cube_doppler" / "000001.mat"),
                {"arr_zyx": np.zeros((2, 2, 2), dtype=np.float32)},
            )

            report = audit_kradar_dataset(str(root))

        self.assertEqual(report["status"], "reduced_doppler_products_only")
        self.assertEqual(report["sampled_arrDREA_present_count"], 0)
        self.assertEqual(report["reduced_doppler_bev_file_count"], 1)

    def test_flags_tensor_shape_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._write_axes(root)
            tensor_directory = root / "sequence_001" / "radar_tesseract"
            tensor_directory.mkdir(parents=True)
            savemat(
                str(tensor_directory / "000001.mat"),
                {"arrDREA": np.zeros((2, 2, 2, 3), dtype=np.float32)},
            )

            report = audit_kradar_dataset(
                str(root), inspect_tensor_headers=True, maximum_tensor_headers=1
            )

        self.assertEqual(report["status"], "raw_drae_tensors_need_review")
        self.assertEqual(
            report["tensor_header_checks"][0]["status"], "shape_mismatch"
        )

    def test_does_not_claim_raw_tensor_presence_without_header_inspection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._write_axes(root)
            tensor_directory = root / "sequence_001" / "radar_tesseract"
            tensor_directory.mkdir(parents=True)
            savemat(
                str(tensor_directory / "000001.mat"),
                {"arrDREA": np.zeros((3, 2, 2, 3), dtype=np.float32)},
            )

            report = audit_kradar_dataset(str(root))

        self.assertEqual(report["status"], "tensor_files_unverified")
        self.assertEqual(report["sampled_arrDREA_present_count"], 0)
        self.assertEqual(report["radar_tesseract_mat_file_count"], 1)

    def test_detects_arrdrea_when_global_axes_are_not_available(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tensor_directory = root / "sequence_001" / "radar_tesseract"
            tensor_directory.mkdir(parents=True)
            savemat(
                str(tensor_directory / "000001.mat"),
                {"arrDREA": np.zeros((3, 2, 2, 3), dtype=np.float32)},
            )

            report = audit_kradar_dataset(
                str(root), inspect_tensor_headers=True, maximum_tensor_headers=1
            )

        self.assertEqual(report["status"], "raw_drae_sample_found_axes_missing")
        self.assertEqual(report["sampled_arrDREA_present_count"], 1)
        self.assertEqual(
            report["tensor_header_checks"][0]["status"],
            "arrDREA_present_axes_unavailable",
        )

    def test_reads_global_axes_from_separate_metadata_root(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "dataset"
            metadata_root = Path(directory) / "framework"
            root.mkdir()
            self._write_axes(metadata_root)
            tensor_directory = root / "sequence_001" / "radar_tesseract"
            tensor_directory.mkdir(parents=True)
            savemat(
                str(tensor_directory / "000001.mat"),
                {"arrDREA": np.zeros((3, 2, 2, 3), dtype=np.float32)},
            )

            report = audit_kradar_dataset(
                str(root),
                metadata_root=str(metadata_root),
                inspect_tensor_headers=True,
                maximum_tensor_headers=1,
            )

        self.assertEqual(report["status"], "raw_drae_tensors_verified")
        self.assertTrue(report["global_axes"]["valid"])
        self.assertEqual(
            report["tensor_header_checks"][0]["status"], "ok"
        )


if __name__ == "__main__":
    unittest.main()
