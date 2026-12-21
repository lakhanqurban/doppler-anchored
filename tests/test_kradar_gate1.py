import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.io import savemat

from doppler_anchored.kradar_gate1 import (
    _presence_blocked_cv,
    _presence_temporal_split,
    run_kradar_gate1,
)


class KRadarGate1Tests(unittest.TestCase):
    def _make_dataset(self, root):
        resources = root / "resources"
        resources.mkdir()
        savemat(
            str(resources / "info_arr.mat"),
            {
                "arrRange": np.arange(1.0, 61.0).reshape(1, -1),
                "arrAzimuth": np.array([[-53.0, 0.0, 53.0]]),
                "arrElevation": np.array([[-5.0, 5.0]]),
            },
        )
        savemat(
            str(resources / "arr_doppler.mat"),
            {"arr_doppler": np.array([[-1.0, 0.0, 1.0]])},
        )
        sequence = root / "1"
        for folder in ("info_calib", "info_label", "radar_tesseract"):
            (sequence / folder).mkdir(parents=True)
        (sequence / "description.txt").write_text(
            "urban,night,normal", encoding="utf-8"
        )
        (sequence / "info_calib" / "calib_radar_lidar.txt").write_text(
            "frame difference,x,y\n32,0,0\n", encoding="utf-8"
        )
        for lidar_index in range(1, 5):
            radar_index = lidar_index + 32
            timestamp = 1000.0 + lidar_index / 10.0
            label = (
                "* idx(tesseract_os2-64)=({:05d}_{:05d}), timestamp={:.6f}\n"
                "*, 0, 7, Sedan, {:.1f}, 0, 0, 0, 2, 1, 1\n"
            ).format(radar_index, lidar_index, timestamp, 10.0 + lidar_index / 2.0)
            (sequence / "info_label" / "{:05d}_{:05d}.txt".format(
                radar_index, lidar_index
            )).write_text(label, encoding="utf-8")
            tensor = np.zeros((3, 60, 2, 3), dtype=np.float64)
            tensor[2, min(59, int(10 + lidar_index / 2.0)), 1, 1] = 100.0
            savemat(
                str(sequence / "radar_tesseract" / "tesseract_{:05d}.mat".format(
                    radar_index
                )),
                {"arrDREA": tensor},
            )

    def test_runs_bounded_frames_and_preserves_source_tensors(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._make_dataset(root)
            report = run_kradar_gate1(str(root), maximum_frames=4)

            self.assertEqual(report["status"], "diagnostic_only")
            self.assertEqual(report["frames_processed"], 4)
            self.assertEqual(report["axis_bins"]["doppler"], 3)
            self.assertEqual(report["motion_check"]["track_range_rate_pairs"], 3)
            self.assertEqual(
                report["gate1_assessment"]["result"], "not_cleared"
            )
            self.assertEqual(
                report["os2_label_timestamp_check"]["timestamps_missing"], 4
            )
            self.assertFalse(report["raw_tensors_deleted"])
            self.assertTrue(
                (root / "1" / "radar_tesseract" / "tesseract_00033.mat").is_file()
            )
            self.assertEqual(
                report["requested_lidar_index_interval"], [1, 4]
            )

    def test_rejects_an_invalid_frame_limit(self):
        with self.assertRaisesRegex(ValueError, "at least two"):
            run_kradar_gate1("not-used", maximum_frames=1)

    def test_presence_threshold_is_calibrated_only_on_first_temporal_split(self):
        frames = [
            {
                "positive_score_max_ratio_to_q999": 2.0,
                "negative_score_max_ratio_to_q999": float(index),
            }
            for index in range(10)
        ]
        result = _presence_temporal_split(frames)

        self.assertEqual(result["calibration_frames"], 6)
        self.assertEqual(result["holdout_frames"], 4)
        self.assertEqual(result["status"], "evaluated")
        self.assertAlmostEqual(result["calibration_negative_q95_threshold"], 4.75)
        self.assertEqual(result["holdout_negative_false_alarm_fraction"], 1.0)

    def test_presence_blocked_cv_uses_contiguous_blocks_and_range_bins(self):
        frames = [
            {
                "lidar_index": index + 1,
                "positive_rois": [{"range_m": 12.0, "score": 2.0}],
                "negative_rois": [
                    {"range_m": 14.0, "score": float(index + 1)}
                ],
            }
            for index in range(10)
        ]

        result = _presence_blocked_cv(
            frames,
            folds=5,
            purge_frames=0,
            range_edges_m=(0.0, 20.0, 40.0),
        )

        self.assertEqual(result["status"], "evaluated")
        self.assertEqual(result["fold_count"], 5)
        near_bin, far_bin = result["range_results"]
        self.assertEqual(near_bin["status"], "evaluated")
        self.assertEqual(near_bin["heldout_positive_roi_count"], 10)
        self.assertEqual(near_bin["heldout_negative_roi_count"], 10)
        self.assertEqual(len(near_bin["folds"]), 5)
        self.assertEqual(far_bin["status"], "insufficient_calibration_data")


if __name__ == "__main__":
    unittest.main()
