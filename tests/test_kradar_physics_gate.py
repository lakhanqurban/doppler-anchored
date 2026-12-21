import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.io import savemat

from doppler_anchored.kradar_physics_gate import (
    _azimuth_balanced_sample,
    _fit_static_doppler,
    _read_ascii_pcd_xy,
    _strongest_per_azimuth,
    _write_overlay_svg,
    _write_doppler_azimuth_svg,
    run_kradar_physics_gate,
)


class KRadarPhysicsGateTests(unittest.TestCase):
    def test_ransac_recovers_static_scene_harmonic_with_outliers(self):
        azimuth = np.linspace(-0.9, 0.9, 240)
        expected = 0.13 - 0.8 * np.cos(azimuth) + 0.35 * np.sin(azimuth)
        observed = expected.copy()
        observed[::4] += np.linspace(0.7, 1.4, observed[::4].size)

        result = _fit_static_doppler(
            azimuth,
            observed,
            residual_threshold=0.02,
            seed=22,
        )

        self.assertEqual(result["status"], "evaluated")
        self.assertGreater(result["inlier_fraction"], 0.70)
        self.assertAlmostEqual(result["intercept_native_units"], 0.13, places=2)
        self.assertAlmostEqual(
            result["cosine_coefficient_native_units"], -0.8, places=2
        )
        self.assertAlmostEqual(
            result["sine_coefficient_native_units"], 0.35, places=2
        )

    def test_ransac_reports_insufficient_background(self):
        result = _fit_static_doppler(
            np.arange(10.0),
            np.arange(10.0),
            residual_threshold=0.1,
            seed=1,
        )

        self.assertEqual(result["status"], "insufficient_background_cells")

    def test_candidate_sampling_preserves_azimuth_coverage(self):
        candidate_mask = np.ones((4, 2, 6), dtype=bool)
        sampled = _azimuth_balanced_sample(
            candidate_mask,
            maximum_per_azimuth=3,
            seed=4,
        )
        azimuth_indices = np.unravel_index(sampled, candidate_mask.shape)[2]
        counts = np.bincount(azimuth_indices, minlength=6)

        self.assertEqual(sampled.size, 18)
        self.assertTrue(np.all(counts == 3))

    def test_strongest_per_azimuth_obeys_power_filtered_candidates(self):
        candidate_mask = np.array(
            [[[True, False], [True, True]], [[False, True], [True, False]]]
        )
        peak_power = np.array(
            [[[3.0, 0.0], [8.0, 5.0]], [[0.0, 9.0], [4.0, 0.0]]]
        )
        doppler_indices = np.array(
            [[[1, 0], [2, 1]], [[0, 3], [0, 0]]]
        )
        doppler_axis = np.array([-1.0, -0.5, 0.5, 1.0])
        azimuth_deg = np.array([-10.0, 10.0])

        points = _strongest_per_azimuth(
            candidate_mask,
            peak_power,
            doppler_indices,
            doppler_axis,
            azimuth_deg,
        )

        self.assertEqual(len(points), 2)
        self.assertEqual([point["peak_power"] for point in points], [8.0, 9.0])
        self.assertEqual([point["doppler_bin"] for point in points], [2, 3])

    def test_reads_ascii_pcd_and_writes_caveated_overlay(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pcd = root / "tiny.pcd"
            pcd.write_text(
                "# .PCD v0.7\nVERSION 0.7\nFIELDS x y z\n"
                "SIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n"
                "WIDTH 2\nHEIGHT 1\nPOINTS 2\nDATA ascii\n"
                "4 1 0\n10 -2 0\n",
                encoding="ascii",
            )
            points = _read_ascii_pcd_xy(pcd)
            self.assertEqual(points.shape, (2, 2))
            svg = root / "overlay.svg"
            _write_overlay_svg(
                points,
                np.array([[5.0, -1.0]]),
                svg,
                label_offset_xy=(-2.54, 0.3),
            )
            content = svg.read_text(encoding="utf-8")
            self.assertIn("Overlay using label XY offset only", content)
            self.assertIn("not calibrated", content)
            plot = root / "doppler-azimuth.svg"
            harmonic = _write_doppler_azimuth_svg(
                [
                    {"azimuth_deg": -20.0, "doppler_native_units": -0.5},
                    {"azimuth_deg": 0.0, "doppler_native_units": -1.0},
                    {"azimuth_deg": 20.0, "doppler_native_units": -0.5},
                ],
                plot,
                power_threshold=3.0,
            )
            self.assertTrue(plot.is_file())
            self.assertGreater(harmonic["r_squared"], 0.0)

    def test_runs_gate0_on_bounded_synthetic_dataset(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            resources = root / "resources"
            resources.mkdir()
            ranges = np.arange(1.0, 61.0)
            azimuth_deg = np.linspace(-53.0, 53.0, 61)
            elevation_deg = np.array([-5.0, 5.0])
            doppler = np.linspace(-2.0, 2.0, 64)
            savemat(
                str(resources / "info_arr.mat"),
                {
                    "arrRange": ranges.reshape(1, -1),
                    "arrAzimuth": azimuth_deg.reshape(1, -1),
                    "arrElevation": elevation_deg.reshape(1, -1),
                },
            )
            savemat(
                str(resources / "arr_doppler.mat"),
                {"arr_doppler": doppler.reshape(1, -1)},
            )
            sequence = root / "1"
            for name in ("info_calib", "info_label", "radar_tesseract", "os2-64", "time_info"):
                (sequence / name).mkdir(parents=True)
            (sequence / "info_calib" / "calib_radar_lidar.txt").write_text(
                "frame difference,x,y\n32,0,0\n", encoding="utf-8"
            )

            expected_by_azimuth = (
                -0.8 * np.cos(np.deg2rad(azimuth_deg))
                + 0.35 * np.sin(np.deg2rad(azimuth_deg))
            )
            tensor = np.zeros(
                (doppler.size, ranges.size, elevation_deg.size, azimuth_deg.size),
                dtype=np.float64,
            )
            for azimuth_index, expected in enumerate(expected_by_azimuth):
                doppler_index = int(np.argmin(np.abs(doppler - expected)))
                tensor[doppler_index, :, :, azimuth_index] = 10.0

            timestamp_rows = []
            for lidar_index in (1, 2):
                radar_index = lidar_index + 32
                timestamp = 1000.0 + lidar_index / 10.0
                timestamp_rows.append(
                    "os2-64_{:05d}.pcd, {:.6f}".format(lidar_index, timestamp)
                )
                (sequence / "info_label" / "{:05d}_{:05d}.txt".format(
                    radar_index, lidar_index
                )).write_text(
                    "* idx(tesseract_os2-64)=({:05d}_{:05d}), timestamp={:.6f}\n"
                    "*, 0, 1, Sedan, 30, 0, 0, 0, 2, 1, 1\n".format(
                        radar_index, lidar_index, timestamp
                    ),
                    encoding="utf-8",
                )
                savemat(
                    str(
                        sequence
                        / "radar_tesseract"
                        / "tesseract_{:05d}.mat".format(radar_index)
                    ),
                    {"arrDREA": tensor},
                )
                (sequence / "os2-64" / "os2-64_{:05d}.pcd".format(
                    lidar_index
                )).write_text(
                    "# .PCD v0.7\nVERSION 0.7\nFIELDS x y z\n"
                    "SIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n"
                    "WIDTH 2\nHEIGHT 1\nPOINTS 2\nDATA ascii\n"
                    "4 1 0\n10 -2 0\n",
                    encoding="ascii",
                )
            (sequence / "time_info" / "os2-64.txt").write_text(
                "\n".join(timestamp_rows) + "\n", encoding="utf-8"
            )

            overlay = root / "gate0.svg"
            doppler_plot = root / "doppler-vs-azimuth.svg"
            result = run_kradar_physics_gate(
                str(root),
                maximum_frames=2,
                maximum_candidates_per_frame=500,
                overlay_path=str(overlay),
                doppler_plot_path=str(doppler_plot),
            )

            self.assertEqual(result["frames_processed"], 2)
            self.assertEqual(
                result["os2_label_timestamp_check"]["timestamps_checked"], 2
            )
            self.assertEqual(
                result["gate0_assessment"]["result"],
                "static_pattern_partial_pass_absolute_check_blocked",
            )
            self.assertEqual(
                result["object_motion_assessment"][
                    "ground_truth_moving_object_count"
                ],
                None,
            )
            self.assertTrue(overlay.is_file())
            self.assertTrue(doppler_plot.is_file())
            plot_content = doppler_plot.read_text(encoding="utf-8")
            self.assertIn("Doppler axis (native units; unverified)", plot_content)
            self.assertEqual(
                result["frame_results"][0]["strongest_per_azimuth_plot"]["status"],
                "written",
            )
            self.assertIn(
                "r_squared",
                result["frame_results"][0]["strongest_per_azimuth_plot"][
                    "first_harmonic_least_squares"
                ],
            )
            self.assertIn(
                "flat_spectrum_cell_count",
                result["frame_results"][0]["spectrum_quality"],
            )
            self.assertEqual(
                result["frame_results"][0]["spectrum_quality"][
                    "multi_bin_maximum_tie_cell_count"
                ],
                0,
            )
            self.assertEqual(result["raw_tensors_deleted"], False)


if __name__ == "__main__":
    unittest.main()
