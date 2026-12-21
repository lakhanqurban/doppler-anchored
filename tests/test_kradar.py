import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.io import savemat

from doppler_anchored.kradar import (
    KRadarAxes,
    load_kradar_axes,
    read_kradar_tensor_mat,
)


class KRadarAxesTests(unittest.TestCase):
    def test_loads_official_matlab_axis_fields_and_converts_degrees(self):
        with tempfile.TemporaryDirectory() as directory:
            info_path = Path(directory) / "info_arr.mat"
            doppler_path = Path(directory) / "arr_doppler.mat"
            savemat(
                str(info_path),
                {
                    "arrRange": np.array([[1.0, 2.0]]),
                    "arrAzimuth": np.array([[-90.0, 0.0, 90.0]]),
                    "arrElevation": np.array([[-10.0, 10.0]]),
                },
            )
            savemat(
                str(doppler_path),
                {"arr_doppler": np.array([[-2.0, 0.0, 2.0]])},
            )

            axes = load_kradar_axes(
                str(info_path), str(doppler_path), doppler_scale_to_mps=0.5
            )

        self.assertEqual(axes.range_m.tolist(), [1.0, 2.0])
        self.assertAlmostEqual(axes.azimuth_rad[0], -np.pi / 2)
        self.assertAlmostEqual(axes.elevation_rad[1], np.deg2rad(10))
        self.assertEqual(axes.doppler_mps.tolist(), [-1.0, 0.0, 1.0])

    def test_accepts_zero_range_axis_bin(self):
        axes = KRadarAxes(
            range_m=np.array([0.0, 1.0]),
            azimuth_rad=np.array([0.0]),
            elevation_rad=np.array([0.0]),
            doppler_mps=np.array([-1.0, 1.0]),
        )
        self.assertEqual(axes.range_m[0], 0.0)

    def test_rejects_non_monotonic_bin_axes(self):
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            KRadarAxes(
                range_m=np.array([1.0, 2.0]),
                azimuth_rad=np.array([0.0, 1.0]),
                elevation_rad=np.array([0.0]),
                doppler_mps=np.array([-1.0, 1.0, 0.0]),
            )


class KRadarTensorReaderTests(unittest.TestCase):
    def _write_tensor(self, tensor):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "tesseract.mat"
        savemat(str(path), {"arrDREA": tensor})
        return str(path)

    def setUp(self):
        self.axes = KRadarAxes(
            range_m=np.array([10.0, 20.0]),
            azimuth_rad=np.array([-np.pi / 2, 0.0, np.pi / 2]),
            elevation_rad=np.array([0.0]),
            doppler_mps=np.array([-2.0, 0.0, 2.0]),
        )

    def test_selects_strongest_doppler_peak_and_converts_drea_coordinates(self):
        tensor = np.zeros((3, 2, 1, 3), dtype=np.float32)
        tensor[2, 0, 0, 1] = 9.0
        tensor[0, 1, 0, 0] = 7.0
        path = self._write_tensor(tensor)

        returns = read_kradar_tensor_mat(
            path,
            self.axes,
            timestamp_seconds=3.0,
            frame_id="kradar_radar",
            sigma_mps=0.4,
            min_power=1.0,
        )

        self.assertEqual(len(returns), 2)
        self.assertEqual(returns[0].position_xyz_m, (10.0, 0.0, 0.0))
        self.assertEqual(returns[0].measured_radial_velocity_mps, 2.0)
        self.assertAlmostEqual(returns[1].position_xyz_m[0], 0.0)
        self.assertAlmostEqual(returns[1].position_xyz_m[1], 20.0)
        self.assertEqual(returns[1].measured_radial_velocity_mps, -2.0)
        self.assertTrue(all(item.timestamp_seconds == 3.0 for item in returns))

    def test_filters_by_power_before_capping_return_count(self):
        tensor = np.zeros((3, 2, 1, 3), dtype=np.float32)
        tensor[1, 0, 0, 0] = 2.0
        tensor[2, 1, 0, 2] = 8.0
        path = self._write_tensor(tensor)

        returns = read_kradar_tensor_mat(
            path,
            self.axes,
            timestamp_seconds=1.0,
            frame_id="kradar_radar",
            sigma_mps=1.0,
            min_power=1.0,
            max_returns=1,
        )

        self.assertEqual(len(returns), 1)
        self.assertEqual(returns[0].measured_radial_velocity_mps, 2.0)
        self.assertAlmostEqual(returns[0].position_xyz_m[0], 0.0)
        self.assertAlmostEqual(returns[0].position_xyz_m[1], -20.0)

    def test_skips_zero_range_cells(self):
        axes = KRadarAxes(
            range_m=np.array([0.0, 1.0]),
            azimuth_rad=np.array([0.0]),
            elevation_rad=np.array([0.0]),
            doppler_mps=np.array([-1.0, 1.0]),
        )
        tensor = np.ones((2, 2, 1, 1), dtype=np.float32)
        path = self._write_tensor(tensor)

        returns = read_kradar_tensor_mat(
            path,
            axes,
            timestamp_seconds=1.0,
            frame_id="kradar_radar",
            sigma_mps=1.0,
            min_power=0.0,
        )

        self.assertEqual(len(returns), 1)
        self.assertEqual(returns[0].position_xyz_m, (1.0, 0.0, 0.0))

    def test_zero_range_does_not_consume_return_cap(self):
        axes = KRadarAxes(
            range_m=np.array([0.0, 1.0]),
            azimuth_rad=np.array([0.0]),
            elevation_rad=np.array([0.0]),
            doppler_mps=np.array([-1.0, 1.0]),
        )
        tensor = np.zeros((2, 2, 1, 1), dtype=np.float32)
        tensor[0, 0, 0, 0] = 100.0
        tensor[1, 1, 0, 0] = 10.0
        path = self._write_tensor(tensor)

        returns = read_kradar_tensor_mat(
            path,
            axes,
            timestamp_seconds=1.0,
            frame_id="kradar_radar",
            sigma_mps=1.0,
            min_power=0.0,
            max_returns=1,
        )

        self.assertEqual(len(returns), 1)
        self.assertEqual(returns[0].position_xyz_m, (1.0, 0.0, 0.0))
        self.assertEqual(returns[0].measured_radial_velocity_mps, 1.0)

    def test_rejects_tensor_shape_mismatch_and_missing_variable(self):
        shape_mismatch = self._write_tensor(np.zeros((2, 2, 1, 3)))
        with self.assertRaisesRegex(ValueError, "does not match expected DREA axes"):
            read_kradar_tensor_mat(
                shape_mismatch,
                self.axes,
                timestamp_seconds=0.0,
                frame_id="kradar",
                sigma_mps=1.0,
                min_power=0.0,
            )

        with tempfile.TemporaryDirectory() as directory:
            missing_path = Path(directory) / "missing.mat"
            savemat(str(missing_path), {"other": np.zeros((1,))})
            with self.assertRaisesRegex(ValueError, "missing arrDREA"):
                read_kradar_tensor_mat(
                    str(missing_path),
                    self.axes,
                    timestamp_seconds=0.0,
                    frame_id="kradar",
                    sigma_mps=1.0,
                    min_power=0.0,
                )


if __name__ == "__main__":
    unittest.main()
