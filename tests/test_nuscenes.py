import struct
import tempfile
import unittest
from pathlib import Path

from doppler_anchored.nuscenes import (
    read_nuscenes_radar_pcd,
    read_nuscenes_radar_pcd_with_diagnostics,
)


_HEADER = """# .PCD v0.7 - Point Cloud Data file format
VERSION 0.7
FIELDS x y z dyn_prop id rcs vx vy vx_comp vy_comp is_quality_valid ambig_state x_rms y_rms invalid_state pdh0 vx_rms vy_rms
SIZE 4 4 4 1 2 4 4 4 4 4 1 1 1 1 1 1 1 1
TYPE F F F I I F F F F F I I I I I I I I
COUNT 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1
WIDTH {count}
HEIGHT 1
VIEWPOINT 0 0 0 1 0 0 0
POINTS {count}
DATA binary
"""
_RECORD = struct.Struct("<fffbhfffffBBBBBBBB")


def _point(x, y, z, vx_comp, vy_comp, *, dyn_prop=0, ambig_state=3, invalid_state=0):
    return _RECORD.pack(
        x,
        y,
        z,
        dyn_prop,
        1,
        10.0,
        0.0,
        0.0,
        vx_comp,
        vy_comp,
        1,
        ambig_state,
        0,
        0,
        invalid_state,
        0,
        0,
        0,
    )


class NuScenesRadarPcdTests(unittest.TestCase):
    def _write_pcd(self, records):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "radar.pcd"
        header = _HEADER.format(count=len(records)).encode("ascii")
        path.write_bytes(header + b"".join(records))
        return str(path)

    def test_reads_compensated_velocity_and_applies_default_filters(self):
        path = self._write_pcd(
            (
                _point(10.0, 0.0, 0.0, 5.0, 0.0),
                _point(0.0, 10.0, 0.0, 0.0, -3.0),
                _point(10.0, 0.0, 0.0, 99.0, 0.0, invalid_state=1),
                _point(10.0, 0.0, 0.0, 99.0, 0.0, ambig_state=1),
            )
        )

        returns = read_nuscenes_radar_pcd(
            path,
            timestamp_seconds=12.5,
            frame_id="radar_front",
            sigma_mps=0.5,
        )

        self.assertEqual(len(returns), 2)
        self.assertEqual(
            [item.measured_radial_velocity_mps for item in returns], [5.0, -3.0]
        )
        self.assertTrue(all(item.timestamp_seconds == 12.5 for item in returns))
        self.assertTrue(all(item.frame_id == "radar_front" for item in returns))
        self.assertTrue(all(item.ego_motion_compensated for item in returns))
        self.assertTrue(all(item.invalid_state == 0 for item in returns))
        self.assertTrue(all(item.dyn_prop == 0 for item in returns))
        self.assertTrue(all(item.ambig_state == 3 for item in returns))

    def test_none_disables_default_state_filters(self):
        path = self._write_pcd(
            (_point(10.0, 0.0, 0.0, 5.0, 0.0, invalid_state=1),)
        )

        returns = read_nuscenes_radar_pcd(
            path,
            timestamp_seconds=1.0,
            frame_id="radar_front",
            sigma_mps=1.0,
            keep_states=None,
        )

        self.assertEqual(len(returns), 1)
        self.assertEqual(returns[0].invalid_state, 1)

    def test_non_finite_and_zero_range_points_are_counted_and_skipped(self):
        path = self._write_pcd(
            (
                _point(float("nan"), 1.0, 0.0, 1.0, 0.0),
                _point(0.0, 0.0, 0.0, 1.0, 0.0),
                _point(10.0, 0.0, 0.0, 1.0, 0.0),
            )
        )

        returns, diagnostics = read_nuscenes_radar_pcd_with_diagnostics(
            path,
            timestamp_seconds=1.0,
            frame_id="radar_front",
            sigma_mps=1.0,
            keep_states=None,
        )

        self.assertEqual(len(returns), 1)
        self.assertEqual(
            diagnostics,
            {
                "raw_pcd_point_count": 3,
                "non_finite_point_count": 1,
                "zero_range_point_count": 1,
            },
        )

    def test_rejects_truncated_payload(self):
        path = self._write_pcd((_point(10.0, 0.0, 0.0, 5.0, 0.0),))
        Path(path).write_bytes(Path(path).read_bytes()[:-1])

        with self.assertRaisesRegex(ValueError, "payload size"):
            read_nuscenes_radar_pcd(
                path,
                timestamp_seconds=1.0,
                frame_id="radar_front",
                sigma_mps=1.0,
            )

    def test_accepts_zero_filled_trailing_padding(self):
        path = self._write_pcd((_point(10.0, 0.0, 0.0, 5.0, 0.0),))
        Path(path).write_bytes(Path(path).read_bytes() + b"\x00" * 16)

        returns = read_nuscenes_radar_pcd(
            path,
            timestamp_seconds=1.0,
            frame_id="radar_front",
            sigma_mps=1.0,
        )

        self.assertEqual(len(returns), 1)

    def test_rejects_nonzero_trailing_data(self):
        path = self._write_pcd((_point(10.0, 0.0, 0.0, 5.0, 0.0),))
        Path(path).write_bytes(Path(path).read_bytes() + b"\x01")

        with self.assertRaisesRegex(ValueError, "payload size"):
            read_nuscenes_radar_pcd(
                path,
                timestamp_seconds=1.0,
                frame_id="radar_front",
                sigma_mps=1.0,
            )

    def test_rejects_nonpositive_uncertainty(self):
        path = self._write_pcd(())
        with self.assertRaises(ValueError):
            read_nuscenes_radar_pcd(
                path,
                timestamp_seconds=1.0,
                frame_id="radar_front",
                sigma_mps=0.0,
            )


if __name__ == "__main__":
    unittest.main()
