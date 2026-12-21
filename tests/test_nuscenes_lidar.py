import struct
import tempfile
import unittest
from pathlib import Path

from doppler_anchored.nuscenes import read_nuscenes_lidar_bin


class NuScenesLidarBinTests(unittest.TestCase):
    def test_reads_five_float_points(self):
        point = struct.pack("<fffff", 1.0, 2.0, 3.0, 0.5, 7.0)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lidar.bin"
            path.write_bytes(point * 2)

            points = read_nuscenes_lidar_bin(str(path))

        self.assertEqual(len(points), 2)
        self.assertEqual(points[0], (1.0, 2.0, 3.0, 0.5, 7.0))

    def test_rejects_incomplete_point(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lidar.bin"
            path.write_bytes(b"\x00" * 19)

            with self.assertRaisesRegex(ValueError, "five-float"):
                read_nuscenes_lidar_bin(str(path))


if __name__ == "__main__":
    unittest.main()
