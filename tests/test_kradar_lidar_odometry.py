import tempfile
import unittest
from pathlib import Path

import numpy as np

from doppler_anchored.kradar_lidar_odometry import (
    _estimate_planar_transform,
    _read_ascii_pcd_xyz,
    _stop_candidates,
    _voxel_downsample,
)


class KRadarLidarOdometryTests(unittest.TestCase):
    def test_icp_recovers_small_planar_transform(self):
        rng = np.random.default_rng(42)
        source = rng.uniform((-30.0, -20.0), (30.0, 20.0), size=(1200, 2))
        angle = 0.012
        rotation = np.array(
            [
                [np.cos(angle), np.sin(angle)],
                [-np.sin(angle), np.cos(angle)],
            ]
        )
        translation = np.array([0.18, -0.07])
        target = source.dot(rotation) + translation

        result = _estimate_planar_transform(source, target)

        self.assertEqual(result["status"], "converged")
        self.assertAlmostEqual(result["translation_magnitude_m"], np.linalg.norm(translation), places=2)
        self.assertAlmostEqual(result["yaw_source_to_target_rad"], -angle, places=2)
        self.assertGreater(result["inlier_fraction"], 0.8)

    def test_reads_and_voxel_downsamples_ascii_pcd(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scan.pcd"
            path.write_text(
                "# .PCD v0.7\nVERSION 0.7\nFIELDS x y z intensity\n"
                "SIZE 4 4 4 4\nTYPE F F F F\nCOUNT 1 1 1 1\n"
                "WIDTH 4\nHEIGHT 1\nPOINTS 4\nDATA ascii\n"
                "5 0 0 1\n5.1 0 0 1\n10 2 0 1\n0 0 0 1\n",
                encoding="ascii",
            )
            points = _read_ascii_pcd_xyz(path)
            sampled = _voxel_downsample(
                points, voxel_size_m=0.5, maximum_points=100
            )

        self.assertEqual(points.shape, (3, 2))
        self.assertEqual(sampled.shape, (2, 2))

    def test_stop_candidate_requires_consecutive_quality_pairs(self):
        pairs = [
            {
                "status": "converged",
                "source_lidar_index": index,
                "target_lidar_index": index + 1,
                "source_timestamp_seconds": index * 0.1,
                "target_timestamp_seconds": (index + 1) * 0.1,
                "speed_mps": 0.1,
                "inlier_fraction": 0.5,
                "median_correspondence_residual_m": 0.1,
            }
            for index in range(10)
        ]

        candidates = _stop_candidates(
            pairs,
            speed_threshold_mps=0.3,
            minimum_duration_seconds=0.5,
            minimum_inlier_fraction=0.25,
            maximum_median_residual_m=0.5,
        )

        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0]["pair_count"], 10)
        self.assertAlmostEqual(candidates[0]["duration_seconds"], 1.0)


if __name__ == "__main__":
    unittest.main()
