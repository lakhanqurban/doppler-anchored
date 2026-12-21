import unittest

from doppler_anchored.association import RadarReturn, Track
from doppler_anchored.pipeline import evaluate_track_integrity


class EvaluateTrackIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.track = Track(
            track_id="vehicle-1",
            center_xyz_m=(10.0, 0.0, 0.0),
            dimensions_xyz_m=(4.0, 2.0, 2.0),
            yaw_rad=0.0,
            velocity_xyz_mps=(5.0, 0.0, 0.0),
            timestamp_seconds=1.0,
            frame_id="radar",
        )

    def test_motion_and_presence_checks_combine_per_frame(self):
        returns = (
            RadarReturn(
                (10.0, 0.0, 0.0),
                measured_radial_velocity_mps=9.0,
                sigma_mps=1.0,
                timestamp_seconds=1.0,
                frame_id="radar",
            ),
        )

        evidence = evaluate_track_integrity(
            self.track,
            (0.0, 0.0, 0.0),
            returns,
            doppler_threshold=3.0,
            absence_probability=0.1,
            absence_threshold=0.8,
        )

        self.assertEqual(evidence.motion.associated_return_count, 1)
        self.assertEqual(evidence.motion.median_normalized_residual, 4.0)
        self.assertEqual(evidence.robustness, 1.0)

    def test_presence_check_remains_available_without_doppler_returns(self):
        evidence = evaluate_track_integrity(
            self.track,
            (0.0, 0.0, 0.0),
            (),
            doppler_threshold=3.0,
            absence_probability=0.95,
            absence_threshold=0.8,
        )

        self.assertIsNone(evidence.motion.median_normalized_residual)
        self.assertAlmostEqual(evidence.robustness, 0.15)


if __name__ == "__main__":
    unittest.main()
