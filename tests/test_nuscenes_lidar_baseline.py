import unittest

from doppler_anchored.association import Track
from doppler_anchored.nuscenes_lidar_baseline import (
    _predict_track_to_time,
    evaluate_nuscenes_lidar_baseline,
)



class CausalTrackPredictionTests(unittest.TestCase):
    def test_extrapolates_track_forward_without_changing_velocity(self):
        track = Track(
            track_id="track-1",
            center_xyz_m=(1.0, 2.0, 3.0),
            dimensions_xyz_m=(4.0, 2.0, 1.5),
            yaw_rad=0.0,
            velocity_xyz_mps=(2.0, -1.0, 0.5),
            timestamp_seconds=1.0,
            frame_id="global",
        )

        predicted = _predict_track_to_time(track, 1.25)

        self.assertEqual(predicted.center_xyz_m, (1.5, 1.75, 3.125))
        self.assertEqual(predicted.velocity_xyz_mps, track.velocity_xyz_mps)
        self.assertEqual(predicted.timestamp_seconds, 1.25)

    def test_rejects_prediction_into_the_past(self):
        track = Track(
            track_id="track-1",
            center_xyz_m=(0.0, 0.0, 0.0),
            dimensions_xyz_m=(1.0, 1.0, 1.0),
            yaw_rad=0.0,
            velocity_xyz_mps=(0.0, 0.0, 0.0),
            timestamp_seconds=1.0,
            frame_id="global",
        )

        with self.assertRaisesRegex(ValueError, "must not precede"):
            _predict_track_to_time(track, 0.9)


class SceneSplitTests(unittest.TestCase):
    def test_rejects_unknown_scene_split(self):
        with self.assertRaisesRegex(ValueError, "scene_split"):
            evaluate_nuscenes_lidar_baseline(
                "unused",
                max_samples=1,
                scene_split="test",
            )


if __name__ == "__main__":
    unittest.main()
