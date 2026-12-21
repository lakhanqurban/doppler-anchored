import unittest

from doppler_anchored.association import Track
from doppler_anchored.lidar_baseline import (
    ConstantVelocityTracker,
    detect_lidar_clusters,
    match_centers,
)
from doppler_anchored.nuscenes_lidar_baseline import _select_lidar_track_config


def _detection(x, timestamp, *, frame_id="global"):
    return Track(
        track_id="cluster",
        center_xyz_m=(x, 0.0, 0.0),
        dimensions_xyz_m=(2.0, 1.0, 1.0),
        yaw_rad=0.0,
        velocity_xyz_mps=(0.0, 0.0, 0.0),
        timestamp_seconds=timestamp,
        frame_id=frame_id,
    )


class LidarClusterDetectorTests(unittest.TestCase):
    def test_clusters_separated_objects_and_removes_ground_height(self):
        first = [
            (x, y, z, 1.0, 0.0)
            for x in (4.0, 4.2, 4.4)
            for y in (0.0, 0.4)
            for z in (0.0, 0.4)
        ]
        second = [
            (x, y, z, 1.0, 0.0)
            for x in (9.0, 9.2, 9.4)
            for y in (0.0, 0.4)
            for z in (0.0, 0.4)
        ]
        ground = [(float(x), 2.0, -1.6, 0.0, 0.0) for x in range(10)]

        detections = detect_lidar_clusters(
            first + second + ground,
            timestamp_seconds=1.0,
            frame_id="lidar",
        )

        self.assertEqual(len(detections), 2)
        self.assertAlmostEqual(detections[0].center_xyz_m[0], 4.2)
        self.assertAlmostEqual(detections[1].center_xyz_m[0], 9.2)
        self.assertTrue(all(detection.frame_id == "lidar" for detection in detections))

    def test_returns_empty_for_empty_cloud(self):
        self.assertEqual(
            detect_lidar_clusters(
                [], timestamp_seconds=1.0, frame_id="lidar"
            ),
            (),
        )

    def test_rejects_nonfinite_points(self):
        with self.assertRaisesRegex(ValueError, "finite"):
            detect_lidar_clusters(
                [(float("nan"), 0.0, 0.0)],
                timestamp_seconds=1.0,
                frame_id="lidar",
            )


class ConstantVelocityTrackerTests(unittest.TestCase):
    def test_confirms_track_and_estimates_global_velocity(self):
        tracker = ConstantVelocityTracker()
        self.assertEqual(tracker.update((_detection(0.0, 0.0),), 0.0), ())

        tracks = tracker.update((_detection(1.0, 1.0),), 1.0)

        self.assertEqual(len(tracks), 1)
        self.assertEqual(tracks[0].track_id, "lidar-track-1")
        self.assertEqual(tracks[0].velocity_xyz_mps, (0.5, 0.0, 0.0))

    def test_unmatched_frame_does_not_emit_stale_track(self):
        tracker = ConstantVelocityTracker(maximum_missed_frames=2)
        tracker.update((_detection(0.0, 0.0),), 0.0)
        self.assertEqual(len(tracker.update((_detection(0.2, 0.1),), 0.1)), 1)

        self.assertEqual(tracker.update((), 0.2), ())

    def test_rejects_nonincreasing_timestamps(self):
        tracker = ConstantVelocityTracker()
        tracker.update((_detection(0.0, 1.0),), 1.0)
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            tracker.update((), 1.0)


class SceneDisjointLidarTrackConfigTests(unittest.TestCase):
    def test_selects_calibration_best_f1_then_recall(self):
        candidates = [
            {
                "config": {"minimum_points": 8},
                "calibration_report": {
                    "tracker": {
                        "center_match_metrics_on_lidar_supported_vehicles": {
                            "f1": 0.20,
                            "recall": 0.30,
                            "precision": 0.15,
                            "predictions": 100,
                        }
                    }
                },
            },
            {
                "config": {"minimum_points": 5},
                "calibration_report": {
                    "tracker": {
                        "center_match_metrics_on_lidar_supported_vehicles": {
                            "f1": 0.24,
                            "recall": 0.25,
                            "precision": 0.23,
                            "predictions": 120,
                        }
                    }
                },
            },
        ]
        selected = _select_lidar_track_config(candidates)
        self.assertEqual(selected["config"]["minimum_points"], 5)

    def test_tie_break_prefers_recall(self):
        candidates = [
            {
                "config": {"minimum_points": 8},
                "calibration_report": {
                    "tracker": {
                        "center_match_metrics_on_lidar_supported_vehicles": {
                            "f1": 0.20,
                            "recall": 0.22,
                            "precision": 0.18,
                            "predictions": 100,
                        }
                    }
                },
            },
            {
                "config": {"minimum_points": 12},
                "calibration_report": {
                    "tracker": {
                        "center_match_metrics_on_lidar_supported_vehicles": {
                            "f1": 0.20,
                            "recall": 0.25,
                            "precision": 0.16,
                            "predictions": 80,
                        }
                    }
                },
            },
        ]
        selected = _select_lidar_track_config(candidates)
        self.assertEqual(selected["config"]["minimum_points"], 12)


class CenterMatchingTests(unittest.TestCase):
    def test_matches_centers_one_to_one(self):
        matches = match_centers(
            [(0.1, 0.0, 0.0), (0.2, 0.0, 0.0)],
            [(0.0, 0.0, 0.0)],
            maximum_distance_m=1.0,
        )

        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0][0], 0)
        self.assertIn(matches[0][1], (0, 1))


if __name__ == "__main__":
    unittest.main()
