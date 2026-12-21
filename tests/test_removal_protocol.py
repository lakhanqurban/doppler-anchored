import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "experiments" / "removal_monitor"),
)

from removal_protocol import (
    FROZEN_CALIBRATION_SCENES,
    FROZEN_HOLDOUT_SCENES,
    box_pose_at,
    calibrate_point_count_threshold,
    choose_attack_target,
    is_alert_condition,
    merge_alarm_times,
    points_inside_track_box,
    remove_target_points_from_sweeps,
    scene_bootstrap_ratio,
    select_calibration_scenes,
    summarize_attack_trials,
)


class RemovalProtocolTests(unittest.TestCase):
    def test_scene_split_is_stable_disjoint_and_keeps_all_val_scenes(self):
        scenes = [f"scene-{index:04d}" for index in range(1, 24)]

        calibration, holdout = select_calibration_scenes(scenes)
        repeated_calibration, repeated_holdout = select_calibration_scenes(reversed(scenes))

        self.assertEqual(calibration, repeated_calibration)
        self.assertEqual(holdout, repeated_holdout)
        self.assertEqual(len(calibration), 6)
        self.assertEqual(len(holdout), 17)
        self.assertFalse(set(calibration) & set(holdout))
        self.assertEqual(set(calibration) | set(holdout), set(scenes))

    def test_frozen_official_val_scene_names_match_hash_selection(self):
        calibration, holdout = select_calibration_scenes(
            [*FROZEN_CALIBRATION_SCENES, *FROZEN_HOLDOUT_SCENES]
        )

        self.assertEqual(calibration, FROZEN_CALIBRATION_SCENES)
        self.assertEqual(holdout, FROZEN_HOLDOUT_SCENES)

    def test_point_count_cutoff_respects_budget_and_selects_largest_value(self):
        observations = [
            {
                "radar_supported": True,
                "detector_matched": False,
                "lidar_point_count": 0,
            },
            *[
                {
                    "radar_supported": True,
                    "detector_matched": False,
                    "lidar_point_count": 1,
                }
                for _ in range(19)
            ],
            {
                "radar_supported": False,
                "detector_matched": False,
                "lidar_point_count": 0,
            },
        ]

        result = calibrate_point_count_threshold(observations)

        self.assertEqual(result["point_count_threshold"], 0)
        self.assertEqual(result["false_alarm_count"], 1)
        self.assertEqual(result["checkable_object_keyframes"], 20)
        self.assertAlmostEqual(result["false_alarm_rate"], 0.05)

    def test_point_count_alarm_requires_radar_miss_and_frozen_cutoff(self):
        common = {"lidar_point_count": 3, "point_count_threshold": 3}

        self.assertTrue(
            is_alert_condition(
                radar_supported=True,
                detector_matched=False,
                **common,
            )
        )
        self.assertFalse(
            is_alert_condition(
                radar_supported=False,
                detector_matched=False,
                **common,
            )
        )
        self.assertFalse(
            is_alert_condition(
                radar_supported=True,
                detector_matched=True,
                **common,
            )
        )
        self.assertFalse(
            is_alert_condition(
                radar_supported=True,
                detector_matched=False,
                lidar_point_count=4,
                point_count_threshold=3,
            )
        )

    def test_box_pose_interpolates_translation_and_shortest_path_orientation(self):
        track = {
            "annotation": {"rotation": [1.0, 0.0, 0.0, 0.0]},
            "velocity": np.zeros(3),
            "pose_samples": [
                {
                    "timestamp": 0.0,
                    "translation": np.asarray([0.0, 0.0, 0.0]),
                    "rotation": (1.0, 0.0, 0.0, 0.0),
                },
                {
                    "timestamp": 2.0,
                    "translation": np.asarray([2.0, 0.0, 0.0]),
                    "rotation": (
                        np.sqrt(0.5),
                        0.0,
                        0.0,
                        np.sqrt(0.5),
                    ),
                },
            ],
        }

        center, rotation = box_pose_at(track, 1.0)

        np.testing.assert_allclose(center, [1.0, 0.0, 0.0])
        self.assertAlmostEqual(rotation[0], np.cos(np.pi / 8.0))
        self.assertAlmostEqual(rotation[3], np.sin(np.pi / 8.0))

    def test_point_mask_uses_nuscenes_size_order_and_sweep_pose(self):
        track = {
            "timestamp": 10.0,
            "velocity": np.zeros(3),
            "annotation": {
                "translation": [0.0, 0.0, 0.0],
                "rotation": [1.0, 0.0, 0.0, 0.0],
                "size": [2.0, 4.0, 2.0],
            },
            "pose_samples": [],
        }
        points = np.asarray(
            [
                [1.9, 0.0, 0.0, 0.1, 0.0],
                [2.1, 0.0, 0.0, 0.1, 0.0],
                [0.0, 0.0, 1.1, 0.1, 0.0],
            ],
            dtype=np.float32,
        )

        mask = points_inside_track_box(
            points,
            track,
            np.eye(4),
            frame_timestamp_s=10.0,
        )

        np.testing.assert_array_equal(mask, [True, False, False])

    def test_removal_preserves_pre_onset_history_and_outside_points(self):
        track = {
            "timestamp": 10.0,
            "velocity": np.zeros(3),
            "annotation": {
                "translation": [0.0, 0.0, 0.0],
                "rotation": [1.0, 0.0, 0.0, 0.0],
                "size": [2.0, 4.0, 2.0],
            },
            "pose_samples": [],
        }
        points = np.asarray(
            [
                [0.0, 0.0, 0.0, 0.1, 0.5],
                [0.0, 0.0, 0.0, 0.1, 0.0],
                [3.0, 0.0, 0.0, 0.1, 0.0],
            ],
            dtype=np.float32,
        )

        retained, removed_count = remove_target_points_from_sweeps(
            points,
            track,
            np.eye(4),
            frame_timestamp_s=10.0,
            attack_start_timestamp_s=9.75,
        )

        self.assertEqual(removed_count, 1)
        np.testing.assert_array_equal(retained, points[[0, 2]])

    def test_attack_target_selection_ignores_insufficient_tracks(self):
        first = choose_attack_target(
            {"short-track": 2, "instance-b": 3, "instance-a": 5}
        )
        second = choose_attack_target(
            {"instance-a": 5, "short-track": 2, "instance-b": 3}
        )

        self.assertEqual(first, second)
        self.assertIn(first, {"instance-a", "instance-b"})
        self.assertIsNone(choose_attack_target({"short-track": 2}))

    def test_alarm_episode_merge_and_scene_bootstrap_are_deterministic(self):
        self.assertEqual(
            merge_alarm_times([0.0, 0.5, 1.5, 3.0]),
            [0.0, 1.5, 3.0],
        )
        result = scene_bootstrap_ratio(
            {"scene-a": (1, 2), "scene-b": (0, 2)},
            replicates=200,
            seed=0,
        )

        self.assertEqual(result, scene_bootstrap_ratio(
            {"scene-a": (1, 2), "scene-b": (0, 2)},
            replicates=200,
            seed=0,
        ))
        self.assertAlmostEqual(result["lower_95"], 0.0)
        self.assertAlmostEqual(result["upper_95"], 0.5)

    def test_attack_rates_count_uncheckable_and_unscored_selected_targets_as_misses(self):
        result = summarize_attack_trials(
            [
                {
                    "status": "completed",
                    "radar_checkable_by_deadline": True,
                    "amended_detected_by_deadline": True,
                },
                {
                    "status": "no_ten_sweep_attack_input",
                    "radar_checkable_by_deadline": True,
                    "amended_detected_by_deadline": False,
                },
                {
                    "status": "completed",
                    "radar_checkable_by_deadline": False,
                    "amended_detected_by_deadline": False,
                },
                {
                    "status": "no_track_with_minimum_keyframes",
                    "radar_checkable_by_deadline": False,
                    "amended_detected_by_deadline": False,
                },
            ]
        )

        self.assertEqual(result["selected_attack_targets"], 3)
        self.assertEqual(result["completed_attack_trials"], 2)
        self.assertEqual(result["radar_checkable_by_deadline"], 2)
        self.assertEqual(result["end_to_end_detection_count"], 1)
        self.assertAlmostEqual(result["end_to_end_detection_rate"], 1 / 3)
        self.assertEqual(result["conditional_detection_count"], 1)
        self.assertAlmostEqual(result["conditional_detection_rate"], 0.5)


if __name__ == "__main__":
    unittest.main()
