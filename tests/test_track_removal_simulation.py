import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "experiments" / "radar_coverage"),
)

from track_simulation import (
    _aligned_box_pose,
    _clean_alarm_timestamps,
    _merge_sweeps_by_timestamp,
    _merge_alarm_times,
    _instance_category_names,
    _replay_stage_scenes,
    _sample_keyframes_by_channel,
    _unmatched_points,
    _select_attack_trials,
    estimate_association_margin,
    persistent_alarm_timestamps,
    point_to_box_distances,
)


class TrackRemovalSimulationTests(unittest.TestCase):
    def test_replay_stages_select_only_their_preregistered_scenes(self):
        self.assertEqual(len(_replay_stage_scenes("train-clean")), 6)
        self.assertEqual(len(_replay_stage_scenes("val-clean")), 4)
        self.assertEqual(
            _replay_stage_scenes("val-clean"),
            _replay_stage_scenes("val-injections"),
        )
        with self.assertRaises(ValueError):
            _replay_stage_scenes("combined")

    def test_clean_association_consumes_merged_sweep_positions(self):
        frame = {
            "active_tracks": [],
            "radar_groups": [
                {
                    "timestamp": 1.0,
                    "timestamp_microseconds": 1_000_000,
                    "channels": ("RADAR_FRONT",),
                    "positions_global": np.asarray([[1.0, 0.0, 0.0]]),
                }
            ],
        }

        unmatched = _unmatched_points(frame, margin_m=1.0)

        self.assertEqual(len(unmatched), 1)
        np.testing.assert_allclose(
            unmatched[0]["positions_global"],
            [[1.0, 0.0, 0.0]],
        )

    def test_keyframes_are_joined_from_raw_nuscenes_tables(self):
        calibrations = {
            "lidar-calibration": {"sensor_token": "lidar-sensor"},
            "radar-calibration": {"sensor_token": "radar-sensor"},
            "camera-calibration": {"sensor_token": "camera-sensor"},
        }
        sensor_channels = {
            "lidar-sensor": "LIDAR_TOP",
            "radar-sensor": "RADAR_FRONT",
            "camera-sensor": "CAM_FRONT",
        }
        records = [
            {
                "token": "lidar-keyframe",
                "sample_token": "sample-1",
                "calibrated_sensor_token": "lidar-calibration",
                "is_key_frame": True,
            },
            {
                "token": "radar-keyframe",
                "sample_token": "sample-1",
                "calibrated_sensor_token": "radar-calibration",
                "is_key_frame": True,
            },
            {
                "token": "camera-sweep",
                "sample_token": "sample-1",
                "calibrated_sensor_token": "camera-calibration",
                "is_key_frame": False,
            },
        ]

        grouped = _sample_keyframes_by_channel(
            records,
            calibrations,
            sensor_channels,
        )

        self.assertEqual(
            [(channel, record["token"]) for channel, record in grouped["sample-1"]],
            [
                ("LIDAR_TOP", "lidar-keyframe"),
                ("RADAR_FRONT", "radar-keyframe"),
            ],
        )

    def test_annotation_instance_resolves_category_from_raw_tables(self):
        categories = {"car-category": "vehicle.car"}
        instances = [
            {"token": "instance-1", "category_token": "car-category"},
        ]

        instance_categories = _instance_category_names(instances, categories)

        self.assertEqual(instance_categories["instance-1"], "vehicle.car")

    def test_point_to_oriented_box_distances_use_nuscenes_size_order(self):
        annotation = {
            "translation": [0.0, 0.0, 0.0],
            "rotation": [1.0, 0.0, 0.0, 0.0],
            "size": [2.0, 4.0, 2.0],
        }
        points = np.asarray(
            [
                [0.0, 0.0, 0.0],
                [3.0, 0.0, 0.0],
                [0.0, 2.0, 0.0],
                [3.0, 2.0, 0.0],
            ]
        )

        distances = point_to_box_distances(points, annotation)

        np.testing.assert_allclose(distances, [0.0, 1.0, 1.0, np.sqrt(2.0)])

    def test_box_margin_is_three_dimensional_including_vertical(self):
        annotation = {
            "translation": [0.0, 0.0, 0.0],
            "rotation": [1.0, 0.0, 0.0, 0.0],
            "size": [2.0, 4.0, 2.0],
        }

        distances = point_to_box_distances(
            np.asarray([[0.0, 0.0, 2.0], [0.0, 0.0, 2.01]]),
            annotation,
        )

        np.testing.assert_allclose(distances, [1.0, 1.01])

    def test_gt_box_pose_interpolates_position_and_orientation(self):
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

        center, rotation = _aligned_box_pose(track, 1.0)

        np.testing.assert_allclose(center, [1.0, 0.0, 0.0])
        self.assertAlmostEqual(rotation[0], np.cos(np.pi / 8.0))
        self.assertAlmostEqual(rotation[3], np.sin(np.pi / 8.0))

    def test_sweeps_with_exact_matching_timestamps_are_merged(self):
        merged = _merge_sweeps_by_timestamp(
            [
                {
                    "timestamp_microseconds": 1_000_000,
                    "channels": ("RADAR_FRONT",),
                    "points_global": np.asarray([[1.0, 0.0, 0.0]]),
                },
                {
                    "timestamp_microseconds": 1_000_000,
                    "channels": ("RADAR_BACK_LEFT",),
                    "points_global": np.asarray([[2.0, 0.0, 0.0]]),
                },
                {
                    "timestamp_microseconds": 2_000_000,
                    "channels": ("RADAR_FRONT",),
                    "points_global": np.empty((0, 3)),
                },
            ]
        )

        self.assertEqual(len(merged), 2)
        self.assertEqual(merged[0]["channels"], ("RADAR_BACK_LEFT", "RADAR_FRONT"))
        self.assertEqual(merged[0]["sweep_count"], 2)
        np.testing.assert_allclose(
            merged[0]["positions_global"],
            [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        )
        self.assertEqual(merged[1]["positions_global"].shape, (0, 3))

    def test_margin_uses_only_returns_within_cap_and_reports_missing_fraction(self):
        estimate = estimate_association_margin(
            [0.0, 1.0, 2.0, 3.0, None, 3.0001],
            search_cap_m=3.0,
        )

        self.assertEqual(estimate["eligible_object_keyframes"], 6)
        self.assertEqual(estimate["object_keyframes_with_return_within_cap"], 4)
        self.assertEqual(estimate["object_keyframes_without_return_within_cap"], 2)
        self.assertAlmostEqual(estimate["fraction_without_return_within_cap"], 1 / 3)
        self.assertAlmostEqual(estimate["nearest_return_distance_p95_m"], 2.85)
        self.assertEqual(estimate["nearest_return_distance_max_m"], 3.0)

    def test_no_return_and_unobservable_events_do_not_reset_persistence(self):
        events = [
            {"timestamp": 0.0, "positive": True},
            {"timestamp": 0.25, "positive": False, "observable": True},
            {"timestamp": 0.5, "positive": True},
            {"timestamp": 0.75, "positive": False, "observable": False},
            {"timestamp": 1.0, "positive": True},
        ]

        self.assertEqual(persistent_alarm_timestamps(events), [1.0])

    def test_gap_over_half_a_second_resets_persistence(self):
        events = [
            {"timestamp": 0.0, "positive": True},
            {"timestamp": 0.5, "positive": True},
            {"timestamp": 1.01, "positive": True},
            {"timestamp": 1.51, "positive": True},
            {"timestamp": 2.01, "positive": True},
        ]

        self.assertEqual(persistent_alarm_timestamps(events), [2.01])

    def test_clean_return_tracks_require_consecutive_spatial_gate(self):
        groups = [
            {
                "timestamp": timestamp,
                "positions_global": np.asarray([[x, 0.0, 0.0]]),
            }
            for timestamp, x in ((0.0, 0.0), (0.5, 10.0), (1.0, 20.0))
        ]
        too_far_groups = [
            {
                "timestamp": timestamp,
                "positions_global": np.asarray([[x, 0.0, 0.0]]),
            }
            for timestamp, x in ((0.0, 0.0), (0.5, 10.01), (1.0, 20.02))
        ]

        self.assertEqual(_clean_alarm_timestamps(groups), [1.0])
        self.assertEqual(_clean_alarm_timestamps(too_far_groups), [])

    def test_episode_merging_uses_strictly_less_than_one_second(self):
        self.assertEqual(
            _merge_alarm_times([0.0, 0.999, 1.0, 2.0]),
            [0.0, 1.0, 2.0],
        )

    def test_attack_onset_selection_is_deterministic_with_keyframe_jitter(self):
        instance_token = "track-1"
        track = {"instance_token": instance_token}
        scene_frames = [
            {
                "timestamp": index * 0.5005,
                "supported_tracks": [track],
                "eligible_targets": [track],
            }
            for index in range(10)
        ]
        frames_by_scene = {
            "scene-0103": scene_frames,
            "scene-0553": [],
            "scene-0796": [],
            "scene-0916": [],
        }

        first = _select_attack_trials(frames_by_scene)
        second = _select_attack_trials(frames_by_scene)

        self.assertEqual(first, second)
        self.assertEqual(len(first["trials"]), 1)
        self.assertEqual(first["trials"][0]["scene"], "scene-0103")
        self.assertEqual(first["trials"][0]["instance_token"], instance_token)

    def test_attack_onset_rejects_keyframe_gaps_over_jitter_tolerance(self):
        track = {"instance_token": "track-1"}
        scene_frames = [
            {
                "timestamp": index * 0.52,
                "supported_tracks": [track],
                "eligible_targets": [track],
            }
            for index in range(10)
        ]
        frames_by_scene = {
            "scene-0103": scene_frames,
            "scene-0553": [],
            "scene-0796": [],
            "scene-0916": [],
        }

        schedule = _select_attack_trials(frames_by_scene)

        self.assertEqual(schedule["trials"], [])


if __name__ == "__main__":
    unittest.main()
