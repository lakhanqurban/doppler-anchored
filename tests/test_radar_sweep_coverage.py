import sys
import unittest
from pathlib import Path

import numpy as np

EXPERIMENT_DIR = (
    Path(__file__).resolve().parents[1] / "experiments" / "radar_coverage"
)
sys.path.insert(0, str(EXPERIMENT_DIR))

from sweep_accumulation import (
    _association_sets,
    _causal_history,
    _group_radar_records,
    _scene_bootstrap_ci,
    _window_groups,
)


class RadarSweepCoverageTests(unittest.TestCase):
    def test_exact_timestamp_groups_merge_channels_and_keep_filter_masks_aligned(self):
        groups = _group_radar_records(
            [
                {
                    "timestamp_microseconds": 1_000_000,
                    "channel": "RADAR_FRONT",
                    "positions_global": np.asarray([[1.0, 0.0, 0.0]]),
                    "state_valid": np.asarray([True]),
                    "radial_speed_valid": np.asarray([False]),
                },
                {
                    "timestamp_microseconds": 1_000_000,
                    "channel": "RADAR_BACK_LEFT",
                    "positions_global": np.asarray([[2.0, 0.0, 0.0]]),
                    "state_valid": np.asarray([False]),
                    "radial_speed_valid": np.asarray([True]),
                },
                {
                    "timestamp_microseconds": 1_000_001,
                    "channel": "RADAR_FRONT",
                    "positions_global": np.asarray([[3.0, 0.0, 0.0]]),
                    "state_valid": np.asarray([True]),
                    "radial_speed_valid": np.asarray([True]),
                },
            ]
        )

        self.assertEqual(len(groups), 2)
        self.assertEqual(
            groups[0]["channels"],
            ("RADAR_BACK_LEFT", "RADAR_FRONT"),
        )
        np.testing.assert_allclose(
            groups[0]["positions_global"],
            [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        )
        np.testing.assert_array_equal(groups[0]["state_valid"], [True, False])
        np.testing.assert_array_equal(
            groups[0]["radial_speed_valid"],
            [False, True],
        )

    def test_causal_history_and_windows_include_boundaries_but_no_future(self):
        groups = [
            {"timestamp_microseconds": timestamp}
            for timestamp in (7_999_999, 8_000_000, 8_750_000, 10_000_000, 10_000_001)
        ]

        history = _causal_history(groups, 10_000_000)

        self.assertEqual(
            [group["timestamp_microseconds"] for group in history],
            [8_000_000, 8_750_000, 10_000_000],
        )
        self.assertEqual(
            [group["timestamp_microseconds"] for group in _window_groups(
                history, 10_000_000, "0.25s"
            )],
            [10_000_000],
        )
        self.assertEqual(
            [group["timestamp_microseconds"] for group in _window_groups(
                history, 10_000_000, "2.00s"
            )],
            [8_000_000, 8_750_000, 10_000_000],
        )

    def test_latest_causal_group_is_one_timestamp_group(self):
        groups = [
            {"timestamp_microseconds": timestamp}
            for timestamp in (9_500_000, 10_000_000)
        ]

        latest = _window_groups(groups, 10_000_000, "latest_causal_group")

        self.assertEqual(len(latest), 1)
        self.assertEqual(latest[0]["timestamp_microseconds"], 10_000_000)

    def test_state_and_speed_filters_do_not_affect_position_association(self):
        track = {
            "instance_token": "target",
            "annotation": {
                "translation": [10.0, 0.0, 0.0],
                "rotation": [1.0, 0.0, 0.0, 0.0],
                "size": [2.0, 4.0, 2.0],
            },
            "velocity": np.zeros(3),
            "timestamp": 1.0,
            "pose_samples": [],
        }
        frame = {
            "global_to_lidar": np.eye(4),
            "supported_tracks": [track],
        }
        group = {
            "timestamp": 1.0,
            "positions_global": np.asarray([[10.0, 0.0, 0.0]]),
            "state_valid": np.asarray([True]),
            "radial_speed_valid": np.asarray([False]),
        }

        associated = _association_sets(frame, group)

        self.assertEqual(associated["raw_valid"][1.0], {"target"})
        self.assertEqual(associated["state_filtered"][1.0], {"target"})
        self.assertEqual(
            associated["state_and_radial_speed_filtered"][1.0],
            set(),
        )

    def test_scene_bootstrap_excludes_and_counts_zero_denominator_draws(self):
        interval = _scene_bootstrap_ci(
            {
                "scene-empty": {
                    "eligible_object_keyframes": 0,
                    "checkable_object_keyframes": 0,
                },
                "scene-a": {
                    "eligible_object_keyframes": 10,
                    "checkable_object_keyframes": 5,
                },
                "scene-b": {
                    "eligible_object_keyframes": 10,
                    "checkable_object_keyframes": 10,
                },
                "scene-c": {
                    "eligible_object_keyframes": 10,
                    "checkable_object_keyframes": 0,
                },
            },
            ("scene-empty", "scene-a", "scene-b", "scene-c"),
        )

        self.assertEqual(
            interval["valid_replicates"] + interval["undefined_replicates"],
            10_000,
        )
        self.assertGreater(interval["undefined_replicates"], 0)
        self.assertGreaterEqual(interval["lower"], 0.0)
        self.assertLessEqual(interval["upper"], 1.0)
        self.assertEqual(
            _scene_bootstrap_ci(
                {"scene-empty": {
                    "eligible_object_keyframes": 0,
                    "checkable_object_keyframes": 0,
                }},
                ("scene-empty",),
            ),
            None,
        )


if __name__ == "__main__":
    unittest.main()
