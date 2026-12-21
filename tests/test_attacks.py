import unittest
from typing import cast
from unittest.mock import patch

from doppler_anchored.attacks import (
    AttackLevel,
    apply_lidar_attack,
    inject_lidar_phantom,
    relocate_lidar_points,
    remove_lidar_points,
)
from doppler_anchored.nuscenes_attack_eval import (
    _default_attack_strengths,
    sweep_nuscenes_attack,
)


class LidarAttackTests(unittest.TestCase):
    def test_injects_reproducible_three_field_phantom(self):
        first = inject_lidar_phantom(
            (),
            center_xyz_m=(10.0, 0.0, 1.0),
            dimensions_xyz_m=(4.0, 2.0, 1.5),
            point_count=20,
            seed=7,
        )
        second = inject_lidar_phantom(
            (),
            center_xyz_m=(10.0, 0.0, 1.0),
            dimensions_xyz_m=(4.0, 2.0, 1.5),
            point_count=20,
            seed=7,
        )
        self.assertEqual(first, second)
        self.assertEqual(first.injected_count, 20)
        self.assertEqual(first.removed_count, 0)
        self.assertTrue(all(len(point) == 3 for point in first.points))

    def test_removes_only_points_in_box(self):
        result = remove_lidar_points(
            ((1.0, 0.0, 0.5), (20.0, 0.0, 0.5)),
            center_xyz_m=(1.0, 0.0, 0.5),
            dimensions_xyz_m=(2.0, 2.0, 2.0),
        )
        self.assertEqual(result.points, ((20.0, 0.0, 0.5),))
        self.assertEqual(result.removed_count, 1)

    def test_removal_respects_box_yaw(self):
        result = remove_lidar_points(
            ((0.0, 1.5, 0.0), (1.5, 0.0, 0.0)),
            center_xyz_m=(0.0, 0.0, 0.0),
            dimensions_xyz_m=(4.0, 2.0, 2.0),
            yaw_rad=1.5707963267948966,
        )
        self.assertEqual(result.points, ((1.5, 0.0, 0.0),))
        self.assertEqual(result.removed_count, 1)

    def test_relocates_points_and_preserves_extra_fields(self):
        result = relocate_lidar_points(
            ((1.0, 0.0, 0.5, 0.8, 12.0), (20.0, 0.0, 0.5, 0.2, 13.0)),
            source_center_xyz_m=(1.0, 0.0, 0.5),
            source_dimensions_xyz_m=(2.0, 2.0, 2.0),
            target_center_xyz_m=(11.0, 0.0, 0.5),
        )
        self.assertEqual(
            result.points,
            (
                (20.0, 0.0, 0.5, 0.2, 13.0),
                (11.0, 0.0, 0.5, 0.8, 12.0),
            ),
        )
        self.assertEqual(result.removed_count, 1)
        self.assertEqual(result.injected_count, 1)

    def test_protocol_rejects_invalid_level_modes(self):
        with self.assertRaisesRegex(ValueError, "A1 supports"):
            apply_lidar_attack(
                (),
                level="A1",
                mode="remove",
                center_xyz_m=(0.0, 0.0, 0.0),
            )
        with self.assertRaisesRegex(ValueError, "level"):
            apply_lidar_attack(
                (),
                level=cast(AttackLevel, "A3"),
                mode="inject",
                center_xyz_m=(0.0, 0.0, 0.0),
            )

    def test_attack_strength_defaults_are_protocol_fixed(self):
        a1 = _default_attack_strengths("A1", "inject")
        a2 = _default_attack_strengths("A2", "remove")
        self.assertEqual(a1["parameter"], "point_count_per_frame")
        self.assertEqual(a1["values"], (10, 25, 50, 100, 250))
        self.assertEqual(a2["parameter"], "margin_m")
        self.assertEqual(a2["values"], (0.0, 0.25, 0.5, 1.0))

    def test_attack_strength_sweep_uses_fixed_holdout_protocol(self):
        def fake_evaluate(**kwargs):
            return {
                "scene_split_names": ["scene-0916"],
                "detector": {
                    "clean_metrics": {"precision": 0.1},
                    "attacked_metrics": {"precision": 0.2},
                    "mean_detection_count_delta_per_frame": 1.0,
                },
                "attack": {
                    "level": kwargs["level"],
                    "mode": kwargs["mode"],
                },
                "point_cloud": {
                    "original_points": 100,
                    "attacked_points": 110,
                },
            }

        with patch(
            "doppler_anchored.nuscenes_attack_eval.evaluate_nuscenes_attack",
            side_effect=fake_evaluate,
        ):
            report = sweep_nuscenes_attack(
                "unused",
                level="A1",
                mode="inject",
                max_samples=162,
                target_policy="fixed_sensor_region",
            )

        self.assertEqual(report["scene_split"], "holdout")
        self.assertEqual(report["attack"]["strength_values"], [10, 25, 50, 100, 250])
        self.assertEqual(len(report["strength_results"]), 5)


if __name__ == "__main__":
    unittest.main()
