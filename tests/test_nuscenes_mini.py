import unittest

from doppler_anchored.nuscenes_mini import (
    _apply_default_state_filters,
    _bootstrap_scene_intervals,
    _cadence_summary,
    _causal_annotations_at_time,
    _estimate_annotation_velocity,
    _margin_sensitivity_summary,
    _motion_stratified_metrics,
    _radial_speed_bin_metrics,
    _replay_clean_temporal_monitors,
    _replay_presence_temporal_monitors,
    _scene_disjoint_presence_calibration,
    _scene_disjoint_residual_calibration,
    _summarize_observations,
    audit_nuscenes_mini,
)
from doppler_anchored.association import RadarReturn
from doppler_anchored.presence import PresenceObservation, RangeBinnedPresenceModel


class NuScenesMiniAuditTests(unittest.TestCase):
    def test_estimates_causal_velocity_from_current_and_previous_annotation(self):
        annotation = {
            "sample_token": "middle",
            "prev": "previous",
            "next": "following",
            "translation": [2.0, 1.0, 0.0],
        }
        annotations = {
            "previous": {"sample_token": "start", "translation": [0.0, 0.0, 0.0]},
            "following": {
                "sample_token": "end",
                "translation": [100.0, -50.0, 10.0],
            },
        }

        velocity = _estimate_annotation_velocity(
            annotation,
            annotations,
            {"start": 10.0, "middle": 11.0, "end": 12.0},
        )

        self.assertEqual(velocity, (2.0, 1.0, 0.0))

    def test_does_not_use_future_annotation_at_track_start(self):
        annotation = {
            "sample_token": "start",
            "prev": "",
            "next": "following",
            "translation": [1.0, 2.0, 3.0],
        }
        annotations = {
            "following": {"sample_token": "end", "translation": [3.0, 2.0, 3.0]}
        }

        velocity = _estimate_annotation_velocity(
            annotation,
            annotations,
            {"start": 4.0, "end": 5.0},
        )

        self.assertIsNone(velocity)

    def test_returns_no_velocity_without_linked_neighbors(self):
        velocity = _estimate_annotation_velocity(
            {"sample_token": "only", "prev": "", "next": ""},
            {},
            {"only": 1.0},
        )

        self.assertIsNone(velocity)

    def test_selects_latest_annotation_without_looking_ahead_or_using_stale_state(self):
        first = {"sample_token": "first"}
        future = {"sample_token": "future"}
        histories = {
            "instance-1": [
                (1.0, first, "vehicle.car"),
                (2.0, future, "vehicle.car"),
            ]
        }

        active = _causal_annotations_at_time(
            histories, 1.5, max_age_seconds=0.75
        )

        self.assertEqual(active, [(first, "vehicle.car", 1.0)])
        self.assertEqual(
            _causal_annotations_at_time(histories, 0.9, max_age_seconds=0.75),
            [],
        )
        self.assertEqual(
            _causal_annotations_at_time(histories, 1.8, max_age_seconds=0.75),
            [],
        )

    def test_summarizes_sweep_cadence_within_groups(self):
        summary = _cadence_summary(
            {"scene-a:RADAR_FRONT": [0.0, 0.1, 0.2], "scene-b:RADAR_FRONT": [5.0]}
        )

        self.assertEqual(summary["interval_count"], 2)
        self.assertAlmostEqual(summary["median_seconds"], 0.1)
        self.assertAlmostEqual(summary["maximum_seconds"], 0.1)

    def test_rejects_negative_box_margin(self):
        with self.assertRaisesRegex(ValueError, "margin_m"):
            audit_nuscenes_mini("unused", margin_m=-0.1)

    def test_reports_forward_hemisphere_and_range_coverage(self):
        summary = _summarize_observations(
            [
                {
                    "associated_returns": 1,
                    "has_velocity": True,
                    "range_m": 30.0,
                    "forward_hemisphere": True,
                    "residuals_mps": {"-1": [], "1": []},
                    "median_signed_residual_mps": {"-1": None, "1": None},
                },
                {
                    "associated_returns": 0,
                    "has_velocity": False,
                    "range_m": 40.0,
                    "forward_hemisphere": True,
                    "residuals_mps": {"-1": [], "1": []},
                    "median_signed_residual_mps": {"-1": None, "1": None},
                },
                {
                    "associated_returns": 0,
                    "has_velocity": True,
                    "range_m": 20.0,
                    "forward_hemisphere": False,
                    "residuals_mps": {"-1": [], "1": []},
                    "median_signed_residual_mps": {"-1": None, "1": None},
                },
            ]
        )

        self.assertEqual(summary["association_coverage"], 1.0 / 3.0)
        self.assertEqual(summary["forward_hemisphere_association_coverage"], 0.5)
        self.assertEqual(
            summary["forward_hemisphere_within_50m_association_coverage"], 0.5
        )
        self.assertAlmostEqual(
            summary["forward_hemisphere_within_50m_checkability"][
                "uncheckable_fraction"
            ],
            0.5,
        )

    def test_motion_strata_compares_to_zero_and_reports_correlation(self):
        observations = [
            {
                "scene_name": "scene-1",
                "forward_hemisphere": True,
                "range_m": 20.0,
                "associated_returns": 1,
                "has_velocity": True,
                "gt_speed_mps": 5.0,
                "gt_radial_velocity_mps": 3.0,
                "predicted_radial_velocity_mps": [3.0, 3.2],
                "measured_radial_velocity_mps": [3.1, 3.3],
            },
            {
                "scene_name": "scene-2",
                "forward_hemisphere": True,
                "range_m": 25.0,
                "associated_returns": 1,
                "has_velocity": True,
                "gt_speed_mps": 0.1,
                "gt_radial_velocity_mps": 0.0,
                "predicted_radial_velocity_mps": [0.0, 0.0],
                "measured_radial_velocity_mps": [0.2, -0.1],
            },
            {
                "scene_name": "scene-3",
                "forward_hemisphere": True,
                "range_m": 25.0,
                "associated_returns": 0,
                "has_velocity": True,
                "gt_speed_mps": 5.0,
                "gt_radial_velocity_mps": 4.0,
                "predicted_radial_velocity_mps": [],
                "measured_radial_velocity_mps": [],
            },
        ]

        result = _motion_stratified_metrics(observations)

        moving = result["moving_gt_2_radial_ge_1mps"]
        self.assertAlmostEqual(
            moving["relative_median_abs_residual_reduction_vs_zero"], 0.96875
        )
        self.assertEqual(moving["unique_scenes_scored"], 1)
        self.assertEqual(moving["annotated_object_scans_in_scope"], 2)
        self.assertEqual(moving["raw_return_checkable_object_scans"], 1)
        self.assertEqual(moving["raw_return_checkability_rate"], 0.5)
        self.assertEqual(
            result["stationary_le_0_5mps"]["scored_object_scans_with_gt_velocity"],
            1,
        )

    def test_radial_speed_bins_report_residuals_and_within_bin_correlation(self):
        observations = [
            {
                "scene_name": "scene-1",
                "forward_hemisphere": True,
                "range_m": 20.0,
                "associated_returns": 2,
                "has_velocity": True,
                "gt_speed_mps": 8.0,
                "gt_radial_velocity_mps": 3.0,
                "predicted_radial_velocity_mps": [3.0, 4.0],
                "measured_radial_velocity_mps": [3.5, 3.5],
            },
            {
                "scene_name": "scene-2",
                "forward_hemisphere": True,
                "range_m": 25.0,
                "associated_returns": 1,
                "has_velocity": True,
                "gt_speed_mps": 8.0,
                "gt_radial_velocity_mps": 4.0,
                "predicted_radial_velocity_mps": [4.0, 5.0],
                "measured_radial_velocity_mps": [4.5, 4.5],
            },
            {
                "scene_name": "scene-3",
                "forward_hemisphere": True,
                "range_m": 25.0,
                "associated_returns": 1,
                "has_velocity": True,
                "gt_speed_mps": 12.0,
                "gt_radial_velocity_mps": 11.0,
                "predicted_radial_velocity_mps": [11.0],
                "measured_radial_velocity_mps": [10.5],
            },
        ]

        result = _radial_speed_bin_metrics(observations)

        self.assertEqual(result["2-5mps"]["scored_object_scans"], 2)
        self.assertAlmostEqual(
            result["2-5mps"][
                "gt_radial_model_median_per_object_abs_residual_mps"
            ],
            0.5,
        )
        self.assertAlmostEqual(
            result["2-5mps"][
                "relative_median_abs_residual_reduction_vs_zero"
            ],
            1.0 - 0.5 / 4.0,
        )
        self.assertGreater(
            result["2-5mps"]["pearson_measured_vs_gt_radial_velocity"], 0.6
        )
        self.assertEqual(result["10mps_and_above"]["unique_scenes_scored"], 1)

    def test_scene_bootstrap_reports_reproducible_coverage_and_motion_intervals(self):
        observations = []
        for scene_name, measured, associated in (
            ("scene-1", 3.1, 1),
            ("scene-2", 3.2, 1),
            ("scene-3", 5.0, 0),
        ):
            observations.append(
                {
                    "scene_name": scene_name,
                    "forward_hemisphere": True,
                    "range_m": 20.0,
                    "associated_returns": associated,
                    "has_velocity": True,
                    "gt_speed_mps": 5.0,
                    "gt_radial_velocity_mps": 3.0,
                    "predicted_radial_velocity_mps": [3.0] if associated else [],
                    "measured_radial_velocity_mps": [measured] if associated else [],
                }
            )

        first = _bootstrap_scene_intervals(observations, iterations=100, seed=7)
        second = _bootstrap_scene_intervals(observations, iterations=100, seed=7)

        self.assertEqual(first, second)
        self.assertEqual(first["status"], "ok")
        self.assertIn("moving_relative_residual_reduction_vs_zero", first["intervals"])
        self.assertIn(
            "relative_residual_reduction_vs_zero",
            first["radial_speed_bin_intervals"]["2-5mps"],
        )
        self.assertEqual(
            first["intervals"]["checkability_rate"],
            [1.0 / 3.0, 1.0],
        )

    def test_audits_default_state_filters_without_dropping_dynamic_classes(self):
        returns = tuple(
            RadarReturn(
                position_xyz_m=(10.0, 0.0, 0.0),
                measured_radial_velocity_mps=0.0,
                sigma_mps=1.0,
                timestamp_seconds=1.0,
                frame_id="RADAR_FRONT",
                invalid_state=invalid,
                dyn_prop=dynamic,
                ambig_state=ambiguity,
            )
            for invalid, dynamic, ambiguity in (
                (0, 0, 3),
                (0, 6, 3),
                (0, 4, 1),
                (1, 0, 3),
            )
        )

        filtered, audit = _apply_default_state_filters(returns)

        self.assertEqual(len(filtered), 2)
        self.assertEqual(audit["removed_by_dyn_prop"], 0)
        self.assertEqual(audit["removed_by_invalid_state"], 1)
        self.assertEqual(audit["removed_by_ambiguity"], 1)

    def test_calibrates_residual_thresholds_on_disjoint_scenes(self):
        def observation(value):
            return {
                "forward_hemisphere": True,
                "range_m": 20.0,
                "has_velocity": True,
                "residuals_mps": {"1": [value]},
            }

        report = _scene_disjoint_residual_calibration(
            {
                "scene-1": [observation(0.1)],
                "scene-2": [observation(0.2)],
                "scene-3": [observation(0.3)],
                "scene-4": [observation(0.4)],
                "scene-5": [observation(0.5)],
            },
            sign=1,
            minimum_range_m=0.0,
            maximum_range_m=50.0,
        )

        self.assertEqual(report["status"], "ok")
        self.assertEqual(report["calibration_scenes"], ["scene-1", "scene-2", "scene-3"])
        self.assertEqual(report["holdout_scenes"], ["scene-4", "scene-5"])
        self.assertAlmostEqual(
            report["thresholds"]["p95"]["threshold_mps"], 0.29
        )
        self.assertEqual(
            report["thresholds"]["p95"]["holdout_exceedance_rate"], 1.0
        )

    def test_replays_always_and_n_of_m_monitors_on_holdout_tracks(self):
        def observation(timestamp, residual, *, associated=True):
            return {
                "instance_token": "instance-1",
                "timestamp_seconds": timestamp,
                "forward_hemisphere": True,
                "range_m": 20.0,
                "has_velocity": True,
                "associated_returns": int(associated),
                "residuals_mps": {"1": [residual] if associated else []},
            }

        report = _replay_clean_temporal_monitors(
            {
                "holdout-scene": {
                    "RADAR_FRONT": [
                        observation(0.0, 0.6),
                        observation(0.5, 0.7),
                        observation(1.0, 0.8),
                        observation(1.5, 0.0, associated=False),
                        observation(2.0, 0.9),
                        observation(2.5, 0.2),
                    ]
                }
            },
            {
                "status": "ok",
                "holdout_scenes": ["holdout-scene"],
                "thresholds": {"p95": {"threshold_mps": 0.5}},
            },
            duration_seconds=0.3,
            max_sample_gap_seconds=0.75,
        )

        result = report["monitor_results_by_calibration_percentile"]["p95"]
        self.assertEqual(result["eligible_associated_object_scans"], 5)
        self.assertEqual(result["always_alarm_episodes"], 1)
        self.assertEqual(result["nofm_alarm_episodes"], 1)

    def test_presence_calibration_uses_disjoint_scene_groups(self):
        def observation(has_return, scene_name):
            return {
                "range_m": 20.0,
                "forward_hemisphere": True,
                "associated_returns": int(has_return),
                "presence_class": "car",
                "projected_width_m": 1.8,
                "radar_azimuth_rad": 0.1,
                "instance_token": "instance-1",
                "channel": "RADAR_FRONT",
                "scene_name": scene_name,
            }

        def sequence(absent_count, present_count, scene_name):
            records = (
                [observation(False, scene_name) for _ in range(absent_count)]
                + [observation(True, scene_name) for _ in range(present_count)]
            )
            for index, record in enumerate(records):
                record["timestamp_seconds"] = index * 0.1
            return records

        report, model = _scene_disjoint_presence_calibration(
            {
                "scene-1": sequence(80, 20, "scene-1"),
                "scene-2": sequence(80, 20, "scene-2"),
                "scene-3": sequence(20, 80, "scene-3"),
                "scene-4": sequence(2, 2, "scene-4"),
                "scene-5": sequence(0, 4, "scene-5"),
            },
            max_false_positive_rate=0.05,
            max_false_alarm_episodes_per_hour=1.0,
            max_sample_gap_seconds=0.2,
        )

        self.assertEqual(report["status"], "ok")
        self.assertEqual(
            report["calibration_scenes"], ["scene-1", "scene-2", "scene-3"]
        )
        self.assertEqual(report["holdout_scenes"], ["scene-4", "scene-5"])
        assert model is not None
        operating_curve = report["temporal_operating_curve"]
        self.assertIn(
            1.0,
            [
                point["calibration_false_alarm_budget_per_hour"]
                for point in operating_curve
            ],
        )
        for point in operating_curve:
            if point["status"] == "ok":
                self.assertLessEqual(
                    point["calibration_metrics"][
                        "false_alarm_episodes_per_hour"
                    ],
                    point["calibration_false_alarm_budget_per_hour"],
                )
        self.assertLessEqual(
            report["selected_temporal_policy"]["calibration_metrics"][
                "false_alarm_episodes_per_hour"
            ],
            1.0,
        )
        probability = model.absence_probability(
            20.0,
            vehicle_class="car",
            projected_width_m=1.8,
            radar_azimuth_rad=0.1,
        )
        assert probability is not None
        self.assertLessEqual(
            report["cross_validation"]["metrics"]["classifier"][
                "false_positive_rate"
            ],
            0.05,
        )
        self.assertGreater(probability, 0.0)
        changed_holdout_report, _ = _scene_disjoint_presence_calibration(
            {
                "scene-1": sequence(80, 20, "scene-1"),
                "scene-2": sequence(80, 20, "scene-2"),
                "scene-3": sequence(20, 80, "scene-3"),
                "scene-4": sequence(0, 4, "scene-4"),
                "scene-5": sequence(4, 0, "scene-5"),
            },
            max_false_positive_rate=0.05,
            max_false_alarm_episodes_per_hour=1.0,
            max_sample_gap_seconds=0.2,
        )
        self.assertEqual(
            report["selected_temporal_policy"]["threshold"],
            changed_holdout_report["selected_temporal_policy"]["threshold"],
        )
        def policy_signature(points):
            return [
                (
                    point["calibration_false_alarm_budget_per_hour"],
                    point["selected_policy"],
                    point["calibration_metrics"],
                )
                for point in points
            ]

        self.assertEqual(
            policy_signature(operating_curve),
            policy_signature(changed_holdout_report["temporal_operating_curve"]),
        )

    def test_presence_temporal_replay_uses_calibration_only(self):
        model = RangeBinnedPresenceModel(minimum_cell_observations=1)
        model.fit(
            [
                PresenceObservation(
                    range_m=20.0,
                    has_return=has_return,
                    vehicle_class="car",
                    projected_width_m=1.8,
                    radar_azimuth_rad=0.1,
                )
                for has_return in [False] * 8 + [True] * 2
            ]
        )
        holdout = [
            {
                "instance_token": "instance-1",
                "timestamp_seconds": timestamp,
                "forward_hemisphere": True,
                "range_m": 20.0,
                "presence_class": "car",
                "projected_width_m": 1.8,
                "radar_azimuth_rad": 0.1,
            }
            for timestamp in (0.0, 0.15, 0.3, 0.45)
        ]
        report = _replay_presence_temporal_monitors(
            {"scene-4": {"RADAR_FRONT": holdout}},
            {
                "status": "ok",
                "holdout_scenes": ["scene-4"],
                "absence_alarm_threshold": 0.7,
            },
            model,
            duration_seconds=0.3,
            max_sample_gap_seconds=0.2,
        )

        self.assertEqual(report["status"], "ok")
        self.assertEqual(report["results"]["always"]["alarm_episodes"], 1)
        self.assertEqual(report["results"]["nofm"]["alarm_episodes"], 1)

    def test_monitor_replay_resets_both_rules_after_an_excessive_gap(self):
        def observation(timestamp):
            return {
                "instance_token": "instance-1",
                "timestamp_seconds": timestamp,
                "forward_hemisphere": True,
                "range_m": 20.0,
                "has_velocity": True,
                "associated_returns": 1,
                "residuals_mps": {"1": [0.9]},
            }

        report = _replay_clean_temporal_monitors(
            {
                "holdout-scene": {
                    "RADAR_FRONT": [
                        observation(0.0),
                        observation(0.1),
                        observation(0.6),
                        observation(0.7),
                    ]
                }
            },
            {
                "status": "ok",
                "holdout_scenes": ["holdout-scene"],
                "thresholds": {"p95": {"threshold_mps": 0.5}},
            },
            duration_seconds=0.3,
            max_sample_gap_seconds=0.3,
        )

        result = report["monitor_results_by_calibration_percentile"]["p95"]
        self.assertEqual(result["always_alarm_episodes"], 0)
        self.assertEqual(result["nofm_alarm_episodes"], 2)

    def test_extracts_margin_sensitivity_without_mutating_report(self):
        report = {
            "association_margin_m": 0.5,
            "overall": {
                "vehicle_object_scans": 10,
                "associated_object_scans": 4,
                "association_coverage": 0.4,
                "forward_hemisphere_within_50m_object_scans": 5,
                "forward_hemisphere_within_50m_associated_object_scans": 3,
                "forward_hemisphere_within_50m_association_coverage": 0.6,
                "median_associated_returns": 1,
                "associated_with_velocity": 4,
                "doppler_signs": {"1": {"median_absolute_residual_mps": 0.2}},
            },
            "by_range_bin": {
                "0-30m": {
                    "vehicle_object_scans": 5,
                    "associated_object_scans": 3,
                    "association_coverage": 0.6,
                    "median_associated_returns": 1,
                }
            },
            "by_radar_channel": {
                "RADAR_FRONT": {
                    "vehicle_object_scans": 10,
                    "associated_object_scans": 4,
                    "association_coverage": 0.4,
                    "forward_hemisphere_within_50m_object_scans": 5,
                    "forward_hemisphere_within_50m_association_coverage": 0.6,
                }
            },
        }

        summary = _margin_sensitivity_summary(report)

        self.assertEqual(summary["association_margin_m"], 0.5)
        self.assertEqual(summary["overall"]["association_coverage"], 0.4)
        self.assertEqual(summary["doppler_signs"], report["overall"]["doppler_signs"])
        self.assertNotIn("margin_sensitivity", report)


if __name__ == "__main__":
    unittest.main()
