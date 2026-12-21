import unittest

from doppler_anchored.nuscenes_attack_monitor import (
    _classify_alarm,
    _summarize_scene_split,
)


class NuScenesAttackMonitorTests(unittest.TestCase):
    def test_phantom_rule_requires_a_candidate_and_an_eligible_radar_view(self):
        radar = {"eligible_radar_channels": 1, "associated_returns": 0}
        self.assertTrue(
            _classify_alarm(
                rule="phantom",
                candidate_detected=True,
                radar_support=radar,
            )
        )
        self.assertFalse(
            _classify_alarm(
                rule="phantom",
                candidate_detected=False,
                radar_support=radar,
            )
        )
        self.assertIsNone(
            _classify_alarm(
                rule="phantom",
                candidate_detected=True,
                radar_support={
                    "eligible_radar_channels": 0,
                    "associated_returns": 0,
                },
            )
        )

    def test_dropout_rule_requires_radar_support_and_a_missing_candidate(self):
        supported_radar = {"eligible_radar_channels": 1, "associated_returns": 2}
        self.assertTrue(
            _classify_alarm(
                rule="dropout",
                candidate_detected=False,
                radar_support=supported_radar,
            )
        )
        self.assertFalse(
            _classify_alarm(
                rule="dropout",
                candidate_detected=True,
                radar_support=supported_radar,
            )
        )

    def test_a2_replay_reports_attack_attributable_dropouts(self):
        radar = {
            "eligible_radar_channels": 1,
            "associated_returns": 1,
        }
        row = {
            "attack_effect": True,
            "removed_points": 12,
            "injected_points": 0,
            "source": {
                "clean_candidate": True,
                "attacked_candidate": False,
                "radar": radar,
                "clean_alarm": False,
                "attack_alarm": True,
            },
        }
        result = _summarize_scene_split(
            {"scene-holdout": [row]},
            ["scene-holdout"],
            level="A2",
            roi="source",
            include_attack=True,
        )
        attack = result["attack_replay"]
        self.assertEqual(attack["attack_effect_frames"], 1)
        self.assertEqual(attack["alarm_frames"], 1)
        self.assertEqual(attack["paired_attack_eligible_frames"], 1)
        self.assertEqual(attack["paired_attack_attributable_recall"], 1.0)

    def test_calibration_summary_excludes_attack_replay(self):
        result = _summarize_scene_split(
            {},
            ["scene-calibration"],
            level="A1",
            roi="source",
            include_attack=False,
        )
        self.assertEqual(result["clean_reference"]["frames"], 0)
        self.assertNotIn("attack_replay", result)

    def test_relocation_candidate_is_not_attributed_without_changed_points(self):
        radar = {
            "eligible_radar_channels": 1,
            "associated_returns": 0,
        }
        row = {
            "attack_effect": False,
            "removed_points": 0,
            "injected_points": 0,
            "destination": {
                "clean_candidate": False,
                "attacked_candidate": True,
                "radar": radar,
                "clean_alarm": False,
                "attack_alarm": True,
            },
        }
        result = _summarize_scene_split(
            {"scene-holdout": [row]},
            ["scene-holdout"],
            level="A2",
            roi="destination",
            include_attack=True,
        )
        self.assertEqual(
            result["attack_replay"]["new_unsupported_candidate_frames"],
            0,
        )


if __name__ == "__main__":
    unittest.main()
