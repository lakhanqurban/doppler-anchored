import unittest

from doppler_anchored.monitor import (
    AlwaysMonitor,
    NofMMonitor,
    combine_integrity_robustness,
)


class CombineIntegrityRobustnessTests(unittest.TestCase):
    def test_motion_violation_is_positive(self):
        score = combine_integrity_robustness(
            normalized_doppler_residual=4.0,
            doppler_threshold=3.0,
            absence_probability=None,
            absence_threshold=0.8,
        )
        self.assertEqual(score, 1.0)

    def test_presence_can_flag_when_doppler_is_unavailable(self):
        score = combine_integrity_robustness(
            normalized_doppler_residual=None,
            doppler_threshold=3.0,
            absence_probability=0.95,
            absence_threshold=0.8,
        )
        self.assertAlmostEqual(score, 0.15)

    def test_no_available_checks_is_rejected(self):
        with self.assertRaises(ValueError):
            combine_integrity_robustness(
                normalized_doppler_residual=None,
                doppler_threshold=3.0,
                absence_probability=None,
                absence_threshold=0.8,
            )

    def test_probability_out_of_range_is_rejected(self):
        with self.assertRaises(ValueError):
            combine_integrity_robustness(
                normalized_doppler_residual=None,
                doppler_threshold=3.0,
                absence_probability=1.1,
                absence_threshold=0.8,
            )


class NofMMonitorTests(unittest.TestCase):
    def test_alarms_after_required_violations(self):
        monitor = NofMMonitor(required_violations=2, window_size=3)
        self.assertFalse(monitor.update(-1.0))
        self.assertFalse(monitor.update(1.0))
        self.assertTrue(monitor.update(0.1))
        self.assertTrue(monitor.update(-1.0))
        self.assertFalse(monitor.update(-1.0))

    def test_rejects_invalid_configuration(self):
        with self.assertRaises(ValueError):
            NofMMonitor(required_violations=0, window_size=3)


class AlwaysMonitorTests(unittest.TestCase):
    def test_alarm_requires_full_duration_of_positive_robustness(self):
        monitor = AlwaysMonitor(duration_seconds=0.3, max_sample_gap_seconds=0.2)
        self.assertEqual(monitor.update(0.0, 1.0), (False, None))
        self.assertEqual(monitor.update(0.15, 0.5), (False, None))
        alarm, robustness = monitor.update(0.3, 0.25)
        self.assertTrue(alarm)
        self.assertEqual(robustness, 0.25)

    def test_nonpositive_sample_breaks_always_condition(self):
        monitor = AlwaysMonitor(duration_seconds=0.2, max_sample_gap_seconds=0.2)
        monitor.update(0.0, 1.0)
        monitor.update(0.1, -0.1)
        self.assertEqual(monitor.update(0.2, 1.0), (False, -0.1))

    def test_large_sample_gap_resets_continuity(self):
        monitor = AlwaysMonitor(duration_seconds=0.2, max_sample_gap_seconds=0.11)
        monitor.update(0.0, 1.0)
        self.assertEqual(monitor.update(0.2, 1.0), (False, None))

    def test_timestamps_must_increase(self):
        monitor = AlwaysMonitor(duration_seconds=0.2, max_sample_gap_seconds=0.1)
        monitor.update(1.0, 1.0)
        with self.assertRaises(ValueError):
            monitor.update(1.0, 1.0)

    def test_reset_clears_history(self):
        monitor = AlwaysMonitor(duration_seconds=0.2, max_sample_gap_seconds=0.11)
        monitor.update(0.0, 1.0)
        monitor.update(0.1, 1.0)
        monitor.reset()
        self.assertEqual(monitor.update(1.0, 1.0), (False, None))


if __name__ == "__main__":
    unittest.main()
