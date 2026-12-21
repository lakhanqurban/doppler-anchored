import unittest

from doppler_anchored.presence import (
    PresenceObservation,
    RangeBinnedPresenceModel,
)


class RangeBinnedPresenceModelTests(unittest.TestCase):
    def test_estimates_smoothed_absence_probability_per_range_bin(self):
        model = RangeBinnedPresenceModel()
        model.fit(
            [
                PresenceObservation(range_m=10.0, has_return=False),
                PresenceObservation(range_m=15.0, has_return=False),
                PresenceObservation(range_m=20.0, has_return=True),
                PresenceObservation(range_m=40.0, has_return=True),
            ]
        )

        near_probability = model.absence_probability(10.0)
        mid_probability = model.absence_probability(40.0)
        assert near_probability is not None
        assert mid_probability is not None
        self.assertAlmostEqual(near_probability, 0.6)
        self.assertAlmostEqual(mid_probability, 1.0 / 3.0)
        self.assertIsNone(model.absence_probability(60.0))

    def test_range_bins_include_boundary_values(self):
        self.assertEqual(RangeBinnedPresenceModel.range_bin(30.0), "0-30m")
        self.assertEqual(RangeBinnedPresenceModel.range_bin(30.01), "30-50m")
        self.assertEqual(RangeBinnedPresenceModel.range_bin(50.0), "30-50m")
        self.assertEqual(RangeBinnedPresenceModel.range_bin(50.01), ">50m")

    def test_conditions_absence_estimate_on_class_width_and_azimuth(self):
        model = RangeBinnedPresenceModel(minimum_cell_observations=1)
        model.fit(
            [
                PresenceObservation(
                    range_m=20.0,
                    has_return=has_return,
                    vehicle_class=vehicle_class,
                    projected_width_m=width,
                    radar_azimuth_rad=azimuth,
                )
                for vehicle_class, width, azimuth, has_return in (
                    ("car", 1.7, 0.1, False),
                    ("car", 1.7, 0.1, False),
                    ("car", 1.7, 0.1, False),
                    ("large_vehicle", 2.8, 0.7, True),
                    ("large_vehicle", 2.8, 0.7, True),
                    ("large_vehicle", 2.8, 0.7, True),
                )
            ]
        )

        car_absence = model.absence_probability(
            20.0,
            vehicle_class="car",
            projected_width_m=1.7,
            radar_azimuth_rad=0.1,
        )
        truck_absence = model.absence_probability(
            20.0,
            vehicle_class="large_vehicle",
            projected_width_m=2.8,
            radar_azimuth_rad=0.7,
        )

        self.assertIsNotNone(car_absence)
        self.assertIsNotNone(truck_absence)
        assert car_absence is not None
        assert truck_absence is not None
        self.assertGreater(car_absence, truck_absence)
        self.assertEqual(RangeBinnedPresenceModel.projected_width_bin(1.7), "narrow")
        self.assertEqual(RangeBinnedPresenceModel.azimuth_bin(0.7), "off_axis")

    def test_rejects_invalid_observations_and_priors(self):
        with self.assertRaisesRegex(ValueError, "range_m"):
            PresenceObservation(range_m=-1.0, has_return=True)
        with self.assertRaisesRegex(ValueError, "prior_alpha"):
            RangeBinnedPresenceModel(prior_alpha=0.0)
        with self.assertRaisesRegex(ValueError, "projected_width_m"):
            PresenceObservation(10.0, True, projected_width_m=0.0)


if __name__ == "__main__":
    unittest.main()
