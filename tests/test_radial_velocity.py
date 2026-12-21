import unittest

from doppler_anchored.radial_velocity import (
    normalized_residual,
    predict_radial_velocity,
)


class PredictRadialVelocityTests(unittest.TestCase):
    def test_projects_relative_velocity_onto_line_of_sight(self):
        predicted = predict_radial_velocity(
            position_radar_m=(10.0, 0.0, 0.0),
            object_velocity_radar_mps=(15.0, 3.0, 0.0),
            ego_velocity_radar_mps=(5.0, 0.0, 0.0),
        )
        self.assertEqual(predicted, 10.0)

    def test_custom_sign_convention(self):
        predicted = predict_radial_velocity(
            position_radar_m=(0.0, 2.0, 0.0),
            object_velocity_radar_mps=(0.0, 4.0, 0.0),
            ego_velocity_radar_mps=(0.0, 0.0, 0.0),
            doppler_sign=-1,
        )
        self.assertEqual(predicted, -4.0)

    def test_tangential_velocity_does_not_change_radial_prediction(self):
        predicted = predict_radial_velocity(
            position_radar_m=(1.0, 0.0, 0.0),
            object_velocity_radar_mps=(0.0, 5.0, 0.0),
            ego_velocity_radar_mps=(0.0, 0.0, 0.0),
        )
        self.assertEqual(predicted, 0.0)

    def test_rejects_zero_position_and_invalid_sign(self):
        with self.assertRaises(ValueError):
            predict_radial_velocity(
                position_radar_m=(0.0, 0.0, 0.0),
                object_velocity_radar_mps=(0.0, 0.0, 0.0),
                ego_velocity_radar_mps=(0.0, 0.0, 0.0),
            )
        with self.assertRaises(ValueError):
            predict_radial_velocity(
                position_radar_m=(1.0, 0.0, 0.0),
                object_velocity_radar_mps=(0.0, 0.0, 0.0),
                ego_velocity_radar_mps=(0.0, 0.0, 0.0),
                doppler_sign=0,
            )


class NormalizedResidualTests(unittest.TestCase):
    def test_measured_minus_predicted_scaled_by_uncertainty(self):
        self.assertEqual(normalized_residual(12.0, 10.0, 0.5), 4.0)

    def test_rejects_nonpositive_sigma(self):
        with self.assertRaises(ValueError):
            normalized_residual(1.0, 0.0, 0.0)


if __name__ == "__main__":
    unittest.main()
