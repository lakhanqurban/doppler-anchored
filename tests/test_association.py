import unittest

from doppler_anchored.association import (
    RadarReturn,
    Track,
    associate_radar_returns,
    evaluate_track_motion,
)


def make_track(yaw_rad=0.0):
    return Track(
        track_id="vehicle-1",
        center_xyz_m=(10.0, 0.0, 0.0),
        dimensions_xyz_m=(4.0, 2.0, 2.0),
        yaw_rad=yaw_rad,
        velocity_xyz_mps=(5.0, 0.0, 0.0),
        timestamp_seconds=1.0,
        frame_id="radar",
    )


def make_return(
    position_xyz_m,
    measured_radial_velocity_mps=5.0,
    sigma_mps=1.0,
    ego_motion_compensated=False,
):
    return RadarReturn(
        position_xyz_m,
        measured_radial_velocity_mps,
        sigma_mps,
        timestamp_seconds=1.0,
        frame_id="radar",
        ego_motion_compensated=ego_motion_compensated,
    )


class AssociationTests(unittest.TestCase):
    def test_associates_only_returns_inside_box(self):
        track = make_track()
        inside = make_return((10.5, 0.0, 0.0))
        outside = make_return((20.0, 0.0, 0.0))

        self.assertEqual(
            associate_radar_returns(track, (inside, outside)),
            (inside,),
        )

    def test_rotated_box_association(self):
        track = make_track(yaw_rad=1.5707963267948966)
        inside_local_x = make_return((10.0, 1.5, 0.0))
        outside_local_y = make_return((12.0, 0.0, 0.0))

        self.assertEqual(
            associate_radar_returns(track, (inside_local_x, outside_local_y)),
            (inside_local_x,),
        )

    def test_margin_expands_box(self):
        track = make_track()
        edge = make_return((12.2, 0.0, 0.0))

        self.assertEqual(associate_radar_returns(track, (edge,)), ())
        self.assertEqual(
            associate_radar_returns(track, (edge,), margin_m=0.25),
            (edge,),
        )

    def test_rejects_negative_margin(self):
        with self.assertRaises(ValueError):
            associate_radar_returns(make_track(), (), margin_m=-0.1)


class TrackMotionEvidenceTests(unittest.TestCase):
    def test_aggregates_normalized_residuals(self):
        track = make_track()
        returns = (
            make_return((10.0, 0.0, 0.0), 6.0, 1.0),
            make_return((11.0, 0.0, 0.0), 7.0, 2.0),
            make_return((20.0, 0.0, 0.0), 50.0, 1.0),
        )

        result = evaluate_track_motion(track, (0.0, 0.0, 0.0), returns)

        self.assertEqual(result.track_id, "vehicle-1")
        self.assertEqual(result.associated_return_count, 2)
        self.assertEqual(result.median_normalized_residual, 1.0)

    def test_no_associated_returns_are_unobservable(self):
        result = evaluate_track_motion(
            make_track(),
            (0.0, 0.0, 0.0),
            (make_return((30.0, 0.0, 0.0)),),
        )

        self.assertEqual(result.associated_return_count, 0)
        self.assertIsNone(result.median_normalized_residual)

    def test_compensated_measurement_does_not_subtract_ego_velocity_twice(self):
        result = evaluate_track_motion(
            make_track(),
            (2.0, 0.0, 0.0),
            (
                make_return(
                    (10.0, 0.0, 0.0),
                    measured_radial_velocity_mps=5.0,
                    ego_motion_compensated=True,
                ),
            ),
        )

        self.assertEqual(result.median_normalized_residual, 0.0)

    def test_mismatched_frames_and_timestamps_are_rejected(self):
        track = make_track()
        wrong_frame = RadarReturn(
            (10.0, 0.0, 0.0), 5.0, 1.0, timestamp_seconds=1.0, frame_id="lidar"
        )
        wrong_time = RadarReturn(
            (10.0, 0.0, 0.0), 5.0, 1.0, timestamp_seconds=1.1, frame_id="radar"
        )

        with self.assertRaisesRegex(ValueError, "same frame_id"):
            associate_radar_returns(track, (wrong_frame,))
        with self.assertRaisesRegex(ValueError, "timestamps must be synchronized"):
            associate_radar_returns(track, (wrong_time,))


if __name__ == "__main__":
    unittest.main()
