import math
import unittest

from doppler_anchored.association import RadarReturn, Track, associate_radar_returns
from doppler_anchored.geometry import RigidTransform


_ROTATE_Z_90 = (
    (0.0, -1.0, 0.0),
    (1.0, 0.0, 0.0),
    (0.0, 0.0, 1.0),
)


class RigidTransformTests(unittest.TestCase):
    def test_point_vector_and_inverse(self):
        transform = RigidTransform(
            rotation=_ROTATE_Z_90,
            translation_m=(2.0, 3.0, 4.0),
            source_frame="sensor",
            target_frame="ego",
        )

        self.assertEqual(transform.transform_point((1.0, 0.0, 0.0)), (2.0, 4.0, 4.0))
        self.assertEqual(transform.transform_vector((1.0, 0.0, 0.0)), (0.0, 1.0, 0.0))
        self.assertEqual(
            transform.inverse().transform_point((2.0, 4.0, 4.0)),
            (1.0, 0.0, 0.0),
        )

    def test_composes_frames_in_application_order(self):
        sensor_to_ego = RigidTransform(
            rotation=_ROTATE_Z_90,
            translation_m=(1.0, 0.0, 0.0),
            source_frame="sensor",
            target_frame="ego",
        )
        ego_to_global = RigidTransform(
            rotation=_ROTATE_Z_90,
            translation_m=(10.0, 0.0, 0.0),
            source_frame="ego",
            target_frame="global",
        )
        sensor_to_global = sensor_to_ego.then(ego_to_global)

        transformed = sensor_to_global.transform_point((1.0, 0.0, 0.0))
        self.assertAlmostEqual(transformed[0], 9.0)
        self.assertAlmostEqual(transformed[1], 1.0)
        self.assertAlmostEqual(transformed[2], 0.0)

    def test_builds_nuscenes_sensor_to_global_transform(self):
        sensor_to_global = RigidTransform.from_nuscenes_records(
            {
                "rotation": [math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)],
                "translation": [1.0, 0.0, 0.0],
            },
            {
                "rotation": [math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)],
                "translation": [10.0, 0.0, 0.0],
            },
            sensor_frame="RADAR_FRONT",
        )

        transformed = sensor_to_global.transform_point((1.0, 0.0, 0.0))
        self.assertAlmostEqual(transformed[0], 9.0)
        self.assertAlmostEqual(transformed[1], 1.0)
        self.assertAlmostEqual(transformed[2], 0.0)
        self.assertEqual(sensor_to_global.source_frame, "RADAR_FRONT")
        self.assertEqual(sensor_to_global.target_frame, "global")

    def test_transform_track_and_return_before_association(self):
        sensor_to_global = RigidTransform(
            rotation=_ROTATE_Z_90,
            translation_m=(0.0, 0.0, 0.0),
            source_frame="radar",
            target_frame="global",
        )
        track = Track(
            track_id="track-1",
            center_xyz_m=(10.0, 0.0, 0.0),
            dimensions_xyz_m=(4.0, 2.0, 2.0),
            yaw_rad=0.0,
            velocity_xyz_mps=(1.0, 0.0, 0.0),
            timestamp_seconds=1.0,
            frame_id="radar",
        )
        radar_return = RadarReturn(
            position_xyz_m=(10.5, 0.0, 0.0),
            measured_radial_velocity_mps=1.0,
            sigma_mps=0.5,
            timestamp_seconds=1.0,
            frame_id="radar",
        )

        transformed_track = sensor_to_global.transform_track(track)
        transformed_return = sensor_to_global.transform_radar_return(radar_return)

        self.assertEqual(transformed_track.center_xyz_m, (0.0, 10.0, 0.0))
        self.assertEqual(transformed_return.position_xyz_m, (0.0, 10.5, 0.0))
        self.assertEqual(transformed_return.measured_radial_velocity_mps, 1.0)
        self.assertEqual(
            associate_radar_returns(transformed_track, (transformed_return,)),
            (transformed_return,),
        )

    def test_rejects_bad_composition_quaternion_and_reflection(self):
        first = RigidTransform.identity("sensor")
        next_transform = RigidTransform.identity("global")
        with self.assertRaisesRegex(ValueError, "cannot compose"):
            first.then(next_transform)

        with self.assertRaisesRegex(ValueError, "must be non-zero"):
            RigidTransform.from_quaternion_translation(
                (0.0, 0.0, 0.0, 0.0),
                (0.0, 0.0, 0.0),
                source_frame="a",
                target_frame="b",
            )

        with self.assertRaisesRegex(ValueError, "determinant"):
            RigidTransform(
                rotation=((-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
                translation_m=(0.0, 0.0, 0.0),
                source_frame="a",
                target_frame="b",
            )


if __name__ == "__main__":
    unittest.main()
