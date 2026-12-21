import json
import os
import unittest
from pathlib import Path

from doppler_anchored.geometry import RigidTransform
from doppler_anchored.nuscenes import (
    read_nuscenes_lidar_bin,
    read_nuscenes_radar_pcd,
)
from doppler_anchored.nuscenes_lidar_baseline import (
    evaluate_nuscenes_lidar_baseline,
)
from doppler_anchored.nuscenes_attack_eval import evaluate_nuscenes_attack
from doppler_anchored.nuscenes_mini import audit_nuscenes_mini


_MINI_ROOT = os.environ.get("NUSCENES_MINI_ROOT")


def _mini_root() -> str:
    if _MINI_ROOT is None:
        raise RuntimeError("NUSCENES_MINI_ROOT is required for this smoke test")
    return _MINI_ROOT


@unittest.skipUnless(
    _MINI_ROOT,
    "Set NUSCENES_MINI_ROOT to the extracted nuScenes mini directory",
)
class NuScenesMiniSmokeTests(unittest.TestCase):
    def test_reads_real_lidar_radar_and_metadata(self):
        root = Path(_mini_root())
        metadata_root = root / "v1.0-mini"

        def load_records(name):
            with (metadata_root / "{}.json".format(name)).open(
                encoding="utf-8"
            ) as stream:
                return json.load(stream)

        samples = load_records("sample")
        sample_data = load_records("sample_data")
        calibrations = {
            record["token"]: record for record in load_records("calibrated_sensor")
        }
        poses = {record["token"]: record for record in load_records("ego_pose")}
        annotations = {
            record["token"]: record for record in load_records("sample_annotation")
        }

        sample = samples[0]
        keyframe_data = {
            Path(record["filename"]).parent.name: record
            for record in sample_data
            if record["sample_token"] == sample["token"]
            and record["is_key_frame"]
        }
        radar_record = keyframe_data["RADAR_FRONT"]
        lidar_record = keyframe_data["LIDAR_TOP"]

        radar_path = root / radar_record["filename"]
        radar_returns = read_nuscenes_radar_pcd(
            str(radar_path),
            timestamp_seconds=radar_record["timestamp"] / 1_000_000.0,
            frame_id="RADAR_FRONT",
            sigma_mps=0.5,
        )
        self.assertTrue(radar_returns)

        radar_to_global = RigidTransform.from_nuscenes_records(
            calibrations[radar_record["calibrated_sensor_token"]],
            poses[radar_record["ego_pose_token"]],
            sensor_frame="RADAR_FRONT",
        )
        global_returns = tuple(
            radar_to_global.transform_radar_return(radar_return)
            for radar_return in radar_returns
        )
        self.assertTrue(global_returns)
        self.assertTrue(
            all(radar_return.frame_id == "global" for radar_return in global_returns)
        )

        lidar_path = root / lidar_record["filename"]
        lidar_points = read_nuscenes_lidar_bin(str(lidar_path))
        self.assertTrue(lidar_points)
        self.assertEqual(len(lidar_points[0]), 5)

        sample_annotations = [
            annotation
            for annotation in annotations.values()
            if annotation["sample_token"] == sample["token"]
        ]
        self.assertTrue(sample_annotations)
        self.assertTrue(
            all(
                annotation["sample_token"] == sample["token"]
                for annotation in sample_annotations
            )
        )

    def test_runs_annotation_aligned_radar_audit_on_one_sample(self):
        report = audit_nuscenes_mini(_mini_root(), max_samples=2, margin_m=0.5)

        self.assertEqual(report["samples_processed"], 2)
        self.assertGreater(report["radar_scans_processed"], 0)
        self.assertEqual(report["association_margin_m"], 0.5)
        self.assertIn("RADAR_FRONT", report["by_radar_channel"])
        self.assertIn("by_vehicle_category", report)
        self.assertIn("by_range_bin", report)
        self.assertGreater(report["radar_sweep_cadence_seconds"]["interval_count"], 0)

    def test_runs_lidar_cluster_and_tracker_baseline(self):
        report = evaluate_nuscenes_lidar_baseline(_mini_root(), max_samples=2)

        self.assertEqual(report["samples_processed"], 2)
        self.assertEqual(
            report["evaluation"]["reference"],
            "vehicle.* sample annotations; used only for scoring",
        )
        self.assertIn(
            "center_match_metrics_on_lidar_supported_vehicles",
            report["detector"],
        )
        self.assertIn("center_match_metrics", report["tracker"])
        self.assertIn("causal_velocity_error_mps", report["tracker"])
        self.assertIn("track_channel_association_coverage", report["radar_motion"])

    def test_runs_a1_attack_comparison_on_real_lidar_frames(self):
        report = evaluate_nuscenes_attack(
            _mini_root(),
            level="A1",
            mode="inject",
            max_samples=2,
            point_count=20,
            seed=4,
        )

        self.assertEqual(report["samples_processed"], 2)
        self.assertEqual(report["attack"]["points_injected_or_relocated"], 40)
        self.assertEqual(
            report["evaluation"]["annotations"],
            "used only for scoring; not used to select attack location",
        )
        self.assertIn("clean_metrics", report["detector"])
        self.assertIn("attacked_metrics", report["detector"])

    def test_runs_oracle_targeted_a2_removal(self):
        report = evaluate_nuscenes_attack(
            _mini_root(),
            level="A2",
            mode="remove",
            max_samples=2,
            scene_split="holdout",
            target_policy="supported_vehicle_oracle",
        )

        self.assertEqual(report["samples_processed"], 2)
        self.assertGreater(report["attack"]["frames_attacked"], 0)
        self.assertGreater(report["attack"]["points_removed"], 0)
        self.assertIn("oracle target selection", report["attack"]["target_location_assumption"])


if __name__ == "__main__":
    unittest.main()
