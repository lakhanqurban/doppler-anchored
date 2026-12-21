import io
import json
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

EXPERIMENT_DIR = Path(__file__).resolve().parents[1] / "experiments" / "scene_mapping"
sys.path.insert(0, str(EXPERIMENT_DIR))

from map_part_scenes import iter_json_array, map_part_scenes


def add_tar_file(archive, name, content):
    data = content if isinstance(content, bytes) else content.encode("utf-8")
    member = tarfile.TarInfo(name)
    member.size = len(data)
    archive.addfile(member, io.BytesIO(data))


class SceneMappingTests(unittest.TestCase):
    def test_streaming_json_array_handles_chunked_nested_values(self):
        text = '[{"name":"a ] , b","values":[1,{"x":true}]},{"name":"c"}]'

        values = list(iter_json_array(io.StringIO(text), chunk_size=7))

        self.assertEqual(
            values,
            [
                {"name": "a ] , b", "values": [1, {"x": True}]},
                {"name": "c"},
            ],
        )

    def test_streaming_json_array_rejects_non_array_input(self):
        with self.assertRaisesRegex(ValueError, "top-level JSON array"):
            list(iter_json_array(io.StringIO('{"not":"an array"}')))

    def test_maps_radar_keyframes_to_official_scene_splits(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            metadata_path = root / "metadata.tgz"
            radar_path = root / "radar.tgz"
            split_source_path = root / "splits.py"

            with tarfile.open(metadata_path, "w:gz") as archive:
                add_tar_file(
                    archive,
                    "v1.0-trainval/scene.json",
                    json.dumps(
                        [
                            {"token": "scene-train-token", "name": "scene-0001"},
                            {"token": "scene-val-token", "name": "scene-0003"},
                        ]
                    ),
                )
                add_tar_file(
                    archive,
                    "v1.0-trainval/sample.json",
                    json.dumps(
                        [
                            {"token": "sample-train", "scene_token": "scene-train-token"},
                            {"token": "sample-val", "scene_token": "scene-val-token"},
                        ]
                    ),
                )
                add_tar_file(
                    archive,
                    "v1.0-trainval/sample_data.json",
                    json.dumps(
                        [
                            {
                                "filename": "samples/RADAR_FRONT/train.pcd",
                                "sample_token": "sample-train",
                                "is_key_frame": True,
                            },
                            {
                                "filename": "samples/RADAR_FRONT/val.pcd",
                                "sample_token": "sample-val",
                                "is_key_frame": True,
                            },
                        ]
                    ),
                )

            with tarfile.open(radar_path, "w:gz") as archive:
                add_tar_file(
                    archive,
                    "samples/RADAR_FRONT/train.pcd",
                    b"train",
                )
                add_tar_file(
                    archive,
                    "samples/RADAR_FRONT/val.pcd",
                    b"val",
                )

            split_source_path.write_text(
                "train_detect = ['scene-0001']\n"
                "train_track = []\n"
                "train = list(sorted(set(train_detect + train_track)))\n"
                "val = ['scene-0003']\n",
                encoding="utf-8",
            )

            result = map_part_scenes(
                metadata_path,
                radar_path,
                split_source_path,
            )

        self.assertEqual(result["radar_keyframe_files"], 2)
        self.assertEqual(result["matched_radar_keyframe_files"], 2)
        self.assertEqual(result["scene_counts"], {"train": 1, "val": 1})
        self.assertEqual(
            [(scene["name"], scene["split"]) for scene in result["scenes"]],
            [("scene-0001", "train"), ("scene-0003", "val")],
        )


if __name__ == "__main__":
    unittest.main()
