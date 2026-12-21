"""Map a nuScenes sensor archive to official train/val scene names."""

import argparse
import ast
import hashlib
import io
import json
import tarfile
from pathlib import Path


SPLIT_SOURCE_URL = (
    "https://github.com/nutonomy/nuscenes-devkit/"
    "blob/master/python-sdk/nuscenes/utils/splits.py"
)
SAMPLE_DATA_PATH = "v1.0-trainval/sample_data.json"
SAMPLE_PATH = "v1.0-trainval/sample.json"
SCENE_PATH = "v1.0-trainval/scene.json"


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def _normalize_archive_path(path):
    while path.startswith("./"):
        path = path[2:]
    return path.lstrip("/")


def iter_json_array(stream, chunk_size=1024 * 1024):
    decoder = json.JSONDecoder()
    buffer = ""
    position = 0
    started = False
    exhausted = False

    def refill():
        nonlocal buffer, position, exhausted
        remainder = buffer[position:]
        chunk = stream.read(chunk_size)
        if chunk:
            buffer = remainder + chunk
        else:
            buffer = remainder
            exhausted = True
        position = 0

    while True:
        while position < len(buffer) and buffer[position].isspace():
            position += 1
        if not started:
            if position == len(buffer):
                if exhausted:
                    raise ValueError("JSON stream ended before an array.")
                refill()
                continue
            if buffer[position] != "[":
                raise ValueError("Expected a top-level JSON array.")
            position += 1
            started = True
            continue

        while position < len(buffer) and (
            buffer[position].isspace() or buffer[position] == ","
        ):
            position += 1
        if position == len(buffer):
            if exhausted:
                raise ValueError("JSON array ended before its closing bracket.")
            refill()
            continue
        if buffer[position] == "]":
            return

        try:
            value, end = decoder.raw_decode(buffer, position)
        except json.JSONDecodeError:
            if exhausted:
                raise
            refill()
            continue
        if not isinstance(value, dict):
            raise ValueError("Expected each JSON array item to be an object.")
        yield value
        position = end
        if position >= chunk_size:
            buffer = buffer[position:]
            position = 0


def load_official_splits(source_path):
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    assignments = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if isinstance(target, ast.Name) and target.id in (
            "train_detect",
            "train_track",
            "val",
        ):
            assignments[target.id] = ast.literal_eval(node.value)

    required = {"train_detect", "train_track", "val"}
    if not required.issubset(assignments):
        raise ValueError("Split source does not define the official train/val lists.")
    train = sorted(set(assignments["train_detect"]) | set(assignments["train_track"]))
    val = sorted(set(assignments["val"]))
    if set(train) & set(val):
        raise ValueError("Official train and val scene lists overlap.")
    return train, val


def _archive_json(archive, member_name):
    member = archive.extractfile(member_name)
    if member is None:
        raise ValueError("Missing metadata table: {}".format(member_name))
    with member:
        return json.load(io.TextIOWrapper(member, encoding="utf-8"))


def map_part_scenes(metadata_path, radar_path, split_source_path):
    train_scenes, val_scenes = load_official_splits(split_source_path)
    split_by_name = dict((name, "train") for name in train_scenes)
    split_by_name.update((name, "val") for name in val_scenes)

    with tarfile.open(radar_path, "r:gz") as radar_archive:
        radar_keyframes = {
            _normalize_archive_path(member.name)
            for member in radar_archive.getmembers()
            if member.isfile()
            and member.name.startswith("samples/RADAR_")
            and member.name.endswith(".pcd")
        }

    with tarfile.open(metadata_path, "r:gz") as metadata_archive:
        scenes = _archive_json(metadata_archive, SCENE_PATH)
        samples = _archive_json(metadata_archive, SAMPLE_PATH)
        scene_names = {
            scene["token"]: scene["name"]
            for scene in scenes
        }
        sample_scenes = {
            sample["token"]: sample["scene_token"]
            for sample in samples
        }

        found_files = set()
        found_scenes = set()
        missing_sample_tokens = 0
        sample_data_member = metadata_archive.extractfile(SAMPLE_DATA_PATH)
        if sample_data_member is None:
            raise ValueError("Missing metadata table: {}".format(SAMPLE_DATA_PATH))
        with sample_data_member:
            stream = io.TextIOWrapper(sample_data_member, encoding="utf-8")
            for record in iter_json_array(stream):
                filename = _normalize_archive_path(record.get("filename", ""))
                if filename not in radar_keyframes:
                    continue
                found_files.add(filename)
                sample_token = record.get("sample_token")
                scene_token = sample_scenes.get(sample_token)
                if scene_token is None:
                    missing_sample_tokens += 1
                    continue
                found_scenes.add(scene_token)

    missing_files = sorted(radar_keyframes - found_files)
    if missing_files or missing_sample_tokens:
        raise ValueError(
            "Could not map radar keyframes: {} files unmatched, "
            "{} records lack a sample scene.".format(
                len(missing_files), missing_sample_tokens
            )
        )

    records = []
    for token in found_scenes:
        name = scene_names.get(token)
        if name is None:
            raise ValueError("A mapped sample references an unknown scene token.")
        split = split_by_name.get(name)
        if split is None:
            raise ValueError(
                "Scene is absent from official train/val lists: {}".format(name)
            )
        records.append({"name": name, "scene_token": token, "split": split})
    records.sort(key=lambda record: record["name"])

    train_count = sum(record["split"] == "train" for record in records)
    val_count = sum(record["split"] == "val" for record in records)
    return {
        "dataset": "nuScenes v1.0-trainval",
        "metadata_archive": {
            "name": metadata_path.name,
            "bytes": metadata_path.stat().st_size,
            "sha256": _sha256(metadata_path),
        },
        "radar_archive": {
            "name": radar_path.name,
            "bytes": radar_path.stat().st_size,
            "sha256": _sha256(radar_path),
        },
        "official_split_source": SPLIT_SOURCE_URL,
        "official_split_source_sha256": _sha256(split_source_path),
        "official_split_counts": {
            "train": len(train_scenes),
            "val": len(val_scenes),
        },
        "radar_keyframe_files": len(radar_keyframes),
        "matched_radar_keyframe_files": len(found_files),
        "scene_count": len(records),
        "scene_counts": {"train": train_count, "val": val_count},
        "scenes": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-archive", required=True, type=Path)
    parser.add_argument("--radar-archive", required=True, type=Path)
    parser.add_argument("--split-source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    if args.output.exists():
        parser.error("output already exists; choose a new path to preserve prior results")
    result = map_part_scenes(
        args.metadata_archive,
        args.radar_archive,
        args.split_source,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(
        "Mapped {}/{} radar keyframes across {} scenes: {} train, {} val.".format(
            result["matched_radar_keyframe_files"],
            result["radar_keyframe_files"],
            result["scene_count"],
            result["scene_counts"]["train"],
            result["scene_counts"]["val"],
        )
    )
    print("Wrote {}".format(args.output))


if __name__ == "__main__":
    main()
