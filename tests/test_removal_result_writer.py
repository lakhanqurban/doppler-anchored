import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "experiments" / "removal_monitor"),
)

from detector_removal import _write_result


class RemovalResultWriterTests(unittest.TestCase):
    def test_writer_logs_calibration_mapping_and_removal_integer_cutoffs(self):
        results = (
            {
                "stage": "calibration-clean",
                "frozen_point_count_threshold": {"point_count_threshold": 8},
            },
            {
                "stage": "holdout-removal",
                "frozen_point_count_threshold": 8,
            },
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            for index, result in enumerate(results):
                output = io.StringIO()
                path = Path(temporary_directory) / f"result-{index}.json"
                with contextlib.redirect_stdout(output):
                    _write_result(path, result)

                self.assertIn("Frozen point-count threshold: 8", output.getvalue())
                self.assertEqual(json.loads(path.read_text(encoding="utf-8")), result)


if __name__ == "__main__":
    unittest.main()
