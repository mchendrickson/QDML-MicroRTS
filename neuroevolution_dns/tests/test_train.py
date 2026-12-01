"""Tests for training output paths."""
import json
from pathlib import Path
import tempfile
import unittest

from neuroevolution_dns.train import write_log


class TrainingOutputTests(unittest.TestCase):
    def test_write_log_creates_missing_parent_directories(self):
        with tempfile.TemporaryDirectory() as directory:
            log_path = Path(directory) / "nested" / "training" / "log.jsonl"

            write_log(log_path, {"generation": 1})

            self.assertEqual(
                json.loads(log_path.read_text(encoding="utf-8")),
                {"generation": 1},
            )


if __name__ == "__main__":
    unittest.main()
