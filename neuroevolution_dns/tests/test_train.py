"""Tests for training output paths."""
import json
from pathlib import Path
import random
import tempfile
import unittest

import numpy as np
import torch

from neuroevolution_dns.train import (
    population_diversity,
    seed_everything,
    write_log,
)


class TrainingOutputTests(unittest.TestCase):
    def test_write_log_creates_missing_parent_directories(self):
        with tempfile.TemporaryDirectory() as directory:
            log_path = Path(directory) / "nested" / "training" / "log.jsonl"

            write_log(log_path, {"generation": 1})

            self.assertEqual(
                json.loads(log_path.read_text(encoding="utf-8")),
                {"generation": 1},
            )

    def test_population_diversity_includes_named_descriptor_summary(self):
        class Population:
            evals = torch.tensor(
                [
                    [0.2, -1.0, 0.0],
                    [0.8, 1.0, 0.5],
                ]
            )

        class Searcher:
            population = Population()
            population_buckets = None

            def compute_selection_scores(self, _fitness, _descriptors, _buckets):
                return torch.tensor([0.1, 0.9])

        summary = population_diversity(
            Searcher(),
            [
                {"name": "strategy", "min": -1.0, "max": 1.0},
                {"name": "timing", "min": -1.0, "max": 1.0},
            ],
            coverage_bins=3,
        )

        self.assertEqual(summary["descriptor_analysis"]["coverage"]["occupied_cells"], 2)
        self.assertEqual(
            summary["descriptor_analysis"]["most_diverse_candidate"]["descriptors"],
            {"strategy": 1.0, "timing": 0.5},
        )
        self.assertEqual(
            [metric["name"] for metric in summary["descriptor_analysis"]["per_metric"]],
            ["strategy", "timing"],
        )

    def test_seed_everything_repeats_python_numpy_and_torch_sequences(self):
        seed_everything(123)
        first = (random.random(), np.random.random(), torch.rand(1).item())
        seed_everything(123)
        second = (random.random(), np.random.random(), torch.rand(1).item())

        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
