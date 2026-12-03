"""Tests for persisted training checkpoint metadata."""
from pathlib import Path
import tempfile
import unittest

import torch

from neuroevolution_dns.checkpoint import (
    load_best,
    save_generation_checkpoint,
    save_quality_diverse_checkpoint,
    save_training_checkpoint,
)


class CheckpointTests(unittest.TestCase):
    def test_training_checkpoint_persists_resume_settings(self):
        class Population:
            values = torch.tensor([[1.0, 2.0]])
            evals = torch.tensor([[0.5, 0.25]])

            def __len__(self):
                return len(self.values)

            def argbest(self):
                return 0

        class Searcher:
            population = Population()
            population_buckets = [0]

        config = {
            "k": 2,
            "q": 1,
            "fitness_evaluator": "win_or_maximal_dominance",
            "outcome_weight": 0.5,
            "device": "cpu",
            "num_actors": 0,
            "num_gpus_per_actor": None,
            "opponent_mode": "mixed",
            "hidden_dim": 24,
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "training.pt"
            save_training_checkpoint(
                path,
                Searcher(),
                generation=3,
                map_path="maps/test.xml",
                max_steps=100,
                opponents=["lightRushAI"],
                training_config=config,
                map_paths=["maps/test.xml", "maps/test_2.xml"],
                run_metadata={
                    "seed": 17,
                    "descriptors": [
                        {"name": "Behavior", "min": -1.0, "max": 1.0}
                    ],
                    "coverage_bins": 3,
                },
            )
            checkpoint = load_best(path)

        self.assertEqual(checkpoint["format_version"], 13)
        self.assertEqual(checkpoint["training_config"], config)
        self.assertEqual(checkpoint["run_metadata"]["seed"], 17)
        self.assertEqual(checkpoint["hidden_dim"], 24)
        self.assertEqual(
            checkpoint["map_paths"],
            ["maps/test.xml", "maps/test_2.xml"],
        )
        self.assertEqual(checkpoint["generation"], 3)
        self.assertEqual(checkpoint["population_buckets"], [0])
        self.assertIn("torch_rng_state", checkpoint)
        self.assertIn("python_rng_state", checkpoint)
        self.assertIn("numpy_rng_state", checkpoint)

    def test_generation_archive_keeps_a_resumable_checkpoint_per_generation(self):
        class Population:
            values = torch.tensor([[1.0, 2.0]])
            evals = torch.tensor([[0.5, 0.25]])

            def __len__(self):
                return len(self.values)

            def argbest(self):
                return 0

        class Searcher:
            population = Population()
            population_buckets = None

        with tempfile.TemporaryDirectory() as directory:
            path = save_generation_checkpoint(
                directory,
                Searcher(),
                generation=7,
                map_path="maps/test.xml",
                max_steps=100,
                opponents=["lightRushAI"],
                training_config={"fitness_evaluator": "equal_challenge"},
                map_paths=["maps/test.xml"],
            )
            checkpoint = load_best(path)

        self.assertEqual(path.name, "generation_0007.pt")
        self.assertEqual(checkpoint["generation"], 7)
        self.assertEqual(
            checkpoint["training_config"]["fitness_evaluator"],
            "equal_challenge",
        )
        self.assertEqual(tuple(checkpoint["population_values"].shape), (1, 2))
        self.assertIn("torch_rng_state", checkpoint)

    def test_quality_subset_persists_policy_width(self):
        class Population:
            values = torch.zeros((1, 2))
            evals = torch.tensor([[0.5, 0.25]])

            def __len__(self):
                return len(self.values)

        class Searcher:
            population = Population()
            population_buckets = [0]
            step_count = 3

            def compute_selection_scores(self, fitness, _descriptors, _buckets):
                return fitness

            def select_population(self, _novelty, _buckets, count):
                return torch.arange(count)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "subset.pt"
            save_quality_diverse_checkpoint(
                path,
                Searcher(),
                count=1,
                map_path="maps/test.xml",
                max_steps=100,
                hidden_dim=24,
            )
            checkpoint = load_best(path)

        self.assertEqual(checkpoint["format_version"], 6)
        self.assertEqual(checkpoint["hidden_dim"], 24)


if __name__ == "__main__":
    unittest.main()
