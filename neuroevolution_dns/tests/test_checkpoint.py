"""Tests for persisted training checkpoint metadata."""
from pathlib import Path
import tempfile
import unittest

import torch

from neuroevolution_dns.checkpoint import load_best, save_training_checkpoint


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
            )
            checkpoint = load_best(path)

        self.assertEqual(checkpoint["format_version"], 11)
        self.assertEqual(checkpoint["training_config"], config)
        self.assertEqual(
            checkpoint["map_paths"],
            ["maps/test.xml", "maps/test_2.xml"],
        )
        self.assertEqual(checkpoint["generation"], 3)
        self.assertEqual(checkpoint["population_buckets"], [0])
        self.assertIn("torch_rng_state", checkpoint)


if __name__ == "__main__":
    unittest.main()
