"""Focused tests for comparison result fields and aggregation."""
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from neuroevolution_dns.comparison import compare_candidates


class ComparisonTests(unittest.TestCase):
    def test_outcome_summary_uses_game_result_and_reports_metric_means(self):
        class Metric:
            name = "Behavior"

            def score(self, trajectory):
                return 0.25

        class Population:
            values = torch.zeros((1, 2))
            evals = torch.tensor([[0.8, 0.4]])

            def __len__(self):
                return len(self.values)

        class FakeGame:
            def __init__(self, _agent, opponent, _map_path, _config):
                self.opponent = opponent

            def play(self, recorder, frame_callback=None):
                return {"wins": 0, "losses": 1, "draws": None}[self.opponent]

        class FakeRecorder:
            def trajectories(self, winner):
                return [SimpleNamespace(winner=winner)]

        problem = SimpleNamespace(
            diversity_evaluator=SimpleNamespace(metrics=[Metric()]),
            game=SimpleNamespace(
                map_path="maps/test.xml",
                config=SimpleNamespace(max_steps=100),
            ),
            parameterize_net=lambda _parameters: object(),
            _get_evaluation_device=lambda: torch.device("cpu"),
        )

        progress = StringIO()
        with (
            patch("neuroevolution_dns.comparison.Game", FakeGame),
            patch("neuroevolution_dns.comparison.GameRecorder", FakeRecorder),
            patch("neuroevolution_dns.comparison.ConvLSTMAgent", return_value=object()),
            redirect_stdout(progress),
        ):
            result = compare_candidates(
                problem,
                Population(),
                [0],
                ["wins", "losses", "draws"],
                ["wins", "losses", "draws"],
            )

        candidate = result["candidates"][0]
        self.assertAlmostEqual(candidate["descriptors"]["Behavior"], 0.4)
        self.assertEqual(
            [
                candidate["opponents"][name]["maps"][0]["win_loss"]
                for name in ("wins", "losses", "draws")
            ],
            [1.0, -1.0, 0.0],
        )
        self.assertEqual(candidate["summary"]["win_rate"], 1 / 3)
        self.assertEqual(candidate["summary"]["mean_win_loss"], 0.0)
        self.assertEqual(candidate["summary"]["mean_metrics"], {"Behavior": 0.25})
        self.assertEqual(result["opponents"]["wins"]["candidate_wins"], 1)
        self.assertEqual(result["metadata"]["max_steps"], 100)
        self.assertIn("3 games remaining", progress.getvalue())
        self.assertIn("0 games remaining", progress.getvalue())

    def test_rejects_mismatched_opponent_names_and_instances(self):
        with self.assertRaisesRegex(ValueError, "same nonzero count"):
            compare_candidates(
                object(),
                SimpleNamespace(evals=torch.zeros((1, 2))),
                [0],
                ["opponent"],
                [],
            )


if __name__ == "__main__":
    unittest.main()
