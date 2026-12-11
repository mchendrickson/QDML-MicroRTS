"""Focused tests for comparison result fields and aggregation."""
from contextlib import redirect_stdout
from io import StringIO
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from neuroevolution_dns.comparison import (
    ComparisonEvaluationWorker,
    _report_comparison_progress,
    _play_match,
    compare_candidates,
    record_candidate_until_win,
)


class ComparisonTests(unittest.TestCase):
    def test_match_result_includes_trajectory_step_count(self):
        class FakeRecorder:
            def trajectories(self, winner):
                return [
                    SimpleNamespace(
                        player=0,
                        winner=winner,
                        num_steps=37,
                    )
                ]

        game = SimpleNamespace(
            play=lambda recorder, frame_callback=None: 0
        )
        with patch("neuroevolution_dns.comparison.GameRecorder", FakeRecorder):
            result = _play_match(game, "map.xml", [], None, 30)

        self.assertEqual(result["game_steps"], 37)

    def test_comparison_progress_overwrites_one_terminal_line(self):
        class TerminalBuffer(StringIO):
            def isatty(self):
                return True

        output = TerminalBuffer()
        with (
            patch(
                "neuroevolution_dns.comparison.time.monotonic",
                side_effect=[1.0, 2.0, 4.0],
            ),
            redirect_stdout(output),
        ):
            _report_comparison_progress(1, 4, 0.0, False)
            _report_comparison_progress(2, 4, 0.0, False)
            _report_comparison_progress(4, 4, 0.0, False)

        self.assertEqual(output.getvalue().count("\n"), 1)
        self.assertEqual(output.getvalue().count("\r"), 3)
        self.assertIn("\033[K", output.getvalue())

    def test_worker_keeps_separate_environments_for_bot_and_self_play(self):
        bot = object()

        class FakeGame:
            def __init__(self, _p0, p1, _map_path, _config, reuse_env):
                self.p0 = None
                self.p1 = p1
                self.reuse_env = reuse_env

        class FakePolicy(torch.nn.Module):
            def __init__(self, **kwargs):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.zeros(1))
                self.hidden_dim = kwargs["hidden_dim"]

        def fake_agent(policy, device):
            return SimpleNamespace(policy=policy, device=device)

        with (
            patch("neuroevolution_dns.comparison.Game", FakeGame),
            patch("neuroevolution_dns.comparison.ConvLSTMPolicy", FakePolicy),
            patch("neuroevolution_dns.comparison.ConvLSTMAgent", side_effect=fake_agent),
            patch(
                "neuroevolution_dns.comparison._play_match",
                side_effect=lambda game, *_args: game,
            ),
            patch("neuroevolution_dns.comparison.torch.set_num_threads"),
        ):
            worker = ComparisonEvaluationWorker(
                ["map.xml"],
                max_steps=10,
                opponents=[bot, None],
                metrics=[],
                device="cpu",
                hidden_dim=24,
            )
            bot_game = worker.evaluate(
                torch.zeros(1), None, 0, 0, None, 30.0
            )
            self_play_game = worker.evaluate(
                torch.zeros(1), torch.ones(1), 1, 0, None, 30.0
            )

        self.assertIsNot(bot_game, self_play_game)
        self.assertIs(bot_game.p1, bot)
        self.assertIsNotNone(self_play_game.p1)
        self.assertEqual(bot_game.p0.policy.hidden_dim, 24)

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
                return [
                    SimpleNamespace(winner=winner, num_steps=100)
                ]

        problem = SimpleNamespace(
            diversity_evaluator=SimpleNamespace(metrics=[Metric()]),
            game=SimpleNamespace(
                map_path="maps/test.xml",
                config=SimpleNamespace(max_steps=100),
            ),
            map_paths=("maps/test.xml", "maps/test_2.xml"),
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
                comparison_map_paths=["maps/test_2.xml"],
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
        self.assertEqual(result["metadata"]["map_paths"], ["maps/test_2.xml"])
        self.assertEqual(
            candidate["opponents"]["wins"]["maps"][0]["map_path"],
            "maps/test_2.xml",
        )
        self.assertIn("3 games remaining", progress.getvalue())
        self.assertIn("0 games remaining", progress.getvalue())

    def test_video_attempts_stop_on_win_or_report_exhausted_limit(self):
        class Population:
            values = torch.zeros((2, 1))

            def __len__(self):
                return len(self.values)

        problem = SimpleNamespace(
            diversity_evaluator=SimpleNamespace(metrics=[]),
            game=SimpleNamespace(config=SimpleNamespace(max_steps=10)),
            map_paths=("first.xml", "second.xml"),
            parameterize_net=lambda _parameters: object(),
            _get_evaluation_device=lambda: torch.device("cpu"),
        )
        outcomes = iter(("loss", "win"))
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("neuroevolution_dns.comparison.Game"),
            patch("neuroevolution_dns.comparison.ConvLSTMAgent"),
            patch(
                "neuroevolution_dns.comparison._play_match",
                side_effect=lambda _game, map_path, *_args: {
                    "map_path": map_path,
                    "outcome": next(outcomes),
                    "win_loss": 1.0,
                    "metrics": {},
                },
            ) as play_match,
        ):
            result = record_candidate_until_win(
                problem,
                Population(),
                0,
                "coacAI",
                object(),
                ["first.xml", "second.xml"],
                directory,
                max_attempts=5,
            )

        self.assertTrue(result["win_found"])
        self.assertEqual(result["attempts"], 2)
        self.assertEqual(result["map_paths_attempted"], ["first.xml", "second.xml"])
        self.assertEqual(play_match.call_count, 2)

        with (
            tempfile.TemporaryDirectory() as directory,
            patch("neuroevolution_dns.comparison.Game"),
            patch("neuroevolution_dns.comparison.ConvLSTMAgent"),
            patch(
                "neuroevolution_dns.comparison._play_match",
                return_value={
                    "map_path": "first.xml",
                    "outcome": "draw",
                    "win_loss": 0.0,
                    "metrics": {},
                },
            ) as play_match,
        ):
            result = record_candidate_until_win(
                problem,
                Population(),
                0,
                "coacAI",
                object(),
                ["first.xml"],
                directory,
                max_attempts=3,
            )

        self.assertFalse(result["win_found"])
        self.assertEqual(result["attempts"], 3)
        self.assertEqual(play_match.call_count, 3)

    def test_rejects_mismatched_opponent_names_and_instances(self):
        with self.assertRaisesRegex(ValueError, "same nonzero count"):
            compare_candidates(
                object(),
                SimpleNamespace(evals=torch.zeros((1, 2))),
                [0],
                ["opponent"],
                [],
            )

    def test_ray_memory_pressure_retries_only_unfinished_games_with_fewer_workers(self):
        class FakeRayError(Exception):
            pass

        class FakeOutOfMemoryError(FakeRayError):
            pass

        class FakeFuture:
            def __init__(self, map_index):
                self.map_index = map_index

        class FakeWorker:
            def __init__(self, ray):
                self.ray = ray
                self.evaluate = SimpleNamespace(remote=self._evaluate)

            def _evaluate(
                self,
                _candidate_values,
                _partner_values,
                _opponent_index,
                map_index,
                _video_path,
                _step_speed,
            ):
                self.ray.evaluated_maps.append(map_index)
                return FakeFuture(map_index)

        class FakeRemoteWorker:
            def __init__(self, ray):
                self.ray = ray

            def options(self, **_options):
                return self

            def remote(self, **_config):
                self.ray.current_actor_count += 1
                return FakeWorker(self.ray)

        class FakeRay:
            exceptions = SimpleNamespace(
                RayError=FakeRayError,
                OutOfMemoryError=FakeOutOfMemoryError,
            )

            def __init__(self):
                self.evaluated_maps = []
                self.current_actor_count = 0
                self.killed_actor_count = 0
                self.actor_counts_by_attempt = []
                self.failed_once = False

            def is_initialized(self):
                return True

            def cluster_resources(self):
                return {"CPU": 2}

            def remote(self, _worker_class):
                return FakeRemoteWorker(self)

            def put(self, value):
                return value

            def wait(self, refs, num_returns):
                return refs[:num_returns], refs[num_returns:]

            def get(self, future):
                if future.map_index == 1 and not self.failed_once:
                    self.failed_once = True
                    raise FakeOutOfMemoryError("node low on memory")
                return {
                    "map_path": f"map-{future.map_index}.xml",
                    "outcome": "win",
                    "win_loss": 1.0,
                    "metrics": {},
                }

            def kill(self, _worker):
                self.killed_actor_count += 1
                if self.killed_actor_count == self.current_actor_count:
                    self.actor_counts_by_attempt.append(self.current_actor_count)
                    self.current_actor_count = 0
                    self.killed_actor_count = 0

        fake_ray = FakeRay()
        problem = SimpleNamespace(
            diversity_evaluator=SimpleNamespace(metrics=[]),
            game=SimpleNamespace(
                map_path="map-0.xml",
                config=SimpleNamespace(max_steps=1),
            ),
            map_paths=("map-0.xml", "map-1.xml"),
            device="cpu",
            parameterize_net=lambda _parameters: object(),
            _get_evaluation_device=lambda: torch.device("cpu"),
        )

        class Population:
            values = torch.zeros((1, 1))
            evals = torch.tensor([[0.8]])

            def __len__(self):
                return len(self.values)

        with patch.dict("sys.modules", {"ray": fake_ray}):
            result = compare_candidates(
                problem,
                Population(),
                [0],
                ["bot"],
                [object()],
                num_actors=2,
            )

        self.assertEqual(fake_ray.actor_counts_by_attempt, [2, 1])
        self.assertEqual(fake_ray.evaluated_maps.count(0), 1)
        self.assertEqual(fake_ray.evaluated_maps.count(1), 2)
        self.assertEqual(
            result["candidates"][0]["opponents"]["bot"]["candidate_wins"],
            2,
        )


if __name__ == "__main__":
    unittest.main()
