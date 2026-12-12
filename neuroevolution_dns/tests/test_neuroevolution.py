"""Fast CPU-only tests for the ConvLSTM policy contract.

Run with:
    python -m unittest neuroevolution_dns.tests.test_neuroevolution
"""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from evotorch.operators import GaussianMutation

from neuroevolution_dns.convlstm_policy import ConvLSTMPolicy
from neuroevolution_dns.convlstm_problem import ConvLSTMProblem
from neuroevolution_dns.convlstm_problem import SELF_PLAY_OPPONENT
from neuroevolution_dns.evaluation_worker import CandidateEvaluationWorker
from neuroevolution_dns.fitness_evaluator import (
    EqualChallengeRatio,
    EqualProgressRatio,
    MeanForceRatio,
    ProductionOutcomeFitness,
    evaluate_fitness,
)
from neuroevolution_dns.neuroevolution import DominatedNoveltySearch


ACTION_SIZES = (6, 4, 4, 4, 4, 7, 49)
NUM_ACTIONS = sum(ACTION_SIZES)


def all_legal_mask(height, width):
    """Return a mask with every action component legal."""
    return torch.ones((1, NUM_ACTIONS, height, width), dtype=torch.bool)


class ConvLSTMPolicyTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.policy = ConvLSTMPolicy().eval()

    def test_forward_returns_actions_and_recurrent_state(self):
        observation = torch.randn(1, 29, 8, 8)
        actions, state = self.policy(observation, all_legal_mask(8, 8))

        self.assertEqual(actions.shape, (1, 7, 8, 8))
        self.assertEqual(len(state), 2)
        self.assertEqual(state[0].shape, (1, 16, 4, 4))
        self.assertEqual(state[1].shape, (1, 16, 4, 4))

    def test_previous_state_is_accepted_on_next_step(self):
        observation = torch.randn(1, 29, 8, 8)
        mask = all_legal_mask(8, 8)

        _, state = self.policy(observation, mask)
        actions, next_state = self.policy(observation, mask, state)

        self.assertEqual(actions.shape, (1, 7, 8, 8))
        self.assertEqual(next_state[0].shape, state[0].shape)
        self.assertEqual(next_state[1].shape, state[1].shape)

    def test_non_default_hidden_width_is_used_by_the_policy(self):
        policy = ConvLSTMPolicy(hidden_dim=24).eval()
        observation = torch.randn(1, 29, 8, 8)
        _, state = policy(observation, all_legal_mask(8, 8))

        self.assertEqual(state[0].shape, (1, 24, 4, 4))
        self.assertEqual(state[1].shape, (1, 24, 4, 4))


    def test_masked_components_cannot_be_selected(self):
        observation = torch.randn(1, 29, 8, 8)
        mask = torch.zeros((1, NUM_ACTIONS, 8, 8), dtype=torch.bool)

        start = 0
        for size in ACTION_SIZES:
            mask[:, start, :, :] = True
            start += size

        actions, _ = self.policy(observation, mask)

        self.assertTrue(torch.equal(actions, torch.zeros_like(actions)))

    def test_state_resets_when_map_size_changes(self):
        small_observation = torch.randn(1, 29, 8, 8)
        _, state = self.policy(small_observation, all_legal_mask(8, 8))

        large_observation = torch.randn(1, 29, 16, 16)
        actions, next_state = self.policy(
            large_observation,
            all_legal_mask(16, 16),
            state,
        )

        self.assertEqual(actions.shape, (1, 7, 16, 16))
        self.assertEqual(next_state[0].shape, (1, 16, 8, 8))
        self.assertEqual(next_state[1].shape, (1, 16, 8, 8))


class EvaluationWorkerTests(unittest.TestCase):
    def test_worker_parameterizes_with_configured_hidden_width(self):
        class FakePolicy(torch.nn.Module):
            def __init__(self, **kwargs):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.zeros(1))
                self.hidden_dim = kwargs["hidden_dim"]

        worker = CandidateEvaluationWorker.__new__(CandidateEvaluationWorker)
        worker.device = torch.device("cpu")
        worker.hidden_dim = 24
        with patch(
            "neuroevolution_dns.evaluation_worker.ConvLSTMPolicy",
            FakePolicy,
        ):
            policy = worker._parameterize(torch.zeros(1))

        self.assertEqual(policy.hidden_dim, 24)


class DominatedNoveltySearchTests(unittest.TestCase):
    def test_scores_distance_to_fitter_candidates_only(self):
        searcher = DominatedNoveltySearch.__new__(DominatedNoveltySearch)
        searcher.k = 2
        fitness = torch.tensor([3.0, 2.0, 1.0, 1.0])
        descriptors = torch.tensor([[0.0], [1.0], [10.0], [20.0]])

        scores = searcher._compute_dominated_novelty(fitness, descriptors)

        self.assertTrue(torch.isinf(scores[0]))
        self.assertEqual(scores[1].item(), 1.0)
        self.assertEqual(
            searcher._select_survivors(scores, count=2).tolist(),
            [0, 3],
        )

    def test_candidates_without_fitter_neighbors_receive_infinity(self):
        searcher = DominatedNoveltySearch.__new__(DominatedNoveltySearch)
        searcher.k = 5
        searcher.popsize = 4
        searcher._operators = []

        scores = searcher._compute_dominated_novelty(
            torch.tensor([1.0]),
            torch.tensor([[2.0]]),
        )

        self.assertTrue(torch.isinf(scores[0]))

    def test_q_selects_multiple_distant_top_fitness_candidates(self):
        searcher = DominatedNoveltySearch.__new__(DominatedNoveltySearch)
        searcher.k = 2
        searcher.q = 2
        fitness = torch.tensor([3.0, 3.0, 3.0, 1.0])
        descriptors = torch.tensor([[0.0], [1.0], [10.0], [20.0]])

        scores = searcher._compute_dominated_novelty(fitness, descriptors)

        self.assertTrue(torch.isinf(scores[0]))
        self.assertTrue(torch.isinf(scores[2]))
        self.assertTrue(torch.isfinite(scores[1]))

    def test_reproduction_uses_top_half_of_dns_scores(self):
        searcher = DominatedNoveltySearch.__new__(DominatedNoveltySearch)
        searcher.k = 2
        searcher.popsize = 4
        searcher._operators = []

        scores = torch.tensor([0.1, 0.9, 0.4, 0.7])

        self.assertEqual(
            searcher._select_reproduction_parents(scores).tolist(),
            [1, 3],
        )

    def test_self_play_keeps_two_candidates_available_for_child_evaluation(self):
        searcher = DominatedNoveltySearch.__new__(DominatedNoveltySearch)
        searcher._problem = SimpleNamespace(opponents=[SELF_PLAY_OPPONENT])
        searcher.popsize = 2
        searcher._operators = []
        scores = torch.tensor([1.0, 0.0])

        parents = searcher._select_reproduction_parents(scores)

        self.assertEqual(len(parents), 2)


class ConvLSTMProblemTests(unittest.TestCase):
    def test_scores_are_averaged_across_maps(self):
        scores = ConvLSTMProblem.aggregate_scores(
            [
                [1.0, 0.5, 1.0],
                [0.0, -0.5, 0.0],
            ]
        )

        self.assertTrue(
            torch.allclose(
                torch.from_numpy(scores),
                torch.tensor([0.5, 0.0, 0.5]),
            )
        )

    def test_parallel_evaluation_reduces_workers_and_retries_after_ray_oom(self):
        import ray

        problem = ConvLSTMProblem.__new__(ConvLSTMProblem)
        problem.evaluation_num_actors = 4
        worker_counts = []

        def run_attempt(
            _values,
            _candidate_buckets,
            _partner_indices,
            completed_scores,
            _ray,
            _progress,
        ):
            worker_counts.append(problem.evaluation_num_actors)
            if len(worker_counts) == 1:
                raise ray.exceptions.OutOfMemoryError("node low on memory")
            completed_scores[(0, 0, 0)] = [0.5]

        with (
            patch.object(problem, "_run_parallel_evaluation", side_effect=run_attempt),
            patch.object(problem, "close_evaluation_workers"),
            patch("neuroevolution_dns.convlstm_problem.time.sleep"),
        ):
            scores = problem._evaluate_population_parallel(None, None, None)

        self.assertEqual(worker_counts, [4, 2])
        self.assertEqual(scores, [(0, 0, 0, [0.5])])

    def test_parallel_evaluation_falls_back_to_serial_after_single_actor_oom(self):
        import ray

        problem = ConvLSTMProblem.__new__(ConvLSTMProblem)
        problem.evaluation_num_actors = 1

        def fail_with_oom(*_args):
            raise ray.exceptions.OutOfMemoryError("node low on memory")

        with (
            patch.object(problem, "_run_parallel_evaluation", side_effect=fail_with_oom),
            patch.object(problem, "close_evaluation_workers"),
            patch("neuroevolution_dns.convlstm_problem.time.sleep"),
        ):
            results = problem._evaluate_population_parallel(None, None, None)

        self.assertEqual(results, [])
        self.assertEqual(problem.evaluation_num_actors, 0)

    def test_serial_fallback_keeps_scores_completed_before_ray_oom(self):
        problem = ConvLSTMProblem.__new__(ConvLSTMProblem)
        problem.games = ["map-0", "map-1"]
        evaluated_maps = []
        problem.parameterize_net = lambda _values: object()
        problem._evaluate_candidate_map = (
            lambda game, *_args: evaluated_maps.append(game) or [0.2]
        )

        results = problem._evaluate_population_serial(
            values=[torch.zeros(1)],
            candidate_opponents=[(0,)],
            partner_indices=[None],
            completed_scores={(0, 0, 0): [0.1]},
        )

        self.assertEqual(evaluated_maps, ["map-1"])
        self.assertEqual(
            results,
            [(0, 0, 0, [0.1]), (0, 0, 1, [0.2])],
        )

    def test_training_evaluation_progress_reports_counts_and_eta(self):
        from contextlib import redirect_stdout
        from io import StringIO

        problem = ConvLSTMProblem.__new__(ConvLSTMProblem)
        problem._evaluation_batch_count = 0
        problem.evaluation_num_actors = 0
        output = StringIO()

        with (
            patch(
                "neuroevolution_dns.convlstm_problem.time.monotonic",
                side_effect=[0.0, 0.0, 1.0, 2.0],
            ),
            redirect_stdout(output),
        ):
            progress = problem._start_evaluation_progress(4, 2)
            problem._report_evaluation_progress(2, progress)
            problem._report_evaluation_progress(4, progress)

        self.assertIn("0/4 games (0%)", output.getvalue())
        self.assertIn("2/4 games (50%)", output.getvalue())
        self.assertIn("4/4 games (100%)", output.getvalue())
        self.assertIn("ETA=1s", output.getvalue())
        self.assertIn("ETA=0s", output.getvalue())

    def test_training_progress_overwrites_one_terminal_line(self):
        from contextlib import redirect_stdout
        from io import StringIO

        class TerminalBuffer(StringIO):
            def isatty(self):
                return True

        problem = ConvLSTMProblem.__new__(ConvLSTMProblem)
        problem._evaluation_batch_count = 0
        problem.evaluation_num_actors = 2
        output = TerminalBuffer()

        with (
            patch(
                "neuroevolution_dns.convlstm_problem.time.monotonic",
                side_effect=[0.0, 0.0, 1.0, 2.0],
            ),
            redirect_stdout(output),
        ):
            progress = problem._start_evaluation_progress(4, 2)
            problem._report_evaluation_progress(2, progress)
            problem._report_evaluation_progress(4, progress)

        self.assertEqual(output.getvalue().count("\n"), 1)
        self.assertEqual(output.getvalue().count("\r"), 2)
        self.assertIn("\033[K", output.getvalue())

    def test_all_mode_averages_each_opponent_across_maps(self):
        class Metric:
            name = "MapMetric"

            def score_games(self, trajectories):
                return trajectories[0].score

        class Fitness:
            def __call__(self, _score_weight, _outcome_weight, trajectories):
                return trajectories[0].score

        class Evaluator:
            metrics = [Metric()]

            def __init__(self):
                self.matchups = []

            def record_game(self, game):
                self.matchups.append((game.p1, game.map_path))
                scores = {
                    ("easy", "small.xml"): (2.0, 0),
                    ("easy", "large.xml"): (4.0, None),
                    ("hard", "small.xml"): (-2.0, 1),
                    ("hard", "large.xml"): (0.0, None),
                }
                score, winner = scores[(game.p1, game.map_path)]
                return (
                    SimpleNamespace(
                        score=score,
                        fitness=score,
                        winner=winner,
                        player=0,
                        num_steps=5,
                    ),
                    SimpleNamespace(
                        score=score,
                        fitness=score,
                        winner=winner,
                        player=1,
                        num_steps=5,
                    ),
                )

        game = SimpleNamespace(
            map_path="small.xml",
            config=SimpleNamespace(max_steps=10, metrics=[]),
        )
        evaluator = Evaluator()
        problem = ConvLSTMProblem(
            game=game,
            map_paths=["small.xml", "large.xml"],
            population_size=1,
            opponents=["easy", "hard"],
            opponent_names=["easy", "hard"],
            opponent_mode="all",
            diversity_evaluator=evaluator,
            fitness_evaluator=Fitness(),
        )
        population = problem.generate_batch(1)

        problem.evaluate_population(population)

        self.assertIsNone(problem.initial_candidate_buckets(1))
        self.assertEqual(
            set(evaluator.matchups),
            {
                ("easy", "small.xml"),
                ("easy", "large.xml"),
                ("hard", "small.xml"),
                ("hard", "large.xml"),
            },
        )
        self.assertTrue(
            torch.allclose(
                population.evals.as_subclass(torch.Tensor)[0],
                torch.tensor([1.0, 1.0]),
            )
        )
        self.assertEqual(
            problem.summarize_generation_fitness(["easy", "hard"]),
            {
                "easy": {"count": 1, "best": 3.0, "mean": 3.0, "worst": 3.0},
                "hard": {"count": 1, "best": -1.0, "mean": -1.0, "worst": -1.0},
            },
        )
        outcomes = problem.summarize_generation_outcomes(["easy", "hard"])
        self.assertEqual(
            outcomes["easy"]["best_wdl"],
            {"wins": 1, "draws": 1, "losses": 0},
        )
        self.assertEqual(
            outcomes["hard"]["best_wdl"],
            {"wins": 0, "draws": 1, "losses": 1},
        )
        map_analysis = problem.summarize_generation_map_metrics(["easy", "hard"])
        self.assertEqual(
            map_analysis["by_map"]["small.xml"]["overall"]["outcomes"],
            {
                "wins": 1,
                "draws": 0,
                "losses": 1,
                "matches": 2,
                "win_rate": 0.5,
                "draw_rate": 0.0,
                "loss_rate": 0.5,
            },
        )
        self.assertEqual(
            map_analysis["by_map"]["small.xml"]["overall"][
                "descriptor_statistics"
            ]["per_metric"]["MapMetric"]["mean"],
            0.0,
        )
        self.assertEqual(
            map_analysis["by_opponent"]["easy"]["overall"]["outcomes"][
                "draws"
            ],
            1,
        )

        evaluator.matchups.clear()
        problem.reset_generation_outcomes()
        searcher = DominatedNoveltySearch(
            problem,
            operators=[
                GaussianMutation(
                    problem,
                    stdev=0.02,
                    mutation_probability=0.05,
                )
            ],
            popsize=1,
            k=1,
            opponent_mode="all",
        )
        self.assertIsNone(searcher.population_buckets)
        searcher.step()
        self.assertEqual(len(evaluator.matchups), 8)


class FitnessScalingTests(unittest.TestCase):
    def test_equal_challenge_rewards_balanced_force_ratios(self):
        scale = EqualChallengeRatio.scale_score

        self.assertEqual(scale(None, 0.5), 1.0)
        self.assertEqual(scale(None, 0.0), 0.0)
        self.assertEqual(scale(None, 1.0), 0.0)

    def test_equal_progress_rewards_neutral_progress(self):
        scale = EqualProgressRatio.scale_score

        self.assertEqual(scale(None, 0.0), 1.0)
        self.assertEqual(scale(None, -1.0), 0.0)
        self.assertEqual(scale(None, 1.0), 0.0)


class ProductionOutcomeFitnessTests(unittest.TestCase):
    def setUp(self):
        self.evaluator = ProductionOutcomeFitness(
            game=SimpleNamespace(),
            agent_player_num=0,
        )

    def _score(self, winner, opponent_name=None):
        trajectory = SimpleNamespace(
            player=0,
            winner=winner,
            won=winner == 0,
            num_steps=5,
        )
        with (
            patch(
                "neuroevolution_dns.fitness_evaluator.count_produced",
                side_effect=[1, 0, 1],
            ),
            patch(
                "neuroevolution_dns.fitness_evaluator.resources_generated",
                return_value=1,
            ),
            patch(
                "neuroevolution_dns.fitness_evaluator.get_all_combat_units",
                return_value=1,
            ),
        ):
            return evaluate_fitness(
                self.evaluator,
                0.0,
                0.0,
                [trajectory],
                opponent_name=opponent_name,
            )

    def test_outcome_rewards_and_coac_bonus_ignore_weights(self):
        self.assertAlmostEqual(self._score(0), 24.7)
        self.assertAlmostEqual(self._score(0, "coacAI"), 64.7)
        self.assertAlmostEqual(self._score(None), 14.7)
        self.assertAlmostEqual(self._score(1), 4.7)

    def test_production_reward_is_capped(self):
        trajectory = SimpleNamespace(
            player=0,
            winner=1,
            won=False,
            num_steps=5,
        )
        with (
            patch(
                "neuroevolution_dns.fitness_evaluator.count_produced",
                side_effect=[100, 100, 100],
            ),
            patch(
                "neuroevolution_dns.fitness_evaluator.resources_generated",
                return_value=100,
            ),
            patch(
                "neuroevolution_dns.fitness_evaluator.get_all_combat_units",
                return_value=100,
            ),
        ):
            fitness = evaluate_fitness(
                self.evaluator,
                0.5,
                0.5,
                [trajectory],
            )

        self.assertEqual(fitness, 8.0)


class PopulationOpponentTests(unittest.TestCase):
    def test_population_is_split_into_balanced_contiguous_buckets(self):
        problem = ConvLSTMProblem.__new__(ConvLSTMProblem)
        problem.population_size = 8
        problem.opponents = tuple(range(6))

        buckets = [
            problem._opponent_bucket(candidate_index)
            for candidate_index in range(problem.population_size)
        ]
        counts = [buckets.count(bucket) for bucket in range(len(problem.opponents))]

        self.assertEqual(buckets, [0, 0, 1, 2, 3, 3, 4, 5])
        self.assertEqual(max(counts) - min(counts), 1)

    def test_self_play_partner_is_a_different_population_member(self):
        for candidate_index in range(8):
            partner_index = ConvLSTMProblem._sample_self_play_partner(
                candidate_index,
                population_size=8,
            )

            self.assertNotEqual(candidate_index, partner_index)
            self.assertGreaterEqual(partner_index, 0)
            self.assertLess(partner_index, 8)

    def test_candidate_plays_once_on_each_configured_map(self):
        class Metric:
            name = "MapMetric"

            def score_games(self, trajectories):
                return trajectories[0].score

        class Fitness:
            def __call__(self, score_weight, outcome_weight, trajectories):
                return 0.5 * (score_weight + outcome_weight) + 0.0 * len(trajectories)

        class Evaluator:
            metrics = [Metric()]

            def __init__(self):
                self.played_maps = []

            def record_game(self, game):
                self.played_maps.append(game.map_path)
                score = 0.2 if game.map_path == "small.xml" else 0.6
                winner = 0 if game.map_path == "small.xml" else None
                return (
                    SimpleNamespace(
                        score=score, winner=winner, player=0, num_steps=5
                    ),
                    SimpleNamespace(
                        score=score, winner=winner, player=1, num_steps=5
                    ),
                )

        first_game = SimpleNamespace(
            map_path="small.xml",
            config=SimpleNamespace(max_steps=10, metrics=[]),
        )
        evaluator = Evaluator()
        problem = ConvLSTMProblem(
            game=first_game,
            map_paths=["small.xml", "large.xml"],
            population_size=4,
            opponents=["bot0", "bot1", "bot2", "bot3"],
            diversity_evaluator=evaluator,
            fitness_evaluator=Fitness(),
            hidden_dim=24,
        )
        population = problem.generate_batch(1)
        self.assertEqual(
            problem.parameterize_net(population.values[0]).conv1.out_channels,
            24,
        )
        problem.evaluate_population(population, candidate_buckets=[2])

        self.assertEqual(
            problem.diversity_evaluator.played_maps,
            ["small.xml", "large.xml"],
        )
        self.assertEqual([game.p1 for game in problem.games], ["bot2", "bot2"])
        outcome_summary = problem.summarize_generation_outcomes(
            ["bot0", "bot1", "bot2", "bot3"]
        )
        self.assertEqual(
            outcome_summary["bot2"]["best_wdl"],
            {"wins": 1, "draws": 1, "losses": 0},
        )
        self.assertEqual(outcome_summary["bot2"]["matches"], 2)
        candidate_summary = problem.summarize_population_candidates(
            population,
            ["bot0", "bot1", "bot2", "bot3"],
        )
        self.assertEqual(len(candidate_summary), 1)
        self.assertEqual(
            candidate_summary[0]["by_opponent"]["bot2"]["by_map"][
                "small.xml"
            ]["wins"],
            1,
        )
        self.assertEqual(
            candidate_summary[0]["by_opponent"]["bot2"]["by_map"][
                "large.xml"
            ]["draws"],
            1,
        )
        self.assertEqual(
            candidate_summary[0]["by_opponent"]["bot2"]["by_map"][
                "small.xml"
            ]["mean_game_steps"],
            5.0,
        )
        self.assertEqual(candidate_summary[0]["outcomes"]["matches"], 2)
        self.assertTrue(
            torch.allclose(
                population.evals.as_subclass(torch.Tensor)[0],
                torch.tensor([0.5, 0.4]),
            )
        )

    def test_self_play_uses_a_distinct_policy_from_the_batch(self):
        class Metric:
            name = "MapMetric"

            def score_games(self, trajectories):
                return trajectories[0].score

        class Evaluator:
            metrics = [Metric()]

            def __init__(self):
                self.policy_pairs = []

            def record_game(self, game):
                self.policy_pairs.append((
                    torch.nn.utils.parameters_to_vector(
                        game.p0.policy.parameters()
                    ).detach().clone(),
                    torch.nn.utils.parameters_to_vector(
                        game.p1.policy.parameters()
                    ).detach().clone(),
                ))
                return (
                    SimpleNamespace(
                        score=0.0, winner=None, player=0, num_steps=5
                    ),
                    SimpleNamespace(
                        score=0.0, winner=None, player=1, num_steps=5
                    ),
                )

        class Fitness:
            def __call__(self, score_weight, outcome_weight, trajectories):
                return (score_weight - outcome_weight) + 0.0 * len(trajectories)

        game = SimpleNamespace(
            map_path="self.xml",
            config=SimpleNamespace(max_steps=10, metrics=[]),
        )
        evaluator = Evaluator()
        problem = ConvLSTMProblem(
            game=game,
            opponents=[SELF_PLAY_OPPONENT],
            population_size=2,
            diversity_evaluator=evaluator,
            fitness_evaluator=Fitness(),
            opponent_mode="all",
        )
        problem._sample_self_play_partner = lambda candidate_index, population_size: (
            candidate_index + 1
        ) % population_size
        population = problem.generate_batch(2)

        problem.evaluate_population(population)

        self.assertEqual(len(evaluator.policy_pairs), 2)
        for candidate_policy, opponent_policy in evaluator.policy_pairs:
            self.assertFalse(torch.equal(candidate_policy, opponent_policy))

        problem.reset_generation_outcomes()
        searcher = DominatedNoveltySearch(
            problem,
            operators=[
                GaussianMutation(
                    problem,
                    stdev=0.02,
                    mutation_probability=0.05,
                )
            ],
            popsize=2,
            k=1,
            opponent_mode="all",
        )
        searcher.step()
        self.assertEqual(len(evaluator.policy_pairs), 6)
        for candidate_policy, opponent_policy in evaluator.policy_pairs[2:]:
            self.assertFalse(torch.equal(candidate_policy, opponent_policy))

    def test_force_masks_broadcast_across_map_sizes(self):
        evaluator = MeanForceRatio.__new__(MeanForceRatio)
        evaluator.game = SimpleNamespace(
            info=SimpleNamespace(
                get_unit_cost_mask=np.ones((1, 8, 8, 27), dtype=np.float32),
                get_unit_max_hp_mask=np.ones((1, 8, 8, 27), dtype=np.float32),
            )
        )
        evaluator.cost_mask = None
        evaluator.inv_max_hp_mask = None

        evaluator._init_masks_lazily()

        self.assertEqual(tuple(evaluator.cost_mask.shape), (1, 1, 1, 6))
        self.assertEqual(tuple(evaluator.inv_max_hp_mask.shape), (1, 1, 1, 6))
        self.assertEqual(
            tuple(evaluator.hp_adjusted_cost(torch.ones((1, 16, 16, 6))).shape),
            (1, 16, 16, 6),
        )

    def test_search_step_routes_current_and_child_batches_through_buckets(self):
        class Metric:
            name = "PolicyWeight"

            def score_games(self, trajectories):
                return trajectories[0].score

        class Evaluator:
            metrics = [Metric()]

            def __init__(self):
                self.opponents = []

            def record_game(self, game):
                self.opponents.append(game.p1)
                score = next(game.p0.policy.parameters()).detach().flatten()[0].item()
                return (
                    SimpleNamespace(
                        score=score, winner=None, player=0, num_steps=5
                    ),
                    SimpleNamespace(
                        score=score, winner=None, player=1, num_steps=5
                    ),
                )

        class Fitness:
            def __call__(self, *args):
                return 0.0 * len(args)

        game = SimpleNamespace(
            map_path="test.xml",
            config=SimpleNamespace(max_steps=10, metrics=[]),
        )
        evaluator = Evaluator()
        problem = ConvLSTMProblem(
            game=game,
            opponents=["bot0", SELF_PLAY_OPPONENT],
            population_size=4,
            diversity_evaluator=evaluator,
            fitness_evaluator=Fitness(),
        )
        searcher = DominatedNoveltySearch(
            problem,
            operators=[
                GaussianMutation(
                    problem,
                    stdev=0.02,
                    mutation_probability=0.05,
                )
            ],
            popsize=4,
            k=1,
        )

        searcher.step()

        self.assertEqual(len(evaluator.opponents), 6)
        self.assertEqual(evaluator.opponents[:2], ["bot0", "bot0"])
        self.assertTrue(all(hasattr(agent, "policy") for agent in evaluator.opponents[2:4]))

    def test_stratified_selection_keeps_each_opponent_represented(self):
        searcher = DominatedNoveltySearch.__new__(DominatedNoveltySearch)
        searcher.popsize = 4
        searcher.k = 1
        searcher.q = 1
        searcher._operators = []
        searcher._target_bucket_counts = {0: 2, 1: 2}
        buckets = [0, 0, 1, 1]
        fitness = torch.tensor([100.0, 90.0, -90.0, -100.0])
        descriptors = torch.tensor([[0.0], [1.0], [0.0], [2.0]])

        novelty = searcher._compute_bucketed_novelty(
            fitness,
            descriptors,
            buckets,
        )
        selected = searcher._select_bucketed_survivors(
            novelty,
            buckets,
            count=2,
        ).tolist()
        parents = searcher._select_reproduction_parents(novelty, buckets).tolist()
        parent_bucket_counts = {
            bucket: sum(buckets[index] == bucket for index in parents)
            for bucket in (0, 1)
        }

        self.assertEqual({buckets[index] for index in selected}, {0, 1})
        self.assertEqual(parent_bucket_counts, {0: 1, 1: 1})

    def test_mixed_mode_uses_global_selection_across_opponents(self):
        searcher = DominatedNoveltySearch.__new__(DominatedNoveltySearch)
        searcher.opponent_mode = "mixed"
        searcher.popsize = 4
        searcher.k = 1
        searcher.q = 1
        searcher._operators = []
        searcher._target_bucket_counts = {0: 2, 1: 2}
        buckets = [0, 0, 1, 1]
        scores = torch.tensor([4.0, 3.0, 2.0, 1.0])

        selected = searcher.select_population(
            scores,
            buckets,
            count=2,
        )

        self.assertEqual(selected.tolist(), [0, 1])

    def test_shuffled_assignments_randomize_balanced_opponent_buckets(self):
        searcher = SimpleNamespace(_target_bucket_counts={0: 2, 1: 2})

        with patch(
            "neuroevolution_dns.neuroevolution.torch.randperm",
            side_effect=[
                torch.tensor([0, 1]),
                torch.tensor([1, 0, 3, 2]),
            ],
        ):
            buckets = DominatedNoveltySearch._shuffled_bucket_assignments(
                searcher,
                4,
            )

        self.assertEqual(buckets, [1, 0, 1, 0])

    def test_shuffled_child_assignments_can_cover_subset_of_opponents(self):
        searcher = SimpleNamespace(
            _target_bucket_counts={bucket: 1 for bucket in range(6)}
        )

        with patch(
            "neuroevolution_dns.neuroevolution.torch.randperm",
            side_effect=[
                torch.tensor([5, 4, 3, 2, 1, 0]),
                torch.tensor([2, 0, 1]),
            ],
        ):
            buckets = DominatedNoveltySearch._shuffled_bucket_assignments(
                searcher,
                3,
            )

        self.assertEqual(buckets, [3, 5, 4])
        self.assertEqual(len(set(buckets)), 3)

    def test_mixed_mode_accepts_unbalanced_survivor_buckets(self):
        searcher = DominatedNoveltySearch.__new__(DominatedNoveltySearch)
        searcher.opponent_mode = "mixed"
        searcher.popsize = 4
        searcher._population_buckets = [0, 0, 1, 1]
        searcher._target_bucket_counts = {0: 2, 1: 2}

        searcher.set_population_buckets([0, 0, 0, 0])

        self.assertEqual(searcher.population_buckets, [0, 0, 0, 0])

    def test_dynamic_modes_reshuffle_current_and_child_matchups(self):
        class Metric:
            name = "PolicyWeight"

            def score_games(self, trajectories):
                return trajectories[0].score

        class Evaluator:
            metrics = [Metric()]

            def __init__(self):
                self.opponents = []

            def record_game(self, game):
                self.opponents.append(game.p1)
                score = next(game.p0.policy.parameters()).detach().flatten()[0].item()
                return (
                    SimpleNamespace(
                        score=score, winner=None, player=0, num_steps=5
                    ),
                    SimpleNamespace(
                        score=score, winner=None, player=1, num_steps=5
                    ),
                )

        class Fitness:
            def __call__(self, *args):
                return 0.0 * len(args)

        expected = ["bot1", "bot0", "bot1", "bot0"]
        for mode in ("reshuffled", "mixed"):
            with self.subTest(mode=mode):
                game = SimpleNamespace(
                    map_path="test.xml",
                    config=SimpleNamespace(max_steps=10, metrics=[]),
                )
                evaluator = Evaluator()
                problem = ConvLSTMProblem(
                    game=game,
                    opponents=["bot0", "bot1"],
                    population_size=4,
                    diversity_evaluator=evaluator,
                    fitness_evaluator=Fitness(),
                )
                searcher = DominatedNoveltySearch(
                    problem,
                    operators=[
                        GaussianMutation(
                            problem,
                            stdev=0.02,
                            mutation_probability=0.05,
                        )
                    ],
                    popsize=4,
                    k=1,
                    opponent_mode=mode,
                )

                with patch(
                    "neuroevolution_dns.neuroevolution.torch.randperm",
                    side_effect=[
                        torch.tensor([0, 1]),
                        torch.tensor([1, 0, 3, 2]),
                        torch.tensor([0, 1]),
                        torch.tensor([1, 0]),
                    ],
                ):
                    searcher.step()

                self.assertEqual(evaluator.opponents[:4], expected)
                self.assertEqual(evaluator.opponents[4:], ["bot1", "bot0"])


if __name__ == "__main__":
    unittest.main()
