"""Fast CPU-only tests for the ConvLSTM policy contract.

Run with:
    python -m unittest neuroevolution_dns.tests.test_neuroevolution
"""
import unittest

import torch

from neuroevolution_dns.convlstm_policy import ConvLSTMPolicy
from neuroevolution_dns.convlstm_problem import ConvLSTMProblem
from neuroevolution_dns.fitness_evaluator import (
    EqualChallengeRatio,
    EqualProgressRatio,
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


class ConvLSTMProblemTests(unittest.TestCase):
    def test_scores_are_averaged_across_opponents(self):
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


if __name__ == "__main__":
    unittest.main()
