"""Fast CPU-only tests for the ConvLSTM policy contract.

Run with:
    python -m unittest neuroevolution_dns.test_neuroevolution
"""
import unittest

import torch

from neuroevolution_dns.neuroevolution import ConvLSTMPolicy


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


if __name__ == "__main__":
    unittest.main()
