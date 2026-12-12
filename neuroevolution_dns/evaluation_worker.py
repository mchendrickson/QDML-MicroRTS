from copy import deepcopy

import numpy as np
import torch
from torch.nn.utils import vector_to_parameters

from game import Game
from neuroevolution_dns.convlstm_agent import ConvLSTMAgent
from neuroevolution_dns.convlstm_policy import ConvLSTMPolicy
from neuroevolution_dns.fitness_evaluator import evaluate_fitness


def game_outcome_code(trajectories, agent_player_num=0):
    """Return 1 for a win, 0 for a draw, or -1 for a loss."""
    agent_trajectory = next(
        (
            trajectory
            for trajectory in trajectories
            if trajectory.player == agent_player_num
        ),
        None,
    )
    if agent_trajectory is None:
        raise ValueError("game trajectories do not include the agent player")
    winner = agent_trajectory.winner
    if winner is None:
        return 0
    if winner == agent_player_num:
        return 1
    if winner in (0, 1):
        return -1
    raise ValueError(f"Unexpected game winner: {winner!r}")


class CandidateEvaluationWorker:
    """Ray actor for isolated MicroRTS candidate/map evaluations."""

    def __init__(
        self,
        map_paths,
        game_config,
        opponents,
        diversity_evaluator,
        fitness_evaluator,
        outcome_weight,
        device,
        hidden_dim=16,
        opponent_names=None,
    ):
        torch.set_num_threads(1)
        self.map_paths = tuple(map_paths)
        self.opponents = tuple(opponents)
        self.diversity_evaluator = deepcopy(diversity_evaluator)
        self.fitness_evaluator = deepcopy(fitness_evaluator)
        self.outcome_weight = outcome_weight
        self.device = torch.device(device)
        self.hidden_dim = int(hidden_dim)
        self.opponent_names = tuple(
            opponent_names
            if opponent_names is not None
            else (
                getattr(opponent, "__name__", type(opponent).__name__)
                for opponent in self.opponents
            )
        )
        if len(self.opponent_names) != len(self.opponents):
            raise ValueError("opponent_names must match the configured opponents")
        self.games = {
            (map_index, bucket_index): Game(
                None,
                None,
                map_path,
                game_config,
                reuse_env=True,
            )
            for map_index, map_path in enumerate(self.map_paths)
            for bucket_index in range(len(self.opponents))
        }

    def evaluate(
        self,
        candidate_values,
        partner_values,
        map_index,
        bucket_index,
    ):
        game = self.games[(map_index, bucket_index)]
        candidate_policy = self._parameterize(candidate_values)
        game.p0 = ConvLSTMAgent(candidate_policy, device=self.device)

        opponent = self.opponents[bucket_index]
        if opponent is None:
            if partner_values is None:
                raise ValueError("self-play jobs require partner parameters")
            partner_policy = self._parameterize(partner_values)
            game.p1 = ConvLSTMAgent(partner_policy, device=self.device)
        else:
            game.p1 = opponent

        trajectories = self.diversity_evaluator.record_game(game)
        diversity_scores = [
            metric.score_games([trajectories[0]])
            for metric in self.diversity_evaluator.metrics
        ]
        self._bind_evaluator_game(self.fitness_evaluator, game)
        fitness = evaluate_fitness(
            self.fitness_evaluator,
            1.0 - self.outcome_weight,
            self.outcome_weight,
            trajectories,
            opponent_name=self.opponent_names[bucket_index],
        )
        agent_trajectory = next(
            trajectory
            for trajectory in trajectories
            if trajectory.player == 0
        )
        return np.asarray(
            [
                *diversity_scores,
                fitness,
                agent_trajectory.num_steps,
                game_outcome_code(trajectories),
            ],
            dtype=np.float32,
        )

    def _parameterize(self, values):
        policy = ConvLSTMPolicy(input_dim=29, hidden_dim=self.hidden_dim).to(self.device)
        vector_to_parameters(
            torch.as_tensor(values, dtype=torch.float32, device=self.device),
            policy.parameters(),
        )
        return policy

    @staticmethod
    def _bind_evaluator_game(evaluator, game):
        evaluator.game = game
        nested_evaluator = getattr(evaluator, "ratio_evaluator", None)
        if nested_evaluator is not None:
            CandidateEvaluationWorker._bind_evaluator_game(nested_evaluator, game)
