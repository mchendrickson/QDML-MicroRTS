import numpy as np
import torch

from evotorch.neuroevolution import NEProblem
from game import Game
from gym_microrts import microrts_ai
from diversity.evaluator import DiversityEvaluator
from neuroevolution_dns.convlstm_policy import ConvLSTMPolicy
from neuroevolution_dns.convlstm_agent import ConvLSTMAgent
from neuroevolution_dns.fitness_evaluator import (
    FitnessEvaluator,
    WinOrMaximalDominance,
    MeanForceRatio,
)


class ConvLSTMProblem(NEProblem):
    def __init__(
        self,
        game: Game,
        # target_win_rate: float = 1.0,
        # challenge_weight: float = 0.0,
        outcome_weight: float = 0.5,
        opponent=microrts_ai.lightRushAI,   # TODO: Deprecated instantly, remove.
        opponents=None,
        device="cpu",
        diversity_evaluator: DiversityEvaluator = None,
        fitness_evaluator: FitnessEvaluator = None,
        num_actors=0,
        num_gpus_per_actor=None,
    ):
        if not 0.0 <= outcome_weight <= 1.0:
            raise ValueError("outcome_weight must be between 0.0 and 1.0")

        self.game = game
        
        # Aim for dominance and victory by default, but allow for custom fitness evaluation.
        self.fitness_evaluator = fitness_evaluator
        if fitness_evaluator is None:
            self.fitness_evaluator = WinOrMaximalDominance(
                MeanForceRatio(self.game, agent_player_num=0),
                self.game,
                agent_player_num=0,
            )

        # self.target_win_rate = target_win_rate
        # self.challenge_weight = challenge_weight

        self.outcome_weight = outcome_weight

        self.opponents = tuple(opponents) if opponents is not None else (opponent,)
        if not self.opponents:
            raise ValueError("at least one opponent is required")
        # self.policy_device = torch.device(
        #     device or ("cuda" if torch.cuda.is_available() else "cpu")
        # )
        self.use_gpu_for_actors = num_gpus_per_actor is not None and num_gpus_per_actor > 0
        self.diversity_evaluator = diversity_evaluator
        if self.diversity_evaluator is None:
            self.diversity_evaluator = DiversityEvaluator(self.game.config.metrics, num_games=1)

        super().__init__(
            objective_sense="max",
            network=ConvLSTMPolicy,
            network_args={
                "input_dim": 29,
                "hidden_dim": 16,
            },
            network_eval_func=self.evaluate_network,
            initial_bounds=(-0.1, 0.1),
            eval_data_length=max(0, len(self.diversity_evaluator.metrics)),
            num_actors=num_actors,
            num_gpus_per_actor=num_gpus_per_actor,
            # device=self.policy_device,
            device=device,
        )

    def _get_evaluation_device(self):
        if self.is_main:
            return self.device

        if self.use_gpu_for_actors:
            return self.aux_device

        return torch.device("cpu")

    @staticmethod
    def aggregate_scores(scores):
        """Average metric scores across opponents while preserving metric order."""
        values = np.asarray(scores, dtype=np.float32)
        if values.ndim != 2 or values.shape[0] < 1:
            raise ValueError("scores must have shape (opponents, metrics)")
        return values.mean(axis=0)

    def evaluate_network(self, network):
        scores = []

        evaluation_device = self._get_evaluation_device()

        self.game.p0 = ConvLSTMAgent(policy=network, device=evaluation_device)
        for opponent in self.opponents:
            self.game.p1 = opponent
            # Record the game and calculate fitness.
            trajectories = self.diversity_evaluator.record_game(self.game)

            # Calculate diversity metrics using the existing trajectories.
            diversity_scores = np.array([
                metric.score_games([trajectories[0]])
                for metric in self.diversity_evaluator.metrics
            ], dtype=np.float32)

            # Calculate the fitness of the agent against the current opponent.
            fitness = self.fitness_evaluator((1.0 - self.outcome_weight), self.outcome_weight, trajectories)
            scores.append(np.append(diversity_scores, fitness))

        score = self.aggregate_scores(scores)
        fitness = score[-1]
        behavior_descriptor = score[:-1]

        eval_result = torch.tensor(
            [fitness, *behavior_descriptor],
            dtype=torch.float32,
        )
        return eval_result

    ### NOTE: Commented out newer version of the above, allows factoringing a target win rate, but it double dips. Leaving it so I can decide later if I want to use it.
    # def evaluate_network(self, network):
    #     scores = []
    #     wins = 0

    #     evaluation_device = self._get_evaluation_device()
    #     self.game.p0 = ConvLSTMAgent(
    #         policy=network,
    #         device=evaluation_device,
    #     )

    #     for opponent in self.opponents:
    #         self.game.p1 = opponent
    #         trajectories = self.diversity_evaluator.record_game(self.game)

    #         diversity_scores = np.array([
    #             metric.score_games([trajectories[0]])
    #             for metric in self.diversity_evaluator.metrics
    #         ], dtype=np.float32)

    #         outcome = self.fitness_evaluator.get_outcome(trajectories)
    #         if outcome == self.fitness_evaluator.outcome.WIN:
    #             wins += 1

    #         fitness = self.fitness_evaluator(0.5, 0.5, trajectories)

    #         scores.append(np.append(diversity_scores, fitness))

    #     score = self.aggregate_scores(scores)

    #     # Calculate challenge fitness across all opponents.
    #     win_rate = wins / len(self.opponents)
    #     target = self.target_win_rate

    #     challenge_fitness = (
    #         1.0 - abs(win_rate - target) / max(target, 1.0 - target)
    #         if target not in (0.0, 1.0)
    #         else (1.0 if win_rate == target else 0.0)
    #     )

    #     # Combine challenge fitness with existing fitness.
    #     fitness = (
    #         self.challenge_weight * challenge_fitness
    #         + (1.0 - self.challenge_weight) * score[-1]
    #     )

    #     behavior_descriptor = score[:-1]

    #     return torch.tensor(
    #         [fitness, *behavior_descriptor],
    #         dtype=torch.float32,
    #     )