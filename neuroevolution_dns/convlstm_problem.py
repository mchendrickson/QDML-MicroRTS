from copy import deepcopy
import gc
import time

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
from neuroevolution_dns.evaluation_worker import (
    CandidateEvaluationWorker,
    game_outcome_code,
)
from neuroevolution_dns.ray_support import is_ray_memory_error


class SelfPlayOpponent:
    """Marker for an opponent sampled from the current candidate batch."""


SELF_PLAY_OPPONENT = SelfPlayOpponent()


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
        map_paths=None,
        population_size=None,
        hidden_dim=16,
    ):
        if not 0.0 <= outcome_weight <= 1.0:
            raise ValueError("outcome_weight must be between 0.0 and 1.0")
        if num_actors is None or int(num_actors) < 0:
            raise ValueError("num_actors must be a non-negative integer")
        if num_gpus_per_actor is not None and (
            float(num_gpus_per_actor) <= 0 or int(num_actors) == 0
        ):
            raise ValueError(
                "num_gpus_per_actor must be positive and requires num_actors > 0"
            )
        if int(hidden_dim) < 1:
            raise ValueError("hidden_dim must be positive")

        self.hidden_dim = int(hidden_dim)
        self.map_paths = tuple(
            str(path) for path in (map_paths if map_paths is not None else (game.map_path,))
        )
        if not self.map_paths:
            raise ValueError("at least one map is required")
        self.games = []
        for index, map_path in enumerate(self.map_paths):
            if index == 0 and str(game.map_path) == map_path:
                map_game = game
            else:
                map_game = Game(None, None, map_path, game.config)
            self.games.append(map_game)
        self.game = self.games[0]
        self.population_size = (
            int(population_size) if population_size is not None else None
        )
        self.evaluation_num_actors = int(num_actors)
        self.evaluation_num_gpus_per_actor = num_gpus_per_actor
        if self.population_size is not None and self.population_size < 1:
            raise ValueError("population_size must be positive")
        self._ray = None
        self._ray_workers = None
        self._owns_ray = False
        self._generation_outcome_records = []
        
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
        if (
            self.population_size is not None
            and self.population_size < len(self.opponents)
        ):
            raise ValueError(
                "population_size must be at least the number of opponents"
            )
        self.diversity_evaluator = diversity_evaluator
        if self.diversity_evaluator is None:
            self.diversity_evaluator = DiversityEvaluator(self.game.config.metrics, num_games=1)

        # Use explicit evaluation jobs; EvoTorch's built-in actors only receive network values,
        # not the bucket and self-play partner metadata required for each candidate.
        super().__init__(
            objective_sense="max",
            network=ConvLSTMPolicy,
            network_args={
                "input_dim": 29,
                "hidden_dim": self.hidden_dim,
            },
            network_eval_func=self.evaluate_network,
            initial_bounds=(-0.1, 0.1),
            eval_data_length=max(0, len(self.diversity_evaluator.metrics)),
            num_actors=0,
            device=device,
        )

    def _get_evaluation_device(self):
        if self.is_main:
            return self.device

        return torch.device("cpu")

    @staticmethod
    def aggregate_scores(scores):
        """Average metric and fitness scores across maps in metric order."""
        values = np.asarray(scores, dtype=np.float32)
        if values.ndim != 2 or values.shape[0] < 1:
            raise ValueError("scores must have shape (maps, metrics)")
        return values.mean(axis=0)

    def initial_candidate_buckets(self, population_size):
        """Return balanced, contiguous opponent assignments for a new population."""
        if population_size < len(self.opponents):
            raise ValueError(
                "population_size must be at least the number of opponents"
            )
        return [
            self._opponent_bucket(slot, population_size)
            for slot in range(population_size)
        ]

    def evaluate_population(self, population, candidate_buckets=None):
        """Evaluate candidates on their assigned opponent bucket across all maps."""
        if self.population_size is None:
            self.population_size = len(population)
        if self.population_size < len(self.opponents):
            raise ValueError(
                "population_size must be at least the number of opponents"
            )

        if candidate_buckets is None:
            if len(population) != self.population_size:
                raise ValueError(
                    "candidate_buckets are required when evaluating a partial population"
                )
            candidate_buckets = self.initial_candidate_buckets(len(population))
        else:
            candidate_buckets = [int(bucket) for bucket in candidate_buckets]
        if len(candidate_buckets) != len(population):
            raise ValueError("candidate_buckets must match the population batch size")
        if any(
            bucket < 0 or bucket >= len(self.opponents)
            for bucket in candidate_buckets
        ):
            raise ValueError("candidate bucket is outside the configured opponents")

        values = population.values.detach().cpu()
        map_scores = [
            [None for _ in self.map_paths]
            for _ in range(len(population))
        ]
        map_outcomes = [
            [None for _ in self.map_paths]
            for _ in range(len(population))
        ]
        partner_indices = [
            self._sample_self_play_partner(index, len(population))
            if self.opponents[bucket] is SELF_PLAY_OPPONENT
            else None
            for index, bucket in enumerate(candidate_buckets)
        ]

        if self.evaluation_num_actors:
            results = self._evaluate_population_parallel(
                values,
                candidate_buckets,
                partner_indices,
            )
            if not self.evaluation_num_actors:
                results = self._evaluate_population_serial(
                    values,
                    candidate_buckets,
                    partner_indices,
                    {
                        (candidate_index, map_index): scores
                        for candidate_index, map_index, scores in results
                    },
                )
        else:
            results = self._evaluate_population_serial(
                values,
                candidate_buckets,
                partner_indices,
            )
        for candidate_index, map_index, scores in results:
            score_values = np.asarray(scores, dtype=np.float32)
            expected_size = len(self.diversity_evaluator.metrics) + 2
            if score_values.shape != (expected_size,):
                raise RuntimeError(
                    "candidate evaluation returned an unexpected score shape: "
                    f"expected {(expected_size,)}, got {score_values.shape}"
                )
            outcome_code = int(score_values[-1])
            if outcome_code not in (-1, 0, 1):
                raise RuntimeError(
                    f"candidate evaluation returned invalid outcome {score_values[-1]}"
                )
            map_scores[candidate_index][map_index] = score_values[:-1]
            map_outcomes[candidate_index][map_index] = outcome_code

        evaluations = []
        for candidate_index, candidate_scores in enumerate(map_scores):
            if any(scores is None for scores in candidate_scores):
                raise RuntimeError("candidate evaluation did not return every map score")
            if any(outcome is None for outcome in map_outcomes[candidate_index]):
                raise RuntimeError(
                    "candidate evaluation did not return every game outcome"
                )
            score = self.aggregate_scores(candidate_scores)
            evaluations.append([score[-1], *score[:-1]])
        self._generation_outcome_records.append(
            (
                tuple(candidate_buckets),
                tuple(tuple(outcomes) for outcomes in map_outcomes),
            )
        )
        population.set_evals(
            torch.as_tensor(
                evaluations,
                dtype=torch.float32,
                device=population.values.device,
            )
        )

    def reset_generation_outcomes(self):
        """Forget match outcomes from prior generations before a new search step."""
        self._generation_outcome_records.clear()

    def summarize_generation_outcomes(self, opponent_names):
        """Summarize evaluated W/D/L records by opponent, including the best candidate."""
        opponent_names = list(opponent_names)
        if len(opponent_names) != len(self.opponents):
            raise ValueError("opponent_names must match the configured opponents")

        summary = {
            name: {
                "evaluated_candidates": 0,
                "matches": 0,
                "wins": 0,
                "draws": 0,
                "losses": 0,
                "best_wdl": None,
            }
            for name in opponent_names
        }
        for candidate_buckets, candidate_outcomes in self._generation_outcome_records:
            for bucket, outcomes in zip(candidate_buckets, candidate_outcomes):
                opponent_summary = summary[opponent_names[bucket]]
                wins = sum(outcome == 1 for outcome in outcomes)
                draws = sum(outcome == 0 for outcome in outcomes)
                losses = sum(outcome == -1 for outcome in outcomes)
                opponent_summary["evaluated_candidates"] += 1
                opponent_summary["matches"] += len(outcomes)
                opponent_summary["wins"] += wins
                opponent_summary["draws"] += draws
                opponent_summary["losses"] += losses
                candidate_wdl = {
                    "wins": wins,
                    "draws": draws,
                    "losses": losses,
                }
                best_wdl = opponent_summary["best_wdl"]
                if best_wdl is None or (
                    wins,
                    draws,
                    -losses,
                ) > (
                    best_wdl["wins"],
                    best_wdl["draws"],
                    -best_wdl["losses"],
                ):
                    opponent_summary["best_wdl"] = candidate_wdl
        return summary

    def evaluate(self, population):
        """Evaluate a batch using the same population bucket assignment as training."""
        self.evaluate_population(population)

    def _evaluate_population_serial(
        self,
        values,
        candidate_buckets,
        partner_indices,
        completed_scores=None,
    ):
        completed_scores = dict(completed_scores or {})
        for candidate_index, bucket in enumerate(candidate_buckets):
            partner_index = partner_indices[candidate_index]
            candidate_policy = deepcopy(
                self.parameterize_net(values[candidate_index])
            )
            partner_policy = (
                deepcopy(self.parameterize_net(values[partner_index]))
                if partner_index is not None
                else None
            )
            for map_index, game in enumerate(self.games):
                key = (candidate_index, map_index)
                if key in completed_scores:
                    continue
                scores = self._evaluate_candidate_map(
                    game,
                    candidate_policy,
                    partner_policy,
                    bucket,
                )
                completed_scores[key] = scores
        return [
            (candidate_index, map_index, scores)
            for (candidate_index, map_index), scores in completed_scores.items()
        ]

    def evaluate_network(self, _network):
        raise RuntimeError(
            "Evaluate candidates through evaluate_population so their opponent "
            f"bucket and self-play partner are explicit (received {type(_network).__name__})"
        )

    def _opponent_bucket(self, candidate_slot, population_size=None):
        population_size = population_size or self.population_size
        if population_size is None or not 0 <= candidate_slot < population_size:
            raise ValueError("candidate slot is outside the configured population")
        return min(
            candidate_slot * len(self.opponents) // population_size,
            len(self.opponents) - 1,
        )

    @staticmethod
    def _sample_self_play_partner(candidate_index, population_size):
        if population_size < 2:
            raise ValueError("self-play requires at least two candidates")
        partner_index = int(torch.randint(population_size - 1, ()).item())
        if partner_index >= candidate_index:
            partner_index += 1
        return partner_index

    def _evaluate_candidate_map(
        self,
        game,
        candidate_policy,
        partner_policy,
        bucket_index,
    ):
        evaluation_device = self._get_evaluation_device()
        game.p0 = ConvLSTMAgent(
            policy=deepcopy(candidate_policy),
            device=evaluation_device,
        )
        opponent = self.opponents[bucket_index]
        if opponent is SELF_PLAY_OPPONENT:
            if partner_policy is None:
                raise ValueError("self-play candidates require a partner policy")
            game.p1 = ConvLSTMAgent(
                policy=deepcopy(partner_policy),
                device=evaluation_device,
            )
        else:
            game.p1 = opponent

        trajectories = self.diversity_evaluator.record_game(game)
        diversity_scores = np.asarray(
            [
                metric.score_games([trajectories[0]])
                for metric in self.diversity_evaluator.metrics
            ],
            dtype=np.float32,
        )
        CandidateEvaluationWorker._bind_evaluator_game(
            self.fitness_evaluator,
            game,
        )
        fitness = self.fitness_evaluator(
            1.0 - self.outcome_weight,
            self.outcome_weight,
            trajectories,
        )
        return np.append(
            np.append(diversity_scores, fitness),
            game_outcome_code(trajectories),
        )

    def _evaluate_population_parallel(
        self,
        values,
        candidate_buckets,
        partner_indices,
    ):
        import ray

        completed_scores = {}
        while self.evaluation_num_actors:
            try:
                self._run_parallel_evaluation(
                    values,
                    candidate_buckets,
                    partner_indices,
                    completed_scores,
                    ray,
                )
                return [
                    (candidate_index, map_index, scores)
                    for (candidate_index, map_index), scores
                    in completed_scores.items()
                ]
            except ray.exceptions.RayError as error:
                if not is_ray_memory_error(error, ray):
                    raise

                previous_actor_count = self.evaluation_num_actors
                self.close_evaluation_workers()
                self.evaluation_num_actors = (
                    previous_actor_count // 2
                    if previous_actor_count > 1
                    else 0
                )
                next_mode = (
                    f"{self.evaluation_num_actors} actors"
                    if self.evaluation_num_actors
                    else "serial evaluation"
                )
                print(
                    "Ray memory pressure during training evaluation; "
                    f"retrying with {next_mode}",
                    flush=True,
                )
                gc.collect()
                time.sleep(2)

        return [
            (candidate_index, map_index, scores)
            for (candidate_index, map_index), scores in completed_scores.items()
        ]

    def _run_parallel_evaluation(
        self,
        values,
        candidate_buckets,
        partner_indices,
        completed_scores,
        ray,
    ):
        if self._ray_workers is None:
            if not ray.is_initialized():
                ray.init(include_dashboard=False, log_to_driver=False)
                self._owns_ray = True
            available_cpus = int(ray.cluster_resources().get("CPU", 0))
            if self.evaluation_num_actors > available_cpus:
                raise ValueError(
                    f"requested {self.evaluation_num_actors} actors but Ray has "
                    f"{available_cpus} CPU resources"
                )
            worker_config = {
                "map_paths": self.map_paths,
                "game_config": self.game.config,
                "opponents": [
                    None if opponent is SELF_PLAY_OPPONENT else opponent
                    for opponent in self.opponents
                ],
                "diversity_evaluator": self.diversity_evaluator,
                "fitness_evaluator": self.fitness_evaluator,
                "outcome_weight": self.outcome_weight,
                "device": self.device,
                "hidden_dim": self.hidden_dim,
            }
            remote_worker = ray.remote(CandidateEvaluationWorker)
            worker_options = {"num_cpus": 1}
            if self.evaluation_num_gpus_per_actor is not None:
                available_gpus = ray.cluster_resources().get("GPU", 0.0)
                required_gpus = (
                    float(self.evaluation_num_gpus_per_actor)
                    * self.evaluation_num_actors
                )
                if required_gpus > available_gpus:
                    raise ValueError(
                        f"requested {required_gpus:g} GPU resources but Ray has "
                        f"{available_gpus:g}"
                    )
                worker_options["num_gpus"] = float(
                    self.evaluation_num_gpus_per_actor
                )
            self._ray_workers = [
                remote_worker.options(**worker_options).remote(**worker_config)
                for _ in range(self.evaluation_num_actors)
            ]
            self._ray = ray

        jobs = []
        for candidate_index, bucket_index in enumerate(candidate_buckets):
            partner_index = partner_indices[candidate_index]
            partner_values = (
                values[partner_index] if partner_index is not None else None
            )
            for map_index in range(len(self.map_paths)):
                if (candidate_index, map_index) in completed_scores:
                    continue
                environment_index = (
                    map_index * len(self.opponents) + bucket_index
                )
                worker = self._ray_workers[
                    environment_index % len(self._ray_workers)
                ]
                jobs.append(
                    (
                        candidate_index,
                        map_index,
                        worker.evaluate.remote(
                            values[candidate_index],
                            partner_values,
                            map_index,
                            bucket_index,
                        ),
                    )
                )

        pending = {
            result_ref: (candidate_index, map_index)
            for candidate_index, map_index, result_ref in jobs
        }
        while pending:
            ready, _ = ray.wait(list(pending), num_returns=1)
            result_ref = ready[0]
            key = pending.pop(result_ref)
            completed_scores[key] = ray.get(result_ref)

    def close_evaluation_workers(self):
        """Release Ray actors created for parallel candidate evaluation."""
        if self._ray_workers is not None:
            for worker in self._ray_workers:
                self._ray.kill(worker)
            self._ray_workers = None
        if self._owns_ray:
            self._ray.shutdown()
            self._owns_ray = False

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