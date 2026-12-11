from copy import deepcopy
import hashlib
import gc
import sys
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
    evaluate_fitness,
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
        opponent_names=None,
        opponent_mode="persistent",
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
        self.opponent_mode = opponent_mode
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
        self._evaluation_batch_count = 0
        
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
        self.opponent_names = tuple(
            opponent_names
            if opponent_names is not None
            else (
                getattr(value, "__name__", type(value).__name__)
                for value in self.opponents
            )
        )
        if len(self.opponent_names) != len(self.opponents):
            raise ValueError("opponent_names must match the configured opponents")
        if (
            self.population_size is not None
            and self.population_size < len(self.opponents)
            and self.opponent_mode != "all"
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
        if self.opponent_mode == "all":
            return None
        if population_size < len(self.opponents):
            raise ValueError(
                "population_size must be at least the number of opponents"
            )
        return [
            self._opponent_bucket(slot, population_size)
            for slot in range(population_size)
        ]

    def evaluate_population(self, population, candidate_buckets=None):
        """Evaluate candidates on assigned opponents or all opponents, across maps."""
        if self.population_size is None:
            self.population_size = len(population)
        if (
            self.opponent_mode != "all"
            and self.population_size < len(self.opponents)
        ):
            raise ValueError(
                "population_size must be at least the number of opponents"
            )

        if self.opponent_mode == "all":
            if candidate_buckets is not None:
                raise ValueError(
                    "candidate_buckets must be omitted in all-opponent mode"
                )
            candidate_opponents = [
                tuple(range(len(self.opponents)))
                for _ in range(len(population))
            ]
        else:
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
            candidate_opponents = [(bucket,) for bucket in candidate_buckets]

        values = population.values.detach().cpu()
        map_scores = [
            [
                [None for _ in self.map_paths]
                for _ in self.opponents
            ]
            for _ in range(len(population))
        ]
        map_outcomes = [
            [
                [None for _ in self.map_paths]
                for _ in self.opponents
            ]
            for _ in range(len(population))
        ]
        map_steps = [
            [
                [None for _ in self.map_paths]
                for _ in self.opponents
            ]
            for _ in range(len(population))
        ]
        partner_indices = [
            self._sample_self_play_partner(index, len(population))
            if any(
                self.opponents[opponent_index] is SELF_PLAY_OPPONENT
                for opponent_index in candidate_opponents[index]
            )
            else None
            for index in range(len(population))
        ]
        total_jobs = (
            sum(len(opponent_indices) for opponent_indices in candidate_opponents)
            * len(self.map_paths)
        )
        progress = self._start_evaluation_progress(
            total_jobs,
            len(population),
        )

        if self.evaluation_num_actors:
            results = self._evaluate_population_parallel(
                values,
                candidate_opponents,
                partner_indices,
                progress=progress,
            )
            if not self.evaluation_num_actors:
                results = self._evaluate_population_serial(
                    values,
                    candidate_opponents,
                    partner_indices,
                    {
                        (candidate_index, opponent_index, map_index): scores
                        for candidate_index, opponent_index, map_index, scores
                        in results
                    },
                    progress=progress,
                )
        else:
            results = self._evaluate_population_serial(
                values,
                candidate_opponents,
                partner_indices,
                progress=progress,
            )
        expected_size = len(self.diversity_evaluator.metrics) + 3
        for candidate_index, opponent_index, map_index, scores in results:
            score_values = np.asarray(scores, dtype=np.float32)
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
            map_scores[candidate_index][opponent_index][map_index] = (
                score_values[:-2]
            )
            map_steps[candidate_index][opponent_index][map_index] = int(
                score_values[-2]
            )
            map_outcomes[candidate_index][opponent_index][map_index] = outcome_code

        evaluations = []
        candidate_fitness_records = []
        for candidate_index, opponent_indices in enumerate(candidate_opponents):
            opponent_scores = []
            fitnesses_by_opponent = [None for _ in self.opponents]
            for opponent_index in opponent_indices:
                candidate_scores = map_scores[candidate_index][opponent_index]
                candidate_outcomes = map_outcomes[candidate_index][opponent_index]
                if any(scores is None for scores in candidate_scores):
                    raise RuntimeError(
                        "candidate evaluation did not return every map score"
                    )
                if any(outcome is None for outcome in candidate_outcomes):
                    raise RuntimeError(
                        "candidate evaluation did not return every game outcome"
                    )
                opponent_score = self.aggregate_scores(candidate_scores)
                opponent_scores.append(opponent_score)
                fitnesses_by_opponent[opponent_index] = float(opponent_score[-1])
            score = np.mean(opponent_scores, axis=0)
            evaluations.append([score[-1], *score[:-1]])
            candidate_fitness_records.append(tuple(fitnesses_by_opponent))
        self._generation_outcome_records.append(
            {
                "candidate_opponents": tuple(
                    tuple(opponents) for opponents in candidate_opponents
                ),
                "policy_ids": tuple(
                    hashlib.sha256(
                        values[candidate_index].contiguous().numpy().tobytes()
                    ).hexdigest()
                    for candidate_index in range(len(population))
                ),
                "map_scores": tuple(
                    tuple(
                        tuple(map_scores[candidate_index][opponent_index])
                        if opponent_index in candidate_opponents[candidate_index]
                        else None
                        for opponent_index in range(len(self.opponents))
                    )
                    for candidate_index in range(len(population))
                ),
                "map_steps": tuple(
                    tuple(
                        tuple(map_steps[candidate_index][opponent_index])
                        if opponent_index in candidate_opponents[candidate_index]
                        else None
                        for opponent_index in range(len(self.opponents))
                    )
                    for candidate_index in range(len(population))
                ),
                "outcomes": tuple(
                    tuple(
                        tuple(map_outcomes[candidate_index][opponent_index])
                        if opponent_index in candidate_opponents[candidate_index]
                        else None
                        for opponent_index in range(len(self.opponents))
                    )
                    for candidate_index in range(len(population))
                ),
                "fitnesses": tuple(candidate_fitness_records),
            }
        )
        population.set_evals(
            torch.as_tensor(
                evaluations,
                dtype=torch.float32,
                device=population.values.device,
            )
        )
        self._evaluation_batch_count += 1

    def summarize_population_candidates(self, population, opponent_names):
        """Join current survivors to their per-opponent/map evaluation results."""
        opponent_names = list(opponent_names)
        if len(opponent_names) != len(self.opponents):
            raise ValueError("opponent_names must match the configured opponents")
        values = population.values.detach().cpu()
        evaluations = population.evals.as_subclass(torch.Tensor).detach().cpu()
        descriptors = evaluations[:, 1:]
        distances = torch.cdist(descriptors, descriptors)
        distances.fill_diagonal_(0.0)
        peer_distances = (
            distances.sum(dim=1) / max(len(population) - 1, 1)
        )
        metric_names = [metric.name for metric in self.diversity_evaluator.metrics]
        evaluations_by_policy = {}
        for record in self._generation_outcome_records:
            for candidate_index, opponent_indices in enumerate(
                record["candidate_opponents"]
            ):
                policy_id = record["policy_ids"][candidate_index]
                policy_results = evaluations_by_policy.setdefault(
                    policy_id,
                    {
                        name: {map_path: [] for map_path in self.map_paths}
                        for name in opponent_names
                    },
                )
                for opponent_index in opponent_indices:
                    opponent_name = opponent_names[opponent_index]
                    for map_index, map_path in enumerate(self.map_paths):
                        scores = record["map_scores"][candidate_index][
                            opponent_index
                        ][map_index]
                        outcome = record["outcomes"][candidate_index][
                            opponent_index
                        ][map_index]
                        steps = record["map_steps"][candidate_index][
                            opponent_index
                        ][map_index]
                        if scores is None or outcome is None or steps is None:
                            raise RuntimeError(
                                "candidate-level evaluation data is incomplete"
                            )
                        policy_results[opponent_name][map_path].append(
                            (scores, outcome, steps)
                        )

        candidates = []
        for candidate_index, candidate_values in enumerate(values):
            policy_id = hashlib.sha256(
                candidate_values.contiguous().numpy().tobytes()
            ).hexdigest()
            if policy_id not in evaluations_by_policy:
                raise RuntimeError(
                    "a surviving candidate has no matching evaluation record"
                )
            policy_results = evaluations_by_policy[policy_id]
            all_rows = [
                row
                for opponent_name in opponent_names
                for map_path in self.map_paths
                for row in policy_results[opponent_name][map_path]
            ]
            by_opponent = {}
            for opponent_name in opponent_names:
                map_results = {}
                opponent_rows = []
                for map_path in self.map_paths:
                    rows = policy_results[opponent_name][map_path]
                    map_results[map_path] = {
                        "map_path": map_path,
                        **self._summarize_candidate_matches(rows, metric_names),
                    }
                    opponent_rows.extend(rows)
                by_opponent[opponent_name] = {
                    **self._summarize_candidate_matches(
                        opponent_rows,
                        metric_names,
                    ),
                    "by_map": map_results,
                }
            candidates.append(
                {
                    "candidate_index": candidate_index,
                    "policy_id": policy_id,
                    "fitness": float(evaluations[candidate_index, 0].item()),
                    "descriptors": {
                        name: float(
                            descriptors[candidate_index, metric_index].item()
                        )
                        for metric_index, name in enumerate(metric_names)
                    },
                    "mean_distance_to_population": float(
                        peer_distances[candidate_index].item()
                    ),
                    "outcomes": self._summarize_candidate_matches(
                        all_rows,
                        metric_names,
                    ),
                    "by_opponent": by_opponent,
                }
            )
        return candidates

    @staticmethod
    def _summarize_candidate_matches(rows, metric_names):
        wins = sum(outcome == 1 for _, outcome, _ in rows)
        draws = sum(outcome == 0 for _, outcome, _ in rows)
        losses = sum(outcome == -1 for _, outcome, _ in rows)
        count = len(rows)
        return {
            "wins": wins,
            "draws": draws,
            "losses": losses,
            "matches": count,
            "win_rate": wins / count if count else None,
            "draw_rate": draws / count if count else None,
            "loss_rate": losses / count if count else None,
            "mean_game_steps": (
                float(np.mean([steps for _, _, steps in rows]))
                if rows
                else None
            ),
            "descriptors": (
                {
                    name: float(
                        np.mean([scores[index] for scores, _, _ in rows])
                    )
                    for index, name in enumerate(metric_names)
                }
                if rows
                else {}
            ),
            "fitness": (
                float(np.mean([scores[-1] for scores, _, _ in rows]))
                if rows
                else None
            ),
        }

    def _start_evaluation_progress(self, total_jobs, candidate_count):
        if total_jobs < 1:
            raise ValueError("evaluation batch must contain at least one game")
        progress = {
            "started": time.monotonic(),
            "total": total_jobs,
            "candidate_count": candidate_count,
            "batch": self._evaluation_batch_count + 1,
            "interval": max(1, (total_jobs + 9) // 10),
            "last_reported": None,
            "interactive": getattr(sys.stdout, "isatty", lambda: False)(),
            "line_open": False,
        }
        progress["phase"] = (
            "current population"
            if progress["batch"] == 1
            else "offspring"
            if progress["batch"] == 2
            else "additional candidates"
        )
        self._report_evaluation_progress(0, progress, force=True)
        return progress

    def _report_evaluation_progress(self, completed, progress, force=False):
        if progress is None:
            return
        total = progress["total"]
        completed = min(completed, total)
        last_reported = progress["last_reported"]
        if (
            not force
            and completed < total
            and last_reported is not None
            and completed - last_reported < progress["interval"]
        ):
            return
        if (
            force
            and not progress["interactive"]
            and last_reported is not None
            and completed == last_reported
            and completed < total
        ):
            return

        elapsed = time.monotonic() - progress["started"]
        if completed == 0:
            eta_text = "calculating"
        else:
            remaining = total - completed
            eta = elapsed * remaining / completed
            eta_text = f"{eta:.0f}s"
        workers = (
            f"{self.evaluation_num_actors} actors"
            if self.evaluation_num_actors
            else "serial"
        )
        percentage = 100.0 * completed / total
        bar_width = 20
        filled = round(bar_width * completed / total)
        bar = "#" * filled + "-" * (bar_width - filled)
        message = (
            f"training {progress['phase']} "
            f"[{bar}] {completed}/{total} games ({percentage:.0f}%); "
            f"candidates={progress['candidate_count']}; "
            f"workers={workers}; elapsed={elapsed:.0f}s; ETA={eta_text}"
        )
        if progress["interactive"]:
            prefix = "\r" if progress["line_open"] else ""
            ending = "\n" if completed == total else ""
            print(f"{prefix}{message}\033[K", end=ending, flush=True)
            progress["line_open"] = completed < total
        else:
            print(message, flush=True)
        progress["last_reported"] = completed

    @staticmethod
    def _finish_evaluation_progress_line(progress):
        if progress is not None and progress["line_open"]:
            print(flush=True)
            progress["line_open"] = False

    def reset_generation_outcomes(self):
        """Forget match outcomes and per-opponent fitnesses before a new search step."""
        self._generation_outcome_records.clear()
        self._evaluation_batch_count = 0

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
        for record in self._generation_outcome_records:
            for candidate_index, opponent_indices in enumerate(
                record["candidate_opponents"]
            ):
                for opponent_index in opponent_indices:
                    outcomes = record["outcomes"][candidate_index][opponent_index]
                    opponent_summary = summary[opponent_names[opponent_index]]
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

    def summarize_generation_fitness(self, opponent_names):
        """Summarize per-opponent fitness among all candidate evaluations this generation."""
        opponent_names = list(opponent_names)
        if len(opponent_names) != len(self.opponents):
            raise ValueError("opponent_names must match the configured opponents")

        values = {name: [] for name in opponent_names}
        for record in self._generation_outcome_records:
            for candidate_index, opponent_indices in enumerate(
                record["candidate_opponents"]
            ):
                for opponent_index in opponent_indices:
                    values[opponent_names[opponent_index]].append(
                        record["fitnesses"][candidate_index][opponent_index]
                    )
        return {
            name: {
                "count": len(scores),
                "best": max(scores) if scores else None,
                "mean": float(np.mean(scores)) if scores else None,
                "worst": min(scores) if scores else None,
            }
            for name, scores in values.items()
        }

    def summarize_generation_map_metrics(self, opponent_names):
        """Summarize evaluated outcomes and behaviors by map and opponent."""
        opponent_names = list(opponent_names)
        if len(opponent_names) != len(self.opponents):
            raise ValueError("opponent_names must match the configured opponents")

        rows_by_map_opponent = {
            (map_index, opponent_index): []
            for map_index in range(len(self.map_paths))
            for opponent_index in range(len(self.opponents))
        }
        for record in self._generation_outcome_records:
            for candidate_index, opponent_indices in enumerate(
                record["candidate_opponents"]
            ):
                for opponent_index in opponent_indices:
                    for map_index in range(len(self.map_paths)):
                        scores = record["map_scores"][candidate_index][
                            opponent_index
                        ][map_index]
                        outcome = record["outcomes"][candidate_index][
                            opponent_index
                        ][map_index]
                        if scores is None or outcome is None:
                            raise RuntimeError(
                                "map-level evaluation data is incomplete"
                            )
                        rows_by_map_opponent[(map_index, opponent_index)].append(
                            (scores, outcome)
                        )

        maps = {}
        opponents = {
            name: {"by_map": {}, "overall_rows": []}
            for name in opponent_names
        }
        overall_rows = []
        for map_index, map_path in enumerate(self.map_paths):
            by_opponent = {}
            map_rows = []
            for opponent_index, opponent_name in enumerate(opponent_names):
                rows = rows_by_map_opponent[(map_index, opponent_index)]
                by_opponent[opponent_name] = self._summarize_map_rows(rows)
                map_rows.extend(rows)
                opponents[opponent_name]["by_map"][map_path] = (
                    self._summarize_map_rows(rows)
                )
                opponents[opponent_name]["overall_rows"].extend(rows)
            maps[map_path] = {
                "overall": self._summarize_map_rows(map_rows),
                "by_opponent": by_opponent,
            }
            overall_rows.extend(map_rows)

        opponent_summaries = {
            name: {
                "overall": self._summarize_map_rows(data["overall_rows"]),
                "by_map": data["by_map"],
            }
            for name, data in opponents.items()
        }
        return {
            "map_paths": list(self.map_paths),
            "descriptor_names": [
                metric.name for metric in self.diversity_evaluator.metrics
            ],
            "overall": self._summarize_map_rows(overall_rows),
            "by_map": maps,
            "by_opponent": opponent_summaries,
        }

    def _summarize_map_rows(self, rows):
        metric_names = [
            metric.name for metric in self.diversity_evaluator.metrics
        ]
        wins = sum(outcome == 1 for _, outcome in rows)
        draws = sum(outcome == 0 for _, outcome in rows)
        losses = sum(outcome == -1 for _, outcome in rows)
        outcome_summary = {
            "wins": wins,
            "draws": draws,
            "losses": losses,
            "matches": len(rows),
            "win_rate": wins / len(rows) if rows else None,
            "draw_rate": draws / len(rows) if rows else None,
            "loss_rate": losses / len(rows) if rows else None,
        }
        if not rows:
            return {
                "outcomes": outcome_summary,
                "fitness": {"count": 0, "mean": None, "best": None, "worst": None},
                "descriptor_statistics": None,
            }

        score_values = np.asarray([scores for scores, _ in rows], dtype=np.float64)
        descriptors = score_values[:, :-1]
        fitness = score_values[:, -1]
        if len(descriptors) > 1:
            distances = np.linalg.norm(
                descriptors[:, None, :] - descriptors[None, :, :],
                axis=2,
            )
            mean_pairwise_distance = float(
                distances[np.triu_indices(len(descriptors), k=1)].mean()
            )
        else:
            mean_pairwise_distance = 0.0
        descriptor_statistics = {
            "mean_pairwise_distance": mean_pairwise_distance,
            "per_metric": {
                metric_name: {
                    "mean": float(descriptors[:, index].mean()),
                    "std": float(descriptors[:, index].std()),
                    "min": float(descriptors[:, index].min()),
                    "max": float(descriptors[:, index].max()),
                }
                for index, metric_name in enumerate(metric_names)
            },
        }
        return {
            "outcomes": outcome_summary,
            "fitness": {
                "count": len(fitness),
                "mean": float(fitness.mean()),
                "best": float(fitness.max()),
                "worst": float(fitness.min()),
            },
            "descriptor_statistics": descriptor_statistics,
        }

    def evaluate(self, population):
        """Evaluate a batch using the same population bucket assignment as training."""
        self.evaluate_population(population)

    def _evaluate_population_serial(
        self,
        values,
        candidate_opponents,
        partner_indices,
        completed_scores=None,
        progress=None,
    ):
        completed_scores = dict(completed_scores or {})
        for candidate_index, opponent_indices in enumerate(candidate_opponents):
            partner_index = partner_indices[candidate_index]
            candidate_policy = deepcopy(
                self.parameterize_net(values[candidate_index])
            )
            for opponent_index in opponent_indices:
                partner_policy = (
                    deepcopy(self.parameterize_net(values[partner_index]))
                    if (
                        partner_index is not None
                        and self.opponents[opponent_index] is SELF_PLAY_OPPONENT
                    )
                    else None
                )
                for map_index, game in enumerate(self.games):
                    key = (candidate_index, opponent_index, map_index)
                    if key in completed_scores:
                        continue
                    scores = self._evaluate_candidate_map(
                        game,
                        candidate_policy,
                        partner_policy,
                        opponent_index,
                    )
                    completed_scores[key] = scores
                    self._report_evaluation_progress(
                        len(completed_scores),
                        progress,
                    )
        return [
            (candidate_index, opponent_index, map_index, scores)
            for (candidate_index, opponent_index, map_index), scores
            in completed_scores.items()
        ]

    def evaluate_network(self, _network):
        raise RuntimeError(
            "Evaluate candidates through evaluate_population so opponent "
            f"assignments and self-play partners are explicit (received {type(_network).__name__})"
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
        return np.append(
            np.append(diversity_scores, fitness),
            [
                agent_trajectory.num_steps,
                game_outcome_code(trajectories),
            ],
        )

    def _evaluate_population_parallel(
        self,
        values,
        candidate_opponents,
        partner_indices,
        progress=None,
    ):
        import ray

        completed_scores = {}
        while self.evaluation_num_actors:
            try:
                self._run_parallel_evaluation(
                    values,
                    candidate_opponents,
                    partner_indices,
                    completed_scores,
                    ray,
                    progress,
                )
                return [
                    (candidate_index, opponent_index, map_index, scores)
                    for (candidate_index, opponent_index, map_index), scores
                    in completed_scores.items()
                ]
            except ray.exceptions.RayError as error:
                if not is_ray_memory_error(error, ray):
                    self._finish_evaluation_progress_line(progress)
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
                self._finish_evaluation_progress_line(progress)
                print(
                    "Ray memory pressure during training evaluation; "
                    f"retrying with {next_mode}",
                    flush=True,
                )
                gc.collect()
                time.sleep(2)

        return [
            (candidate_index, opponent_index, map_index, scores)
            for (candidate_index, opponent_index, map_index), scores
            in completed_scores.items()
        ]

    def _run_parallel_evaluation(
        self,
        values,
        candidate_opponents,
        partner_indices,
        completed_scores,
        ray,
        progress=None,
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
                "opponent_names": self.opponent_names,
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
        for candidate_index, opponent_indices in enumerate(candidate_opponents):
            partner_index = partner_indices[candidate_index]
            partner_values = (
                values[partner_index] if partner_index is not None else None
            )
            for opponent_index in opponent_indices:
                for map_index in range(len(self.map_paths)):
                    key = (candidate_index, opponent_index, map_index)
                    if key in completed_scores:
                        continue
                    environment_index = (
                        map_index * len(self.opponents) + opponent_index
                    )
                    worker = self._ray_workers[
                        environment_index % len(self._ray_workers)
                    ]
                    jobs.append(
                        (
                            key,
                            worker.evaluate.remote(
                                values[candidate_index],
                                partner_values,
                                map_index,
                                opponent_index,
                            ),
                        )
                    )

        pending = {
            result_ref: key
            for key, result_ref in jobs
        }
        while pending:
            ready, _ = ray.wait(
                list(pending),
                num_returns=1,
                timeout=10.0,
            )
            if not ready:
                self._report_evaluation_progress(
                    len(completed_scores),
                    progress,
                    force=True,
                )
                continue
            result_ref = ready[0]
            key = pending.pop(result_ref)
            completed_scores[key] = ray.get(result_ref)
            self._report_evaluation_progress(
                len(completed_scores),
                progress,
            )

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