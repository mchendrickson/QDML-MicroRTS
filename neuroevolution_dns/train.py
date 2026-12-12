"""Train neural MicroRTS policies with Dominated Novelty Search.

Run this module from the repository root:

    python -m neuroevolution_dns.train --generations 20 --popsize 8

By default, the population is divided into balanced opponent buckets, and
survivors keep their bucket across generations. ``--opponent-mode`` also
supports reshuffling balanced matchups, global selection, or evaluating every
candidate against every opponent. Bucketed candidates play their assigned
opponent once on every configured map; all-opponent mode evaluates every
opponent/map pair. During a generation, the terminal reports game-count
progress and an ETA separately for current-population and offspring evaluation.
The
default opponent set is
``lightRushAI POHeavyRush PORangedRush POWorkerRush coacAI self_play``.
Self-play samples a different policy from the current batch.
Parent directories for configured output files are created automatically.
To change the opponents or maps:

    python -m neuroevolution_dns.train \
        --opponents lightRushAI POHeavyRush self_play \
        --maps maps/8x8/basesWorkers8x8.xml maps/16x16/basesWorkers16x16.xml

Common workflows:

    # Enable crossover and two isolated candidate-evaluation workers.
    python -m neuroevolution_dns.train \
        --generations 20 --popsize 8 --crossover --num-actors 2

    # Save checkpoints and JSON-lines generation logs.
    python -m neuroevolution_dns.train \
        --checkpoint runs/dns.pt \
        --checkpoint-every 5 \
        --archive-generations runs/dns/generations \
        --log-file runs/dns.jsonl

    # Resume with the same population, architecture, opponents, and settings.
    python -m neuroevolution_dns.train \
        --resume --checkpoint runs/dns.pt

    # Compare DNS-selected candidates after training and save GIFs.
    python -m neuroevolution_dns.train \
        --comparison-count 4 \
        --comparison-file runs/dns-comparison.json \
        --comparison-videos runs/dns-videos

    # Watch a single saved policy or the quality-diverse subset.
    python -m neuroevolution_dns.watch_best \
        --load-checkpoint --checkpoint runs/dns.pt
    python -m neuroevolution_dns.watch_best \
        --load-subset --subset-checkpoint runs/conv_lstm_subset.pt

Use ``python -m neuroevolution_dns.train --help`` and
``python -m neuroevolution_dns.watch_best --help`` for the complete option
lists. The package's public classes are re-exported from
``neuroevolution_dns``.
"""
import argparse
import cProfile
import json
from pathlib import Path
import pstats
import random
import secrets
import time

from gym_microrts import microrts_ai
import numpy as np
import torch
from evotorch.operators import GaussianMutation, SimulatedBinaryCrossOver

from game import Game, GameConfig
from neuroevolution_dns.checkpoint import (
    load_best,
    save_generation_checkpoint,
    save_quality_diverse_checkpoint,
    save_training_checkpoint,
)
from neuroevolution_dns.comparison import compare_candidates, save_comparison
from neuroevolution_dns.convlstm_problem import ConvLSTMProblem
from neuroevolution_dns.convlstm_problem import SELF_PLAY_OPPONENT
from neuroevolution_dns.descriptor_analysis import (
    describe_metrics,
    mean_pairwise_descriptor_distance,
    descriptor_population_summary,
)
from neuroevolution_dns.neuroevolution import DominatedNoveltySearch
from neuroevolution_dns.fitness_evaluator import (
    EqualProgressRatio,
    FitnessEvaluator,
    ProductionOutcomeFitness,
    WinOrMaximalDominance,
    MeanForceRatio,
    EqualChallengeRatio,
    MaximalDominanceRatio,
    ProgressiveMeanForceRatio,
)


DEFAULT_MAP = "maps/8x8/basesWorkers8x8Obstacle.xml"
DEFAULT_OPPONENTS = (
    "lightRushAI",
    "POHeavyRush",
    "PORangedRush",
    "POWorkerRush",
    "coacAI",
    "self_play",
)

def resolve_fitness_evaluator(name, game: Game) -> FitnessEvaluator:
    if name == "mean_force_ratio":
        return MeanForceRatio(game, agent_player_num=0)
    elif name == "maximal_dominance":
        return MaximalDominanceRatio(
            MeanForceRatio(game, agent_player_num=0),
            game,
            agent_player_num=0,
        )
    elif name == "equal_challenge":
        return EqualChallengeRatio(
            MeanForceRatio(game, agent_player_num=0),
            game,
            agent_player_num=0
        )
    elif name == "win_or_maximal_dominance":
        return WinOrMaximalDominance(
            MeanForceRatio(game, agent_player_num=0),
            game,
            agent_player_num=0,
        )
    elif name == "equal_progress":
        return EqualProgressRatio(game, agent_player_num=0)
    elif name == "progressive_mean_force":
        return ProgressiveMeanForceRatio(game, agent_player_num=0)
    elif name == "production_outcome":
        return ProductionOutcomeFitness(game, agent_player_num=0)
    else:
        raise ValueError(f"Unknown fitness evaluator: {name}")

def resolve_device(name):
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("--device cuda was requested, but CUDA is unavailable")
    return name


def resolve_opponent(name):
    if name == "self_play":
        return SELF_PLAY_OPPONENT
    opponent = getattr(microrts_ai, name, None)
    if opponent is None or not callable(opponent):
        raise ValueError(f"Unknown MicroRTS opponent: {name}")
    return opponent


def resolve_opponents(names):
    return [resolve_opponent(name) for name in names]


def write_log(path, record):
    if path is not None:
        log_path = Path(path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record) + "\n")


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_searcher(
    problem,
    popsize,
    k,
    crossover=False,
    q=1,
    opponent_mode="persistent",
):
    if crossover and popsize < 2:
        raise ValueError("crossover requires popsize to be at least 2")
    operators = []
    if crossover:
        operators.append(
            SimulatedBinaryCrossOver(
                problem,
                tournament_size=2,
                eta=10.0,
                num_children=popsize,
            )
        )
    operators.append(
        GaussianMutation(
            problem,
            stdev=0.02,
            mutation_probability=0.05,
        )
    )
    return DominatedNoveltySearch(
        problem,
        operators=operators,
        popsize=popsize,
        k=k,
        q=q,
        opponent_mode=opponent_mode,
    )


def population_diversity(searcher, metric_metadata, coverage_bins=3):
    """Return novelty and descriptor-spread statistics for the current population."""
    evaluations = searcher.population.evals.as_subclass(torch.Tensor)
    descriptors = evaluations[:, 1:]
    fitness = evaluations[:, 0]
    novelty = searcher.compute_selection_scores(
        fitness,
        descriptors,
        searcher.population_buckets,
    )

    mean_pairwise_distance = mean_pairwise_descriptor_distance(descriptors)

    # Compute mean and max novelty, ignoring infinite values, unless all values are infinite.
    finite_novelty = novelty[torch.isfinite(novelty)]
    if len(finite_novelty) == 0:
        mean_novelty = float("inf")
        max_novelty = float("inf")
    else:
        mean_novelty = float(finite_novelty.mean().item())
        max_novelty = float(finite_novelty.max().item())

    return {
        "mean_novelty": mean_novelty,
        "max_novelty": max_novelty,
        "mean_pairwise_distance": mean_pairwise_distance,
        "descriptor_analysis": descriptor_population_summary(
            fitness,
            descriptors,
            novelty,
            metric_metadata,
            bins=coverage_bins,
        ),
    }


def print_run_metadata(metadata):
    seed = metadata["seed"]
    seed_text = str(seed) if seed is not None else "unrecorded (legacy checkpoint)"
    print(f"run seed: {seed_text}")
    print(
        "behavior descriptors "
        f"(scores in [-1, 1]; {metadata['coverage_bins']} uniform bins per metric):"
    )
    for index, metric in enumerate(metadata["descriptors"]):
        print(
            f"  D{index}: {metric['name']} "
            f"[{metric['min']:.1f}, {metric['max']:.1f}]"
        )


def opponent_fitness_summary(searcher, opponent_names):
    """Report fitness statistics separately for each opponent bucket."""
    fitness = searcher.population.evals[:, 0]
    buckets = searcher.population_buckets
    if buckets is None:
        problem = searcher.problem
        return problem.summarize_generation_fitness(opponent_names)

    summary = {}
    for bucket_index, name in enumerate(opponent_names):
        indices = [
            index
            for index, bucket in enumerate(buckets)
            if bucket == bucket_index
        ]
        if not indices:
            summary[name] = {
                "count": 0,
                "best": None,
                "mean": None,
                "worst": None,
            }
            continue
        bucket_fitness = fitness[indices]
        summary[name] = {
            "count": len(indices),
            "best": float(bucket_fitness.max().item()),
            "mean": float(bucket_fitness.mean().item()),
            "worst": float(bucket_fitness.min().item()),
        }
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--generations", type=int, default=20, help="Generations to run.")
    parser.add_argument("--popsize", type=int, default=8, help="Population size.")
    parser.add_argument("--max-steps", type=int, default=1000, help="Step limit per game.")
    parser.add_argument(
        "--hidden-dim",
        type=int,
        default=16,
        help="ConvLSTM channel width; use a new checkpoint when changing it.",
    )
    parser.add_argument("--checkpoint", default="runs/conv_lstm_best.pt", help="Checkpoint path.")
    parser.add_argument(
        "--subset-checkpoint",
        default="runs/conv_lstm_subset.pt",
        help="Checkpoint for the quality-diverse policy subset.",
    )
    parser.add_argument(
        "--subset-size",
        type=int,
        default=4,
        help="Number of policies to save in the quality-diverse subset.",
    )
    parser.add_argument("--resume", action="store_true", help="Resume from the checkpoint.")
    parser.add_argument(
        "--seed",
        type=int,
        help="Random seed; generated automatically for new runs and restored on resume.",
    )
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument(
        "--opponents",
        nargs="+",
        default=list(DEFAULT_OPPONENTS),
        help="Evaluation opponents; use self_play to sample another population candidate.",
    )
    parser.add_argument(
        "--opponent-mode",
        choices=("persistent", "reshuffled", "mixed", "all"),
        default="persistent",
        help=(
            "persistent keeps opponent-specific niches; reshuffled randomizes "
            "balanced assignments each generation but selects within opponents; "
            "mixed randomizes assignments and uses global DNS selection; all "
            "evaluates every candidate against every opponent and averages fitness"
        ),
    )
    parser.add_argument(
        "--opponent",
        dest="single_opponent",
        help="Deprecated single-opponent alias for --opponents.",
    )
    # parser.add_argument(
    #     "--target-win-rate",
    #     type=float,
    #     default=1.0,
    #     help="Target win rate for fitness (0.0-1.0). 1.0 maximizes wins; 0.5 targets a balanced challenge.",
    # )
    # parser.add_argument(
    #     "--challenge-weight",
    #     type=float,
    #     default=0.0,
    #     help="Weight given to win rate when combining it with the existing fitness (0.0-1.0).",
    # )
    parser.add_argument(
        "--outcome-weight",
        type=float,
        default=0.5,
        help=(
            "Weight given to game outcome for weighted fitness evaluators "
            "(0.0-1.0); ignored by production_outcome."
        ),
    )
    parser.add_argument(
        "--fitness-evaluator",
        choices=(
            "mean_force_ratio",
            "maximal_dominance",
            "equal_challenge",
            "win_or_maximal_dominance",
            "equal_progress",
            "progressive_mean_force",
            "production_outcome",
        ),
        default="win_or_maximal_dominance",
        help=(
            "Fitness evaluator used to score individual games; "
            "production_outcome uses fixed win/draw/loss and production rewards."
        ),
    )
    parser.add_argument("--checkpoint-every", type=int, default=1)
    parser.add_argument(
        "--archive-generations",
        help=(
            "Directory for a full resumable checkpoint of every generation, "
            "so earlier populations remain available for later comparison."
        ),
    )
    parser.add_argument(
        "--coverage-bins",
        type=int,
        help=(
            "Uniform bins per descriptor for reported coverage; defaults to the "
            "saved setting on resume or 3 for a new run."
        ),
    )
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument("--log-file", help="Append generation records as JSON Lines.")
    parser.add_argument("--profile", help="Write a cProfile report to this path.")
    parser.add_argument("--k", type=int, default=-1, help="Nearest neighbors used for novelty.")
    parser.add_argument("--q", type=int, default=1, help="Number of candidates with no eligible neighbors to receive infinite scores.")
    parser.add_argument(
        "--num-actors",
        type=int,
        default=2,
        help=(
            "Ray workers for candidate/map evaluation and final comparisons; "
            "worker count is reduced and unfinished work retried after Ray memory "
            "pressure; use 0 to disable parallelism."
        ),
    )
    parser.add_argument(
        "--num-gpus-per-actor",
        type=float,
        default=None,
        help="Optional GPU allocation per evaluation worker.",
    )
    parser.add_argument(
        "--crossover",
        action="store_true",
        help="Create children with simulated binary crossover before mutation.",
    )
    parser.add_argument("--comparison-count", type=int, default=4,
                        help="Number of high-fitness policies to compare after training.")
    parser.add_argument(
        "--comparison-candidates",
        nargs="+",
        type=int,
        help=(
            "Explicit zero-based population indices to compare; when provided, "
            "these override --comparison-count."
        ),
    )
    parser.add_argument(
        "--comparison-maps",
        nargs="+",
        help=(
            "Subset of map paths from --maps for comparison games and GIFs; "
            "defaults to all training maps."
        ),
    )
    parser.add_argument("--comparison-file",
                        help="Write post-training opponent comparison as JSON.")
    parser.add_argument("--comparison-videos",
                        help="Directory for candidate/opponent GIF recordings.")
    parser.add_argument(
        "--skip-comparison-videos",
        action="store_true",
        help="Run comparisons and save JSON without capturing GIFs.",
    )
    parser.add_argument("--comparison-step-speed", type=float, default=30.0,
                        help="Playback rate used for comparison GIFs.")
    parser.add_argument(
        "--skip-comparison",
        action="store_true",
        help="Skip post-training comparison games and their JSON results.",
    )
    parser.add_argument(
        "--maps",
        nargs="+",
        help="Maps each candidate is evaluated on once per generation.",
    )
    parser.add_argument(
        "--map",
        dest="map_path",
        help="Single-map alias for --maps.",
    )
    args = parser.parse_args()
    if args.opponent_mode == "mixed":
        print(
            "warning: mixed mode compares raw fitness across opponents of "
            "different difficulty; this can favor easier matchups"
        )
    if args.checkpoint_every < 1 or args.log_every < 1:
        parser.error("--checkpoint-every and --log-every must be positive")
    if args.coverage_bins is not None and args.coverage_bins < 1:
        parser.error("--coverage-bins must be positive")
    if args.seed is not None and not 0 <= args.seed <= 2**32 - 1:
        parser.error("--seed must be between 0 and 4294967295")
    if not 0.0 <= args.outcome_weight <= 1.0:
        parser.error("--outcome-weight must be between 0.0 and 1.0")
    if args.q < 1:
        parser.error("--q must be positive")
    if args.subset_size < 1 or args.subset_size > args.popsize:
        parser.error("--subset-size must be between 1 and --popsize")
    if args.num_actors < 0:
        parser.error("--num-actors must be non-negative")
    if args.comparison_count < 1 or args.comparison_count > args.popsize:
        parser.error("--comparison-count must be between 1 and --popsize")
    if args.hidden_dim < 1:
        parser.error("--hidden-dim must be positive")
    if args.comparison_candidates is not None:
        if len(set(args.comparison_candidates)) != len(args.comparison_candidates):
            parser.error("--comparison-candidates must not contain duplicates")
        if any(
            index < 0 or index >= args.popsize
            for index in args.comparison_candidates
        ):
            parser.error("comparison candidate indices must be within --popsize")
    if args.num_gpus_per_actor is not None:
        if args.num_actors < 1:
            parser.error("--num-gpus-per-actor requires --num-actors > 0")
        if args.num_gpus_per_actor <= 0:
            parser.error("--num-gpus-per-actor must be positive")
    if (
        args.num_actors > 0
        and args.device == "cuda"
        and args.num_gpus_per_actor is None
    ):
        parser.error("--device cuda with parallel workers requires --num-gpus-per-actor")
    if args.k < 1:
        args.k = args.popsize // 4  # Default k to 25% of the population size, rounded down.
    if args.k < 1:
        args.k = 1
    if args.maps and args.map_path:
        parser.error("use either --maps or --map, not both")
    map_paths = args.maps or [args.map_path or DEFAULT_MAP]
    if args.comparison_maps is not None:
        if len(set(args.comparison_maps)) != len(args.comparison_maps):
            parser.error("--comparison-maps must not contain duplicates")
        unavailable_maps = [
            path for path in args.comparison_maps if path not in map_paths
        ]
        if unavailable_maps:
            parser.error(
                "--comparison-maps must be selected from --maps: "
                + ", ".join(unavailable_maps)
            )
    opponent_names = [args.single_opponent] if args.single_opponent else args.opponents
    if len(set(opponent_names)) != len(opponent_names):
        parser.error("--opponents must not contain duplicates")
    if args.opponent_mode != "all" and args.popsize < len(opponent_names):
        parser.error("--popsize must be at least the number of opponent buckets")
    if "self_play" in opponent_names and args.popsize < 2:
        parser.error("self_play requires --popsize of at least 2")
    opponents = resolve_opponents(opponent_names)

    checkpoint = load_best(args.checkpoint) if args.resume else None
    saved_run_metadata = (
        checkpoint.get("run_metadata", {})
        if checkpoint is not None
        else {}
    )
    if args.coverage_bins is None:
        args.coverage_bins = (
            saved_run_metadata.get("coverage_bins", 3)
            if checkpoint is not None
            else 3
        )
    saved_seed = saved_run_metadata.get("seed")
    if (
        saved_seed is not None
        and args.seed is not None
        and args.seed != saved_seed
    ):
        parser.error("--seed must match the seed recorded in the resumed checkpoint")
    if saved_seed is not None:
        run_seed = int(saved_seed)
    elif args.resume:
        if args.seed is not None:
            parser.error(
                "the resumed checkpoint does not record a seed; "
                "the original run seed cannot be overridden"
            )
        run_seed = None
    else:
        run_seed = args.seed if args.seed is not None else secrets.randbelow(2**32)
    if run_seed is not None:
        seed_everything(run_seed)

    game_config = GameConfig(render=False, verbose=False, max_steps=args.max_steps)
    game = Game(
        p0=None,    # Will be set in evaluate_network
        p1=None,    # Assigned by the bucket-aware evaluator.
        map_path=map_paths[0],
        config=game_config,
    )

    problem = ConvLSTMProblem(
        opponents=opponents,
        fitness_evaluator=resolve_fitness_evaluator(args.fitness_evaluator, game),
        # target_win_rate=args.target_win_rate,
        # challenge_weight=args.challenge_weight,
        outcome_weight=args.outcome_weight,
        device=resolve_device(args.device),
        num_actors=args.num_actors,
        num_gpus_per_actor=args.num_gpus_per_actor,
        map_paths=map_paths,
        population_size=args.popsize,
        hidden_dim=args.hidden_dim,
        opponent_names=opponent_names,
        opponent_mode=args.opponent_mode,
        game=game,
    )
    descriptor_metadata = describe_metrics(problem.diversity_evaluator.metrics)
    if (
        checkpoint is not None
        and saved_run_metadata.get("descriptors") is not None
        and saved_run_metadata["descriptors"] != descriptor_metadata
    ):
        raise ValueError(
            "Checkpoint descriptors do not match the configured behavior metrics"
        )
    run_metadata = {
        "seed": run_seed,
        "descriptors": descriptor_metadata,
        "coverage_bins": args.coverage_bins,
        "coverage_binning": "uniform",
    }
    print_run_metadata(run_metadata)
    searcher = make_searcher(
        problem,
        args.popsize,
        args.k,
        crossover=args.crossover,
        q=args.q,
        opponent_mode=args.opponent_mode,
    )

    first_generation = 1
    if args.resume:
        if checkpoint.get("algorithm") != "DominatedNoveltySearch":
            raise ValueError("Checkpoint was not created by DominatedNoveltySearch")
        if checkpoint.get("crossover", False) != args.crossover:
            raise ValueError(
                "Checkpoint crossover setting does not match --crossover. "
                "Resume with the same reproduction configuration."
            )
        if checkpoint.get("opponents") is not None and checkpoint["opponents"] != opponent_names:
            raise ValueError(
                "Checkpoint opponents do not match --opponents. "
                "Resume with the original opponent list."
            )
        saved_map_paths = checkpoint.get(
            "map_paths",
            [checkpoint.get("map_path")],
        )
        if saved_map_paths != map_paths:
            raise ValueError(
                "Checkpoint maps do not match --maps. "
                "Resume with the original map list."
            )
        if checkpoint.get("max_steps") != args.max_steps:
            raise ValueError(
                "Checkpoint max_steps does not match --max-steps. "
                "Resume with the original step limit."
            )
        saved_config = checkpoint.get("training_config")
        expected_config = {
            "k": args.k,
            "q": args.q,
            "fitness_evaluator": args.fitness_evaluator,
            "outcome_weight": args.outcome_weight,
            "device": args.device,
        }
        if checkpoint.get("format_version", 0) >= 9:
            expected_config["map_paths"] = map_paths
        checkpoint_version = checkpoint.get("format_version", 0)
        if checkpoint_version >= 12:
            expected_config["hidden_dim"] = args.hidden_dim
        elif args.hidden_dim != 16:
            raise ValueError(
                "Legacy checkpoints use hidden_dim=16; start a new run to "
                "change --hidden-dim."
            )
        if checkpoint_version >= 11:
            expected_config["opponent_mode"] = args.opponent_mode
        elif checkpoint_version >= 10:
            if args.opponent_mode != "persistent":
                raise ValueError(
                    "Legacy checkpoints only support --opponent-mode persistent"
                )
            expected_config["bucket_selection"] = "opponent_stratified_v1"
        elif args.opponent_mode != "persistent":
            raise ValueError(
                "Legacy checkpoints only support --opponent-mode persistent"
            )
        if saved_config is None:
            if checkpoint["format_version"] >= 8:
                raise ValueError("Checkpoint is missing its training configuration")
            print(
                "warning: legacy checkpoint does not record all training settings; "
                "resume configuration cannot be fully verified"
            )
        else:
            mismatched_settings = [
                key
                for key, expected_value in expected_config.items()
                if key not in saved_config or saved_config[key] != expected_value
            ]
            if mismatched_settings:
                raise ValueError(
                    "Checkpoint training settings do not match: "
                    f"{', '.join(mismatched_settings)}. Resume with the original settings."
                )
        if "population_values" not in checkpoint:
            raise ValueError("Checkpoint does not contain a resumable population")
        if checkpoint["population_values"].shape != searcher.population.values.shape:
            saved_shape = tuple(checkpoint["population_values"].shape)
            current_shape = tuple(searcher.population.values.shape)
            raise ValueError(
                "Checkpoint population shape does not match the requested "
                f"--popsize/policy: saved {saved_shape}, current {current_shape}. "
                "Resume with the original --popsize and policy architecture."
            )
        if checkpoint["parameters"].numel() != searcher.population.values.shape[1]:
            raise ValueError("Checkpoint policy shape does not match this policy")
        if checkpoint["population_evals"].shape != searcher.population.evals.shape:
            raise ValueError("Checkpoint evaluation shape does not match this problem")
        searcher.population.set_values(checkpoint["population_values"])
        searcher.population.set_evals(checkpoint["population_evals"])
        saved_buckets = checkpoint.get("population_buckets")
        if saved_buckets is not None:
            searcher.set_population_buckets(saved_buckets)
        # EvoTorch does not expose a public setter for this counter.
        searcher._steps_count = int(checkpoint["generation"])
        if checkpoint.get("python_rng_state") is not None:
            random.setstate(checkpoint["python_rng_state"])
        numpy_rng_state = checkpoint.get("numpy_rng_state")
        if numpy_rng_state is not None:
            np.random.set_state(
                (
                    numpy_rng_state["name"],
                    np.asarray(numpy_rng_state["keys"], dtype=np.uint32),
                    numpy_rng_state["position"],
                    numpy_rng_state["has_gaussian"],
                    numpy_rng_state["cached_gaussian"],
                )
            )
        torch.set_rng_state(checkpoint["torch_rng_state"])
        cuda_rng_states = checkpoint.get("torch_cuda_rng_states")
        if cuda_rng_states is not None:
            torch.cuda.set_rng_state_all(cuda_rng_states)
        first_generation = int(checkpoint["generation"]) + 1
        print(f"Resuming from generation {checkpoint['generation']}")

    def run_training():
        started = time.perf_counter()
        for generation in range(first_generation, first_generation + args.generations):
            generation_started = time.perf_counter()

            problem.reset_generation_outcomes()
            searcher.step()

            generation_elapsed = time.perf_counter() - generation_started
            elapsed = time.perf_counter() - started
            diversity = population_diversity(
                searcher,
                descriptor_metadata,
                coverage_bins=args.coverage_bins,
            )
            per_opponent_fitness = opponent_fitness_summary(
                searcher,
                opponent_names,
            )
            opponent_outcomes = problem.summarize_generation_outcomes(
                opponent_names
            )
            map_analysis = problem.summarize_generation_map_metrics(
                opponent_names
            )
            candidate_evaluations = problem.summarize_population_candidates(
                searcher.population,
                opponent_names,
            )
            record = {
                "generation": generation,
                "elapsed_seconds": elapsed,
                "generation_seconds": generation_elapsed,
                "opponent_fitness": per_opponent_fitness,
                "opponent_outcomes": opponent_outcomes,
                "map_analysis": map_analysis,
                "candidate_evaluations": candidate_evaluations,
                "run_metadata": run_metadata,
                **diversity,
            }
            final_generation = generation == first_generation + args.generations - 1
            checkpoint_settings = {
                "searcher": searcher,
                "generation": generation,
                "map_path": map_paths[0],
                "max_steps": args.max_steps,
                "crossover": args.crossover,
                "opponents": opponent_names,
                "map_paths": map_paths,
                "training_config": {
                    "k": args.k,
                    "q": args.q,
                    "fitness_evaluator": args.fitness_evaluator,
                    "outcome_weight": args.outcome_weight,
                    "device": args.device,
                    "num_actors": args.num_actors,
                    "num_gpus_per_actor": args.num_gpus_per_actor,
                    "map_paths": map_paths,
                    "opponent_mode": args.opponent_mode,
                    "hidden_dim": args.hidden_dim,
                },
                "run_metadata": run_metadata,
            }
            if generation % args.checkpoint_every == 0 or final_generation:
                save_training_checkpoint(
                    args.checkpoint,
                    **checkpoint_settings,
                )
            if args.archive_generations:
                archived_path = save_generation_checkpoint(
                    args.archive_generations,
                    **checkpoint_settings,
                )
                print(f"saved_generation_checkpoint={archived_path}")
            if generation % args.log_every == 0 or final_generation:
                write_log(args.log_file, record)
                print(
                    f"generation={generation} elapsed={elapsed:.1f}s "
                    f"generation_time={generation_elapsed:.1f}s"
                )
                print(
                    f"  diversity: mean_novelty={record['mean_novelty']:.3f}, "
                    f"max_novelty={record['max_novelty']:.3f}, "
                    f"mean_pairwise_distance="
                    f"{record['mean_pairwise_distance']:.3f}"
                )
                descriptor_analysis = record["descriptor_analysis"]
                coverage = descriptor_analysis["coverage"]
                most_diverse = descriptor_analysis["most_diverse_candidate"]
                novelty_text = (
                    "inf"
                    if most_diverse["novelty_is_infinite"]
                    else f"{most_diverse['novelty']:.3f}"
                )
                values_text = ", ".join(
                    f"D{index}={value:+.2f}"
                    for index, value in enumerate(
                        most_diverse["descriptors"].values()
                    )
                )
                spread_text = "; ".join(
                    f"D{index} mean+/-std={metric['mean']:+.2f}/"
                    f"{metric['std']:.2f} "
                    f"[{metric['min']:+.2f},{metric['max']:+.2f}]"
                    for index, metric in enumerate(
                        descriptor_analysis["per_metric"]
                    )
                )
                print(
                    f"  descriptors: coverage={coverage['occupied_cells']}/"
                    f"{coverage['total_cells']} ({coverage['percentage']:.2f}%); "
                    f"most-novel candidate={most_diverse['index']} "
                    f"fitness={most_diverse['fitness']:.3f} "
                    f"novelty={novelty_text}; values=[{values_text}]"
                )
                print(f"  descriptor population: {spread_text}")
                candidates_with_matches = [
                    candidate
                    for candidate in candidate_evaluations
                    if candidate["outcomes"]["matches"]
                ]
                most_winning = (
                    max(
                        candidates_with_matches,
                        key=lambda candidate: (
                            candidate["outcomes"]["win_rate"],
                            candidate["fitness"],
                        ),
                    )
                    if candidates_with_matches
                    else None
                )
                most_diverse_candidate = (
                    max(
                        candidate_evaluations,
                        key=lambda candidate: (
                            candidate["mean_distance_to_population"],
                            candidate["outcomes"]["win_rate"]
                            if candidate["outcomes"]["win_rate"] is not None
                            else -1.0,
                            candidate["fitness"],
                        ),
                    )
                    if candidate_evaluations
                    else None
                )

                def print_candidate_highlight(label, candidate, extra):
                    if candidate is None:
                        print(f"  {label}: unavailable")
                        return
                    outcomes = candidate["outcomes"]
                    descriptor_values = ", ".join(
                        f"{name}={value:+.2f}"
                        for name, value in candidate["descriptors"].items()
                    )
                    win_rate = outcomes["win_rate"]
                    win_rate_text = (
                        f"{win_rate:.3f}" if win_rate is not None else "n/a"
                    )
                    print(
                        f"  {label}: candidate={candidate['candidate_index']} "
                        f"fitness={candidate['fitness']:.3f} "
                        f"W-D-L={outcomes['wins']}-{outcomes['draws']}-"
                        f"{outcomes['losses']}/{outcomes['matches']} "
                        f"win_rate={win_rate_text} "
                        f"{extra}; descriptors=[{descriptor_values}]"
                    )

                print_candidate_highlight(
                    "most-winning candidate",
                    most_winning,
                    f"mean_distance="
                    f"{most_winning['mean_distance_to_population']:.3f}"
                    if most_winning is not None
                    else "",
                )
                print_candidate_highlight(
                    "most-diverse candidate",
                    most_diverse_candidate,
                    (
                        f"mean_distance="
                        f"{most_diverse_candidate['mean_distance_to_population']:.3f}"
                    )
                    if most_diverse_candidate is not None
                    else "",
                )
                for opponent_name in opponent_names:
                    outcome = opponent_outcomes[opponent_name]
                    best = outcome["best_wdl"]
                    best_text = (
                        f"{best['wins']}-{best['draws']}-{best['losses']}/"
                        f"{len(problem.map_paths)}"
                        if best is not None
                        else "n/a"
                    )
                    fitness = per_opponent_fitness[opponent_name]
                    survivor_fitness = (
                        "n/a"
                        if fitness["best"] is None
                        else (
                            f"{fitness['best']:.3f}/"
                            f"{fitness['mean']:.3f}/"
                            f"{fitness['worst']:.3f}"
                        )
                    )
                    print(
                        f"  {opponent_name}: best W-D-L={best_text}; "
                        f"all={outcome['wins']}-{outcome['draws']}-"
                        f"{outcome['losses']} ({outcome['matches']} matches, "
                        f"{outcome['evaluated_candidates']} candidates); "
                        f"fitness best/mean/worst={survivor_fitness}"
                    )

    try:
        if args.profile:
            profile_path = Path(args.profile)
            profile_path.parent.mkdir(parents=True, exist_ok=True)
            profiler = cProfile.Profile()
            profiler.runcall(run_training)
            profiler.dump_stats(str(profile_path))
            pstats.Stats(profiler).sort_stats("cumulative").print_stats(20)
        else:
            run_training()
    finally:
        problem.close_evaluation_workers()

    save_quality_diverse_checkpoint(
        args.subset_checkpoint,
        searcher,
        args.subset_size,
        map_paths[0],
        args.max_steps,
        map_paths=map_paths,
        hidden_dim=args.hidden_dim,
    )
    print(f"saved_subset={args.subset_checkpoint} size={args.subset_size}")

    if not args.skip_comparison:
        if args.comparison_candidates is not None:
            candidate_indices = args.comparison_candidates
        else:
            evaluations = searcher.population.evals.as_subclass(torch.Tensor)
            comparison_novelty = searcher.compute_selection_scores(
                evaluations[:, 0],
                evaluations[:, 1:],
                searcher.population_buckets,
            )
            candidate_indices = searcher.select_population(
                comparison_novelty,
                searcher.population_buckets,
                count=args.comparison_count,
            ).tolist()
        comparison = compare_candidates(
            problem,
            searcher.population,
            candidate_indices,
            opponent_names,
            opponents,
            videos_dir=(
                None
                if args.skip_comparison_videos
                else args.comparison_videos
            ),
            step_speed=args.comparison_step_speed,
            num_actors=args.num_actors,
            num_gpus_per_actor=args.num_gpus_per_actor,
            comparison_map_paths=args.comparison_maps,
        )
        if args.comparison_file:
            save_comparison(args.comparison_file, comparison)
            print(f"saved_comparison={args.comparison_file}")
        for opponent_name, summary in comparison["opponents"].items():
            print(
                f"opponent={opponent_name} "
                f"wins={summary['candidate_wins']} "
                f"draws={summary['candidate_draws']} "
                f"losses={summary['candidate_losses']} "
                f"win_rate={summary['win_rate']:.3f} "
                f"mean_win_loss={summary['mean_win_loss']:.3f}"
            )


if __name__ == "__main__":
    main()
