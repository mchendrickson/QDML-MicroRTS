"""Train neural MicroRTS policies with Dominated Novelty Search.

Run this module from the repository root:

    python -m neuroevolution_dns.train --generations 20 --popsize 8

Every candidate is evaluated against the default opponent set:
``lightRushAI POHeavyRush POWorkerRush PORangedRush``. To use a different
set, pass one or more names:

    python -m neuroevolution_dns.train \
        --opponents lightRushAI POHeavyRush POWorkerRush PORangedRush

Common workflows:

    # Enable crossover and parallel candidate evaluation.
    python -m neuroevolution_dns.train \
        --generations 20 --popsize 8 --crossover --num-actors 2

    # Save checkpoints and JSON-lines generation logs.
    python -m neuroevolution_dns.train \
        --checkpoint runs/dns.pt \
        --checkpoint-every 5 \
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
import pstats
import time
import ray

from gym_microrts import microrts_ai
import torch
from evotorch.operators import GaussianMutation, SimulatedBinaryCrossOver

from game import Game, GameConfig
from neuroevolution_dns.checkpoint import (
    load_best,
    save_quality_diverse_checkpoint,
    save_training_checkpoint,
)
from neuroevolution_dns.comparison import compare_candidates, save_comparison
from neuroevolution_dns.convlstm_problem import ConvLSTMProblem
from neuroevolution_dns.neuroevolution import DominatedNoveltySearch
from neuroevolution_dns.fitness_evaluator import (
    EqualProgressRatio,
    FitnessEvaluator,
    WinOrMaximalDominance,
    MeanForceRatio,
    EqualChallengeRatio,
    MaximalDominanceRatio,
    ProgressiveMeanForceRatio,
)


DEFAULT_OPPONENTS = ( #lightRushAI POHeavyRush PORangedRush POWorkerRush coacAI 
    "lightRushAI",
    "POHeavyRush",
    "PORangedRush",
    "POWorkerRush",
    "coacAI",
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
    else:
        raise ValueError(f"Unknown fitness evaluator: {name}")

def resolve_device(name):
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("--device cuda was requested, but CUDA is unavailable")
    return name


def resolve_opponent(name):
    opponent = getattr(microrts_ai, name, None)
    if opponent is None or not callable(opponent):
        raise ValueError(f"Unknown MicroRTS opponent: {name}")
    return opponent


def resolve_opponents(names):
    return [resolve_opponent(name) for name in names]


def write_log(path, record):
    if path is not None:
        with open(path, "a", encoding="utf-8") as file:
            file.write(json.dumps(record) + "\n")


def make_searcher(problem, popsize, k, crossover=False, q=1):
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
    )


def population_diversity(searcher):
    """Return novelty and descriptor-spread statistics for the current population."""
    evaluations = searcher.population.evals.as_subclass(torch.Tensor)
    descriptors = evaluations[:, 1:]
    fitness = evaluations[:, 0]
    novelty = searcher._compute_dominated_novelty(fitness, descriptors)

    if len(descriptors) < 2:
        mean_pairwise_distance = 0.0
    else:
        distances = torch.cdist(descriptors, descriptors)
        upper_triangle = distances[
            torch.triu_indices(
                len(descriptors),
                len(descriptors),
                offset=1,
                device=descriptors.device,
            ).unbind()
        ]
        mean_pairwise_distance = float(upper_triangle.mean().item())
        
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
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--generations", type=int, default=20, help="Generations to run.")
    parser.add_argument("--popsize", type=int, default=8, help="Population size.")
    parser.add_argument("--max-steps", type=int, default=1000, help="Step limit per game.")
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
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument(
        "--opponents",
        nargs="+",
        default=list(DEFAULT_OPPONENTS),
        help="microrts_ai bots every candidate plays against.",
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
        help="Weight given to the outcome of a game for fitness. (0.0-1.0).",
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
        ),
        default="win_or_maximal_dominance",
        help="Fitness evaluator used to score individual games.",
    )
    parser.add_argument("--checkpoint-every", type=int, default=1)
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument("--log-file", help="Append generation records as JSON Lines.")
    parser.add_argument("--profile", help="Write a cProfile report to this path.")
    parser.add_argument("--k", type=int, default=-1, help="Nearest neighbors used for novelty.")
    parser.add_argument("--q", type=int, default=1, help="Number of candidates with no eligible neighbors to receive infinite scores.")
    parser.add_argument("--num-actors", type=int, default=0,
                        help="Parallel EvoTorch evaluation actors; 0 evaluates in this process.")
    parser.add_argument(
        "--num-gpus-per-actor",
        type=float,
        default=None,
        help="Fractional GPU allocation per EvoTorch actor.",
    )
    parser.add_argument(
        "--crossover",
        action="store_true",
        help="Create children with simulated binary crossover before mutation.",
    )
    parser.add_argument("--comparison-count", type=int, default=4,
                        help="Number of high-fitness policies to compare after training.")
    parser.add_argument("--comparison-file",
                        help="Write post-training opponent comparison as JSON.")
    parser.add_argument("--comparison-videos",
                        help="Directory for optional candidate/opponent GIF recordings.")
    parser.add_argument("--comparison-step-speed", type=float, default=30.0,
                        help="Playback rate used for comparison GIFs.")
    parser.add_argument(
        "--skip-comparison",
        action="store_true",
        help="Skip post-training candidate comparisons.",
    )
    parser.add_argument(
        "--map",
        default="maps/8x8/basesWorkers8x8Obstacle.xml",
        dest="map_path",
        help="MicroRTS map path.",
    )
    args = parser.parse_args()
    if args.checkpoint_every < 1 or args.log_every < 1:
        parser.error("--checkpoint-every and --log-every must be positive")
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
    if args.num_gpus_per_actor is not None:
        if args.num_actors < 1:
            parser.error("--num-gpus-per-actor requires --num-actors > 0")
        if args.num_gpus_per_actor <= 0:
            parser.error("--num-gpus-per-actor must be positive")
    if args.k < 1:
        args.k = args.popsize // 4  # Default k to 25% of the population size, rounded down.
    if args.k < 1:
        args.k = 1
    opponent_names = [args.single_opponent] if args.single_opponent else args.opponents
    opponents = resolve_opponents(opponent_names)

    game_config = GameConfig(render=False, verbose=False, max_steps=args.max_steps)
    game = Game(
        p0=None,    # Will be set in evaluate_network
        p1=None,    # Will be set in ConvLSTMProblem.evaluate_network TODO: Need to make Game handle multiple oppnents on its own.
        map_path=args.map_path,
        config=game_config,
    )
    
    if args.num_gpus_per_actor is not None:
        if not ray.is_initialized():
            ray.init(num_gpus=1)

    problem = ConvLSTMProblem(
        opponents=opponents,
        fitness_evaluator=resolve_fitness_evaluator(args.fitness_evaluator, game),
        # target_win_rate=args.target_win_rate,
        # challenge_weight=args.challenge_weight,
        outcome_weight=args.outcome_weight,
        device=resolve_device(args.device),
        num_actors=args.num_actors,
        num_gpus_per_actor=args.num_gpus_per_actor,
        game=game,
    )
    searcher = make_searcher(
        problem,
        args.popsize,
        args.k,
        crossover=args.crossover,
        q=args.q,
    )

    first_generation = 1
    if args.resume:
        checkpoint = load_best(args.checkpoint)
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
        if checkpoint.get("map_path") != args.map_path:
            raise ValueError(
                "Checkpoint map does not match --map. "
                "Resume with the original map."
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
            "num_actors": args.num_actors,
            "num_gpus_per_actor": args.num_gpus_per_actor,
        }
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
        # EvoTorch does not expose a public setter for this counter.
        searcher._steps_count = int(checkpoint["generation"])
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

            searcher.step()

            generation_elapsed = time.perf_counter() - generation_started
            elapsed = time.perf_counter() - started
            population_fitness = searcher.population.evals[:, 0]
            diversity = population_diversity(searcher)
            record = {
                "generation": generation,
                "elapsed_seconds": elapsed,
                "generation_seconds": generation_elapsed,
                "population_best": float(population_fitness.max().item()),
                "population_mean": float(population_fitness.mean().item()),
                "population_worst": float(population_fitness.min().item()),
                **diversity,
            }
            final_generation = generation == first_generation + args.generations - 1
            if generation % args.checkpoint_every == 0 or final_generation:
                save_training_checkpoint(
                    args.checkpoint,
                    searcher,
                    generation,
                    args.map_path,
                    args.max_steps,
                    args.crossover,
                    opponent_names,
                    training_config={
                        "k": args.k,
                        "q": args.q,
                        "fitness_evaluator": args.fitness_evaluator,
                        "outcome_weight": args.outcome_weight,
                        "device": args.device,
                        "num_actors": args.num_actors,
                        "num_gpus_per_actor": args.num_gpus_per_actor,
                    },
                )
            if generation % args.log_every == 0 or final_generation:
                write_log(args.log_file, record)
                print(
                    f"generation={generation} elapsed_seconds={elapsed:.2f} "
                    f"generation_seconds={generation_elapsed:.2f} "
                    f"population_best={record['population_best']:.3f} "
                    f"population_mean={record['population_mean']:.3f} "
                    f"population_worst={record['population_worst']:.3f} "
                    f"mean_novelty={record['mean_novelty']:.3f} "
                    f"max_novelty={record['max_novelty']:.3f} "
                    f"mean_pairwise_distance={record['mean_pairwise_distance']:.3f}"
                )

    if args.profile:
        profiler = cProfile.Profile()
        profiler.runcall(run_training)
        profiler.dump_stats(args.profile)
        pstats.Stats(profiler).sort_stats("cumulative").print_stats(20)
    else:
        run_training()

    save_quality_diverse_checkpoint(
        args.subset_checkpoint,
        searcher,
        args.subset_size,
        args.map_path,
        args.max_steps,
    )
    print(f"saved_subset={args.subset_checkpoint} size={args.subset_size}")

    if not args.skip_comparison:
        evaluations = searcher.population.evals.as_subclass(torch.Tensor)
        comparison_novelty = searcher._compute_dominated_novelty(
            evaluations[:, 0],
            evaluations[:, 1:],
        )
        candidate_indices = searcher._select_survivors(
            comparison_novelty,
            count=args.comparison_count,
        ).tolist()
        comparison = compare_candidates(
            problem,
            searcher.population,
            candidate_indices,
            opponent_names,
            opponents,
            videos_dir=args.comparison_videos,
            step_speed=args.comparison_step_speed,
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
