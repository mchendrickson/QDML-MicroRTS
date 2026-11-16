"""Train the neural MicroRTS policy with dominated novelty search.

Examples:
    python -m neuroevolution_dns.train --generations 10 --popsize 8
    python -m neuroevolution_dns.train --resume --checkpoint runs/conv_lstm_best.pt
    python -m neuroevolution_dns.watch_best --load-subset --subset-checkpoint runs/conv_lstm_subset.pt
    python -m neuroevolution_dns.train --generations 20 --popsize 8 --max-steps 1000 --device cpu --opponent coacAI --checkpoint-every 5 --log-every 1 --log-file runs/coac_dns.jsonl --profile runs/coac_dns.prof --checkpoint runs/coac_dns.pt
"""
import argparse
import cProfile
import json
import pstats
import time

from gym_microrts import microrts_ai

from gym_microrts import microrts_ai
import torch
from evotorch.operators import GaussianMutation

from neuroevolution_dns.checkpoint import (
    load_best,
    save_quality_diverse_checkpoint,
    save_training_checkpoint,
)
from neuroevolution_dns.neuroevolution import ConvLSTMProblem, DominatedNoveltySearch


def resolve_device(name):
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("--device cuda was requested, but CUDA is unavailable")
    return name


def resolve_opponent(name):
    opponent = getattr(microrts_ai, name, None)
    if opponent is None or not callable(opponent):
        raise ValueError(f"Unknown MicroRTS opponent: {name}")
    return opponent


def write_log(path, record):
    if path is not None:
        with open(path, "a", encoding="utf-8") as file:
            file.write(json.dumps(record) + "\n")


def make_searcher(problem, popsize, k, archive_threshold):
    return DominatedNoveltySearch(
        problem,
        operators=[
            GaussianMutation(
                problem,
                stdev=0.02,
                mutation_probability=0.05,
            )
        ],
        popsize=popsize,
        k=k,
        archive_threshold=archive_threshold,
    )


def population_diversity(searcher):
    """Return novelty and descriptor-spread statistics for the current population."""
    evaluations = searcher.population.evals.as_subclass(torch.Tensor)
    descriptors = evaluations[:, 1:]
    novelty = searcher._compute_novelty(descriptors)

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

    return {
        "mean_novelty": float(novelty.mean().item()),
        "max_novelty": float(novelty.max().item()),
        "mean_pairwise_distance": mean_pairwise_distance,
        "archive_size": searcher.desc_archive.shape[0],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--generations", type=int, default=5, help="Generations to run.")
    parser.add_argument("--popsize", type=int, default=8, help="Population size.")
    parser.add_argument("--max-steps", type=int, default=100, help="Step limit per game.")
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
    parser.add_argument("--opponent", default="lightRushAI", help="microrts_ai opponent name.")
    parser.add_argument("--checkpoint-every", type=int, default=1)
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument("--log-file", help="Append generation records as JSON Lines.")
    parser.add_argument("--profile", help="Write a cProfile report to this path.")
    parser.add_argument("--k", type=int, default=5, help="Nearest neighbors used for novelty.")
    parser.add_argument(
        "--archive-threshold",
        type=float,
        default=0.1,
        help="Minimum descriptor distance for archive insertion.",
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
    if args.subset_size < 1 or args.subset_size > args.popsize:
        parser.error("--subset-size must be between 1 and --popsize")

    problem = ConvLSTMProblem(
        map_path=args.map_path,
        max_steps=args.max_steps,
        opponent=resolve_opponent(args.opponent),
        device=resolve_device(args.device),
    )
    searcher = make_searcher(
        problem,
        args.popsize,
        args.k,
        args.archive_threshold,
    )

    first_generation = 1
    if args.resume:
        checkpoint = load_best(args.checkpoint)
        if checkpoint.get("algorithm") != "DominatedNoveltySearch":
            raise ValueError("Checkpoint was not created by DominatedNoveltySearch")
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
        if "archive_descriptors" not in checkpoint or "archive_fitness" not in checkpoint:
            raise ValueError("Checkpoint does not contain a DNS archive")

        searcher.population.set_values(checkpoint["population_values"])
        searcher.population.set_evals(checkpoint["population_evals"])
        searcher.desc_archive = checkpoint["archive_descriptors"].to(
            device=problem.device,
            dtype=problem.eval_dtype,
        )
        searcher.fitness_archive = checkpoint["archive_fitness"].to(
            device=problem.device,
            dtype=problem.eval_dtype,
        )
        # EvoTorch does not expose a public setter for this counter.
        searcher._steps_count = int(checkpoint["generation"])
        torch.set_rng_state(checkpoint["torch_rng_state"])
        first_generation = int(checkpoint["generation"]) + 1
        print(f"Resuming from generation {checkpoint['generation']}")

    def run_training():
        started = time.perf_counter()
        for generation in range(first_generation, first_generation + args.generations):
            searcher.step()
            elapsed = time.perf_counter() - started
            population_fitness = searcher.population.evals[:, 0]
            diversity = population_diversity(searcher)
            record = {
                "generation": generation,
                "elapsed_seconds": elapsed,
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
                )
            if generation % args.log_every == 0 or final_generation:
                write_log(args.log_file, record)
                print(
                    f"generation={generation} elapsed_seconds={elapsed:.2f} "
                    f"population_best={record['population_best']:.3f} "
                    f"population_mean={record['population_mean']:.3f} "
                    f"population_worst={record['population_worst']:.3f} "
                    f"mean_novelty={record['mean_novelty']:.3f} "
                    f"max_novelty={record['max_novelty']:.3f} "
                    f"mean_pairwise_distance={record['mean_pairwise_distance']:.3f} "
                    f"archive_size={record['archive_size']}"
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


if __name__ == "__main__":
    main()
