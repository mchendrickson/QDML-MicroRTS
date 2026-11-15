"""Train the neural MicroRTS policy with dominated novelty search.

Examples:
    python -m neuroevolution_dns.train --generations 10 --popsize 8
    python -m neuroevolution_dns.train --resume --checkpoint runs/conv_lstm_best.pt
    python -m neuroevolution_dns.watch_best --load-subset \
        --subset-checkpoint runs/conv_lstm_subset.pt
"""
import argparse
import time

import torch
from evotorch.operators import GaussianMutation

from neuroevolution_dns.checkpoint import (
    load_best,
    save_quality_diverse_checkpoint,
    save_training_checkpoint,
)
from neuroevolution_dns.neuroevolution import ConvLSTMProblem, DominatedNoveltySearch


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
    if args.subset_size < 1 or args.subset_size > args.popsize:
        parser.error("--subset-size must be between 1 and --popsize")

    problem = ConvLSTMProblem(map_path=args.map_path, max_steps=args.max_steps)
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
            raise ValueError("Checkpoint population shape does not match --popsize")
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

    started = time.perf_counter()
    for generation in range(first_generation, first_generation + args.generations):
        searcher.step()
        elapsed = time.perf_counter() - started
        population_fitness = searcher.population.evals[:, 0]
        save_training_checkpoint(
            args.checkpoint,
            searcher,
            generation,
            args.map_path,
            args.max_steps,
        )
        print(f"generation={generation} elapsed_seconds={elapsed:.2f}")
        print(
            f"population_best={population_fitness.max().item():.3f} "
            f"population_mean={population_fitness.mean().item():.3f} "
            f"population_worst={population_fitness.min().item():.3f} "
            f"archive_size={searcher.desc_archive.shape[0]}"
        )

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
