"""Run a small EvoTorch experiment for the neural MicroRTS policy.

Examples:
    python -m neuroevolution_dns.train --generations 10 --popsize 8
    python -m neuroevolution_dns.train --resume --checkpoint runs/conv_lstm_best.pt
"""
import argparse
import time

import torch
from evotorch.algorithms import GeneticAlgorithm
from evotorch.operators import GaussianMutation

from neuroevolution_dns.checkpoint import load_best, save_training_checkpoint
from neuroevolution_dns.neuroevolution import ConvLSTMProblem


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--generations", type=int, default=5, help="Generations to run.")
    parser.add_argument("--popsize", type=int, default=8, help="Population size.")
    parser.add_argument("--max-steps", type=int, default=100, help="Step limit per game.")
    parser.add_argument("--checkpoint", default="runs/conv_lstm_best.pt", help="Checkpoint path.")
    parser.add_argument("--resume", action="store_true", help="Resume from the checkpoint.")
    parser.add_argument(
        "--map",
        default="maps/8x8/basesWorkers8x8Obstacle.xml",
        dest="map_path",
        help="MicroRTS map path.",
    )
    args = parser.parse_args()

    problem = ConvLSTMProblem(
        map_path=args.map_path,
        max_steps=args.max_steps,
    )
    searcher = GeneticAlgorithm(
        problem,
        operators=[
            GaussianMutation(
                problem,
                stdev=0.02,
                mutation_probability=0.05,
            )
        ],
        popsize=args.popsize,
        elitist=True,
        re_evaluate=False,
    )

    first_generation = 1
    if args.resume:
        checkpoint = load_best(args.checkpoint)
        if "population_values" not in checkpoint:
            raise ValueError("Checkpoint does not contain a resumable population")
        if checkpoint["population_values"].shape != searcher.population.values.shape:
            raise ValueError("Checkpoint population shape does not match --popsize")
        if checkpoint["parameters"].numel() != searcher.population.values.shape[1]:
            raise ValueError("Checkpoint policy shape does not match this policy")

        searcher.population.set_values(checkpoint["population_values"])
        searcher.population.set_evals(checkpoint["population_evals"])
        # EvoTorch does not expose a public setter for this counter.
        searcher._steps_count = int(checkpoint["generation"])
        torch.set_rng_state(checkpoint["torch_rng_state"])
        first_generation = int(checkpoint["generation"]) + 1
        print(f"Resuming from generation {checkpoint['generation']}")

    started = time.perf_counter()
    for generation in range(first_generation, first_generation + args.generations):
        searcher.step()
        elapsed = time.perf_counter() - started
        population_fitness = searcher.population.evals.flatten()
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
            f"global_best={searcher.status['best_eval']:.3f}"
        )


if __name__ == "__main__":
    main()
