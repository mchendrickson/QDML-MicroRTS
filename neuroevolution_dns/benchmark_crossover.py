"""Compare DNS mutation-only and crossover-plus-mutation reproduction.

This benchmark uses a cheap synthetic neural-network problem, so it measures
reproduction overhead and optimization behavior without starting MicroRTS.

Example:
    python -m neuroevolution_dns.benchmark_crossover --generations 20
"""
import argparse
import time

import torch
from evotorch.neuroevolution import NEProblem

from neuroevolution_dns.train import make_searcher


def make_problem():
    def evaluate(network):
        parameters = torch.nn.utils.parameters_to_vector(network.parameters())
        fitness = -(parameters - 0.25).square().mean()
        descriptor = parameters[:2]
        return torch.cat((fitness.reshape(1), descriptor))

    return NEProblem(
        objective_sense="max",
        network=lambda: torch.nn.Linear(4, 1),
        network_eval_func=evaluate,
        initial_bounds=(-1.0, 1.0),
        eval_data_length=2,
        device="cpu",
    )


def run(crossover, generations, popsize, k):
    torch.manual_seed(0)
    problem = make_problem()
    searcher = make_searcher(problem, popsize, k, crossover)
    started = time.perf_counter()
    for _ in range(generations):
        searcher.step()
    elapsed = time.perf_counter() - started
    fitness = searcher.population.evals[:, 0]
    return {
        "crossover": crossover,
        "elapsed_seconds": elapsed,
        "best_fitness": float(fitness.max().item()),
        "mean_fitness": float(fitness.mean().item()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--generations", type=int, default=10)
    parser.add_argument("--popsize", type=int, default=8)
    parser.add_argument("--k", type=int, default=3)
    args = parser.parse_args()
    if args.generations < 1 or args.popsize < 2 or args.k < 1:
        parser.error("--generations and --k must be positive; --popsize must be at least 2")

    for crossover in (False, True):
        result = run(crossover, args.generations, args.popsize, args.k)
        print(
            f"crossover={result['crossover']} "
            f"elapsed_seconds={result['elapsed_seconds']:.4f} "
            f"best_fitness={result['best_fitness']:.6f} "
            f"mean_fitness={result['mean_fitness']:.6f}"
        )


if __name__ == "__main__":
    main()
