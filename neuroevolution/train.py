"""Evolve ObsNetwork weights with EvoTorch by playing them against opponents. Run from the repository root:

    .venv/Scripts/python -m neuroevolution.train --population 20 --generations 20

Writes the settings (args.json), each generation's fitness (history.csv), the fittest network seen so far
(best_network.pt) and, for distribution-based algorithms, the current centre (center_network.pt) to runs/<run name>/. Play the
result with neuroevolution.play.
"""
import argparse
import csv
import json
import os
import random
import sys
import time

import numpy as np
import torch

from neuroevolution.algorithms import Algorithm, make_searcher
from neuroevolution.evaluate import DEFAULT_MAP, DEFAULT_OPPONENT, GameProblem, make_opponent
from neuroevolution.network import DEFAULT_HIDDEN, ObsNetwork, network_from_params, save_network


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exp-name", default="evo", help="Name used in the run folder")
    parser.add_argument("--seed", type=int, default=1, help="Seeds evolution. Games against a random bot still vary")
    parser.add_argument("--runs-dir", default="runs", help="Where run folders are written")
    parser.add_argument("--algorithm", type=Algorithm, choices=list(Algorithm), default=Algorithm.GA,
                        help="The search algorithm. " + "; ".join(f"{a}: {a.description}" for a in Algorithm))
    parser.add_argument("--population", type=int, default=20, help="Networks per generation")
    parser.add_argument("--generations", type=int, default=20)
    parser.add_argument("--stdev-init", type=float, default=0.1, help="Initial spread of the search around its centre (ga, cosyne: mutation size)")
    parser.add_argument("--filters", type=int, default=4, help="Convolution filters; 16 hidden-layer inputs per filter")
    parser.add_argument("--hidden", type=int, nargs="*", default=list(DEFAULT_HIDDEN),
                        help="Hidden layer sizes in order, e.g. --hidden 32 32 32 (none given = no hidden layer)")
    parser.add_argument("--opponents", nargs="+", default=[DEFAULT_OPPONENT],
                        help="Opponents every network plays: \"random\" (Python RandomAgent) or microrts_ai bot names")
    parser.add_argument("--opponent-weights", type=float, nargs="+", default=None,
                        help="How much each opponent's games count toward fitness, one per opponent, e.g. 0.8 0.1 0.1 "
                             "(default: equal)")
    parser.add_argument("--maps", nargs="+", default=[DEFAULT_MAP], help="8x8 maps every network plays on")
    parser.add_argument("--max-steps", type=int, default=2000, help="Step limit per game")
    parser.add_argument("--num-workers", type=int, default=20,
                        help="Processes playing games in parallel, each with its own JVM (0 = play in this process)")
    return parser.parse_args()


class TrainingLog:
    """After each generation: print its fitness, add it to history.csv, save any new best network and the centre
    (for algorithms that have one)."""

    def __init__(self, run_dir, network_config):
        self.network_config = network_config
        self.best_path = os.path.join(run_dir, "best_network.pt")
        self.center_path = os.path.join(run_dir, "center_network.pt")
        self.history_path = os.path.join(run_dir, "history.csv")
        self.best_fitness = float("-inf")
        with open(self.history_path, "w", newline="") as f:
            csv.writer(f).writerow(["generation", "best_fitness", "avg_fitness", "seconds"])

    def record(self, generation, searcher, seconds):
        status = searcher.status
        best_fitness, avg_fitness = float(status["pop_best_eval"]), float(status["mean_eval"])
        print(f"generation {generation}: best {best_fitness:.3f}, average {avg_fitness:.3f}, {seconds:.0f}s", flush=True)
        with open(self.history_path, "a", newline="") as f:
            csv.writer(f).writerow([generation, best_fitness, avg_fitness, round(seconds, 1)])
        if best_fitness > self.best_fitness:
            self.best_fitness = best_fitness
            params = status["pop_best"].values.detach().cpu().numpy()
            save_network(network_from_params(self.network_config, params), self.best_path, fitness=best_fitness)
        if "center" in status:  # Where the search distribution now sits; not yet scored
            center = status["center"].detach().cpu().numpy()
            save_network(network_from_params(self.network_config, center), self.center_path)


def main():
    args = parse_args()
    for name in args.opponents:
        make_opponent(name)  # Stop on a misspelled opponent now, not after the workers have started
    if args.opponent_weights is not None and (len(args.opponent_weights) != len(args.opponents)
                                              or min(args.opponent_weights) < 0 or sum(args.opponent_weights) <= 0):
        sys.exit("--opponent-weights needs one non-negative weight per opponent, with a positive total.")
    run_dir = os.path.join(args.runs_dir, f"{args.exp_name}__{args.seed}__{int(time.time())}")
    os.makedirs(run_dir)
    with open(os.path.join(run_dir, "args.json"), "w") as f:  # Every setting the run used
        json.dump(vars(args), f, indent=2)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    network = ObsNetwork(filters=args.filters, hidden=args.hidden)  # PyTorch's own initial weights are the start point
    center = network.get_params()
    problem = GameProblem(network.config, args.opponents, args.maps, args.max_steps, args.num_workers,
                          init_center=center, init_stdev=args.stdev_init, seed=args.seed,
                          opponent_weights=args.opponent_weights)
    log = TrainingLog(run_dir, network.config)
    print(f"{network.num_params()} weights, {args.algorithm}", flush=True)
    try:
        searcher = make_searcher(args.algorithm, problem, args.population, args.stdev_init, torch.as_tensor(center))
        for generation in range(1, args.generations + 1):
            start = time.monotonic()
            searcher.step()
            log.record(generation, searcher, time.monotonic() - start)
    finally:
        problem.close()
    print(f"Best fitness {log.best_fitness:.3f}, saved to {log.best_path}")


if __name__ == "__main__":
    main()
    if sys.platform == "darwin":  # On macOS, shutting down the JVM at exit can hang
        sys.stdout.flush()
        os._exit(0)
