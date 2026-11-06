"""Evolve ObsNeatNetwork genomes with NEAT by playing them against opponents. Run from the repository root:

    .venv/Scripts/python -m neuroevolution.train --population 20 --generations 20

Writes the settings (args.json), each generation's fitness (history.csv) and the fittest genome seen so far
(best_genome.pkl) to runs/<run name>/. Play the result with neuroevolution.play.
"""
import argparse
import csv
import json
import os
import random
import sys
import time

import numpy as np
import tensorflow as tf
from nevopy.callbacks import Callback
from nevopy.neat.population import NeatPopulation

from neuroevolution.evaluate import DEFAULT_MAP, DEFAULT_OPPONENT, GameScheduler, fitness_function, make_opponent
from neuroevolution.network import ObsNeatNetwork, save_genome


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exp-name", default="neat", help="Name used in the run folder")
    parser.add_argument("--seed", type=int, default=1, help="Seeds evolution. Games against a random bot still vary")
    parser.add_argument("--runs-dir", default="runs", help="Where run folders are written")
    parser.add_argument("--population", type=int, default=20, help="Genomes per generation")
    parser.add_argument("--generations", type=int, default=20)
    parser.add_argument("--filters", type=int, default=4, help="Convolution filters; NEAT gets 16 inputs per filter")
    parser.add_argument("--opponents", nargs="+", default=[DEFAULT_OPPONENT],
                        help="Opponents every genome plays: \"random\" (Python RandomAgent) or microrts_ai bot names")
    parser.add_argument("--maps", nargs="+", default=[DEFAULT_MAP], help="16x16 maps every genome plays on")
    parser.add_argument("--max-steps", type=int, default=2000, help="Step limit per game")
    parser.add_argument("--num-workers", type=int, default=20,
                        help="Processes playing games in parallel, each with its own JVM (0 = play in this process)")
    return parser.parse_args()


class TrainingLog(Callback):
    """After each generation is scored: print its fitness, add it to history.csv, and save any new best genome.

    The best genome must be saved here. Once evolve() has finished, the population holds offspring that haven't been
    scored, so population.fittest() no longer means anything.
    """

    def __init__(self, run_dir):
        super().__init__()
        self.best_path = os.path.join(run_dir, "best_genome.pkl")
        self.history_path = os.path.join(run_dir, "history.csv")
        self.best_fitness = float("-inf")
        self.generation = 0
        self.start = time.monotonic()
        with open(self.history_path, "w", newline="") as f:
            csv.writer(f).writerow(["generation", "best_fitness", "avg_fitness", "max_hidden_nodes", "seconds"])

    def on_generation_start(self, current_generation, max_generations, **kwargs):
        self.generation = current_generation
        self.start = time.monotonic()

    def on_fitness_calculated(self, best_fitness, avg_fitness, **kwargs):
        seconds = time.monotonic() - self.start
        hidden = kwargs.get("max_hidden_nodes", 0)
        print(f"generation {self.generation}: best {best_fitness:.3f}, average {avg_fitness:.3f}, "
              f"hidden nodes {hidden}, {seconds:.0f}s", flush=True)
        with open(self.history_path, "a", newline="") as f:
            csv.writer(f).writerow([self.generation, best_fitness, avg_fitness, hidden, round(seconds, 1)])
        if best_fitness > self.best_fitness:
            self.best_fitness = best_fitness
            save_genome(self.population.fittest(), self.best_path)


def main():
    args = parse_args()
    for name in args.opponents:
        make_opponent(name)  # Stop on a misspelled opponent now, not after the workers have started
    run_dir = os.path.join(args.runs_dir, f"{args.exp_name}__{args.seed}__{int(time.time())}")
    os.makedirs(run_dir)
    with open(os.path.join(run_dir, "args.json"), "w") as f:  # Every setting the run used
        json.dump(vars(args), f, indent=2)

    random.seed(args.seed)
    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)

    scheduler = GameScheduler(args.num_workers)
    log = TrainingLog(run_dir)
    try:
        population = NeatPopulation(size=args.population, base_genome=ObsNeatNetwork(filters=args.filters).genome,
                                    processing_scheduler=scheduler)
        population.evolve(generations=args.generations, callbacks=[log], verbose=0,
                          fitness_function=fitness_function(args.opponents, args.maps, args.max_steps))
    finally:
        scheduler.close()
    print(f"Best fitness {log.best_fitness:.3f}, saved to {log.best_path}")


if __name__ == "__main__":
    main()
    if sys.platform == "darwin":  # On macOS, shutting down the JVM at exit can hang
        sys.stdout.flush()
        os._exit(0)
