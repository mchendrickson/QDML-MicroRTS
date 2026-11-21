"""Evolve ObsNetwork weights with EvoTorch by playing them against opponents. Run from the repository root:

    .venv/Scripts/python -m neuroevolution.train --population 20 --generations 20

Writes the settings (args.json), each generation's fitness (history.csv), the fittest network seen so far
(best_network.pt) and, for distribution-based algorithms, the current centre (center_network.pt) to runs/<run name>/. Play the
result with neuroevolution.play.

With --algorithm map-elites, it also writes the grid: every cell's elite network to elites/, and archive.csv listing
each filled cell's bins, metric scores and fitness.
"""
import argparse
import csv
import glob
import json
import os
import random
import sys
import time

import numpy as np
import torch

from neuroevolution.algorithms import Algorithm, bin_edges, cell_bins, make_searcher
from neuroevolution.evaluate import (DEFAULT_MAPS, DEFAULT_OPPONENT, SELF_PLAY, GameProblem, all_metric_names,
                                     make_metric, make_opponent)
from neuroevolution.network import DEFAULT_HIDDEN, ObsNetwork, network_from_params, save_network


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exp-name", default="evo", help="Name used in the run folder")
    parser.add_argument("--seed", type=int, default=1, help="Seeds evolution. Games against a random bot still vary")
    parser.add_argument("--runs-dir", default="runs", help="Where run folders are written")
    parser.add_argument("--algorithm", type=Algorithm, choices=list(Algorithm), default=Algorithm.GA,
                        help="The search algorithm. " + "; ".join(f"{a}: {a.description}" for a in Algorithm))
    parser.add_argument("--population", type=int, default=20, help="Networks per generation (not map-elites)")
    parser.add_argument("--generations", type=int, default=20)
    parser.add_argument("--stdev-init", type=float, default=0.1, help="Initial spread of the search around its centre (ga, cosyne: mutation size)")
    parser.add_argument("--filters", type=int, default=4, help="Convolution filters; 16 hidden-layer inputs per filter")
    parser.add_argument("--hidden", type=int, nargs="*", default=list(DEFAULT_HIDDEN),
                        help="Hidden layer sizes in order, e.g. --hidden 32 32 32 (none given = no hidden layer)")
    parser.add_argument("--opponents", nargs="+", default=[DEFAULT_OPPONENT],
                        help="Opponents every network plays: \"random\" (Python RandomAgent), microrts_ai bot names, or "
                             f"\"{SELF_PLAY}\" (self-play: a network from the current elites, see --self-play-top)")
    parser.add_argument("--self-play-top", type=float, default=0.0,
                        help=f"With --opponents {SELF_PLAY}: the fraction of networks, fittest first, that make up the "
                             "self-play pool, e.g. 0.2 for the top 20%% (default 0: only the single fittest network)")
    parser.add_argument("--opponent-weights", type=float, nargs="+", default=None,
                        help="How much each opponent's games count toward fitness, one per opponent, e.g. 0.8 0.1 0.1 "
                             "(default: equal)")
    parser.add_argument("--maps", nargs="+", default=DEFAULT_MAPS, help="8x8 maps every network plays on")
    parser.add_argument("--max-steps", type=int, default=2000, help="Step limit per game")
    parser.add_argument("--metrics", nargs="*", default=None,
                        help="map-elites: the diversity metrics in diversity/example_metrics.py that make the grid's axes "
                             "(default, or --metrics with no names: every metric there)")
    parser.add_argument("--bins", type=int, default=5,
                        help="map-elites: bins per metric; the grid has bins ** (number of metrics) cells")
    parser.add_argument("--num-workers", type=int, default=20,
                        help="Processes playing games in parallel, each with its own JVM (0 = play in this process)")
    parser.add_argument("--wandb", action="store_true", help="Also log the run to Weights & Biases")
    parser.add_argument("--wandb-project", default="qdml-microrts-neuroevolution")
    parser.add_argument("--wandb-entity", default=None, help="W&B team or user (default: your default entity)")
    return parser.parse_args()


class TrainingLog:
    """After each generation: print its fitness, add it to history.csv, save any new best network and the centre
    (for algorithms that have one).

    For MAP-Elites, pass metric_names and num_bins: the fitness is then the elites' (only filled cells count), history.csv
    also gets how many cells are filled and the QD score (the sum of the elites' fitness), and the grid is saved to
    elites/ and archive.csv.
    """

    def __init__(self, run_dir, network_config, wandb_run=None, metric_names=None, num_bins=None):
        self.network_config = network_config
        self.wandb_run = wandb_run  # Also log each generation here, if given
        self.metric_names, self.num_bins = metric_names, num_bins
        self.best_path = os.path.join(run_dir, "best_network.pt")
        self.center_path = os.path.join(run_dir, "center_network.pt")
        self.history_path = os.path.join(run_dir, "history.csv")
        self.elites_dir = os.path.join(run_dir, "elites")
        self.archive_path = os.path.join(run_dir, "archive.csv")
        self.best_fitness = float("-inf")
        columns = ["generation", "best_fitness", "avg_fitness", "seconds"]
        if self.metric_names:
            columns += ["cells_filled", "qd_score"]
            os.makedirs(self.elites_dir)
        with open(self.history_path, "w", newline="") as f:
            csv.writer(f).writerow(columns)

    @property
    def saved_paths(self):
        """Every file this log writes, for uploading at the end of the run."""
        return ([self.best_path, self.center_path, self.history_path, self.archive_path]
                + glob.glob(os.path.join(self.elites_dir, "*.pt")))

    def record(self, generation, searcher, seconds):
        status = searcher.status
        stats = {}
        if self.metric_names:
            # Only filled cells hold an elite; the rest hold leftovers that don't fit them
            filled = searcher.filled.cpu().numpy()
            fitnesses = searcher.population.evals[:, 0].detach().cpu().numpy()
            best = int(np.flatnonzero(filled)[np.argmax(fitnesses[filled])])
            best_fitness, avg_fitness = float(fitnesses[best]), float(fitnesses[filled].mean())
            best_params = searcher.population.values[best].detach().cpu().numpy()
            stats = {"cells_filled": int(filled.sum()), "qd_score": float(fitnesses[filled].sum())}
            extra = f", {stats['cells_filled']}/{len(filled)} cells, QD score {stats['qd_score']:.2f}"
        else:
            best_fitness, avg_fitness = float(status["pop_best_eval"]), float(status["mean_eval"])
            best_params = status["pop_best"].values.detach().cpu().numpy()
            extra = ""
        print(f"generation {generation}: best {best_fitness:.3f}, average {avg_fitness:.3f}{extra}, {seconds:.0f}s",
              flush=True)
        with open(self.history_path, "a", newline="") as f:
            csv.writer(f).writerow([generation, best_fitness, avg_fitness, round(seconds, 1)] + list(stats.values()))
        if best_fitness > self.best_fitness:
            self.best_fitness = best_fitness
            save_network(network_from_params(self.network_config, best_params), self.best_path, fitness=best_fitness)
        if "center" in status:  # Where the search distribution now sits; not yet scored
            center = status["center"].detach().cpu().numpy()
            save_network(network_from_params(self.network_config, center), self.center_path)
        if self.metric_names:
            self.save_archive(searcher)
        if self.wandb_run is not None:
            self.wandb_run.log({"best_fitness": best_fitness, "avg_fitness": avg_fitness,
                                "best_fitness_so_far": self.best_fitness, "seconds": seconds, **stats}, step=generation)

    def save_archive(self, searcher):
        """Save each filled cell's elite as elites/cell_<bin per metric>.pt, and list them in archive.csv."""
        filled = searcher.filled.cpu().numpy()
        values = searcher.population.values.detach().cpu().numpy()
        evals = searcher.population.evals.detach().cpu().numpy()  # Column 0 the fitness, then one per metric
        edges = bin_edges(self.num_bins).tolist()
        rows, kept = [], set()
        for cell in np.flatnonzero(filled):
            bins = cell_bins(int(cell), len(self.metric_names), self.num_bins)
            path = os.path.join(self.elites_dir, "cell_" + "_".join(map(str, bins)) + ".pt")
            save_network(network_from_params(self.network_config, values[cell]), path, fitness=float(evals[cell, 0]))
            kept.add(os.path.normcase(os.path.abspath(path)))
            rows.append([int(cell), os.path.relpath(path, os.path.dirname(self.archive_path)), float(evals[cell, 0])]
                        + [f"{edges[b]:.2f} to {edges[b + 1]:.2f}" for b in bins] + evals[cell, 1:].tolist())
        for path in glob.glob(os.path.join(self.elites_dir, "*.pt")):  # Cells don't empty, but stay in step anyway
            if os.path.normcase(os.path.abspath(path)) not in kept:
                os.remove(path)
        with open(self.archive_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["cell", "network", "fitness"] + [f"{m}_bin" for m in self.metric_names]
                            + list(self.metric_names))
            writer.writerows(rows)


def self_play_pool(searcher, top_fraction, map_elites):
    """The weights of the fittest top_fraction of the searcher's networks (at least one), fittest first.

    For MAP-Elites, only filled cells count. For the other algorithms it's the latest generation's population.
    """
    values = searcher.population.values.detach().cpu().numpy()
    fitnesses = searcher.population.evals[:, 0].detach().cpu().numpy()
    candidates = np.flatnonzero(searcher.filled.cpu().numpy()) if map_elites else np.arange(len(values))
    ranked = candidates[np.argsort(-fitnesses[candidates])]  # Fittest first
    count = max(1, int(round(top_fraction * len(ranked))))
    return [values[k] for k in ranked[:count]]


def validate_args(args):
    """Check the settings before anything starts, exiting with a message on a bad one. With map-elites and no
    --metrics, fills in every metric."""
    if not 0.0 <= args.self_play_top <= 1.0:
        sys.exit("--self-play-top must be between 0 and 1.")
    for name in args.opponents:
        make_opponent(name)  # Stop on a misspelled opponent now, not after the workers have started
    if args.opponent_weights is not None and (len(args.opponent_weights) != len(args.opponents)
                                              or min(args.opponent_weights) < 0 or sum(args.opponent_weights) <= 0):
        sys.exit("--opponent-weights needs one non-negative weight per opponent, with a positive total.")
    if args.algorithm is Algorithm.MAP_ELITES:
        if not args.metrics:  # Left out, or given with no names
            args.metrics = all_metric_names()
        for name in args.metrics:
            make_metric(name)  # Stop on a misspelled metric now too
        if args.bins < 1:
            sys.exit("--bins must be at least 1.")


def make_run_dir(args):
    """Create the run folder, save every setting to its args.json, and return (run name, run folder)."""
    run_name = f"{args.exp_name}__{args.seed}__{int(time.time())}"
    run_dir = os.path.join(args.runs_dir, run_name)
    os.makedirs(run_dir)
    with open(os.path.join(run_dir, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)
    return run_name, run_dir


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def start_wandb(args, run_name, run_dir, network):
    """The Weights & Biases run with --wandb, else None. Call before the workers start, so a failed login doesn't leave
    them running."""
    if not args.wandb:
        return None
    import wandb  # Only needed with --wandb
    return wandb.init(project=args.wandb_project, entity=args.wandb_entity, name=run_name, dir=run_dir,
                      config={**vars(args), "algorithm": str(args.algorithm), "num_params": network.num_params()})


def finish_wandb(wandb_run, log, run_dir):
    """Upload the networks and history to the W&B run (if any) and close it."""
    if wandb_run is None:
        return
    for path in log.saved_paths:
        if os.path.exists(path):
            wandb_run.save(path, base_path=run_dir, policy="now")  # Keep the networks with the W&B run
    wandb_run.finish()


def evolve(args, searcher, problem, log, map_elites):
    """Run every generation, logging each one and, with self-play, handing its elites to the next as opponents."""
    for generation in range(1, args.generations + 1):
        start = time.monotonic()
        searcher.step()
        log.record(generation, searcher, time.monotonic() - start)
        if problem.self_play:  # The next generation plays this one's elites
            problem.set_self_play_pool(self_play_pool(searcher, args.self_play_top, map_elites))


def main():
    args = parse_args()
    validate_args(args)
    map_elites = args.algorithm is Algorithm.MAP_ELITES
    metric_names = args.metrics if map_elites else None
    run_name, run_dir = make_run_dir(args)
    seed_everything(args.seed)

    network = ObsNetwork(filters=args.filters, hidden=args.hidden)  # PyTorch's own initial weights are the start point
    center = network.get_params()
    wandb_run = start_wandb(args, run_name, run_dir, network)
    problem = GameProblem(network.config, args.opponents, args.maps, args.max_steps, args.num_workers,
                          init_center=center, init_stdev=args.stdev_init, seed=args.seed,
                          opponent_weights=args.opponent_weights, metric_names=metric_names or ())
    log = TrainingLog(run_dir, network.config, wandb_run, metric_names=metric_names, num_bins=args.bins)
    grid = f", {args.bins ** len(args.metrics)} cells over {', '.join(args.metrics)}" if map_elites else ""
    print(f"{network.num_params()} weights, {args.algorithm}{grid}", flush=True)
    try:
        searcher = make_searcher(args.algorithm, problem, args.population, args.stdev_init, torch.as_tensor(center),
                                 num_bins=args.bins)
        evolve(args, searcher, problem, log, map_elites)
    finally:
        problem.close()
        finish_wandb(wandb_run, log, run_dir)
    print(f"Best fitness {log.best_fitness:.3f}, saved to {log.best_path}")


if __name__ == "__main__":
    main()
    if sys.platform == "darwin":  # On macOS, shutting down the JVM at exit can hang
        sys.stdout.flush()
        os._exit(0)
