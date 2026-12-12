"""Evolve a grid of GridObsNetwork play styles with MAP-Elites (EvoTorch), playing them against opponents. Run from the
repository root:

    .venv/Scripts/python -m neuroevolution.train --metrics HeavyVsLight WorkersVsCombatants --bins 5 --generations 20

Add --map-size 16 to train on the 16x16 maps instead of the 8x8 ones. To continue a stopped run, or run one for longer:

    .venv/Scripts/python -m neuroevolution.train --resume neuroevolution/runs/<run name> --generations 300

MAP-Elites splits the range of each diversity metric into bins, making a grid of cells. Every generation, children are
bred from the cells' networks with the genetic algorithm's operators (tournament selection, simulated binary crossover,
Gaussian mutation), --children of them, the children play, and each child is offered to the cell its metric scores fall in:
it takes the cell if the cell is empty or it is fitter than the network there.

Writes the settings (args.json), each generation's fitness (history.csv), the fittest network seen so far
(best_network.pt), every cell's elite network (elites/) and archive.csv, listing each filled cell's bins, metric scores
and fitness, to neuroevolution/runs/<run name>/. Play a result with neuroevolution.play.
"""
import argparse
import csv
import glob
import json
import os
import random
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np
import torch
from evotorch.algorithms import MAPElites
from evotorch.operators import GaussianMutation, SimulatedBinaryCrossOver

from neuroevolution.evaluate import (DEFAULT_MAP_SIZE, DEFAULT_OPPONENTS, MAPS, SELF_PLAY, GameProblem,
                                     all_metric_names, make_metric, make_opponent, map_size)
from neuroevolution.network import (DEFAULT_FILTERS, PACKAGE_DIR, GridObsNetwork, load_network, network_from_params,
                                    save_network)

DEFAULT_GENERATIONS = 50


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exp-name", default="evoV3", help="Name used in the run folder")
    parser.add_argument("--seed", type=int, default=1, help="Seeds evolution. Games against a random bot still vary")
    parser.add_argument("--runs-dir", default=os.path.join(PACKAGE_DIR, "runs"),
                        help="Where run folders are written (default: neuroevolution/runs, wherever training is started)")
    parser.add_argument("--generations", type=int, default=None,
                        help=f"The last generation to run (default: {DEFAULT_GENERATIONS}; with --resume, the resumed "
                             "run's own, so a stopped run finishes)")
    parser.add_argument("--resume", default=None, metavar="RUN_DIR",
                        help="Continue a run folder from its last finished generation, with its own settings "
                             "(args.json). Only --generations and --num-workers come from this command")
    parser.add_argument("--children", type=int, default=24,
                        help="Children bred and scored per generation; must be even. A multiple of --num-workers keeps "
                             "every worker busy (generation 1 also scores one starting network per cell)")
    parser.add_argument("--stdev-init", type=float, default=0.05,
                        help="Mutation size: the standard deviation of the Gaussian noise added to each child's weights "
                             "(starting networks are independent PyTorch initializations, so this doesn't affect them)")
    parser.add_argument("--tournament-size", type=int, default=1,
                        help="Each parent is the fittest of this many elites drawn at random from the filled cells "
                             "(1 = uniform, as in standard MAP-Elites; higher = fitter parents, less exploration)")
    parser.add_argument("--crossover-eta", type=float, default=8.0,
                        help="Simulated binary crossover's eta: higher keeps children closer to their parents")
    parser.add_argument("--filters", type=int, default=DEFAULT_FILTERS,
                        help="Channels in each 3x3 convolution layer (the 1x1 output layer always has 78)")
    parser.add_argument("--opponents", nargs="+", default=list(DEFAULT_OPPONENTS),
                        help="Opponents every network plays: \"random\" (Python RandomAgent), microrts_ai bot names, or "
                             f"\"{SELF_PLAY}\" (self-play: a network from the self-play pool, see --self-play-min). "
                             f"Default: {' '.join(DEFAULT_OPPONENTS)}")
    parser.add_argument("--self-play-min", type=int, default=10,
                        help=f"With --opponents {SELF_PLAY}: the self-play pool is every elite with positive fitness, "
                             "topped up to at least this many networks with generation 1's random starting networks")
    parser.add_argument("--opponent-weights", type=float, nargs="+", default=None,
                        help="How much each opponent's games count toward fitness, one per opponent, e.g. 0.8 0.1 0.1 "
                             "(default: equal)")
    parser.add_argument("--map-size", type=int, choices=sorted(MAPS), default=DEFAULT_MAP_SIZE,
                        help="Train on 8x8 or 16x16 maps: picks the built-in map set (default: 8). --maps must match it")
    parser.add_argument("--maps", nargs="+", default=None,
                        help="Maps networks play on, all --map-size x --map-size "
                             "(default: the 11 built-in basesWorkers maps of that size)")
    parser.add_argument("--maps-per-network", type=int, default=0,
                        help="How many of --maps each network plays, picked at random per network (0, or more than there "
                             "are maps: all of them)")
    parser.add_argument("--max-steps", type=int, default=2000, help="Step limit per game")
    parser.add_argument("--metrics", nargs="*", default=None,
                        help="The diversity metrics in diversity/diversity_metrics.py that make the grid's axes "
                             "(default, or --metrics with no names: every metric there)")
    parser.add_argument("--bins", type=int, default=3, help="Bins per metric; the grid has bins ** (number of metrics) cells")
    parser.add_argument("--num-workers", type=int, default=24,
                        help="Processes playing games in parallel, each with its own JVM (0 = play in this process)")
    parser.add_argument("--wandb", action="store_true", help="Also log the run to Weights & Biases")
    parser.add_argument("--wandb-project", default="qdml-microrts-neuroevolution")
    parser.add_argument("--wandb-entity", default=None, help="W&B team or user (default: your default entity)")
    return parser.parse_args()


def bin_edges(num_bins):
    """Edges splitting [-1, 1], the range of every diversity metric, into num_bins equal bins."""
    return torch.linspace(-1.0, 1.0, num_bins + 1)


def make_feature_grid(num_metrics, num_bins):
    """The MAP-Elites grid: tensor (num_bins ** num_metrics, num_metrics, 2) of each cell's [lower, upper] bound per
    metric. Cells are in row-major order of their bins: cell index = sum of bin[m] * num_bins ** (num_metrics - 1 - m).

    EvoTorch counts a score on a bound as inside the cell, so each upper bound is moved just below the next bin's lower
    bound: otherwise a score on an edge (0, from a metric with nothing to count, is common) would fill two cells.
    """
    edges = bin_edges(num_bins)
    upper = torch.nextafter(edges[1:], torch.tensor(float("-inf")))
    upper[-1] = 1.0  # The top bin includes 1
    bins = torch.stack([edges[:-1], upper], dim=1)  # (num_bins, 2)
    index = torch.cartesian_prod(*[torch.arange(num_bins)] * num_metrics).reshape(-1, num_metrics)
    return bins[index]  # (cells, num_metrics, 2)


def cell_bins(cell, num_metrics, num_bins):
    """The bin of each metric for a cell index of make_feature_grid, as a tuple."""
    bins = []
    for _ in range(num_metrics):
        cell, b = divmod(cell, num_bins)
        bins.append(b)
    return tuple(reversed(bins))


class FilledCellsCrossOver(SimulatedBinaryCrossOver):
    """Simulated binary crossover whose tournaments only draw parents from MAP-Elites' filled cells.

    EvoTorch's MAPElites keeps a network in every cell: an empty cell holds a copy of the population's first network
    with that network's real fitness, and its tournaments draw from all of them. With few cells filled, most parents
    would be that one copy. Set searcher once the MAPElites exists; until a cell is filled (generation 1's breeding),
    tournaments draw from the whole population, the scored starting networks.
    """
    searcher = None

    def _do(self, batch):
        if self.searcher is not None:
            filled = self.searcher.filled.as_subclass(torch.Tensor).nonzero().flatten()
            if len(filled) > 0:
                batch = batch[filled]
        return super()._do(batch)


def make_searcher(problem, num_bins, mutation_stdev, num_children, tournament_size, crossover_eta):
    """MAP-Elites over problem.metric_names, num_bins bins each, breeding num_children children (an even number) per
    generation with the GA's operators. Parents come from the filled cells only (FilledCellsCrossOver).

    re_evaluate=False: each elite keeps the score it won its cell with, so a generation costs num_children networks'
    games. Generation 1 also scores the starting networks, one per cell, each a freshly initialized network from
    GameProblem._fill.
    """
    grid = make_feature_grid(len(problem.metric_names), num_bins)
    crossover = FilledCellsCrossOver(problem, tournament_size=tournament_size, eta=crossover_eta,
                                     num_children=num_children)
    searcher = MAPElites(problem, feature_grid=grid, re_evaluate=False, operators=[
        crossover,
        GaussianMutation(problem, stdev=mutation_stdev),
    ])
    crossover.searcher = searcher
    return searcher


def filled_elites(searcher):
    """(cell indices of the filled cells, all cells' weights, all cells' evals). Evals column 0 is the fitness, then one
    column per metric. Unfilled cells hold leftovers that don't fit them, so only the filled indices count."""
    filled = np.flatnonzero(searcher.filled.cpu().numpy())
    values = searcher.population.values.detach().cpu().numpy()
    evals = searcher.population.evals.detach().cpu().numpy()
    return filled, values, evals


class TrainingLog:
    """After each generation: print its fitness, add it to history.csv, save any new best network, and save the grid to
    elites/ and archive.csv. Fitness is the elites' (filled cells only); history.csv also gets how many cells are filled
    and the QD score, the sum of the elites' fitness. With resume=True, the run folder's files already exist, and
    history.csv is added to rather than started over.
    """

    def __init__(self, run_dir, network_config, metric_names, num_bins, problem, wandb_run=None, resume=False):
        self.network_config = network_config
        self.problem = problem  # Holds each elite's record against the scripted bots
        self.metric_names, self.num_bins = metric_names, num_bins
        self.wandb_run = wandb_run  # Also log each generation here, if given
        self.best_path = os.path.join(run_dir, "best_network.pt")
        self.history_path = os.path.join(run_dir, "history.csv")
        self.elites_dir = os.path.join(run_dir, "elites")
        self.archive_path = os.path.join(run_dir, "archive.csv")
        self.best_fitness = float("-inf")
        os.makedirs(self.elites_dir, exist_ok=resume)
        if not resume:
            with open(self.history_path, "w", newline="") as f:
                csv.writer(f).writerow(["generation", "best_fitness", "avg_fitness", "seconds", "cells_filled",
                                        "qd_score"])

    @property
    def saved_paths(self):
        """Every file this log writes, for uploading at the end of the run."""
        return [self.best_path, self.history_path, self.archive_path] + glob.glob(os.path.join(self.elites_dir, "*.pt"))

    def record(self, generation, searcher, seconds):
        filled, values, evals = filled_elites(searcher)
        fitnesses = evals[filled, 0]
        best = filled[np.argmax(fitnesses)]
        best_fitness, avg_fitness = float(evals[best, 0]), float(fitnesses.mean())
        stats = {"cells_filled": len(filled), "qd_score": float(fitnesses.sum())}
        print(f"generation {generation}: best {best_fitness:.3f}, average {avg_fitness:.3f}, "
              f"{stats['cells_filled']}/{len(values)} cells, QD score {stats['qd_score']:.2f}, {seconds:.0f}s",
              flush=True)
        with open(self.history_path, "a", newline="") as f:
            csv.writer(f).writerow([generation, best_fitness, avg_fitness, round(seconds, 1)] + list(stats.values()))
        if best_fitness > self.best_fitness:
            self.best_fitness = best_fitness
            save_network(network_from_params(self.network_config, values[best]), self.best_path, fitness=best_fitness)
        self.save_archive(searcher)
        if self.wandb_run is not None:
            self.wandb_run.log({"best_fitness": best_fitness, "avg_fitness": avg_fitness,
                                "best_fitness_so_far": self.best_fitness, "seconds": seconds, **stats}, step=generation)

    def save_archive(self, searcher):
        """Save each filled cell's elite as elites/cell_<bin per metric>.pt, and list them in archive.csv.

        Besides each cell's bins, metric scores and fitness, archive.csv says whether its elite beat any scripted bot
        (beat_scripted_bot) and which ones, as games won out of games played (bots_beaten, e.g. "lightRushAI 1/2").
        """
        filled, values, evals = filled_elites(searcher)
        self.problem.keep_bot_records([values[cell] for cell in filled])
        games_per_bot = self.problem.maps_per_network
        edges = bin_edges(self.num_bins).tolist()
        rows, kept = [], set()
        for cell in filled:
            bins = cell_bins(int(cell), len(self.metric_names), self.num_bins)
            path = os.path.join(self.elites_dir, "cell_" + "_".join(map(str, bins)) + ".pt")
            save_network(network_from_params(self.network_config, values[cell]), path, fitness=float(evals[cell, 0]))
            kept.add(os.path.normcase(os.path.abspath(path)))
            rows.append([int(cell), os.path.relpath(path, os.path.dirname(self.archive_path)), float(evals[cell, 0])]
                        + [f"{edges[b]:.2f} to {edges[b + 1]:.2f}" for b in bins] + evals[cell, 1:].tolist()
                        + bot_columns(self.problem.bot_record(values[cell]), games_per_bot))
        for path in glob.glob(os.path.join(self.elites_dir, "*.pt")):  # Cells don't empty, but stay in step anyway
            if os.path.normcase(os.path.abspath(path)) not in kept:
                os.remove(path)
        with open(self.archive_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["cell", "network", "fitness"] + [f"{m}_bin" for m in self.metric_names]
                            + list(self.metric_names) + ["beat_scripted_bot", "bots_beaten"])
            writer.writerows(rows)


def bot_columns(wins, games_per_bot):
    """archive.csv's [beat_scripted_bot, bots_beaten] for one elite's {scripted opponent: games won} (blank if
    unknown): "yes"/"no", and each beaten bot as "name won/played", separated by "; "."""
    if wins is None:
        return ["", ""]
    beaten = [f"{name} {won}/{games_per_bot}" for name, won in wins.items() if won > 0]
    return ["yes" if beaten else "no", "; ".join(beaten)]


def self_play_pool(searcher, minimum, starting_networks, rng):
    """The weights of every filled cell's elite with positive fitness, topped up to at least minimum networks (when
    there are enough) with starting_networks, generation 1's random starting networks, picked at random by rng without
    repeats. Before any cell is filled, the pool is just minimum starting networks."""
    filled, values, evals = filled_elites(searcher)
    pool = [values[k] for k in filled if evals[k, 0] > 0]
    missing = min(minimum - len(pool), len(starting_networks))
    if missing > 0:
        pool += [starting_networks[k] for k in rng.choice(len(starting_networks), size=missing, replace=False)]
    return pool


def load_archive(searcher, problem, run_dir, metric_names, opponents):
    """Put a run's saved elites (elites/ and archive.csv) back into a new searcher, so its next step breeds from them
    as the run's would have. Returns how many cells were filled.

    Each elite keeps the fitness and metric scores it was saved with, as with re_evaluate=False, and its record against
    the scripted bots goes back into problem so archive.csv keeps it. Empty cells get a copy of one elite, as EvoTorch's
    own empty cells do: its metric scores are outside their bounds, so they stay empty. This sets two of EvoTorch's
    private attributes (_filled and _first_iter), so check them if EvoTorch is upgraded.
    """
    with open(os.path.join(run_dir, "archive.csv"), newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        sys.exit(f"{run_dir}/archive.csv has no elites to resume from.")
    scripted = [name for name in opponents if name != SELF_PLAY]
    values = searcher.population.values.detach().clone()
    evals = torch.zeros(len(values), 1 + len(metric_names), dtype=values.dtype)
    filled = torch.zeros(len(values), dtype=torch.bool)
    for row in rows:
        cell = int(row["cell"])
        params = load_network(os.path.join(run_dir, row["network"])).get_params()
        values[cell] = torch.as_tensor(params, dtype=values.dtype)
        evals[cell] = torch.tensor([float(row["fitness"])] + [float(row[m]) for m in metric_names])
        filled[cell] = True
        if row["beat_scripted_bot"]:  # Blank if the record wasn't known when it was saved
            won = {name: int(record.split("/")[0]) for name, record in
                   (part.rsplit(" ", 1) for part in row["bots_beaten"].split("; ") if part)}
            problem.bot_wins[params.tobytes()] = {name: won.get(name, 0) for name in scripted}
    first = filled.nonzero()[0, 0]
    values[~filled], evals[~filled] = values[first].clone(), evals[first].clone()
    searcher.population.access_values(keep_evals=True)[:] = values
    searcher.population.access_evals()[:] = evals
    searcher._filled[:] = filled
    searcher._first_iter = False  # Otherwise EvoTorch's first step would score every cell again
    return int(filled.sum())


def last_generation(run_dir):
    """The last generation in a run folder's history.csv (0 if it has none)."""
    with open(os.path.join(run_dir, "history.csv"), newline="") as f:
        return max((int(row["generation"]) for row in csv.DictReader(f)), default=0)


def resume_args(args):
    """With --resume: the run folder's saved settings (args.json), with this command's --resume and --num-workers,
    and --generations if it was given. Settings newer than the run take this command's values (their defaults)."""
    path = os.path.join(args.resume, "args.json")
    try:
        with open(path) as f:
            saved = json.load(f)
    except OSError:
        sys.exit(f"Can't resume {args.resume}: it has no args.json, so it isn't a training run folder.")
    for name in ["history.csv", "archive.csv"]:
        if not os.path.exists(os.path.join(args.resume, name)):
            sys.exit(f"Can't resume {args.resume}: it has no {name} (it stopped before finishing a generation).")
    generations = args.generations if args.generations is not None else saved.get("generations")
    return argparse.Namespace(**{**vars(args), **saved, "resume": args.resume, "num_workers": args.num_workers,
                                 "generations": generations})


def validate_args(args):
    """Check the settings before anything starts, exiting with a message on a bad one. With no --metrics, fills in
    every metric."""
    if args.self_play_min < 1:
        sys.exit("--self-play-min must be at least 1.")
    for name in args.opponents:
        make_opponent(name)  # Stop on a misspelled opponent now, not after the workers have started
    if args.opponent_weights is not None and (len(args.opponent_weights) != len(args.opponents)
                                              or min(args.opponent_weights) < 0 or sum(args.opponent_weights) <= 0):
        sys.exit("--opponent-weights needs one non-negative weight per opponent, with a positive total.")
    if not args.metrics:  # Left out, or given with no names
        args.metrics = all_metric_names()
    for name in args.metrics:
        make_metric(name)  # Stop on a misspelled metric now too
    if args.children < 2 or args.children % 2:
        sys.exit("--children must be an even number, at least 2 (crossover makes children in pairs).")
    if args.tournament_size < 1:
        sys.exit("--tournament-size must be at least 1.")
    if args.crossover_eta <= 0:
        sys.exit("--crossover-eta must be positive.")
    if args.bins < 1:
        sys.exit("--bins must be at least 1.")
    if args.maps is None:
        args.maps = list(MAPS[args.map_size])
    for path in args.maps:
        try:
            width, height = map_size(path)
        except (OSError, ET.ParseError):
            sys.exit(f"Can't read map {path!r} (paths are relative to gym_microrts' microrts folder, e.g. "
                     f"{MAPS[args.map_size][0]}).")
        if (width, height) != (args.map_size, args.map_size):
            sys.exit(f"{path} is {width}x{height}, but --map-size is {args.map_size}: every map must be "
                     f"{args.map_size}x{args.map_size}.")
    if args.maps_per_network < 0:
        sys.exit("--maps-per-network must be at least 0 (0 = all maps).")
    if args.maps_per_network == 0 or args.maps_per_network > len(args.maps):
        args.maps_per_network = len(args.maps)


def make_run_dir(args):
    """Create the run folder (or with --resume, use the resumed one), save every setting to its args.json, and return
    (run name, run folder)."""
    if args.resume:
        run_dir = os.path.abspath(args.resume)
    else:
        run_dir = os.path.join(args.runs_dir, f"{args.exp_name}__{args.seed}__{int(time.time())}")
        os.makedirs(run_dir)
    with open(os.path.join(run_dir, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)
    return os.path.basename(run_dir), run_dir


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
                      config={**vars(args), "num_params": network.num_params()})


def finish_wandb(wandb_run, log, run_dir):
    """Upload the networks and history to the W&B run (if any) and close it."""
    if wandb_run is None:
        return
    for path in log.saved_paths:
        if os.path.exists(path):
            wandb_run.save(path, base_path=run_dir, policy="now")  # Keep the networks with the W&B run
    wandb_run.finish()


def evolve(args, searcher, problem, log, seed, first_generation=1):
    """Run generations first_generation to args.generations, logging each one and, with self-play, handing its elites
    to the next as opponents.

    The self-play pool's filler comes from the starting networks, saved before generation 1 replaces the ones that
    don't win a cell. A resumed run has no starting networks left, so its filler is copies of its elites.
    """
    starting_networks = searcher.population.values.detach().cpu().numpy().copy()
    rng = np.random.default_rng(seed)  # Picks the filler; separate from GameProblem's, so maps are unchanged
    if problem.self_play:  # Generation 1 plays a random sample of the starting networks
        problem.set_self_play_pool(self_play_pool(searcher, args.self_play_min, starting_networks, rng))
    for generation in range(first_generation, args.generations + 1):
        start = time.monotonic()
        searcher.step()
        log.record(generation, searcher, time.monotonic() - start)
        if problem.self_play:  # The next generation plays this one's elites
            problem.set_self_play_pool(self_play_pool(searcher, args.self_play_min, starting_networks, rng))


def main():
    args = parse_args()
    done = 0  # Generations already run
    if args.resume:
        args = resume_args(args)
        done = last_generation(args.resume)
    if args.generations is None:
        args.generations = DEFAULT_GENERATIONS
    if args.generations <= done:
        sys.exit(f"{args.resume} has already run {done} generations; give --generations above {done} to continue it.")
    validate_args(args)
    run_name, run_dir = make_run_dir(args)
    seed = args.seed + done  # A resumed run doesn't repeat the random draws its first generations made
    seed_everything(seed)

    network = GridObsNetwork(filters=args.filters)  # PyTorch's own initial weights are the start point
    wandb_run = start_wandb(args, run_name, run_dir, network)
    problem = GameProblem(network.config, args.opponents, args.maps, args.max_steps, args.num_workers,
                          init_center=network.get_params(), init_stdev=args.stdev_init, seed=seed,
                          opponent_weights=args.opponent_weights, metric_names=args.metrics,
                          maps_per_network=args.maps_per_network)
    log = TrainingLog(run_dir, network.config, args.metrics, args.bins, problem, wandb_run, resume=bool(args.resume))
    print(f"{network.num_params()} weights, map-elites, {args.bins ** len(args.metrics)} cells over "
          f"{', '.join(args.metrics)}", flush=True)
    try:
        searcher = make_searcher(problem, args.bins, args.stdev_init, args.children, args.tournament_size,
                                 args.crossover_eta)
        if args.resume:
            cells = load_archive(searcher, problem, run_dir, args.metrics, args.opponents)
            print(f"Resuming {run_name} after generation {done}: {cells} cells filled", flush=True)
        evolve(args, searcher, problem, log, seed, first_generation=done + 1)
    finally:
        problem.close()
        finish_wandb(wandb_run, log, run_dir)
    print(f"Best fitness {log.best_fitness:.3f}, saved to {log.best_path}")


if __name__ == "__main__":
    main()
    if sys.platform == "darwin":  # On macOS, shutting down the JVM at exit can hang
        sys.stdout.flush()
        os._exit(0)
