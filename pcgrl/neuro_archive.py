"""Slot a PCGRL run's elites into a MAP-Elites archive built like the GridNet-NeuroEvolution-Map-Elites branch's
(neuroevolution/train.py and neuroevolution/evaluate.py). Run from the repository root:

    .venv/bin/python -m pcgrl.neuro_archive runs/<run name>

Each elite's controller plays every map against every opponent and is scored as that branch scores a network:
fitness is game_fitness averaged over maps and opponents, and its features are every diversity metric's score_games
over all of its games. The grid splits each metric's [-1, 1] into --bins equal bins (bins ** metrics cells), and an
elite takes a cell if the cell is empty or it is fitter than the elite there.

The neuroevolution default opponents include "self" (the network elites); there is no network pool here, so only the
scripted bots play. Writes to run_dir/<--out>/: archive.csv in the neuroevolution branch's format (its network column
is the elite's PCGRL cell), archive.pkl ({grid cell bins: (structure, fitness, features, PCGRL cell)}) and
evaluations.csv, every PCGRL elite's scores and whether it kept its cell.
"""
import argparse
import csv
import json
import multiprocessing as mp
import os
import pickle

import numpy as np
from gym_microrts import microrts_ai

from agents import ControllerAgent
from diversity import GameRecorder, Metric, diversity_metrics
from main import play
from pcgrl.archive import Archive, NeuroArchive
from pcgrl.common import load_representation
from pcgrl.evaluate import game_fitness

# From neuroevolution/evaluate.py and neuroevolution/train.py
MAPS = [f"maps/8x8/basesWorkers8x8{s}.xml" for s in ["", "B", "C", "D", "E", "F", "G", "H", "I", "J", "Obstacle"]]
OPPONENTS = ["lightRushAI", "POHeavyRush", "POWorkerRush", "PORangedRush", "coacAI"]
MAX_STEPS = 2000
BINS = 3


def all_metric_names():
    """Names of every Metric subclass defined in diversity.diversity_metrics, in the order they're defined there."""
    return [name for name, cls in vars(diversity_metrics).items()
            if isinstance(cls, type) and issubclass(cls, Metric) and cls.__module__ == diversity_metrics.__name__]


def bin_edges(num_bins):
    """Edges splitting [-1, 1], the range of every diversity metric, into num_bins equal bins."""
    return np.linspace(-1.0, 1.0, num_bins + 1)


def cell_index(bins, num_bins):
    """make_feature_grid's row-major index of a cell."""
    index = 0
    for b in bins:
        index = index * num_bins + b
    return index


_representation = None  # Each pool worker's own Representation
_horizon = None


def _init_worker(representation_path, horizon):
    global _representation, _horizon
    _representation = load_representation(representation_path)
    _horizon = horizon


def _evaluate(task):
    """evaluate_params for one controller: (fitness, features, {opponent: games won})."""
    structure, maps, opponents, metric_names = task
    agent = ControllerAgent(_representation.decode(structure), horizon=_horizon)
    fitnesses = np.zeros((len(maps), len(opponents)))
    trajectories = []
    bot_wins = {name: 0 for name in opponents}
    for i, map_path in enumerate(maps):
        for j, name in enumerate(opponents):
            recorder = GameRecorder()
            winner = play(agent, getattr(microrts_ai, name), map_path=map_path, max_steps=MAX_STEPS, render=False,
                          verbose=False, recorder=recorder)
            trajectories.append(recorder.trajectories(winner)[0])
            fitnesses[i, j] = game_fitness(trajectories[-1], name)
            bot_wins[name] += int(trajectories[-1].won)
    features = [getattr(diversity_metrics, m)().score_games(trajectories) for m in metric_names]
    return float(fitnesses.mean()), features, bot_wins


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", help="PCGRL run folder holding args.json and the archive")
    parser.add_argument("--archive", default="archive.pkl", help="Archive file in run_dir")
    parser.add_argument("--bins", type=int, default=BINS, help="Bins per metric")
    parser.add_argument("--num-workers", type=int, default=os.cpu_count(), help="Processes playing games in parallel")
    parser.add_argument("--out", default="neuro_archive", help="Folder written in run_dir")
    return parser.parse_args()


def main():
    args = parse_args()
    with open(os.path.join(args.run_dir, "args.json")) as f:
        run_args = json.load(f)
    archive = Archive.load(os.path.join(args.run_dir, args.archive))
    pcgrl_cells = sorted(archive.elites)
    metric_names = all_metric_names()

    tasks = [(archive.elites[c].structure, MAPS, OPPONENTS, metric_names) for c in pcgrl_cells]
    print(f"{len(tasks)} elites x {len(MAPS)} maps x {len(OPPONENTS)} opponents, metrics {', '.join(metric_names)}")
    # The controllers' time feature is measured against the game length they were trained with
    with mp.get_context("spawn").Pool(args.num_workers, _init_worker,
                                      (run_args["representation"], run_args["max_steps"])) as pool:
        results = []
        for i, result in enumerate(pool.imap(_evaluate, tasks, chunksize=1), 1):
            results.append(result)
            print(f"  {i}/{len(tasks)} elites, fitness {result[0]:.2f}")
        pool.terminate()  # Kill the workers outright: on macOS a JVM can hang while shutting down

    neuro = NeuroArchive(len(metric_names), bins_per_dim=args.bins)
    grid = {}  # Grid cell bins -> index into pcgrl_cells/results of its elite
    for k, (fitness, features, _) in enumerate(results):
        cell = neuro.cell(features)
        if cell not in grid or fitness > results[grid[cell]][0]:
            grid[cell] = k

    out_dir = os.path.join(args.run_dir, args.out)
    os.makedirs(out_dir, exist_ok=True)
    edges = bin_edges(args.bins)
    with open(os.path.join(out_dir, "archive.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["cell", "network", "fitness"] + [f"{m}_bin" for m in metric_names] + metric_names
                        + ["beat_scripted_bot", "bots_beaten"])
        for cell in sorted(grid):
            fitness, features, wins = results[grid[cell]]
            beaten = [f"{name} {won}/{len(MAPS)}" for name, won in wins.items() if won > 0]
            writer.writerow([cell_index(cell, args.bins), "pcgrl " + " ".join(map(str, pcgrl_cells[grid[cell]])),
                             fitness] + [f"{edges[b]:.2f} to {edges[b + 1]:.2f}" for b in cell] + list(features)
                            + ["yes" if beaten else "no", "; ".join(beaten)])
    with open(os.path.join(out_dir, "evaluations.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["pcgrl_cell", "pcgrl_win_rate", "cell", "kept", "fitness"] + metric_names + OPPONENTS)
        for k, (fitness, features, wins) in enumerate(results):
            cell = neuro.cell(features)
            writer.writerow([" ".join(map(str, pcgrl_cells[k])), archive.elites[pcgrl_cells[k]].win_rate,
                             " ".join(map(str, cell)), grid[cell] == k, fitness] + list(features)
                            + [wins[o] / len(MAPS) for o in OPPONENTS])
    with open(os.path.join(out_dir, "archive.pkl"), "wb") as f:
        pickle.dump({cell: (archive.elites[pcgrl_cells[k]].structure, results[k][0], np.array(results[k][1]),
                            pcgrl_cells[k]) for cell, k in grid.items()}, f)
    print(f"\n{len(grid)}/{args.bins ** len(metric_names)} cells filled by {len(results)} elites, "
          f"QD score {sum(results[k][0] for k in grid.values()):.2f}. Saved to {out_dir}")


if __name__ == "__main__":  # Required: the "spawn" workers re-import this module
    main()
