"""Replay every elite of a run's archive on every map against every opponent, and report win rates. Training plays each
structure on only maps_per_eval random maps, so this gives each elite's full win rate. Run from the repository root:

    .venv/bin/python -m pcgrl.evaluate_archive runs/<run name>
    .venv/bin/python -m pcgrl.evaluate_archive runs/<run name> --archive archive_10000.pkl --opponents coacAI

A win scores 1 and a draw (or hitting --max-steps) 0.5, as in training. Writes elite_winrates.csv to the run folder:
one row per elite, with its overall win rate, one column per opponent and one per map.
"""
import argparse
import csv
import json
import multiprocessing as mp
import os

import numpy as np
from gym_microrts import microrts_ai

from agents import ControllerAgent
from main import play
from pcgrl.archive import Archive
from pcgrl.common import load_representation

_representation = None  # Each pool worker's own Representation
_max_steps = None


def _init_worker(representation_path, max_steps):
    global _representation, _max_steps
    _representation = load_representation(representation_path)
    _max_steps = max_steps


def _play(task):
    """Score of one game for player 0 (the elite's controller): 1 win, 0.5 draw, 0 loss."""
    structure, map_path, opponent = task
    agent = ControllerAgent(_representation.decode(structure), horizon=_max_steps)
    winner = play(agent, opponent, map_path=map_path, max_steps=_max_steps, render=False, verbose=False)
    return 1.0 if winner == 0 else 0.5 if winner is None else 0.0


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", help="Run folder holding args.json and the archive")
    parser.add_argument("--archive", default="archive.pkl", help="Archive file in run_dir")
    parser.add_argument("--maps", nargs="+", default=None, help="Maps to play (default: the run's --maps)")
    parser.add_argument("--opponents", nargs="+", default=None,
                        help="microrts_ai bot names to play (default: the run's --opponents)")
    parser.add_argument("--max-steps", type=int, default=None, help="Step limit per game (default: the run's)")
    parser.add_argument("--num-workers", type=int, default=os.cpu_count(), help="Processes playing games in parallel")
    parser.add_argument("--out", default="elite_winrates.csv", help="CSV file written to run_dir")
    return parser.parse_args()


def main():
    args = parse_args()
    with open(os.path.join(args.run_dir, "args.json")) as f:
        run_args = json.load(f)
    maps = args.maps or run_args["maps"]
    opponent_names = args.opponents or run_args["opponents"]
    max_steps = args.max_steps or run_args["max_steps"]
    archive = Archive.load(os.path.join(args.run_dir, args.archive))
    cells = sorted(archive.elites)

    games = [(m, o) for m in maps for o in opponent_names]
    tasks = [(archive.elites[c].structure, m, getattr(microrts_ai, o)) for c in cells for m, o in games]
    print(f"{len(cells)} elites x {len(maps)} maps x {len(opponent_names)} opponents = {len(tasks)} games")
    with mp.get_context("spawn").Pool(args.num_workers, _init_worker,
                                      (run_args["representation"], max_steps)) as pool:
        scores = []
        for i, score in enumerate(pool.imap(_play, tasks, chunksize=1), 1):
            scores.append(score)
            if i % 500 == 0 or i == len(tasks):
                print(f"  {i}/{len(tasks)} games")
        pool.terminate()  # Kill the workers outright: on macOS a JVM can hang while shutting down
    scores = np.array(scores).reshape(len(cells), len(maps), len(opponent_names))

    map_names = [os.path.splitext(os.path.basename(m))[0] for m in maps]
    rows = []
    for c, s in zip(cells, scores):
        elite = archive.elites[c]
        row = {"cell": " ".join(map(str, c)), "descriptors": " ".join(f"{d:.2f}" for d in elite.descriptors),
               "train_win_rate": elite.win_rate, "win_rate": s.mean()}
        row.update({o: s[:, j].mean() for j, o in enumerate(opponent_names)})
        row.update({m: s[i].mean() for i, m in enumerate(map_names)})
        rows.append(row)
    out_path = os.path.join(args.run_dir, args.out)
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n{'cell':<10}{'train':>7}{'all':>7}" + "".join(f"{o[:12]:>14}" for o in opponent_names))
    for row in sorted(rows, key=lambda r: -r["win_rate"]):
        print(f"{row['cell']:<10}{row['train_win_rate']:>7.2f}{row['win_rate']:>7.2f}"
              + "".join(f"{row[o]:>14.2f}" for o in opponent_names))
    print(f"\n{'mean':<10}{np.mean([r['train_win_rate'] for r in rows]):>7.2f}{scores.mean():>7.2f}"
          + "".join(f"{scores[:, :, j].mean():>14.2f}" for j in range(len(opponent_names))))
    print("\nBy map (mean over elites and opponents):")
    for i, m in enumerate(map_names):
        print(f"  {m:<28}{scores[:, i].mean():.2f}")
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":  # Required: the "spawn" workers re-import this module
    main()
