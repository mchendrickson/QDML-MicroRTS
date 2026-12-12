"""An agent that plays one of the elite networks from a neuroevolution (MAP-Elites) training run.

Not imported by agents/__init__.py, because it loads torch: import it with
    from agents.neuroevolution_agent import NeuroevolutionAgent
"""
import csv  # Reading the run's archive.csv
import os

from agents.base import Agent  # The abstract base class every agent inherits from
from neuroevolution.network import RUNS_DIRS, latest_run_dir, load_network, outputs_to_actions


def find_run_dir(run):
    """The run folder for run: a path to it, or a run name (e.g. "evo__1__1794292067") looked up in RUNS_DIRS."""
    if os.path.isdir(run):
        return run
    for runs_dir in RUNS_DIRS:
        path = os.path.join(runs_dir, run)
        if os.path.isdir(path):
            return path
    raise FileNotFoundError(f"No training run {run!r}: not a folder, and not in any of {RUNS_DIRS}.")


def read_archive(run_dir):
    """The rows of the run's archive.csv, one dict per filled cell."""
    path = os.path.join(run_dir, "archive.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{run_dir} has no archive.csv: it isn't a MAP-Elites run.")
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def cell_name(cell):
    """The elite file name (without .pt) for cell: bins as a sequence like (2, 0), or a string "2_0" / "cell_2_0"."""
    if isinstance(cell, str):
        cell = cell[:-3] if cell.endswith(".pt") else cell
        return cell if cell.startswith("cell_") else "cell_" + cell
    return "cell_" + "_".join(str(int(b)) for b in cell)


class NeuroevolutionAgent(Agent):
    """Plays the elite network of one MAP-Elites cell from a training run.

    run:  the training run, as a path to its folder or its name. Default: the most recent run (see latest_run_dir).
    cell: which elite to play, as the bin of each metric in the run's --metrics order, e.g. (2, 0), or the elite's file
          name, e.g. "cell_2_0". Bin 0 is the one nearest -1. Default: the fittest elite.

    After construction: run_dir, cell (the elite's file name, e.g. "cell_2_0"), network_path, fitness (from the
    archive) and network.
    """

    def __init__(self, run=None, cell=None):
        self.run_dir = find_run_dir(run) if run is not None else latest_run_dir()
        if self.run_dir is None:
            raise FileNotFoundError(f"No MAP-Elites training runs found in any of {RUNS_DIRS}.")
        # Each archive row names its elite's file, relative to the run folder (with that OS's separator)
        rows = {os.path.splitext(os.path.basename(row["network"].replace("\\", "/")))[0]: row
                for row in read_archive(self.run_dir)}
        if not rows:
            raise ValueError(f"{self.run_dir} has no elites yet.")
        if cell is None:
            self.cell = max(rows, key=lambda name: float(rows[name]["fitness"]))  # The fittest elite
        else:
            self.cell = cell_name(cell)
            if self.cell not in rows:
                raise ValueError(f"{self.run_dir} has no elite in {self.cell}; filled cells: {', '.join(sorted(rows))}.")
        self.fitness = float(rows[self.cell]["fitness"])
        self.network_path = os.path.join(self.run_dir, "elites", self.cell + ".pt")
        self.network = load_network(self.network_path)

    def act(self, obs, mask):
        """See Agent.act for input/output shapes. The network reads maps of any size."""
        return outputs_to_actions(self.network(obs), mask)
