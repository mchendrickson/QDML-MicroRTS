"""The MAP-Elites archive: a grid over the behaviour descriptors, keeping the fittest controller structure found in
each cell.

With min_win_rate set, the archive keeps controllers that are "good enough" rather than the strongest: a controller
must reach that win rate to enter, and above it fitness is how central it is in its cell. So each cell keeps the
controller most typical of its style, and a stronger one never replaces it just for being stronger."""
import itertools
import pickle
from dataclasses import dataclass

import numpy as np


@dataclass
class Elite:
    """The best structure found so far for one archive cell."""
    structure: object  # A Representation's structure (e.g. an FSM)
    fitness: float  # Higher is better (see Archive.fitness)
    descriptors: np.ndarray  # Behaviour descriptors it was placed by, each in [low, high]
    win_rate: float = None


class Archive:
    """Grid of bins_per_dim bins on each descriptor dimension over [low, high].

    Bin centres are evenly spaced from low to high, ends included: with 5 bins over [-1, 1] they are -1, -0.5, 0, 0.5
    and 1. The metrics often score exactly -1 or 1 (a pure style) or 0 (neither, or balanced), so those land at a cell
    centre rather than on a cell edge. The two outer bins are half as wide inside [low, high]. bins_per_dim must be odd,
    so that the middle of the range is a centre too.
    """

    def __init__(self, num_dims, bins_per_dim=5, low=-1.0, high=1.0, min_win_rate=None):
        if bins_per_dim < 3 or bins_per_dim % 2 == 0:
            raise ValueError(f"bins_per_dim must be odd and at least 3, got {bins_per_dim}")
        self.num_dims = num_dims  # Number of behaviour descriptors (one per diversity metric)
        self.bins_per_dim = bins_per_dim
        self.low, self.high = low, high  # Descriptor range (diversity metrics score in [-1, 1])
        self.min_win_rate = min_win_rate  # None = elites are compared by the evaluator's fitness
        self.elites = {}  # Cell (tuple of bin indices) -> Elite

    @classmethod
    def from_evaluations(cls, evaluations, num_dims, **kwargs):
        """Rebuild an archive from a run's evaluations.pkl ((structure, EvalResult) pairs, in evaluation order), e.g.
        with another min_win_rate or bins_per_dim to test how sensitive results are to them."""
        archive = cls(num_dims, **kwargs)
        for structure, result in evaluations:
            archive.insert(structure, result)
        return archive

    @property
    def bin_width(self):
        """Distance between neighbouring bin centres."""
        return (self.high - self.low) / (self.bins_per_dim - 1)

    def cell(self, descriptors):
        """The cell a descriptor vector falls in: the nearest bin centre on each dimension."""
        scaled = (np.asarray(descriptors, dtype=np.float64) - self.low) / self.bin_width
        return tuple(np.clip(np.rint(scaled).astype(int), 0, self.bins_per_dim - 1))

    def cell_center(self, cell):
        """Descriptor vector at the centre of a cell."""
        return self.low + np.asarray(cell) * self.bin_width

    def centrality(self, descriptors):
        """1 at the centre of the descriptors' cell, falling to 0 at its corners. Distance is measured in bin widths,
        so every descriptor counts equally."""
        width = self.bin_width
        offset = (np.asarray(descriptors, dtype=np.float64) - self.cell_center(self.cell(descriptors))) / width
        return 1.0 - np.linalg.norm(offset) / (0.5 * np.sqrt(self.num_dims))  # Each offset is in [-0.5, 0.5]

    def fitness(self, result):
        """What elites are compared by, for an EvalResult. Without min_win_rate: the evaluator's fitness. With it: None
        (rejected) below that win rate, otherwise centrality."""
        if self.min_win_rate is None:
            return result.fitness
        if result.win_rate < self.min_win_rate:
            return None
        return self.centrality(result.descriptors)

    def insert(self, structure, result):
        """Keep the structure if its cell is empty or it beats the cell's elite (Algorithm 1, lines 9-10). A tie keeps
        the current elite.

        result: the structure's EvalResult. Returns "new" (filled an empty cell), "improved" (replaced a worse elite)
        or None (not kept).
        """
        fitness = self.fitness(result)
        if fitness is None:
            return None
        cell = self.cell(result.descriptors)
        current = self.elites.get(cell)
        if current is not None and fitness <= current.fitness:
            return None
        self.elites[cell] = Elite(structure, float(fitness), np.asarray(result.descriptors), result.win_rate)
        return "new" if current is None else "improved"

    def random_elite(self, rng):
        """A uniformly random elite's structure (Algorithm 1, line 21), or None if the archive is empty."""
        if not self.elites:
            return None
        cells = list(self.elites)
        return self.elites[cells[rng.integers(len(cells))]].structure

    def sample_target(self, rng, p_empty=0.5):
        """Descriptors for the generator to aim at: the centre of an empty cell with probability p_empty (while any
        are left), otherwise of any cell."""
        all_cells = list(itertools.product(range(self.bins_per_dim), repeat=self.num_dims))
        empty = [c for c in all_cells if c not in self.elites]
        pool = empty if empty and rng.random() < p_empty else all_cells
        return self.cell_center(pool[rng.integers(len(pool))])

    @property
    def coverage(self):
        """Fraction of cells filled."""
        return len(self.elites) / self.bins_per_dim ** self.num_dims

    @property
    def qd_score(self):
        """Sum of the elites' fitnesses: rewards both filling cells and filling them well."""
        return sum(e.fitness for e in self.elites.values())

    @property
    def max_fitness(self):
        """Best fitness in the archive (0 if empty)."""
        return max((e.fitness for e in self.elites.values()), default=0.0)

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path):
        with open(path, "rb") as f:
            return pickle.load(f)


class NeuroArchive(Archive):
    """The GridNet-NeuroEvolution-Map-Elites branch's grid (neuroevolution/train.py's make_feature_grid): [low, high]
    split into bins_per_dim equal bins on each descriptor. Each bin holds its lower edge, and the top bin also holds
    high. Elites are compared by the evaluator's fitness."""

    def __init__(self, num_dims, bins_per_dim=3, low=-1.0, high=1.0):
        if bins_per_dim < 1:
            raise ValueError(f"bins_per_dim must be at least 1, got {bins_per_dim}")
        self.num_dims = num_dims
        self.bins_per_dim = bins_per_dim
        self.low, self.high = low, high
        self.min_win_rate = None
        self.elites = {}

    @property
    def bin_width(self):
        return (self.high - self.low) / self.bins_per_dim

    def cell(self, descriptors):
        edges = np.linspace(self.low, self.high, self.bins_per_dim + 1)
        bins = np.searchsorted(edges, np.asarray(descriptors, dtype=np.float64), side="right") - 1
        return tuple(int(b) for b in np.clip(bins, 0, self.bins_per_dim - 1))

    def cell_center(self, cell):
        return self.low + (np.asarray(cell) + 0.5) * self.bin_width
