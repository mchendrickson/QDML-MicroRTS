"""Example representation: a utility system built by tile edits.

Every value an Intent attribute can take (e.g. worker_task=harvest) is one row, and every feature is one column. Each
cell holds a tile: a (weight, response curve) pair. A row's utility is sum_j weight * curve(feature_j),
as in UtilityAI.java. Every game step the controller plays the highest-utility value of each attribute; ties go to the
attribute's first value, so the empty structure plays like an empty FSM (harvest, attack, train nothing).

This is a simpler system than UtilityAI.java: it scores one Intent per step for the whole team, using the features of
agents/controller_agent.py, rather than macro options and a decision per unit.

Edit actions: write a tile into a cell (action = cell * N_TILES + tile), stop.
"""
from dataclasses import dataclass

import numpy as np

from agents.controller_agent import FEATURES, Controller, Intent
from pcgrl.fsm import ATTRIBUTES
from pcgrl.representation import Representation

# Same response curves as UtilityAI.java's curve()
RESPONSES = {
    "linear": lambda x: x,
    "quadratic": lambda x: x * x,
    "sqrt": np.sqrt,
    "logistic": lambda x: 1.0 / (1.0 + np.exp(-10.0 * (x - 0.5))),
    "inverse": lambda x: 1.0 - x,
}
CURVES = tuple(RESPONSES)
WEIGHT_VALUES = np.linspace(-1.0, 1.0, 7)
N_WEIGHTS, N_CURVES = len(WEIGHT_VALUES), len(CURVES)
N_TILES = N_WEIGHTS * N_CURVES  # tile = weight index * N_CURVES + curve index

# (attribute index, value index) of each row
ROWS = tuple((a, v) for a, (_, values) in enumerate(ATTRIBUTES) for v in range(len(values)))
GRID_SHAPE = (len(ROWS), len(FEATURES))
NUM_CELLS = GRID_SHAPE[0] * GRID_SHAPE[1]
STOP = NUM_CELLS * N_TILES  # The last action; every lower action writes a tile into a cell


def tile(weight, curve="linear"):
    """The tile holding the allowed weight closest to the given one, with the given response curve."""
    return int(np.abs(WEIGHT_VALUES - weight).argmin()) * N_CURVES + CURVES.index(curve)


def attribute_rows():
    """The rows of each attribute, as one (attribute name, row indices) pair per attribute."""
    return [(name, [r for r, (attribute, _) in enumerate(ROWS) if attribute == a])
            for a, (name, _) in enumerate(ATTRIBUTES)]


@dataclass(frozen=True)
class Utility:
    tiles: np.ndarray  # GRID_SHAPE int8: the tile of each cell (tile = weight index * N_CURVES + curve index)

    def copy(self):
        return Utility(self.tiles.copy())


class UtilityController(Controller):
    """Plays a Utility: scores every row on the features, then takes the best value of each attribute."""

    def __init__(self, utility):
        self.utility = utility
        self.weights = WEIGHT_VALUES[utility.tiles // N_CURVES]
        self.curves = utility.tiles % N_CURVES
        self.attribute_rows = attribute_rows()

    def row_utilities(self, features):
        """float array of shape (len(ROWS),): sum_j weight * curve(feature_j) for each row."""
        responses = np.stack([RESPONSES[name](features) for name in CURVES])  # (N_CURVES, len(FEATURES))
        return (self.weights * responses[self.curves, np.arange(len(FEATURES))]).sum(axis=1)

    def decide(self, features):
        utilities = self.row_utilities(features)
        intent = {}
        for (name, rows), (_, values) in zip(self.attribute_rows, ATTRIBUTES):
            intent[name] = values[int(utilities[rows].argmax())]
        return Intent(**intent)


class UtilityRepresentation(Representation):
    num_actions = STOP + 1
    # Per cell: one-hot weight + one-hot curve
    cell_size = N_WEIGHTS + N_CURVES
    obs_size = NUM_CELLS * cell_size

    def empty(self):
        """Every weight 0, so every attribute plays its first value (harvest, attack, train nothing)."""
        return Utility(np.full(GRID_SHAPE, tile(0.0), dtype=np.int8))

    def random(self, rng):
        return Utility(rng.integers(0, N_TILES, size=GRID_SHAPE, dtype=np.int8))

    def seed_structures(self):
        """The same styles as FSMRepresentation: one per barracks unit choice (build barracks, no new workers), plus a
        worker rush. Each gives its chosen values a constant preference through the bias feature."""
        barracks_units = [[0, 1, unit, 0, 0] for unit in range(1, len(ATTRIBUTES[2][1]))]
        return [self._constant(choices) for choices in barracks_units + [[1, 0, 0, 1, 0]]]

    def _constant(self, choices):
        """A Utility that always plays value index choices[a] of each attribute a."""
        utility = self.empty()
        bias = FEATURES.index("bias")
        for a, v in enumerate(choices):
            utility.tiles[ROWS.index((a, v)), bias] = tile(1.0)
        return utility

    def apply(self, structure, action):
        if action == STOP:
            return structure, True
        cell, new_tile = divmod(action, N_TILES)
        r, c = divmod(cell, GRID_SHAPE[1])
        if structure.tiles[r, c] == new_tile:  # Illegal edits change nothing
            return structure, False
        utility = structure.copy()
        utility.tiles[r, c] = new_tile
        return utility, False

    def action_mask(self, structure):
        """Only real changes: every tile except the one a cell already holds, and stop."""
        mask = np.ones(self.num_actions, dtype=bool)
        mask[np.arange(NUM_CELLS) * N_TILES + structure.tiles.reshape(-1)] = False
        return mask

    def observe(self, structure):
        tiles = structure.tiles.reshape(-1)
        weights = np.eye(N_WEIGHTS, dtype=np.float32)[tiles // N_CURVES]
        curves = np.eye(N_CURVES, dtype=np.float32)[tiles % N_CURVES]
        return np.concatenate([weights, curves], axis=1).reshape(-1)

    def key(self, structure):
        return structure.tiles.tobytes()

    def decode(self, structure):
        return UtilityController(structure)

    def encode(self, controller):
        return controller.utility
