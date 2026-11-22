"""Example representation: a small finite-state machine built by graph edits.

Each node (state) holds an Intent: whether to train workers and build barracks, which unit barracks train, and what
workers and the army do. Each edge i -> j holds a condition on one feature (feature > or < threshold). Every game
step the controller follows the first outgoing edge of the current state whose condition holds, then plays the
(possibly new) state's Intent. Node 0 is the start state.

Edit actions: add node, delete node, set a node attribute, add/replace edge, delete edge, stop.
"""
import itertools
from dataclasses import dataclass

import numpy as np

from agents.controller_agent import FEATURES, Controller, Intent
from pcgrl.representation import Representation

MAX_NODES = 4
# Node attributes and the values each can take; a node stores the index of each value
ATTRIBUTES = (
    ("train_worker", (False, True)),
    ("build_barracks", (False, True)),
    ("barracks_unit", (None, "Light", "Heavy", "Ranged")),
    ("worker_task", ("harvest", "attack")),
    ("army_task", ("attack", "defend")),
)
OPS = (">", "<")
THRESHOLDS = (0.25, 0.5, 0.75)
NO = -1  # Marks a missing node or edge

# Every edit action, as a tuple; an action's index in this list is what the generator outputs
ACTIONS = (
    [("add_node",)]
    + [("delete_node", i) for i in range(MAX_NODES)]
    + [("set", i, a, v) for i in range(MAX_NODES)
       for a, (_, values) in enumerate(ATTRIBUTES) for v in range(len(values))]
    + [("add_edge", i, j, f, o, t) for i, j in itertools.permutations(range(MAX_NODES), 2)
       for f in range(len(FEATURES)) for o in range(len(OPS)) for t in range(len(THRESHOLDS))]
    + [("delete_edge", i, j) for i, j in itertools.permutations(range(MAX_NODES), 2)]
    + [("stop",)]
)
BIAS = FEATURES.index("bias")  # Always 1: "bias > t" always holds (an unconditional transition), "bias < t" never does


def never_fires(feature, op):
    """True for a condition that can never hold ("bias < t"), so an edge with it would be dead."""
    return feature == BIAS and OPS[op] == "<"


@dataclass(frozen=True)
class FSM:
    nodes: np.ndarray  # (MAX_NODES, len(ATTRIBUTES)) int8: value index of each attribute; a row of NO = no node
    edges: np.ndarray  # (MAX_NODES, MAX_NODES, 3) int8: feature, op, threshold index; NO = no edge

    def copy(self):
        return FSM(self.nodes.copy(), self.edges.copy())

    def exists(self, i):
        return self.nodes[i, 0] != NO


class FSMController(Controller):
    """Plays an FSM: one transition check per game step, then the current state's Intent."""

    def __init__(self, fsm):
        self.fsm = fsm
        self.state = 0

    def reset(self):
        self.state = 0

    def decide(self, features):
        for j in range(MAX_NODES):
            feature, op, threshold = self.fsm.edges[self.state, j]
            if feature == NO:
                continue
            value = features[feature]
            if (value > THRESHOLDS[threshold]) if OPS[op] == ">" else (value < THRESHOLDS[threshold]):
                self.state = j
                break
        node = self.fsm.nodes[self.state]
        return Intent(**{name: values[node[a]] for a, (name, values) in enumerate(ATTRIBUTES)})


class FSMRepresentation(Representation):
    num_actions = len(ACTIONS)
    # Per node: exists + one-hot of every attribute. Per ordered pair: exists + one-hot feature, op and threshold
    node_size = 1 + sum(len(values) for _, values in ATTRIBUTES)
    edge_size = 1 + len(FEATURES) + len(OPS) + len(THRESHOLDS)
    obs_size = MAX_NODES * node_size + MAX_NODES * MAX_NODES * edge_size

    def empty(self):
        """Only the start node, with every attribute at its first value (harvest, attack, train nothing)."""
        nodes = np.full((MAX_NODES, len(ATTRIBUTES)), NO, dtype=np.int8)
        nodes[0] = 0
        return FSM(nodes, np.full((MAX_NODES, MAX_NODES, 3), NO, dtype=np.int8))

    def random(self, rng):
        fsm = self.empty()
        for i in range(rng.integers(1, MAX_NODES + 1)):
            fsm.nodes[i] = [rng.integers(len(values)) for _, values in ATTRIBUTES]
        alive = [i for i in range(MAX_NODES) if fsm.exists(i)]
        for i, j in itertools.permutations(alive, 2):
            if rng.random() < 0.3:
                feature, op = rng.integers(len(FEATURES)), rng.integers(len(OPS))
                if never_fires(feature, op):
                    op = OPS.index(">")
                fsm.edges[i, j] = [feature, op, rng.integers(len(THRESHOLDS))]
        return fsm

    def seed_structures(self):
        """One-state FSMs: one per barracks unit choice (build barracks, no new workers), plus a worker rush."""
        seeds = []
        for unit in range(1, len(ATTRIBUTES[2][1])):
            fsm = self.empty()
            fsm.nodes[0] = [0, 1, unit, 0, 0]
            seeds.append(fsm)
        rush = self.empty()
        rush.nodes[0] = [1, 0, 0, 1, 0]
        return seeds + [rush]

    def apply(self, structure, action):
        kind, *args = ACTIONS[action]
        if kind == "stop":
            return structure, True
        if not self.action_mask(structure)[action]:  # Illegal edits change nothing
            return structure, False
        fsm = structure.copy()
        if kind == "add_node":
            fsm.nodes[[i for i in range(MAX_NODES) if not fsm.exists(i)][0]] = 0
        elif kind == "delete_node":
            i, = args
            fsm.nodes[i] = NO
            fsm.edges[i, :] = NO
            fsm.edges[:, i] = NO
        elif kind == "set":
            i, a, v = args
            fsm.nodes[i, a] = v
        elif kind == "add_edge":
            i, j, *condition = args
            fsm.edges[i, j] = condition
        elif kind == "delete_edge":
            i, j = args
            fsm.edges[i, j] = NO
        return fsm, False

    def action_mask(self, structure):
        fsm = structure
        mask = np.zeros(self.num_actions, dtype=bool)
        for index, (kind, *args) in enumerate(ACTIONS):
            if kind == "add_node":
                mask[index] = not all(fsm.exists(i) for i in range(MAX_NODES))
            elif kind == "delete_node":
                mask[index] = args[0] != 0 and fsm.exists(args[0])  # The start node stays
            elif kind == "set":
                i, a, v = args
                mask[index] = fsm.exists(i) and fsm.nodes[i, a] != v  # Only real changes
            elif kind == "add_edge":
                i, j, *condition = args
                mask[index] = (fsm.exists(i) and fsm.exists(j) and list(fsm.edges[i, j]) != condition
                               and not never_fires(*condition[:2]))
            elif kind == "delete_edge":
                mask[index] = fsm.edges[args[0], args[1], 0] != NO
            else:  # stop
                mask[index] = True
        return mask

    def observe(self, structure):
        nodes = np.zeros((MAX_NODES, self.node_size), dtype=np.float32)
        for i in range(MAX_NODES):
            if structure.exists(i):
                nodes[i, 0] = 1.0
                offset = 1
                for a, (_, values) in enumerate(ATTRIBUTES):
                    nodes[i, offset + structure.nodes[i, a]] = 1.0
                    offset += len(values)
        edges = np.zeros((MAX_NODES, MAX_NODES, self.edge_size), dtype=np.float32)
        for i, j in itertools.permutations(range(MAX_NODES), 2):
            feature, op, threshold = structure.edges[i, j]
            if feature != NO:
                edges[i, j, [0, 1 + feature, 1 + len(FEATURES) + op, 1 + len(FEATURES) + len(OPS) + threshold]] = 1.0
        return np.concatenate([nodes.reshape(-1), edges.reshape(-1)])

    def key(self, structure):
        return structure.nodes.tobytes() + structure.edges.tobytes()

    def decode(self, structure):
        return FSMController(structure)

    def encode(self, controller):
        return controller.fsm
