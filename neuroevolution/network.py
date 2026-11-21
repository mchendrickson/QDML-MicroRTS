"""The network and agent: a small convolution unit shrinks the observation, then a fully connected network picks actions.

EvoTorch evolves a flat vector of numbers, so the network's shape is fixed and evolution only changes its weights.
"""
import glob  # Finding training runs
import os

import numpy as np  # Array maths for the observation, outputs and actions
import torch  # The network itself
from torch import nn
from torch.nn.utils import parameters_to_vector, vector_to_parameters  # Network weights <-> one flat vector

from agents.base import ACTION_SPLITS, Agent  # Where each action component starts in the 78 options, and the base class

OBS_SHAPE = (8, 8, 27)  # Height, width and planes of one observation (layout described in agents.Agent.act)
PATCH_SIZE = 2  # The convolution reads the map in non-overlapping 2x2 patches, so 8x8 becomes 4x4
NUM_ACTION_OUTPUTS = 78  # One network output per option in a cell's action mask (layout described in agents.base)


DEFAULT_HIDDEN = (32, 32, 32)  # Sizes of the hidden layers, in order

PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
# Where training runs may be: train.py writes to runs/ under whatever directory it was started from
RUNS_DIRS = [os.path.join(PACKAGE_DIR, "runs"), os.path.join(os.path.dirname(PACKAGE_DIR), "runs"),
             os.path.join(os.getcwd(), "runs")]


def latest_run_dir():
    """The training run in any of RUNS_DIRS whose MAP-Elites archive (archive.csv) was saved most recently, or None
    if there is none."""
    archives = {os.path.normcase(os.path.abspath(p)): p for d in RUNS_DIRS
                for p in glob.glob(os.path.join(d, "*", "archive.csv"))}
    latest = max(archives.values(), key=os.path.getmtime, default=None)
    return os.path.dirname(latest) if latest else None


class ObsNetwork(nn.Module):
    """Maps one observation to 78 scores: (8, 8, 27) -> (4, 4, filters) -> flatten -> hidden layers -> 78.

    hidden lists the hidden layer sizes in order (a single int means one layer); an empty list or 0 drops them, so the
    flattened convolution output feeds the 78 outputs directly.
    get_params() and set_params() turn all the weights into one flat vector and back, which is what EvoTorch evolves.
    """

    def __init__(self, filters=4, hidden=DEFAULT_HIDDEN, num_outputs=NUM_ACTION_OUTPUTS):
        super().__init__()
        if isinstance(hidden, int):  # One layer, as networks saved before multiple hidden layers store it
            hidden = [hidden] if hidden > 0 else []
        hidden = [int(size) for size in hidden]
        if any(size <= 0 for size in hidden):
            raise ValueError(f"Hidden layer sizes must be positive, got {hidden}.")
        self.config = {"filters": filters, "hidden": hidden, "num_outputs": num_outputs}  # Enough to rebuild it
        side = OBS_SHAPE[0] // PATCH_SIZE  # Width and height of the map after the convolution
        layers = [nn.Conv2d(OBS_SHAPE[2], filters, kernel_size=PATCH_SIZE, stride=PATCH_SIZE), nn.Tanh(), nn.Flatten()]
        width = side * side * filters
        for size in hidden:
            layers += [nn.Linear(width, size), nn.Tanh()]
            width = size
        layers.append(nn.Linear(width, num_outputs))
        self.layers = nn.Sequential(*layers)
        self.requires_grad_(False)  # Weights are only ever set by evolution, never by gradients

    def forward(self, obs):
        """Input: array of shape (8, 8, 27). Output: float array of shape (num_outputs,)."""
        obs = np.asarray(obs, dtype=np.float32)
        if obs.shape != OBS_SHAPE:
            raise ValueError(f"The network expects observations of shape {OBS_SHAPE} (an 8x8 map), got {obs.shape}.")
        x = torch.as_tensor(obs).permute(2, 0, 1).unsqueeze(0)  # (1, 27, 8, 8)
        return self.layers(x)[0].numpy()

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def get_params(self):
        """All the weights as one float32 array of shape (num_params(),)."""
        return parameters_to_vector(self.parameters()).numpy().copy()

    def set_params(self, params):
        """Set all the weights from an array made by get_params() (or evolved from one). Returns self."""
        vector_to_parameters(torch.from_numpy(np.array(params, dtype=np.float32, copy=True)), self.parameters())
        return self


def network_from_params(config, params):
    """The ObsNetwork with this config (ObsNetwork.config) and these weights."""
    return ObsNetwork(**config).set_params(params)


def save_network(network, path, fitness=None):
    """Save a network's config, weights and (optionally) fitness to a file."""
    torch.save({"config": network.config, "params": torch.as_tensor(network.get_params()), "fitness": fitness}, path)


def load_network(path):
    """Load a network saved by save_network(). Only load files you trust: unpickling can run code."""
    saved = torch.load(path)
    return network_from_params(saved["config"], saved["params"])


def outputs_to_actions(outputs, mask):
    """Give every cell the highest-scoring legal option for each of the 7 action components.

    Input:  outputs - float array of shape (78,): one score per action option, shared by every unit.
            mask    - int array of shape (num_cells, 78); 1 = that option is currently legal.
    Output: int32 array of shape (num_cells * 7,). A component with no legal options stays 0.
    """
    legal_scores = np.where(mask == 1, outputs, -np.inf)  # (num_cells, 78) illegal options can never be the highest
    components = np.split(legal_scores, ACTION_SPLITS, axis=1)  # The 7 components, each (num_cells, its option count)
    return np.stack([c.argmax(axis=1) for c in components], axis=1).astype(np.int32).reshape(-1)


class ObsNetworkAgent(Agent):
    """Plays an ObsNetwork with 78 outputs.

    The network sees the whole map once per step, so all units share one set of scores: they only choose differently
    when different options are legal for them.
    """

    def __init__(self, network):
        if network.config["num_outputs"] != NUM_ACTION_OUTPUTS:
            raise ValueError(f"The network needs {NUM_ACTION_OUTPUTS} outputs, "
                             f"but has {network.config['num_outputs']}.")
        self.network = network

    def act(self, obs, mask):
        """See Agent.act for input/output shapes."""
        return outputs_to_actions(self.network(obs), mask)
