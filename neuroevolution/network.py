"""The network and agent: a Gridnet-style convolution network that scores the 78 action options of every map cell.

The map keeps its 8x8 size through every layer, so each unit's scores come from its own neighbourhood. EvoTorch evolves a flat vector of numbers, so the network's shape is fixed and evolution only changes its weights.
"""
import glob  # Finding training runs
import os

import numpy as np  # Array maths for the observation, outputs and actions
import torch  # The network itself
from torch import nn
from torch.nn.utils import parameters_to_vector, vector_to_parameters  # Network weights <-> one flat vector

from agents.base import ACTION_SPLITS, Agent  # Where each action component starts in the 78 options, and the base class

OBS_SHAPE = (8, 8, 27)  # Height, width and planes of one observation (layout described in agents.Agent.act)
NUM_ACTION_OUTPUTS = 78  # One network output per option in a cell's action mask (layout described in agents.base)
DEFAULT_FILTERS = 16  # Channels in each 3x3 convolution layer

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


class GridObsNetwork(nn.Module):
    """Maps one observation to 78 scores per cell: (8, 8, 27) -> two 3x3 convolutions -> 1x1 convolution -> (64, 78).

    Padding keeps the map 8x8 throughout, so row y*8 + x of the output holds the scores of cell (y, x), worked out from
    the 5x5 square around it. The 1x1 convolution is the same small linear layer applied at every cell.
    get_params() and set_params() turn all the weights into one flat vector and back, which is what EvoTorch evolves.
    """

    def __init__(self, filters=DEFAULT_FILTERS, num_outputs=NUM_ACTION_OUTPUTS):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(OBS_SHAPE[2], filters, kernel_size=3, padding=1), nn.Tanh(),  # (1, filters, 8, 8)
            nn.Conv2d(filters, filters, kernel_size=3, padding=1), nn.Tanh(),  # (1, filters, 8, 8)
            nn.Conv2d(filters, num_outputs, kernel_size=1),  # (1, 78, 8, 8)
        )
        self.config = {"filters": filters, "num_outputs": num_outputs}  # Enough to rebuild it
        self.requires_grad_(False)  # Weights are only ever set by evolution, never by gradients

    def forward(self, obs):
        """Input: array of shape (8, 8, 27). Output: float array of shape (64, 78)."""
        obs = np.asarray(obs, dtype=np.float32)
        if obs.shape != OBS_SHAPE:
            raise ValueError(f"The network expects observations of shape {OBS_SHAPE} (an 8x8 map), got {obs.shape}.")
        x = torch.as_tensor(obs).permute(2, 0, 1).unsqueeze(0)  # (8, 8, 27) -> (27, 8, 8) -> (1, 27, 8, 8)
        out = self.layers(x)[0]  # (78, 8, 8)
        # Move the scores last before reshaping, so each row is one cell's 78 scores: (8, 8, 78) -> (64, 78)
        return out.permute(1, 2, 0).reshape(-1, out.shape[0]).numpy()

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
    """The GridObsNetwork with this config (GridObsNetwork.config) and these weights."""
    return GridObsNetwork(**config).set_params(params)


def save_network(network, path, fitness=None):
    """Save a network's config, weights and (optionally) fitness to a file."""
    torch.save({"config": network.config, "params": torch.as_tensor(network.get_params()), "fitness": fitness}, path)


def load_network(path):
    """Load a network saved by save_network(). Only load files you trust: unpickling can run code."""
    saved = torch.load(path)
    return network_from_params(saved["config"], saved["params"])


def outputs_to_actions(outputs, mask):
    """Give every cell the highest-scoring legal option for each of the 7 action components.

    Input:  outputs - float array of shape (num_cells, 78): each cell's score for every action option. A (78,) array
                      also works: broadcasting then gives every cell the same scores.
            mask    - int array of shape (num_cells, 78); 1 = that option is currently legal.
    Output: int32 array of shape (num_cells * 7,). A component with no legal options stays 0.
    """
    legal_scores = np.where(mask == 1, outputs, -np.inf)  # (num_cells, 78) illegal options can never be the highest
    components = np.split(legal_scores, ACTION_SPLITS, axis=1)  # The 7 components, each (num_cells, its option count)
    return np.stack([c.argmax(axis=1) for c in components], axis=1).astype(np.int32).reshape(-1)


class GridObsNetworkAgent(Agent):
    """Plays a GridObsNetwork with 78 outputs per cell.

    Every unit picks from its own cell's scores, so units can choose differently even when the same options are legal.
    """

    def __init__(self, network):
        if network.config["num_outputs"] != NUM_ACTION_OUTPUTS:
            raise ValueError(f"The network needs {NUM_ACTION_OUTPUTS} outputs, "
                             f"but has {network.config['num_outputs']}.")
        self.network = network

    def act(self, obs, mask):
        """See Agent.act for input/output shapes."""
        return outputs_to_actions(self.network(obs), mask)
