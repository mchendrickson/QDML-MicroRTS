"""The network and agent: a small convolution unit shrinks the observation, then a NEvoPy NEAT network picks actions."""
import pickle  # Saves genome states to disk

import numpy as np  # Array maths for the observation, outputs and actions

from agents.base import ACTION_SPLITS, Agent  # Where each action component starts in the 78 options, and the base class
from nevopy.fixed_topology.genomes import FixedTopologyGenome  # Network whose layers never change shape
from nevopy.fixed_topology.layers.tf_layers import TFConv2DLayer  # Convolution layer NEvoPy can evolve
from nevopy.genetic_algorithm.config import GeneticAlgorithmConfig  # Evolution settings for the convolution unit
from nevopy.neat.config import NeatConfig  # Evolution settings for the NEAT network
from nevopy.neat.genes import NodeGene  # One node of a NEAT network
from nevopy.neat.genomes import FixTopNeatGenome  # A fixed-topology network that feeds into a NEAT network

OBS_SHAPE = (16, 16, 27)  # Height, width and planes of one observation (layout described in agents.Agent.act)
PATCH_SIZE = 4  # The convolution reads the map in non-overlapping 4x4 patches, so 16x16 becomes 4x4
NUM_ACTION_OUTPUTS = 78  # One network output per option in a cell's action mask (layout described in agents.base)


class ObsNeatNetwork:
    """Maps one observation to a NEAT network's outputs: (16, 16, 27) -> (4, 4, filters) -> flatten -> NEAT.

    self.genome is an ordinary NEvoPy genome, so it can be evolved by passing it as NeatPopulation's base_genome.
    """

    def __init__(self, num_outputs=NUM_ACTION_OUTPUTS, filters=4, initial_connections=True):
        conv_unit = FixedTopologyGenome(
            layers=[TFConv2DLayer(filters=filters, kernel_size=(PATCH_SIZE, PATCH_SIZE), strides=(PATCH_SIZE, PATCH_SIZE))],
            config=GeneticAlgorithmConfig(),
            input_shape=(1,) + OBS_SHAPE,  # Keras layers expect a batch axis, here a batch of one observation
        )
        side = OBS_SHAPE[0] // PATCH_SIZE  # Width and height of the map after the convolution
        self.genome = FixTopNeatGenome(fito_genome=conv_unit, num_neat_inputs=side * side * filters,
                                       num_neat_outputs=num_outputs, config=NeatConfig(),
                                       initial_neat_connections=initial_connections)

    def process(self, obs):
        """Input: int array of shape (16, 16, 27). Output: float array of shape (num_outputs,)."""
        return self.genome.process(to_batch(obs))


def to_batch(obs):
    """The observation as the float batch of one that the convolution expects: shape (1, 16, 16, 27)."""
    return np.asarray(obs, dtype=np.float32)[np.newaxis]


def genome_state(genome):
    """A genome as plain data, for saving it or sending it to another process.

    Needed because pickling a genome itself fails with a RecursionError: its nodes and connections all point at each
    other, and at 4992 connections that chain is too deep for pickle. That rules out genome.save() as well.
    """
    conv_weights = genome.fito_genome.layers[0].weights
    return {
        "num_outputs": len(genome.output_nodes),
        "filters": conv_weights[0].shape[-1],  # Kernel weights have shape (height, width, planes, filters)
        "conv_weights": conv_weights,
        "hidden_nodes": [node.id for node in genome.hidden_nodes],
        "connections": [(c.id, c.from_node.id, c.to_node.id, c.weight, c.enabled) for c in genome.connections],
        "fitness": genome.fitness,
    }


def genome_from_state(state):
    """Rebuild the genome that genome_state() described."""
    genome = ObsNeatNetwork(state["num_outputs"], state["filters"], initial_connections=False).genome
    genome.fito_genome.layers[0].weights = state["conv_weights"]
    genome.fitness = state["fitness"]
    nodes = {node.id: node for node in genome.nodes()}  # Input, bias and output nodes get the same ids in every genome
    for node_id in state["hidden_nodes"]:
        nodes[node_id] = NodeGene(node_id, NodeGene.Type.HIDDEN, genome.config.hidden_nodes_activation,
                                  genome.config.initial_node_activation)
        genome.hidden_nodes.append(nodes[node_id])
    for cid, from_id, to_id, weight, enabled in state["connections"]:
        genome.add_connection(cid, nodes[from_id], nodes[to_id], enabled=enabled, weight=weight)
    return genome


def save_genome(genome, path):
    """Save a genome to a file, as its plain-data state."""
    with open(path, "wb") as f:
        pickle.dump(genome_state(genome), f)


def load_genome(path):
    """Load a genome saved by save_genome(). Only load files you trust: unpickling can run code."""
    with open(path, "rb") as f:
        return genome_from_state(pickle.load(f))


def outputs_to_actions(outputs, mask):
    """Give every cell the highest-scoring legal option for each of the 7 action components.

    Input:  outputs - float array of shape (78,): one score per action option, shared by every unit.
            mask    - int array of shape (num_cells, 78); 1 = that option is currently legal.
    Output: int32 array of shape (num_cells * 7,). A component with no legal options stays 0.
    """
    legal_scores = np.where(mask == 1, outputs, -np.inf)  # (num_cells, 78) illegal options can never be the highest
    components = np.split(legal_scores, ACTION_SPLITS, axis=1)  # The 7 components, each (num_cells, its option count)
    return np.stack([c.argmax(axis=1) for c in components], axis=1).astype(np.int32).reshape(-1)


class ObsNeatAgent(Agent):
    """Plays a genome with 78 outputs, such as ObsNeatNetwork().genome or one evolved from it.

    The genome sees the whole map once per step, so all units share one set of scores: they only choose differently
    when different options are legal for them.
    """

    def __init__(self, genome):
        if len(genome.output_nodes) != NUM_ACTION_OUTPUTS:
            raise ValueError(f"The genome needs {NUM_ACTION_OUTPUTS} outputs, but has {len(genome.output_nodes)}.")
        self.genome = genome

    def bind(self, client, utt, player):
        """Called by main.play() before each game. Clears activations left over from the previous game."""
        self.genome.reset()

    def act(self, obs, mask):
        """See Agent.act for input/output shapes."""
        return outputs_to_actions(np.asarray(self.genome.process(to_batch(obs))), mask)
