"""The EvoTorch search algorithms train.py can use, and how each is set up.

Three kinds:
- Distribution-based (SNES, PGPE, CEM, CMAES): keep a Gaussian over the weights, sample a generation from it, and move
  it towards the better samples. Their centre is the distribution's mean, saved as center_network.pt.
- Population-based (GA, COSYNE): keep a population of networks, and breed the next one from the fittest. They have no
  centre.
- Quality-diversity (MAP-Elites): keeps a grid of networks, one cell per range of diversity-metric scores, and in each
  cell only the fittest network seen with scores in that range.

Most algorithms score `popsize` networks per generation, so the same --population costs the same number of games.
The exceptions: GA also scores its first population once, in generation 1, and CoSyNE rescores a shuffled copy of its
whole population every generation on top of the new children, about 1.5 * popsize in all. MAP-Elites ignores popsize:
it scores one child per grid cell every generation, plus the starting networks in generation 1.
"""
from enum import Enum

import torch
from evotorch.algorithms import CEM, CMAES, PGPE, SNES, Cosyne, GeneticAlgorithm, MAPElites
from evotorch.operators import GaussianMutation, SimulatedBinaryCrossOver

TOURNAMENT_SIZE = 4  # GA and CoSyNE pick each parent as the fittest of this many random networks


class Algorithm(str, Enum):
    """A search algorithm. The value is what --algorithm takes."""

    # SNES: Separable Natural Evolution Strategy. Keeps a mean and one standard deviation per weight. Each generation it
    # ranks the samples and follows the natural gradient: the mean moves towards the better samples, and each weight's
    # spread widens if good samples lay far from the mean on it, or narrows if they lay close. Scales well to many
    # weights because it ignores correlations between them.
    SNES = "snes"

    # PGPE: Policy Gradients with Parameter-based Exploration. Also a mean and one spread per weight, but samples in
    # mirrored pairs (mean + noise and mean - noise), so comparing each pair's fitness gives a low-noise gradient
    # estimate. The mean's update goes through ClipUp, an optimiser like momentum SGD with a cap on step size.
    PGPE = "pgpe"

    # CEM: Cross-Entropy Method. The simplest distribution method: sample a generation, keep the fittest quarter (the
    # elites), and set the new mean and spread to the elites' mean and spread. No gradients or learning rates.
    CEM = "cem"

    # CMA-ES: Covariance Matrix Adaptation Evolution Strategy. Moves the mean to a weighted average of the best samples,
    # and adapts the spread from the path the mean has recently travelled: long straight runs grow the step size,
    # zig-zags shrink it. Full CMA-ES learns correlations between all weights; this is the separable (diagonal) version,
    # one spread per weight, since a full 5,090 x 5,090 matrix would be far too slow.
    CMAES = "cmaes"

    # GA: Genetic Algorithm. Keeps a population of networks, not a distribution. Parents are picked by tournament (the
    # fittest of a few random networks), children are made by simulated binary crossover (mixing each weight of two
    # parents) then Gaussian mutation (adding small noise), and the best of parents and children survive (elitism).
    GA = "ga"

    # CoSyNE: Cooperative Synapse Neuroevolution. A GA that also, every generation, shuffles each single weight among
    # the population's networks, with better networks' weights less likely to move. Good weights can then spread and
    # be tried in combination with other networks' weights, not just inherited as a whole network.
    COSYNE = "cosyne"

    # MAP-Elites: Multi-dimensional Archive of Phenotypic Elites. Splits the range of each diversity metric into bins,
    # making a grid of cells. Every generation, children are bred from the cells' networks as in the GA (tournament
    # selection, simulated binary crossover, Gaussian mutation), one per cell, the children play, and
    # each child is offered to the cell its metric scores fall in: it takes the cell if the cell is empty or it is
    # fitter than the network there. The result is the best network found for every combination of play styles.
    MAP_ELITES = "map-elites"

    def __str__(self):
        return self.value  # So argparse lists choices as "snes", not "Algorithm.SNES"

    @property
    def description(self):
        return DESCRIPTIONS[self]


DESCRIPTIONS = {
    Algorithm.SNES: "separable natural evolution strategy: one spread per weight, natural-gradient updates",
    Algorithm.PGPE: "policy gradients with parameter-based exploration, with the ClipUp optimiser",
    Algorithm.CEM: "cross-entropy method: refit the Gaussian to the fittest quarter of each generation",
    Algorithm.CMAES: "CMA-ES, separable (diagonal) since a full covariance matrix is too big for thousands of weights",
    Algorithm.GA: "genetic algorithm: tournament selection, simulated binary crossover, Gaussian mutation, elitism",
    Algorithm.COSYNE: "cooperative synapse neuroevolution: GA that also shuffles single weights between networks",
    Algorithm.MAP_ELITES: "MAP-Elites: a grid over diversity-metric scores, keeping the fittest network in each cell; "
                          "children bred by GA crossover and mutation",
}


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


def make_searcher(algorithm, problem, popsize, stdev_init, center, num_bins=5):
    """The EvoTorch searcher for algorithm.

    stdev_init: for the distribution-based algorithms, the initial spread around center. For GA, CoSyNE and MAP-Elites,
                the mutation size (their first population is sampled around center by GameProblem).
    num_bins:   MAP-Elites only: bins per diversity metric (problem.metric_names).
    """
    algorithm = Algorithm(algorithm)
    if algorithm is Algorithm.MAP_ELITES:
        # re_evaluate=False, as for GA: each elite keeps the score it won its cell with, so a generation costs one game
        # set per cell. Children are bred with the GA's operators: tournament-selected parents from the archive, simulated
        # binary crossover, then Gaussian mutation
        grid = make_feature_grid(len(problem.metric_names), num_bins)
        return MAPElites(problem, feature_grid=grid, re_evaluate=False, operators=[
            SimulatedBinaryCrossOver(problem, tournament_size=TOURNAMENT_SIZE, eta=8),
            GaussianMutation(problem, stdev=stdev_init),
        ])
    if algorithm is Algorithm.SNES:
        return SNES(problem, popsize=popsize, stdev_init=stdev_init, center_init=center)
    if algorithm is Algorithm.PGPE:
        return PGPE(problem, popsize=popsize, stdev_init=stdev_init, center_init=center,
                    center_learning_rate=0.01, stdev_learning_rate=0.1)
    if algorithm is Algorithm.CEM:
        return CEM(problem, popsize=popsize, stdev_init=stdev_init, center_init=center, parenthood_ratio=0.25)
    if algorithm is Algorithm.CMAES:
        return CMAES(problem, popsize=popsize, stdev_init=stdev_init, center_init=center, separable=True)
    if algorithm is Algorithm.GA:
        # re_evaluate=False: parents keep their old fitness instead of replaying their games, so a generation costs
        # popsize games, not twice that. The catch: with noisy games, a lucky parent can survive on one good score
        return GeneticAlgorithm(problem, popsize=popsize, re_evaluate=False, operators=[
            SimulatedBinaryCrossOver(problem, tournament_size=TOURNAMENT_SIZE, eta=8),
            GaussianMutation(problem, stdev=stdev_init),
        ])
    return Cosyne(problem, popsize=popsize, tournament_size=TOURNAMENT_SIZE, mutation_stdev=stdev_init)
