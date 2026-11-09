"""The EvoTorch search algorithms train.py can use, and how each is set up.

Two kinds:
- Distribution-based (SNES, PGPE, CEM, CMAES): keep a Gaussian over the weights, sample a generation from it, and move
  it towards the better samples. Their centre is the distribution's mean, saved as center_network.pt.
- Population-based (GA, COSYNE): keep a population of networks, and breed the next one from the fittest. They have no
  centre.

Most algorithms score `popsize` networks per generation, so the same --population costs the same number of games.
The exceptions: GA also scores its first population once, in generation 1, and CoSyNE rescores a shuffled copy of its
whole population every generation on top of the new children, about 1.5 * popsize in all.
"""
from enum import Enum

from evotorch.algorithms import CEM, CMAES, PGPE, SNES, Cosyne, GeneticAlgorithm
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
}


def make_searcher(algorithm, problem, popsize, stdev_init, center):
    """The EvoTorch searcher for algorithm.

    stdev_init: for the distribution-based algorithms, the initial spread around center. For GA and CoSyNE, the
                mutation size (their first population is sampled around center by GameProblem).
    """
    algorithm = Algorithm(algorithm)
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
