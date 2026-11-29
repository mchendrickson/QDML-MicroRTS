"""Dominated Novelty Search and compatibility exports for neural evolution."""

from evotorch import operators
from evotorch.core import SolutionBatch
import torch

from evotorch.algorithms import SearchAlgorithm
from evotorch.algorithms.searchalgorithm import SinglePopulationAlgorithmMixin
from evotorch.neuroevolution import NEProblem

from neuroevolution_dns.convlstm_agent import ConvLSTMAgent
from neuroevolution_dns.convlstm_policy import ConvLSTMPolicy
from neuroevolution_dns.convlstm_problem import ConvLSTMProblem


class DominatedNoveltySearch(
    SearchAlgorithm,
    SinglePopulationAlgorithmMixin,
):
    """
    Evolve solutions using the competition function from the DNS paper.

    Each candidate is scored by its mean distance to its ``k`` nearest
    eligible neighbors. A neighbor is eligible if it has fitness greater
    than or equal to the candidate's fitness (excluding the candidate itself).

    Candidates with no eligible neighbors receive an infinite score.
    """

    def __init__(
        self,
        problem: NEProblem,
        operators: list[operators.Operator],
        popsize=10,
        k=5,
        **kwargs,
    ):
        if popsize < 1:
            raise ValueError("popsize must be positive")
        if k < 1:
            raise ValueError("k must be positive")

        SearchAlgorithm.__init__(self, problem, **kwargs)
        SinglePopulationAlgorithmMixin.__init__(self)

        self.popsize = int(popsize)
        self.k = int(k)
        self._operators = list(operators)
        if not self._operators:
            raise ValueError("operators must contain at least one reproduction operator")
        self._population = problem.generate_batch(self.popsize)

    @property
    def population(self):
        return self._population
    
    def _eval_and_score(self, population: SolutionBatch) -> torch.Tensor:
        """Evaluate the population and compute their DNS scores."""
        self.problem.evaluate(population)
        evaluations = population.evals.as_subclass(torch.Tensor)
        fitness = evaluations[:, 0]
        descriptors = evaluations[:, 1:]
        
        return self._compute_dominated_novelty(fitness, descriptors)

    def _step(self):
        current_scores = self._eval_and_score(self._population) # TODO: see if we can cache rather than evaluate parents twice effectively. This plays two simulations as is.
        parent_indices = self._select_reproduction_parents(current_scores)
        parents = self._population[parent_indices]

        children = parents
        for operator in self._operators:
            children = operator(children)

        extended_pop = SolutionBatch.cat([self._population, children])
        dominated_novelty = self._eval_and_score(extended_pop)
        selected_indices = self._select_survivors(
            dominated_novelty,
            count=self.popsize,
        )
        self._population = extended_pop[selected_indices]

    def _select_reproduction_parents(
        self,
        dominated_novelty: torch.Tensor,
    ) -> torch.Tensor:
        """Select the highest-scoring half of the population for reproduction."""
        parent_count = max(1, (self.popsize + 1) // 2)
        if self._has_crossover_operator:
            parent_count = max(2, parent_count)
        parent_count = min(parent_count, dominated_novelty.numel())
        return self._select_survivors(dominated_novelty, count=parent_count)

    @property
    def _has_crossover_operator(self) -> bool:
        return any(isinstance(operator, operators.CrossOver) for operator in self._operators)

    def _compute_dominated_novelty(
        self,
        fitness: torch.Tensor,
        descriptors: torch.Tensor,
    ) -> torch.Tensor:
        """Return mean distance to each candidate's nearest fitter neighbors."""
        if fitness.ndim != 1:
            raise ValueError("fitness must be one-dimensional")
        if descriptors.ndim != 2:
            raise ValueError("descriptors must have shape (population, descriptor_dim)")
        if descriptors.shape[0] != fitness.shape[0]:
            raise ValueError("fitness and descriptors must have matching lengths")
        
        # Row index represents the candidate, and column index represents the neighbor.
        # Entry is the distance from the candidate to the neighbor in descriptor space.
        distances = torch.cdist(descriptors, descriptors)   # Shape: (population, population).
        
        # Create a boolean table indicating which candidates are fitter than each candidate.
        # An entry is true if the candidate in that row is less than or equally fit to the neighbor
        # in that column. We choose "less than or equal to" because we want equal valued candidates
        # to compete with each other, otherwise they would all be assigned infinite novelty scores
        # regardless of how close they are to each other in descriptor space.
        # The diagonal is false because a candidate is not fitter than itself.
        # The row index represents the candidate, and the column index represents the neighbor. 
        fitter = fitness[None, :] >= fitness[:, None] # shape: (population, population)
        fitter.fill_diagonal_(False)
        
        # Assign infinite distance to pairings that are ineligible for comparison (i.e., where the
        # neighbor is not fitter than the candidate). This is needed as topk will sort the distances
        # and pick the smallest, so we need to ensure that ineligible comparisions are largest to
        # not get picked. This part has nothing to do with the fact that the fittest candidate in
        # the population will be assigned infinite score, that happens later.
        distances = distances.masked_fill(~fitter, torch.inf)
        
        # Calculate the number of fitter neighbors for each candidate.
        fitter_count = fitter.sum(dim=1)    # Shape: (population). 
        
        # Limit the number of neighbors considered to at most the number of fitter neighbors or k.
        # Each entry represents the number of neighbors that will be considered for that candidate
        # at the same index.
        neighbor_count = torch.minimum(
            fitter_count,
            torch.full_like(fitter_count, self.k),
        )   # Shape: (population).

        # Get the distances to the nearest fitter neighbors.
        available_columns = min(self.k, descriptors.shape[0])   # Account for cases where there are fewer candidates than k.
        nearest_distances = distances.topk(     
            available_columns,
            largest=False,
            dim=1,
        ).values    # Get the available_columns smallest distances. Shape: (population, available_columns), where available_columns are sorted in ascending order by distance. But population remains in candidate order.
        
        # Create a tensor of neighbor indices to to use in masking out distances that exceed the
        # number of available fitter neighbors for each candidate. This ensure we do not include
        # infinite distances when we calculate the mean distance to fitter neighbors.
        neighbor_positions = torch.arange(
            available_columns,
            device=fitness.device,
        )[None, :]
        
        # Fill the positions that would be infinite with zeros.
        valid_distances = nearest_distances.masked_fill(
            neighbor_positions >= neighbor_count[:, None],
            0.0,
        )
        scores = valid_distances.sum(dim=1) # Sum the distances to the nearest fitter neighbors for each candidate. Ineligible neighbors (those that are not fitter) will add zero to the sum. Candidates with no fitter neighbors will have a sum of zero.
        has_fitter = fitter_count > 0
        scores = scores / neighbor_count.clamp_min(1) # Divide the sum of distances by the number of that candidate's fitter neighbors, ensuring we don't divide by zero for candidates with no fitter neighbors.
        
        # Return the scores for the candidates at the same indices, but assign infinite scores to
        # candidates with no fitter neighbors.
        return torch.where(
            has_fitter,
            scores,
            torch.full_like(scores, torch.inf),
        )

    def _compute_novelty(
        self,
        descriptors: torch.Tensor,
        fitness: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return DNS novelty when fitness is supplied, otherwise plain kNN novelty."""
        if fitness is not None:
            return self._compute_dominated_novelty(fitness, descriptors)
        if descriptors.ndim != 2:
            raise ValueError("descriptors must have shape (population, descriptor_dim)")
        if descriptors.shape[0] < 2:
            return torch.zeros(
                descriptors.shape[0],
                dtype=descriptors.dtype,
                device=descriptors.device,
            )
        distances = torch.cdist(descriptors, descriptors)
        distances.fill_diagonal_(torch.inf)
        neighbor_count = min(self.k, descriptors.shape[0] - 1)
        return distances.topk(neighbor_count, largest=False, dim=1).values.mean(dim=1)

    def _select_survivors(
        self,
        dominated_novelty: torch.Tensor,
        count=None,
    ) -> torch.Tensor:
        """Select candidates with the highest DNS competition scores."""
        count = self.popsize if count is None else int(count)
        if count < 1 or count > dominated_novelty.numel():
            raise ValueError("count must be between 1 and the number of candidates")
        return torch.topk(
            dominated_novelty,
            count,
            largest=True,
            sorted=True,
        ).indices


__all__ = [
    "ConvLSTMAgent",
    "ConvLSTMPolicy",
    "ConvLSTMProblem",
    "DominatedNoveltySearch",
]
