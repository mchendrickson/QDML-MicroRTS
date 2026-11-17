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
    """Evolve solutions using the competition function from the DNS paper.

    Each candidate is scored by its mean distance to its ``k`` nearest
    higher-fitness candidates. Candidates with no higher-fitness candidates
    receive an infinite score.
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

    def _step(self):
        self.problem.evaluate(self._population)
        current_evaluations = self._population.evals.as_subclass(torch.Tensor)
        current_fitness = current_evaluations[:, 0]
        current_descriptors = current_evaluations[:, 1:]
        current_scores = self._compute_dominated_novelty(
            current_fitness,
            current_descriptors,
        )
        parent_indices = self._select_reproduction_parents(current_scores)
        parents = self._population[parent_indices]

        children = parents
        for operator in self._operators:
            children = operator(children)

        extended_pop = SolutionBatch.cat([self._population, children])
        self.problem.evaluate(extended_pop)
        evaluations = extended_pop.evals.as_subclass(torch.Tensor)
        fitness = evaluations[:, 0]
        descriptors = evaluations[:, 1:]

        dominated_novelty = self._compute_dominated_novelty(
            fitness,
            descriptors,
        )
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

        distances = torch.cdist(descriptors, descriptors)
        fitter = fitness[None, :] > fitness[:, None]
        distances = distances.masked_fill(~fitter, torch.inf)
        fitter_count = fitter.sum(dim=1)
        neighbor_count = torch.minimum(
            fitter_count,
            torch.full_like(fitter_count, self.k),
        )

        available_columns = min(self.k, descriptors.shape[0])
        nearest_distances = distances.topk(
            available_columns,
            largest=False,
            dim=1,
        ).values
        neighbor_positions = torch.arange(
            available_columns,
            device=fitness.device,
        )[None, :]
        valid_distances = nearest_distances.masked_fill(
            neighbor_positions
            >= neighbor_count[:, None],
            0.0,
        )
        scores = valid_distances.sum(dim=1)
        has_fitter = fitter_count > 0
        scores = scores / neighbor_count.clamp_min(1)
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
