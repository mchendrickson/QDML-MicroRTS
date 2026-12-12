"""Dominated Novelty Search and compatibility exports for neural evolution."""

from evotorch import operators
from evotorch.core import SolutionBatch
import torch

from evotorch.algorithms import SearchAlgorithm
from evotorch.algorithms.searchalgorithm import SinglePopulationAlgorithmMixin
from evotorch.neuroevolution import NEProblem

from neuroevolution_dns.convlstm_agent import ConvLSTMAgent
from neuroevolution_dns.convlstm_policy import ConvLSTMPolicy
from neuroevolution_dns.convlstm_problem import (
    ConvLSTMProblem,
    SELF_PLAY_OPPONENT,
)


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

    This version is modified such that if there are multiple candidates with no eligible neighbors,
    the ``q`` most distant of them will receive an infinite score, and the rest will receive a
    finite score by competing with each other, just like the candidates with eligible neighbors do.
    This ensures that the best candidates are preserved without potentially creating clusters of
    very similar equally fit candidates.
    """

    def __init__(
        self,
        problem: NEProblem,
        operators: list[operators.Operator],
        popsize=10,
        k=5,
        q=1,
        opponent_mode="persistent",
        **kwargs,
    ):
        if popsize < 1:
            raise ValueError("popsize must be positive")
        if k < 1:
            raise ValueError("k must be positive")
        if q < 1:
            raise ValueError("q must be positive")
        if opponent_mode not in ("persistent", "reshuffled", "mixed", "all"):
            raise ValueError(
                "opponent_mode must be 'persistent', 'reshuffled', 'mixed', or 'all'"
            )

        SearchAlgorithm.__init__(self, problem, **kwargs)
        SinglePopulationAlgorithmMixin.__init__(self)

        self.popsize = int(popsize)
        self.k = int(k)
        self.q = int(q)
        self.opponent_mode = opponent_mode
        self._operators = list(operators)
        if not self._operators:
            raise ValueError("operators must contain at least one reproduction operator")
        self._population = problem.generate_batch(self.popsize)
        bucket_initializer = getattr(problem, "initial_candidate_buckets", None)
        self._population_buckets = (
            bucket_initializer(self.popsize)
            if bucket_initializer is not None
            else None
        )
        self._target_bucket_counts = self._count_buckets(self._population_buckets)

    @property
    def population(self):
        return self._population

    @property
    def population_buckets(self):
        return (
            list(self._population_buckets)
            if self._population_buckets is not None
            else None
        )

    def set_population_buckets(self, buckets):
        if self._population_buckets is None:
            raise ValueError("this searcher does not use opponent buckets")
        buckets = [int(bucket) for bucket in buckets]
        if len(buckets) != self.popsize:
            raise ValueError("population bucket count must match popsize")
        if not set(buckets).issubset(self._target_bucket_counts):
            raise ValueError("population contains an unknown opponent bucket")
        if (
            getattr(self, "opponent_mode", "persistent") == "persistent"
            and self._count_buckets(buckets) != self._target_bucket_counts
        ):
            raise ValueError("population buckets do not match configured bucket sizes")
        self._population_buckets = buckets

    @staticmethod
    def _count_buckets(buckets):
        if buckets is None:
            return None
        return {
            bucket: buckets.count(bucket)
            for bucket in sorted(set(buckets))
        }

    def _eval_and_score(
        self,
        population: SolutionBatch,
        candidate_buckets=None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate the population and return the fitness and descriptors for each candidate."""
        population_evaluator = getattr(
            self.problem,
            "evaluate_population",
            None,
        )
        if population_evaluator is None:
            self.problem.evaluate(population)
        else:
            population_evaluator(
                population,
                candidate_buckets=candidate_buckets,
            )
        evaluations = population.evals.as_subclass(torch.Tensor)
        fitness = evaluations[:, 0]
        descriptors = evaluations[:, 1:]

        return fitness, descriptors

    def _step(self):
        if (
            self._population_buckets is not None
            and getattr(self, "opponent_mode", "persistent")
            in ("reshuffled", "mixed")
        ):
            self._population_buckets = self._shuffled_bucket_assignments(
                self.popsize
            )

        cur_fit, cur_desc = self._eval_and_score(
            self._population,
            candidate_buckets=self._population_buckets,
        )
        current_scores = self.compute_selection_scores(
            cur_fit,
            cur_desc,
            self._population_buckets,
        )
        parent_indices = self._select_reproduction_parents(
            current_scores,
            self._population_buckets,
        )
        parents = self._population[parent_indices]
        parent_buckets = (
            [self._population_buckets[index] for index in parent_indices.tolist()]
            if self._population_buckets is not None
            else None
        )

        children = parents
        for operator in self._operators:
            result = operator(children)
            if result is not None:
                children = result

        if getattr(self, "opponent_mode", "persistent") in (
            "reshuffled",
            "mixed",
        ):
            child_buckets = self._shuffled_bucket_assignments(len(children))
        else:
            child_buckets = self._assign_child_buckets(
                parent_buckets,
                len(children),
            )
        child_fit, child_desc = self._eval_and_score(
            children,
            candidate_buckets=child_buckets,
        )
        extended_pop = SolutionBatch.cat([self._population, children])
        extended_fit = torch.cat([cur_fit, child_fit])
        extended_desc = torch.cat([cur_desc, child_desc])
        extended_buckets = (
            self._population_buckets + child_buckets
            if self._population_buckets is not None
            else None
        )
        dominated_novelty = self.compute_selection_scores(
            extended_fit,
            extended_desc,
            extended_buckets,
        )
        selected_indices = self.select_population(
            dominated_novelty,
            extended_buckets,
            count=self.popsize,
        )
        self._population = extended_pop[selected_indices]
        if extended_buckets is not None:
            self._population_buckets = [
                extended_buckets[index]
                for index in selected_indices.tolist()
            ]

    def _shuffled_bucket_assignments(self, count):
        if not self._target_bucket_counts:
            return None
        bucket_ids = sorted(self._target_bucket_counts)
        bucket_order = torch.randperm(len(bucket_ids)).tolist()
        shuffled_bucket_ids = [bucket_ids[index] for index in bucket_order]
        buckets = [
            shuffled_bucket_ids[index % len(shuffled_bucket_ids)]
            for index in range(count)
        ]
        assignment_order = torch.randperm(count).tolist()
        return [buckets[index] for index in assignment_order]

    def compute_selection_scores(
        self,
        fitness: torch.Tensor,
        descriptors: torch.Tensor,
        candidate_buckets=None,
    ) -> torch.Tensor:
        """Score novelty globally or within opponent groups, per the selected mode."""
        if (
            getattr(self, "opponent_mode", "persistent") == "mixed"
            or candidate_buckets is None
        ):
            return self._compute_dominated_novelty(fitness, descriptors)
        return self._compute_bucketed_novelty(
            fitness,
            descriptors,
            candidate_buckets,
        )

    def select_population(
        self,
        scores: torch.Tensor,
        candidate_buckets=None,
        count=None,
    ) -> torch.Tensor:
        """Select survivors globally or with fixed opponent-group quotas."""
        if (
            getattr(self, "opponent_mode", "persistent") == "mixed"
            or candidate_buckets is None
        ):
            return self._select_survivors(scores, count=count)
        return self._select_bucketed_survivors(
            scores,
            candidate_buckets,
            count=count,
        )

    def _select_reproduction_parents(
        self,
        dominated_novelty: torch.Tensor,
        candidate_buckets=None,
    ) -> torch.Tensor:
        """Select reproduction parents while retaining representation per opponent."""
        parent_count = max(1, (self.popsize + 1) // 2)
        if self._has_crossover_operator:
            parent_count = max(2, parent_count)
        problem = getattr(self, "_problem", None)
        if (
            self.popsize > 1
            and any(
                opponent is SELF_PLAY_OPPONENT
                for opponent in getattr(problem, "opponents", ())
            )
        ):
            parent_count = max(2, parent_count)
        parent_count = min(parent_count, dominated_novelty.numel())
        if (
            candidate_buckets is not None
            and getattr(self, "opponent_mode", "persistent") != "mixed"
        ):
            active_buckets = sorted(set(candidate_buckets))
            parent_count = min(
                self.popsize,
                max(parent_count, len(active_buckets)),
            )
            quotas = self._allocate_bucket_quotas(
                self._target_bucket_counts,
                parent_count,
                minimum_one=True,
            )
            selected = []
            for bucket, quota in quotas.items():
                if quota == 0:
                    continue
                indices = [
                    index
                    for index, value in enumerate(candidate_buckets)
                    if value == bucket
                ]
                local_scores = dominated_novelty[indices]
                local_order = torch.topk(
                    local_scores,
                    min(quota, len(indices)),
                    largest=True,
                    sorted=True,
                ).indices.tolist()
                selected.extend(indices[index] for index in local_order)
            return torch.tensor(
                selected,
                dtype=torch.long,
                device=dominated_novelty.device,
            )
        return self._select_survivors(dominated_novelty, count=parent_count)

    def _compute_bucketed_novelty(self, fitness, descriptors, candidate_buckets):
        if candidate_buckets is None:
            return self._compute_dominated_novelty(fitness, descriptors)
        if len(candidate_buckets) != len(fitness):
            raise ValueError("candidate buckets must match evaluation count")
        scores = torch.empty_like(fitness)
        for bucket in sorted(set(candidate_buckets)):
            indices = [
                index
                for index, value in enumerate(candidate_buckets)
                if value == bucket
            ]
            index_tensor = torch.tensor(
                indices,
                dtype=torch.long,
                device=fitness.device,
            )
            scores[index_tensor] = self._compute_dominated_novelty(
                fitness[index_tensor],
                descriptors[index_tensor],
            )
        return scores

    def _assign_child_buckets(self, parent_buckets, child_count):
        if parent_buckets is None:
            return None
        if not parent_buckets:
            raise ValueError("cannot assign child buckets without parents")
        if self._has_crossover_operator:
            # EvoTorch does not expose crossover lineage, so sample the evaluation
            # bucket from the selected parents' bucket distribution.
            choices = torch.randint(len(parent_buckets), (child_count,)).tolist()
            return [parent_buckets[index] for index in choices]
        return [
            parent_buckets[index % len(parent_buckets)]
            for index in range(child_count)
        ]

    @staticmethod
    def _allocate_bucket_quotas(bucket_counts, count, minimum_one=False):
        if not bucket_counts or count < 0:
            raise ValueError("bucket counts and a non-negative selection count are required")
        if count > sum(bucket_counts.values()):
            raise ValueError("selection count cannot exceed the population size")
        quotas = {bucket: 0 for bucket in bucket_counts}
        if minimum_one:
            if count < len(bucket_counts):
                raise ValueError("selection count must include every opponent bucket")
            quotas.update({bucket: 1 for bucket in bucket_counts})
            while sum(quotas.values()) < count:
                available = [
                    bucket
                    for bucket, size in bucket_counts.items()
                    if quotas[bucket] < size
                ]
                if not available:
                    raise ValueError("cannot allocate requested bucket quotas")
                bucket = max(
                    available,
                    key=lambda value: (
                        bucket_counts[value] - quotas[value],
                        -value,
                    ),
                )
                quotas[bucket] += 1
            return quotas

        total = sum(bucket_counts.values())
        exact = {
            bucket: count * size / total
            for bucket, size in bucket_counts.items()
        }
        for bucket in quotas:
            quotas[bucket] = int(exact[bucket])
        remaining = count - sum(quotas.values())
        remainder_order = sorted(
            bucket_counts,
            key=lambda bucket: (
                exact[bucket] - quotas[bucket],
                bucket_counts[bucket],
                -bucket,
            ),
            reverse=True,
        )
        for index in range(remaining):
            quotas[remainder_order[index]] += 1
        return quotas

    def _select_bucketed_survivors(
        self,
        scores,
        candidate_buckets,
        count=None,
    ):
        if candidate_buckets is None:
            return self._select_survivors(scores, count=count)
        count = self.popsize if count is None else int(count)
        if count < 1 or count > len(scores):
            raise ValueError("count must be between 1 and the number of candidates")
        quotas = self._allocate_bucket_quotas(
            self._target_bucket_counts,
            count,
        )
        selected = []
        for bucket, quota in quotas.items():
            if quota == 0:
                continue
            indices = [
                index
                for index, value in enumerate(candidate_buckets)
                if value == bucket
            ]
            if len(indices) < quota:
                raise ValueError(
                    f"not enough candidates in opponent bucket {bucket} "
                    f"to select {quota} survivors"
                )
            index_tensor = torch.tensor(
                indices,
                dtype=torch.long,
                device=scores.device,
            )
            local_order = torch.topk(
                scores[index_tensor],
                quota,
                largest=True,
                sorted=True,
            ).indices.tolist()
            selected.extend(indices[index] for index in local_order)
        return torch.tensor(selected, dtype=torch.long, device=scores.device)

    @property
    def _has_crossover_operator(self) -> bool:
        return any(isinstance(operator, operators.CrossOver) for operator in self._operators)

    def _compute_dominated_novelty(
        self,
        fitness: torch.Tensor,
        descriptors: torch.Tensor,
    ) -> torch.Tensor:
        return self.compute_dominated_novelty(
            fitness,
            descriptors,
            k=self.k,
            q=getattr(self, "q", 1),
        )

    @staticmethod
    def compute_dominated_novelty(
        fitness: torch.Tensor,
        descriptors: torch.Tensor,
        k: int,
        q: int,
    ) -> torch.Tensor:
        """Return mean distance to each candidate's nearest fitter neighbors."""
        if k < 1:
            raise ValueError("k must be positive")
        if q < 1:
            raise ValueError("q must be positive")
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

        # Account for cases where there are fewer candidates than k.
        available_columns = min(k, descriptors.shape[0] - 1)
        
        # If there are multiple candidates with no strictly fitter neighbors, we want to
        # assign infinite novelty scores to the most distant of them. To do this, we will
        # mask out the distances to candidates that have strictly fitter neighbors, and then
        # find the nearest distances to the remaining candidates. We will then assign infinite
        # novelty scores to the most distant of those candidates.
        strictly_fitter = fitness[None, :] > fitness[:, None] # shape: (population, population)
        strictly_fitter_count = strictly_fitter.sum(dim=1) # shape: (population)
        has_strictly_fitter = strictly_fitter_count > 0 # shape: (population)
        num_unmatched = (~has_strictly_fitter).sum().item()
        if num_unmatched > 1:
            _less_fit_dists = torch.clone(distances)
            _less_fit_dists.fill_diagonal_(torch.inf)
            _less_fit_dists = _less_fit_dists.masked_fill(has_strictly_fitter[:, None], 0.0) # shape: (population, population)
            nearest_distances_to_unmatched = _less_fit_dists.topk(available_columns, largest=False, dim=1).values # shape: (population, available_columns)
            unmatched_scores = (nearest_distances_to_unmatched.sum(dim=1) / available_columns).masked_fill(has_strictly_fitter, -torch.inf) # shape: (population)

            # Select up to q most distant unmatched candidates to assign an infinite novelty score to.
            most_distant_unmatched = torch.topk(unmatched_scores, min(q, num_unmatched), largest=True, dim=0).indices # shape: (min(q, population),)
            inf_mask = torch.zeros_like(fitness, dtype=torch.bool) # shape: (population)
            inf_mask[most_distant_unmatched] = True # shape: (population)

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
            torch.full_like(fitter_count, k),
        )   # Shape: (population).

        # Get the distances to the nearest fitter neighbors.
        nearest_distances = distances.topk(     
            available_columns,
            largest=False,
            dim=1,
        ).values    # Get the available_columns smallest distances. Shape: (population, available_columns), where available_columns are sorted in ascending order by distance. But population remains in candidate order.
        
        # Create a tensor of neighbor indices to to use in masking out distances that exceed the
        # number of available fitter neighbors for each candidate. This ensure we do not include
        # ineligible distances when we calculate the mean distance to fitter neighbors.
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
        
        if num_unmatched > 1:
            # Assign infinite novelty scores to the q most distant, equally unmatched candidates, if any.
            scores = torch.where(
                inf_mask,
                torch.full_like(scores, torch.inf),
                scores,
            )
        else:
            # Assign infinite novelty scores to the candidate with no equal/fitter neighbors.
            scores = torch.where(
                has_fitter,
                scores,
                torch.full_like(scores, torch.inf),
            )
        # Return the scores for the candidates at the same indices, but assign infinite scores to
        # candidates with no fitter neighbors.
        return scores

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
