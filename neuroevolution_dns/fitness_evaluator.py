from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch

from agents.base import Agent
from diversity.diversity_metrics import (
    BARRACKS_PLANE,
    WORKER_PLANE,
    count_produced,
    get_all_combat_units,
    resources_generated,
)
from game import Game
from recorder.trajectory import Trajectory

# TODO: Normalize w_score and w_outcome so that they sum to 1.0

BASE_PLANE = 15

@dataclass(frozen=True)
class Outcome:
    """
    Numeric values for game outcomes.
    
    Example usage:
        win = Outcome.WIN
        bigger_win = Outcome(WIN=2.0).WIN   # Notice how we can create a new Outcome with different values if desired.
    """
    WIN: float = 1.0
    LOSS: float = -1.0
    DRAW: float = 0.0


class FitnessEvaluator(ABC):
    """
    Abstract base class for evaluating the fitness of an Agent in a Game.
    
    Subclasses must implement the eval_score method to define how the score is calculated based on
    the game state and trajectories.
    
    Once instantiated, the FitnessEvaluator can be called with weights for score and outcome, along
    with the trajectories of both players, to compute a final fitness value. Call the instance like
    a function.
    
    Attributes:
        game (Game): The game instance in which the agent is evaluated.
        agent_player_num (int): The player number of the agent (0 or 1).
        opponent_player_num (int): The player number of the opponent (0 or 1).
        outcome (Outcome): An instance of the Outcome class defining the numeric values for win,
            loss, and draw.
    """
    @classmethod
    def get_agent_player(cls, game: Game, agent: Agent) -> int:
        """Determine the agent's player number based on its identity."""
        if game.p0 is agent:
            return 0 
        elif game.p1 is agent:
            return 1
        else:
            raise ValueError("Agent is not one of the players in this game.")
    
    def __init__(self, game: Game, agent_player_num: int, outcome: Outcome = Outcome):
        self.game = game
        self.agent_player_num = agent_player_num
        self.opponent_player_num = 1 - self.agent_player_num
        self.outcome = outcome
        
    def __call__(self, w_score, w_outcome, trajectories):
        """
        Determine the game outcome, calculate the score, and determine the final fitness value based
        on the weighted combination of score and outcome.
        
        w_score: weight for the score component
        w_outcome: weight for the outcome component
        trajectories: list of Trajectory objects for both players
        """
        return w_score * self.scale_score(self.eval_score(trajectories)) + w_outcome * self.get_outcome(trajectories)

    def evaluate_game(
        self,
        w_score,
        w_outcome,
        trajectories,
        *,
        opponent_name=None,
    ):
        """Evaluate a game with optional opponent context for specialized evaluators."""
        return self(w_score, w_outcome, trajectories)
    
    def get_outcome(self, trajectories: list[Trajectory]) -> float:
        """Determine the outcome of the game for the agent."""
        agent_trajectory = next(t for t in trajectories if t.player == self.agent_player_num)
        if agent_trajectory.winner is None:
            return self.outcome.DRAW
        elif agent_trajectory.winner == self.agent_player_num:
            return self.outcome.WIN
        else:
            return self.outcome.LOSS
        
    def agent_mask(self, obs: torch.Tensor) -> torch.Tensor:
        """Create a mask for the agent's units based on the owner plane."""
        owner_plane = 11 + self.agent_player_num
        return obs[..., owner_plane] == 1
    
    def scale_score(self, score: float) -> float:
        """
        Scales a [0, 1] score to the range [-1, 1] by default. Evaluators that need different
        scaling should override this method.
        """
        return 2 * score - 1.0

    @abstractmethod
    def eval_score(self, trajectories: list[Trajectory]) -> float:
        """Evaluate the score based on the game state and trajectories."""
        raise NotImplementedError("Subclasses must implement the eval_score method.")


def evaluate_fitness(
    evaluator,
    w_score,
    w_outcome,
    trajectories,
    *,
    opponent_name=None,
):
    """Evaluate built-in FitnessEvaluators with context while preserving callable adapters."""
    if isinstance(evaluator, FitnessEvaluator):
        return evaluator.evaluate_game(
            w_score,
            w_outcome,
            trajectories,
            opponent_name=opponent_name,
        )
    return evaluator(w_score, w_outcome, trajectories)


class ProductionOutcomeFitness(FitnessEvaluator):
    """Use fixed outcome rewards plus capped production; score/outcome weights are ignored."""

    WIN_REWARD = 20.0
    DRAW_REWARD = 10.0
    LOSS_REWARD = 0.0
    RESOURCE_REWARD = 0.1
    WORKER_REWARD = 0.1
    BUILDING_REWARD = 0.5
    COMBAT_UNIT_REWARD = 4.0
    COACAI_WIN_MULTIPLIER = 3.0
    PRODUCTION_REWARD_LIMIT = 8.0

    def eval_score(self, trajectories: list[Trajectory]) -> float:
        """Return the production reward for the agent's trajectory."""
        agent_trajectory = next(
            trajectory
            for trajectory in trajectories
            if trajectory.player == self.agent_player_num
        )
        buildings = count_produced(
            agent_trajectory,
            BASE_PLANE,
        ) + count_produced(agent_trajectory, BARRACKS_PLANE)
        production_reward = (
            self.RESOURCE_REWARD * resources_generated(agent_trajectory)
            + self.WORKER_REWARD * count_produced(
                agent_trajectory,
                WORKER_PLANE,
            )
            + self.BUILDING_REWARD * buildings
            + self.COMBAT_UNIT_REWARD * get_all_combat_units(agent_trajectory)
        )
        return min(self.PRODUCTION_REWARD_LIMIT, production_reward)

    def __call__(self, w_score, w_outcome, trajectories):
        return self.evaluate_game(w_score, w_outcome, trajectories)

    def evaluate_game(
        self,
        w_score,
        w_outcome,
        trajectories,
        *,
        opponent_name=None,
    ):
        agent_trajectory = next(
            trajectory
            for trajectory in trajectories
            if trajectory.player == self.agent_player_num
        )
        if agent_trajectory.won:
            result = self.WIN_REWARD
            if opponent_name == "coacAI":
                result += self.WIN_REWARD * (self.COACAI_WIN_MULTIPLIER - 1.0)
        elif agent_trajectory.winner is None:
            result = self.DRAW_REWARD
        else:
            result = self.LOSS_REWARD
        return result + self.eval_score(trajectories)
    


class WinOrMaximalDominance(FitnessEvaluator):
    """
    Award maximum fitness for a win. Otherwise, evaluate performance using
    maximal dominance.

    Wins receive 1.0 regardless of dominance. Losses (and optionally draws)
    receive a score in [-1, 1] based on the dominance ratio.
    """

    def __init__(
        self,
        ratio_evaluator: FitnessEvaluator,
        game: Game,
        agent_player_num: int,
        outcome: Outcome = Outcome,
        draw_is_win: bool = False,
    ):
        super().__init__(game, agent_player_num, outcome)
        self.ratio_evaluator = ratio_evaluator
        self.draw_is_win = draw_is_win

    def eval_score(self, trajectories: list[Trajectory]) -> float:
        return self.ratio_evaluator.eval_score(trajectories)

    def __call__(self, w_score, w_outcome, trajectories):
        result = self.get_outcome(trajectories)

        if result == self.outcome.WIN:
            return self.outcome.WIN

        if result == self.outcome.DRAW and self.draw_is_win:
            return self.outcome.WIN

        return w_score * self.scale_score(self.eval_score(trajectories)) + w_outcome * self.get_outcome(trajectories)


# TODO: scale_score() made this class redundant... maybe... We could just use MeanForceRatio with a different scale_score() implementation.
class MaximalDominanceRatio(FitnessEvaluator):
    """
    Evaluate the agent's dominance over the opponent based on the ratio of their forces and resources.
    
    The score is scaled to the range [-1, 1] (by the base class), where 1 indicates complete dominance and -1 indicates
    complete subjugation. If the Agent loses with a high average dominance, it is penalized less
    than if it loses with a low average dominance. Wining is rewarded with greater dominance
    rewarding the most.
    
    Formula: 2 * (dominance_ratio) - 1
    
    Attributes:
        ratio_evaluator (FitnessEvaluator): An instance of a FitnessEvaluator that calculates the
            dominance ratio based on the game state and trajectories.
    """
    def __init__(self, ratio_evaluator: FitnessEvaluator, game: Game, agent_player_num: int, outcome: Outcome = Outcome):
        super().__init__(game, agent_player_num, outcome)
        self.ratio_evaluator = ratio_evaluator
        
    def eval_score(self, trajectories: list[Trajectory]) -> float:
        return self.ratio_evaluator.eval_score(trajectories) # ratio_evaluator returns a score in [0, 1], but base class scales it to [-1, 1].


class EqualChallengeRatio(FitnessEvaluator):
    """
    Evaluate the agent's performance in a balanced challenge scenario.
    
    The goal is to maintain a dominance ratio where neither player is dominant over the other. The
    score is scaled to the range [0, 1]. Regardless of the outcome, the agent is penalized most for
    either dominating or being dominated too much. By default, the agent is rewarded more by
    winning, but this can be configured depending on how you weigh the score and outcome when
    calling the fitness evaluator.
    
    Formula: 1 - 2 * |dominance_ratio - 0.5|
    
    Attributes:
        ratio_evaluator (FitnessEvaluator): An instance of a FitnessEvaluator that calculates the
            dominance ratio based on the game state and trajectories.
    """
    def __init__(self, ratio_evaluator: FitnessEvaluator, game: Game, agent_player_num: int, outcome: Outcome = Outcome):
        super().__init__(game, agent_player_num, outcome)
        self.ratio_evaluator = MaximalDominanceRatio(ratio_evaluator, game, agent_player_num, outcome)
        
    def scale_score(self, score: float) -> float:
        """Reward ratios near one half and penalize strong imbalances."""
        return 1.0 - abs(2.0 * score - 1.0)

    def eval_score(self, trajectories: list[Trajectory]) -> float:
        return self.ratio_evaluator.eval_score(trajectories)
    
    
class MeanForceRatio(FitnessEvaluator):
    """
    Evaluate the agent's performance based on the mean force ratio over the course of the game.
    
    The force ratio is calculated as the percentage of the total force belonging to the agent.
    The score is normalized by the number of steps in the game. Force is defined as the agent's
    total HP-adjusted cost of all their units on the map, plus half of their unspent resources.
    
    Formula: mean_force_ratio = (game_total_agent_force / game_total_agent_force + game_total_opponent_force)
    
    Proposed alternative formula: mean_force_ratio = (sum of force ratios at each step) / (number of steps)
    
    Attributes:
        game (Game): The game instance.
        agent (Agent): The agent being evaluated.
        outcome (Outcome): The values for win, loss, and draw.
    """
    def __init__(self, game: Game, agent_player_num: int, outcome: Outcome = Outcome):
        super().__init__(game, agent_player_num, outcome)
        self.cost_mask = None  # To be initialized in eval_score
        self.inv_max_hp_mask = None  # To be initialized in eval_score

    def scale_score(self, score: float) -> float:
        return score # [0, 1] range by design, but can be changed if needed.

    def _init_masks_lazily(self):
        # Start index at 15 to capture only non-resource unit types:
        # base, barracks, worker, light, heavy, ranged
        if self.cost_mask is None or self.inv_max_hp_mask is None:
            self.cost_mask = torch.from_numpy(
                self.game.info.get_unit_cost_mask
            ).float()[:, :1, :1, 15:21]
            self.inv_max_hp_mask = torch.from_numpy(
                self.game.info.get_unit_max_hp_mask
            ).float()[:, :1, :1, 15:21]

    def eval_score(self, trajectories: list[Trajectory]) -> float:
        """
        Calculate the mean force ratio for the agent over the course of the game.
        
        NOTE: An alternate implementation could be to calculate the mean force ratio at each step
        and then average those ratios, but this implementation calculates the total forces for both
        players and then computes the ratio. May want to try the other way if it seems agents have
        certain preferances in terms of resource aqcuisition or game length or something...
        """
        self._init_masks_lazily()
        
        # Get trajectories for the agent and opponent.
        agent_trajectory = next(t for t in trajectories if t.player == self.agent_player_num)
        opponent_trajectory = next(t for t in trajectories if t.player == self.opponent_player_num)
        
        # Get the unspent resources for agent, observation, and step count.
        obs = torch.from_numpy(agent_trajectory.obs).float()  # shape: (steps, height, width, 27)
        agent_resources = self.get_unspent_resources(agent_trajectory)
        
        # Calculate resource score by discounting sum of unspent resources over the game by half
        agent_resource_score = agent_resources.sum() * 0.5
        opponent_resource_score = self.get_unspent_resources(opponent_trajectory).sum() * 0.5
        
        # Get the player force planes for both players. [p0, p1]
        player_forces = self.player_force_planes(obs).sum(dim=(0,1,2))   # shape: (2)
        
        # Add resource scores to the player forces.
        player_forces[self.agent_player_num] += agent_resource_score
        player_forces[self.opponent_player_num] += opponent_resource_score
        
        # Calculate the mean force ratio over the course of the game.
        force_ratio = player_forces[self.agent_player_num] / player_forces.sum() # percentage of total force belonging to the agent
                
        return force_ratio.item()
              
    def player_force_planes(self, obs: torch.Tensor):
        """
        Return the two planes where each cell in each plane is the the hp adjusted cost of the
        unit residing in that cell. Each plane represents units belonging to one of the two players.
        """
        # get hp adjusted costs of all units
        hp_frac = self.hp_fraction(obs)
        hp_adjusted_costs = self.hp_adjusted_cost(hp_frac)
        
        # compress all units into one plane
        compressed = hp_adjusted_costs.sum(dim=-1)  # Only one unit occupies a cell so this adds one number with all zeros, if there is a unit in the cell.
        
        # multiply compressed plane by each player plane. Only each player's units will be multiplied with their plane.
        return compressed.unsqueeze(-1) * (obs[..., 11:13] == 1).float() # player 0, player 1
        
    def get_unspent_resources(self, trajectory: Trajectory) -> torch.Tensor:
        # Convert resource histories to tensors.
        # Each should contain the unspent resources at each recorded step.
        return torch.as_tensor(
            trajectory.resources,
            dtype=torch.float32
        ).reshape(-1)
    
    def cur_hp_mask(self, obs: torch.Tensor) -> torch.Tensor:
        """
        Return the current HPs of the unit types occupying each cell. The HP is stored in the
        plane representing the unit type of the unit at that cell. That is, if there is a unit in
        that map cell, its current HP is stored in the plane corresponding to its unit type.
        Returned shape: (steps, height, width, 6) for the 6 non-resource unit types (base, barracks,
        worker, light, heavy, ranged).
        """
        # Get a single plane representing the current HP of the units in each cell of the plane
        unit_hps = torch.argmax(obs[..., 0:5], dim=-1)
        # repeat the unit_hps plane 6 times to match the shape of the non-resource unit type planes 
        stacked = torch.stack([unit_hps] * 6, dim=-1)

        return stacked * obs[..., 15:21] # base, barracks, worker, light, heavy, ranged
    
    def hp_fraction(self, obs: torch.Tensor) -> torch.Tensor:
        """Return the fraction of HP remaining for each unit type in each cell."""
        return self.cur_hp_mask(obs) * self.inv_max_hp_mask
    
    def hp_adjusted_cost(self, hp_fraction: torch.Tensor) -> torch.Tensor:
        """Return the cost of each unit type in each cell, adjusted by its current HP fraction."""
        return self.cost_mask * hp_fraction


class ProgressiveMeanForceRatio(MeanForceRatio):
    """Score force reductions according to whether the agent is ahead or behind."""

    def scale_score(self, score: float) -> float:
        return score

    def eval_score(self, trajectories: list[Trajectory]) -> float:
        """Average positive force events while ahead and negative ones while behind."""
        self._init_masks_lazily()

        agent_trajectory = next(
            t for t in trajectories
            if t.player == self.agent_player_num
        )
        opponent_trajectory = next(
            t for t in trajectories
            if t.player == self.opponent_player_num
        )

        obs = torch.as_tensor(agent_trajectory.obs, dtype=torch.float32)
        forces = self.player_force_planes(obs).sum(dim=(1, 2))

        agent_resources = self.get_unspent_resources(agent_trajectory)
        opponent_resources = self.get_unspent_resources(opponent_trajectory)
        forces[:, self.agent_player_num] += agent_resources * 0.5
        forces[:, self.opponent_player_num] += opponent_resources * 0.5

        agent_force = forces[:, self.agent_player_num]
        opponent_force = forces[:, self.opponent_player_num]
        agent_change = agent_force[1:] - agent_force[:-1]
        opponent_change = opponent_force[1:] - opponent_force[:-1]

        positive_events = (
            (agent_force[1:] > opponent_force[1:])
            & (opponent_change < 0)
        )
        negative_events = (
            (agent_force[1:] < opponent_force[1:])
            & (agent_change < 0)
        )

        total_force = (agent_force[1:] + opponent_force[1:]).clamp_min(1e-8)
        positive_rewards = (
            agent_force[1:] / total_force
        ) * positive_events.float()
        negative_rewards = (
            opponent_force[1:] / total_force
        ) * negative_events.float()
        num_events = positive_events.sum() + negative_events.sum()

        if num_events == 0:
            return 0.0

        return ((positive_rewards.sum() - negative_rewards.sum()) / num_events).item()


class EqualProgressRatio(EqualChallengeRatio):
    """Reward progress while favoring a balanced force ratio."""

    def scale_score(self, score: float) -> float:
        """Convert the signed progressive score to a balance score in [0, 1]."""
        return 1.0 - abs(score)

    def __init__(
        self,
        game: Game,
        agent_player_num: int,
        outcome: Outcome = Outcome,
    ):
        ratio_evaluator = ProgressiveMeanForceRatio(
            game,
            agent_player_num,
            outcome,
        )
        super().__init__(ratio_evaluator, game, agent_player_num, outcome)