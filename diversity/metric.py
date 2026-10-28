"""Abstract base class for diversity metrics, and the recorded game data they score."""
from abc import ABC, abstractmethod  # Tools for defining abstract classes and methods
from dataclasses import dataclass  # Simple container classes

import numpy as np  # Array maths for the recorded game data


@dataclass
class Trajectory:
    """Everything one player saw and did in one game. T = number of steps played.

    Recorded from the Java game state, so it's available for Python agents and Java bots alike. Every array is
    from this player's point of view: in obs, owner plane 11 is this player's units and plane 12 the opponent's.
    """
    obs: np.ndarray     # (T, 16, 16, 27) uint8 - observation before each step (layout described in agents.Agent.act)
    mask: np.ndarray    # (T, 256, 78) bool     - legal options before each step; a cell row with any True
                        #                         holds one of this player's units that could be given an action
    action: np.ndarray  # (T, 256, 7) int8      - the actions this player's units actually started each step, as the
                        #                         7 components described in agents.base. All 0 (NOOP) where no action
                        #                         started, including requested actions the game couldn't carry out
    resources: np.ndarray
    player: int         # 0 or 1 - which player this trajectory belongs to
    winner: object      # 0 (player 0 won), 1 (player 1 won) or None (draw / hit max_steps)

    @property
    def num_steps(self):
        """Number of steps the game lasted."""
        return len(self.action)

    @property
    def won(self):
        """True if this player won the game."""
        return self.winner == self.player

    @property
    def unit_mask(self):
        """(T, 256) bool - True where this player had a unit it could command that step (only those actions count)."""
        return self.mask.any(axis=2)


class Metric(ABC):
    """Base class for one diversity metric: turns a player's recorded games into one score in [-1, 1].

    To make a new metric, subclass this and implement score(). Override score_games() instead if the metric
    needs to look at all games together rather than averaging a per-game score.
    """

    @property
    def name(self):
        """Label for this metric in the output vector. Defaults to the class name."""
        return type(self).__name__

    @abstractmethod
    def score(self, trajectory):
        """Score one game. Input: a Trajectory. Output: a float in [-1, 1]."""

    def score_games(self, trajectories):
        """Score all of a player's games. Input: list of Trajectory. Output: a float in [-1, 1].

        Default: the mean of the per-game scores (which stays in [-1, 1]).
        """
        return float(np.mean([self.score(t) for t in trajectories]))
