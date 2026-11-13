"""Abstract base class for diversity metrics"""

from abc import ABC, abstractmethod
import numpy as np

from recorder.trajectory import Trajectory  # Container for one player's recorded game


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
