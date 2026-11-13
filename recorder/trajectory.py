"""Responsible for storing recorded game data."""

from dataclasses import dataclass
import numpy as np


@dataclass
class Trajectory:
    """
    Everything one player saw and did in one game. T = number of steps played.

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