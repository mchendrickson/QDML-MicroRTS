"""Example metric showing how to write one. Replace with your own metrics."""
import numpy as np  # Array maths over the recorded game

from diversity.metric import Metric  # The abstract base class every metric inherits from

# Observation plane indices (last axis of Trajectory.obs), from the layout in agents.Agent.act:
# hit points 0-4, resources 5-9, owner 10-12 (none, this player, opponent),
# unit type 13-20 (none, resource, base, barracks, worker, light, heavy, ranged), unit action 21-26
OWNER_SELF_PLANE = 11  # 1 where the unit belongs to the player being measured
LIGHT_PLANE = 18  # 1 where the unit is a light unit
HEAVY_PLANE = 19  # 1 where the unit is a heavy unit


def count_produced(trajectory, type_plane):
    """How many units of one type the player produced: the sum of step-to-step increases in how many it owns.

    A unit appears in the observation when its production finishes. If one dies on the same step another is
    produced, the two cancel out, so this can slightly undercount.
    """
    obs = trajectory.obs  # (T, 16, 16, 29)
    owned = (obs[..., OWNER_SELF_PLANE] == 1) & (obs[..., type_plane] == 1)  # (T, 16, 16) player's units of this type
    counts = owned.sum(axis=(1, 2)).astype(np.int64)  # (T,) how many the player owns at each step
    return int(np.clip(np.diff(counts), 0, None).sum())  # Add up only the increases


class HeavyVsLight(Metric):
    """Balance between the heavy and light units the player produced.

    -1 = only light units, 1 = only heavy units, 0 = an equal number of each (or none of either).
    """

    def score(self, trajectory):
        light = count_produced(trajectory, LIGHT_PLANE)  # Light units produced this game
        heavy = count_produced(trajectory, HEAVY_PLANE)  # Heavy units produced this game
        if light + heavy == 0:  # Produced neither: no preference either way
            return 0.0
        return (heavy - light) / (heavy + light)  # Ranges from -1 (all light) to 1 (all heavy)
