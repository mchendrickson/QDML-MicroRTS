"""Example metric showing how to write one. Replace with your own metrics."""
import numpy as np  # Array maths over the recorded game

from diversity.metric import Metric  # The abstract base class every metric inherits from

# Observation plane indices (last axis of Trajectory.obs), from the layout in agents.Agent.act:
# hit points 0-4, resources 5-9, owner 10-12 (none, this player, opponent),
# unit type 13-20 (none, resource, base, barracks, worker, light, heavy, ranged), unit action 21-26
OWNER_SELF_PLANE = 11
BARRACKS_PLANE = 16
WORKER_PLANE = 17
LIGHT_PLANE = 18
HEAVY_PLANE = 19
RANGED_PLANE = 20


def count_produced(trajectory, type_plane):
    """How many units of one type the player produced: the sum of step-to-step increases in how many it owns.

    A unit appears in the observation when its production finishes. If one dies on the same step another is
    produced, the two cancel out, so this can slightly undercount.
    """
    obs = trajectory.obs  # (T, 16, 16, 27)
    owned = (obs[..., OWNER_SELF_PLANE] == 1) & (obs[..., type_plane] == 1)  # (T, 16, 16) player's units of this type
    counts = owned.sum(axis=(1, 2)).astype(np.int64)  # (T,) how many the player owns at each step
    return int(np.clip(np.diff(counts), 0, None).sum())  # Add up only the increases


def get_all_combat_units(trajectory):
    light = count_produced(trajectory, LIGHT_PLANE)
    heavy = count_produced(trajectory, HEAVY_PLANE)
    ranged = count_produced(trajectory, RANGED_PLANE)
    return light + heavy + ranged


def get_all_units(trajectory):
    return get_all_combat_units(trajectory) + count_produced(trajectory, WORKER_PLANE)


def resources_generated(trajectory, start=0, end=None):
    """Total resources the player gained between steps start and end (increases in its bank,
ignoring spending)."""
    bank = trajectory.resources[start:end]  # (steps in range,) resources banked at each step
    return int(np.clip(np.diff(bank), 0, None).sum())  # Add up only the increases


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


class RangedVsMelee(Metric):
    """Balance between the ranged and melee units the player produced.

    -1 = only ranged units, 1 = only melee units, 0 = an equal number of each (or none of either).
    """

    def score(self, trajectory):
        ranged = count_produced(trajectory, RANGED_PLANE)
        melee = count_produced(trajectory, LIGHT_PLANE) + count_produced(trajectory, HEAVY_PLANE)
        if ranged + melee == 0:  # Produced neither: no preference either way
            return 0.0
        return (melee - ranged) / (ranged + melee)  # Ranges from -1 (all ranged) to 1 (all melee)


class WorkersVsCombatants(Metric):
    """Balance between the workers produced vs combatants the player produced.

    -1 = only workers, 1 = only combatants, 0 = an equal number of each (or none of either).
    """

    def score(self, trajectory):
        combatants = get_all_combat_units(trajectory)
        workers = count_produced(trajectory, WORKER_PLANE)
        if combatants + workers == 0:
            return 0.0
        return (combatants - workers) / (combatants + workers)


class EarlyEconomyVsLateEconomy(Metric):
    """ Determine whether most of the resources are made in the beginning of the game or late in the game

    -1 is a super early economic boom, 1 is super late rolling economy.
    """

    def score(self, trajectory):
        half = trajectory.num_steps // 2
        resources_first_half = resources_generated(trajectory, start=0, end=half)
        resources_total = resources_generated(trajectory)
        if resources_total == 0:  # Nothing happened in this game
            return 0.0
        percentage_first_half = resources_first_half / resources_total
        return -((2 * percentage_first_half) - 1)


class BarracksVsWorkers(Metric):
    def score(self, trajectory):
        workers = count_produced(trajectory, WORKER_PLANE)
        barracks = count_produced(trajectory, BARRACKS_PLANE)
        if barracks + workers == 0:
            return 0.0
        return (barracks - workers) / (barracks + workers)


class HeavyVsAllUnits(Metric):
    """Share of the player's produced units (workers and combat units) that were heavy.

    -1 = no heavy units, 1 = only heavy units, 0 = half were heavy (or no units produced).
    """

    def score(self, trajectory):
        heavy = count_produced(trajectory, HEAVY_PLANE)
        total = get_all_units(trajectory)
        if total == 0:
            return 0.0
        return (2 * heavy - total) / total


class LightVsAllUnits(Metric):
    """Share of the player's produced units (workers and combat units) that were light.

    -1 = no light units, 1 = only light units, 0 = half were light (or no units produced).
    """

    def score(self, trajectory):
        light = count_produced(trajectory, LIGHT_PLANE)
        total = get_all_units(trajectory)
        if total == 0:
            return 0.0
        return (2 * light - total) / total


class RangedVsAllUnits(Metric):
    """Share of the player's produced units (workers and combat units) that were ranged.

    -1 = no ranged units, 1 = only ranged units, 0 = half were ranged (or no units produced).
    """

    def score(self, trajectory):
        ranged = count_produced(trajectory, RANGED_PLANE)
        total = get_all_units(trajectory)
        if total == 0:
            return 0.0
        return (2 * ranged - total) / total


class WorkersVsAllUnits(Metric):
    """Share of the player's produced units (workers and combat units) that were workers.

    -1 = no workers, 1 = only workers, 0 = half were workers (or no units produced).
    """

    def score(self, trajectory):
        workers = count_produced(trajectory, WORKER_PLANE)
        total = get_all_units(trajectory)
        if total == 0:
            return 0.0
        return (2 * workers - total) / total
