"""Plays genomes against opponents, scores their games, and runs those games in parallel during training."""
import multiprocessing as mp
from functools import partial

import numpy as np
from gym_microrts import microrts_ai
from nevopy.processing.base_scheduler import ProcessingScheduler

from agents import RandomAgent
from diversity import GameRecorder
from diversity.example_metrics import get_all_units, resources_generated
from main import play
from neuroevolution.network import ObsNeatAgent, genome_from_state, genome_state

DEFAULT_MAP = "maps/16x16/basesWorkers16x16.xml"  # The network expects a 16x16 map
DEFAULT_OPPONENT = "randomBiasedAI"
OPPONENT_OWNER_PLANE = 12  # Observation plane that is 1 where a unit belongs to the opponent

# Each progress term of the fitness adds up to PROGRESS_WEIGHT, reached at these amounts. The three together are worth
# less than the gap between results, so a better result always beats more progress
PROGRESS_WEIGHT = 0.1
RESOURCES_SCALE = 20
UNITS_SCALE = 10
KILLS_SCALE = 10


def make_opponent(name, seed=0):
    """The opponent called name: "random" (Python RandomAgent), or the name of a Java bot in microrts_ai."""
    if name == "random":
        return RandomAgent(seed=seed)
    bot = getattr(microrts_ai, name, None)
    if bot is None:
        raise ValueError(f"Unknown opponent {name!r}: expected \"random\" or a bot in gym_microrts.microrts_ai.")
    return bot


def opponent_units_lost(trajectory):
    """How many of the opponent's units died: the sum of step-to-step decreases in how many it has."""
    counts = trajectory.obs[..., OPPONENT_OWNER_PLANE].sum(axis=(1, 2)).astype(np.int64)  # (T,) opponent units per step
    return int(np.clip(-np.diff(counts), 0, None).sum())  # Add up only the decreases


def game_fitness(trajectory):
    """Score one game, always >= 0 (NEvoPy shares out offspring by fitness, which breaks on negative values).

    The result (win 1, draw 0.5, loss 0) decides most of it. Early networks almost never win, so that alone would give
    selection nothing to work with: progress adds up to 0.3 more, for gathering, producing and killing.
    """
    result = 1.0 if trajectory.won else 0.5 if trajectory.winner is None else 0.0
    progress = (min(resources_generated(trajectory) / RESOURCES_SCALE, 1.0)
                + min(get_all_units(trajectory) / UNITS_SCALE, 1.0)
                + min(opponent_units_lost(trajectory) / KILLS_SCALE, 1.0))
    return result + PROGRESS_WEIGHT * progress


def evaluate_state(state, opponents, map_paths, max_steps):
    """Fitness of a genome_state(): its mean game_fitness over every (map, opponent) pair."""
    agent = ObsNeatAgent(genome_from_state(state))
    fitnesses = []
    for map_path in map_paths:
        for name in opponents:
            recorder = GameRecorder()
            winner = play(agent, make_opponent(name), map_path=map_path, max_steps=max_steps, render=False,
                          verbose=False, recorder=recorder)
            fitnesses.append(game_fitness(recorder.trajectories(winner)[0]))
    return float(np.mean(fitnesses))


class GameScheduler(ProcessingScheduler):
    """Tells NEvoPy how to score a generation: func runs on each genome's plain-data state, in worker processes.

    Each process can host only one JVM, so parallel games need processes. NEvoPy's own schedulers can't be used for
    those, because they would have to pickle the genomes (see network.genome_state). num_workers=0 plays in this process.
    """

    def __init__(self, num_workers):
        # "spawn" starts each worker fresh, so no JVM state is copied from this process
        self.pool = mp.get_context("spawn").Pool(num_workers) if num_workers > 0 else None

    def run(self, items, func):
        states = [genome_state(genome) for genome in items]
        if self.pool is None:
            return [func(state) for state in states]
        return self.pool.map(func, states, chunksize=1)  # Results come back in the order of states

    def close(self):
        if self.pool is not None:
            self.pool.terminate()  # Kill the workers outright: on macOS a JVM can hang while shutting down


def fitness_function(opponents, map_paths, max_steps):
    """The func to give GameScheduler. A partial of a module-level function, so it can be sent to workers."""
    return partial(evaluate_state, opponents=opponents, map_paths=map_paths, max_steps=max_steps)
