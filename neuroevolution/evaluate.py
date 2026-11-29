"""Plays networks against opponents, scores their games, and runs those games in parallel during training."""
import multiprocessing as mp
import os
import xml.etree.ElementTree as ET
from functools import partial

import gym_microrts
import numpy as np
import torch
from evotorch import Problem
from gym_microrts import microrts_ai

from agents import RandomAgent
from diversity import GameRecorder, Metric, diversity_metrics
from diversity.diversity_metrics import (BARRACKS_PLANE, WORKER_PLANE, count_produced, get_all_combat_units,
                                         resources_generated)
from main import play
from neuroevolution.network import GridObsNetwork, GridObsNetworkAgent, network_from_params

# The built-in map sets, by map size (--map-size). Each has 11 maps of one base and one worker per player, the bases
# placed differently on each. There's no 16x16 version of the Obstacle map, so the 16x16 set has the K map instead.
MAPS = {
    8: ["maps/8x8/basesWorkers8x8.xml",
        "maps/8x8/basesWorkers8x8B.xml",
        "maps/8x8/basesWorkers8x8C.xml",
        "maps/8x8/basesWorkers8x8D.xml",
        "maps/8x8/basesWorkers8x8E.xml",
        "maps/8x8/basesWorkers8x8F.xml",
        "maps/8x8/basesWorkers8x8G.xml",
        "maps/8x8/basesWorkers8x8H.xml",
        "maps/8x8/basesWorkers8x8I.xml",
        "maps/8x8/basesWorkers8x8J.xml",
        "maps/8x8/basesWorkers8x8Obstacle.xml"],
    16: ["maps/16x16/basesWorkers16x16.xml",
         "maps/16x16/basesWorkers16x16B.xml",
         "maps/16x16/basesWorkers16x16C.xml",
         "maps/16x16/basesWorkers16x16D.xml",
         "maps/16x16/basesWorkers16x16E.xml",
         "maps/16x16/basesWorkers16x16F.xml",
         "maps/16x16/basesWorkers16x16G.xml",
         "maps/16x16/basesWorkers16x16H.xml",
         "maps/16x16/basesWorkers16x16I.xml",
         "maps/16x16/basesWorkers16x16J.xml",
         "maps/16x16/basesWorkers16x16K.xml"],
}
DEFAULT_MAP_SIZE = 8
DEFAULT_MAPS = MAPS[DEFAULT_MAP_SIZE]
MICRORTS_DIR = os.path.join(os.path.dirname(gym_microrts.__file__), "microrts")  # Map paths are relative to this


def map_size(map_path):
    """(width, height) of a map, read from its file; map_path is relative to MICRORTS_DIR, as the env takes it."""
    root = ET.parse(os.path.join(MICRORTS_DIR, map_path)).getroot()
    return int(root.get("width")), int(root.get("height"))

SELF_PLAY = "self"  # Opponent name meaning "a network from the self-play pool" (the current elites)
DEFAULT_OPPONENTS = ["lightRushAI", "POHeavyRush", "POWorkerRush", "PORangedRush", "coacAI", SELF_PLAY]
BASE_PLANE = 15  # Observation plane that is 1 where a unit is a base

# Fitness for one game (game_fitness): the result, plus a reward for each thing the network did
WIN_REWARD, DRAW_REWARD, LOSS_REWARD = 20.0, 10.0, 0.0  # A coacAI win gets COACAI_WIN_MULTIPLIER x WIN_REWARD
RESOURCE_REWARD = 0.1  # Per resource harvested (returned to the network's bank)
WORKER_REWARD = 0.1  # Per worker produced
BUILDING_REWARD = 0.5  # Per building (base or barracks) constructed
COMBAT_UNIT_REWARD = 4.0  # Per light, heavy or ranged unit produced
COACAI_WIN_MULTIPLIER = 3  # A win against coacAI scores this many times WIN_REWARD
# A game's production reward (resources, workers, buildings and combat units together) never exceeds this. It's below
# the 10-point gap between results, so production never lifts a loss above a draw or a draw above a win.
PRODUCTION_REWARD_LIMIT = 8.0


def make_opponent(name, seed=0):
    """The opponent called name: "random" (Python RandomAgent), or the name of a Java bot in microrts_ai.

    SELF_PLAY ("self") is also a valid opponent name, but its network comes from the self-play pool, so it isn't built
    here: this returns None for it.
    """
    if name == SELF_PLAY:
        return None
    if name == "random":
        return RandomAgent(seed=seed)
    bot = getattr(microrts_ai, name, None)
    if bot is None:
        raise ValueError(f"Unknown opponent {name!r}: expected \"random\" or a bot in gym_microrts.microrts_ai.")
    return bot


def all_metric_names():
    """Names of every Metric subclass defined in diversity.example_metrics, in the order they're defined there."""
    return [name for name, cls in vars(diversity_metrics).items()
            if isinstance(cls, type) and issubclass(cls, Metric) and cls.__module__ == diversity_metrics.__name__]


def make_metric(name):
    """The metric called name: a Metric subclass in diversity.example_metrics, e.g. "HeavyVsLight"."""
    if name not in all_metric_names():
        raise ValueError(f"Unknown metric {name!r}: expected one of {', '.join(all_metric_names())}.")
    return getattr(diversity_metrics, name)()


def game_fitness(trajectory, opponent_name):
    """Score one game against opponent_name: +20 for a win (COACAI_WIN_MULTIPLIER times that, 60, against coacAI),
    +10 for a draw (including hitting max_steps), 0 for a loss, plus a production reward: +0.1 per resource
    harvested, +0.1 per worker produced, +0.5 per building constructed and +4 per combat unit produced, capped at
    PRODUCTION_REWARD_LIMIT (8) per game.

    Units and buildings count when they appear on the map (count_produced), so the starting base and workers don't.
    """
    result = WIN_REWARD if trajectory.won else DRAW_REWARD if trajectory.winner is None else LOSS_REWARD
    # result already holds one WIN_REWARD, so a coacAI win adds the other (COACAI_WIN_MULTIPLIER - 1)
    result += WIN_REWARD * (COACAI_WIN_MULTIPLIER - 1) if trajectory.won and opponent_name == "coacAI" else 0
    buildings = count_produced(trajectory, BASE_PLANE) + count_produced(trajectory, BARRACKS_PLANE)
    production_reward = min(PRODUCTION_REWARD_LIMIT,
                            RESOURCE_REWARD * resources_generated(trajectory)
                            + WORKER_REWARD * count_produced(trajectory, WORKER_PLANE)
                            + BUILDING_REWARD * buildings
                            + COMBAT_UNIT_REWARD * get_all_combat_units(trajectory))
    result += production_reward
    return result


def evaluate_params(params, map_paths, self_play_params=None, *, config, opponents, max_steps, metric_names,
                    opponent_weights=None):
    """Score the network with this config and weights on map_paths. Returns (fitness, features, bot_wins).

    fitness:  its game_fitness over every (map, opponent) pair, averaged over maps and weighted over opponents by
              opponent_weights (one per opponent; None = equal weights).
    features: one score in [-1, 1] per name in metric_names, each the metric's score_games over all of the network's
              games.
    bot_wins: {scripted opponent name: games won against it}, one entry per opponent other than SELF_PLAY.

    map_paths:        the maps this network plays (GameProblem samples them per network).
    self_play_params: needed when opponents includes SELF_PLAY. One weight vector per map in map_paths: the self-play
                      opponent the network meets on that map (picked from the self-play pool by GameProblem).
    """
    agent = GridObsNetworkAgent(network_from_params(config, params))
    fitnesses = np.zeros((len(map_paths), len(opponents)))
    trajectories = []  # The network's side of every game
    bot_wins = {name: 0 for name in opponents if name != SELF_PLAY}
    for i, map_path in enumerate(map_paths):
        for j, name in enumerate(opponents):
            if name == SELF_PLAY:
                opponent = GridObsNetworkAgent(network_from_params(config, self_play_params[i]))
            else:
                opponent = make_opponent(name)
            recorder = GameRecorder()
            winner = play(agent, opponent, map_path=map_path, max_steps=max_steps, render=False,
                          verbose=False, recorder=recorder)
            trajectories.append(recorder.trajectories(winner)[0])
            fitnesses[i, j] = game_fitness(trajectories[-1], name)
            if name != SELF_PLAY and trajectories[-1].won:
                bot_wins[name] += 1
    fitness = float(np.average(fitnesses.mean(axis=0), weights=opponent_weights))
    return fitness, [make_metric(name).score_games(trajectories) for name in metric_names], bot_wins


def init_worker():
    """Each worker runs one small network: one thread each stops 20 workers fighting over the CPU's cores."""
    torch.set_num_threads(1)


class GameProblem(Problem):
    """The EvoTorch problem: maximise the fitness of a GridObsNetwork's weights, playing a batch's games in parallel.

    Each process can host only one JVM, so parallel games need processes. EvoTorch's own num_actors would start them
    with ray; a plain process pool does the same job with less to go wrong. num_workers=0 plays in this process.

    New networks that EvoTorch asks the problem for (MAP-Elites' starting networks) are each a freshly built
    GridObsNetwork, so every one has its own PyTorch initial weights (see _fill).

    metric_names: the diversity metrics (in diversity.diversity_metrics) every network is also scored with, at least
                  one. Their scores go in each solution's eval data, after the fitness, in this order.

    Maps: each network plays maps_per_network maps drawn at random (without repeats) from map_paths; None plays them
    all. Every opponent plays on the same maps.

    Self-play: when opponents includes SELF_PLAY, each network meets one network from self.self_play_pool per map,
    picked at random. The pool starts as just init_center; train.py sets it before generation 1 and replaces it after
    every generation (set_self_play_pool).
    """

    def __init__(self, network_config, opponents, map_paths, max_steps, num_workers, init_center, init_stdev,
                 metric_names, seed=None, opponent_weights=None, maps_per_network=None):
        if not metric_names:
            raise ValueError("GameProblem needs at least one metric name.")
        if maps_per_network is not None and not 1 <= maps_per_network <= len(map_paths):
            raise ValueError(f"maps_per_network must be between 1 and {len(map_paths)}, got {maps_per_network}.")
        self.network_config = network_config
        self.init_center = torch.as_tensor(init_center, dtype=torch.float32)
        self.init_stdev = init_stdev
        self.fitness = partial(evaluate_params, config=network_config, opponents=opponents, max_steps=max_steps,
                               opponent_weights=opponent_weights,
                               metric_names=tuple(metric_names))  # Module-level, so it can go to workers
        self.metric_names = list(metric_names)
        self.self_play = SELF_PLAY in opponents
        self.map_paths = list(map_paths)
        self.maps_per_network = maps_per_network or len(self.map_paths)
        self.self_play_pool = [np.asarray(init_center, dtype=np.float32)]  # Until the first generation has elites
        self.rng = np.random.default_rng(seed)  # Picks each network's maps and self-play opponents
        self.bot_wins = {}  # Weights (as bytes) -> that network's {scripted opponent: games won}; see bot_record
        super().__init__("max", solution_length=GridObsNetwork(**network_config).num_params(), dtype=torch.float32,
                         seed=seed, eval_data_length=len(self.metric_names))
        # "spawn" starts each worker fresh, so no JVM state is copied from this process
        self.pool = (mp.get_context("spawn").Pool(num_workers, initializer=init_worker) if num_workers > 0
                     else None)

    def _fill(self, values):
        """Fill values, shape (n, num_params), with n new networks' weights, writing into it in place.

        Each row gets its own freshly built network, so the starting networks are independent rather than copies of
        one network with noise added. Their weights come from PyTorch's global generator, seeded by --seed.
        """
        for row in values:  # Each row is a view into values, so copy_ fills values itself
            row.copy_(torch.as_tensor(GridObsNetwork(**self.network_config).get_params(), dtype=torch.float32))

    def set_self_play_pool(self, pool):
        """Replace the self-play pool: a list of weight vectors, the networks later batches play as SELF_PLAY."""
        if len(pool) == 0:
            raise ValueError("The self-play pool needs at least one network.")
        self.self_play_pool = [np.asarray(p, dtype=np.float32) for p in pool]

    def _job(self, params):
        """The arguments for scoring one network: (params, its maps, its self-play opponent on each map or None)."""
        picks = self.rng.choice(len(self.map_paths), size=self.maps_per_network, replace=False)
        maps = [self.map_paths[k] for k in sorted(picks)]
        opponents = None
        if self.self_play:  # Drawn from the pool with replacement
            opponents = [self.self_play_pool[k] for k in self.rng.integers(len(self.self_play_pool), size=len(maps))]
        return params, maps, opponents

    def _evaluate_batch(self, batch):
        params = [row for row in batch.values.detach().cpu().numpy()]
        jobs = [self._job(p) for p in params]
        if self.pool is None:
            results = [self.fitness(*job) for job in jobs]
        else:
            results = self.pool.starmap(self.fitness, jobs, chunksize=1)  # Results come back in the order of jobs
        fitnesses, features, bot_wins = zip(*results)
        for p, wins in zip(params, bot_wins):
            self.bot_wins[np.asarray(p, dtype=np.float32).tobytes()] = wins
        batch.set_evals(torch.tensor(fitnesses, dtype=torch.float32),
                        torch.tensor(features, dtype=torch.float32).reshape(len(params), -1))

    def bot_record(self, params):
        """The scored network with these weights' {scripted opponent: games won}, or None if it wasn't scored here.

        Each network plays maps_per_network games against each scripted opponent.
        """
        return self.bot_wins.get(np.asarray(params, dtype=np.float32).tobytes())

    def keep_bot_records(self, params_list):
        """Forget the bot records of every network not in params_list (e.g. the current elites), to save memory."""
        keep = {np.asarray(p, dtype=np.float32).tobytes() for p in params_list}
        self.bot_wins = {key: wins for key, wins in self.bot_wins.items() if key in keep}

    def close(self):
        if self.pool is not None:
            self.pool.terminate()  # Kill the workers outright: on macOS a JVM can hang while shutting down
