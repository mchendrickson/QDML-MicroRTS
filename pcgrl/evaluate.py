"""EvaluateIndividual (Algorithm 1, lines 1-8): play a structure's controller against every opponent on randomly chosen
maps, then score its fitness (win rate) and behaviour descriptors (diversity metrics)."""
import multiprocessing as mp
from dataclasses import dataclass

import numpy as np
from gym_microrts import microrts_ai

from agents import ControllerAgent
from diversity import GameRecorder
from diversity.diversity_metrics import (BARRACKS_PLANE, WORKER_PLANE, EarlyEconomyVsLateEconomy, HeavyVsLight,
                                         RangedVsMelee, WorkersVsCombatants, count_produced, get_all_combat_units,
                                         resources_generated)
from main import play

# Games against a bot are deterministic, so different maps (not reps) give different games
# Variant A is skipped: it is identical to basesWorkers8x8.xml
DEFAULT_MAPS = tuple(f"maps/8x8/basesWorkers8x8{variant}.xml" for variant in ("", *"BCDEFGHIJ"))
DEFAULT_OPPONENTS = (microrts_ai.lightRushAI,)

# game_fitness, from the GridNet-NeuroEvolution-Map-Elites branch's neuroevolution/evaluate.py
BASE_PLANE = 15  # Observation plane that is 1 where a unit is a base
WIN_REWARD, DRAW_REWARD, LOSS_REWARD = 20.0, 10.0, 0.0  # A coacAI win gets COACAI_WIN_MULTIPLIER x WIN_REWARD
RESOURCE_REWARD = 0.1  # Per resource harvested (returned to the bank)
WORKER_REWARD = 0.1  # Per worker produced
BUILDING_REWARD = 0.5  # Per building (base or barracks) constructed
COMBAT_UNIT_REWARD = 4.0  # Per light, heavy or ranged unit produced
COACAI_WIN_MULTIPLIER = 3
PRODUCTION_REWARD_LIMIT = 8.0  # Below the 10-point gap between results, so production never changes a result's rank


def game_fitness(trajectory, opponent_name):
    """Score one game: the result (win 20, or 60 against coacAI; draw 10; loss 0) plus a production reward of 0.1 per
    resource harvested, 0.1 per worker, 0.5 per building and 4 per combat unit produced, capped at
    PRODUCTION_REWARD_LIMIT."""
    result = WIN_REWARD if trajectory.won else DRAW_REWARD if trajectory.winner is None else LOSS_REWARD
    result += WIN_REWARD * (COACAI_WIN_MULTIPLIER - 1) if trajectory.won and opponent_name == "coacAI" else 0
    buildings = count_produced(trajectory, BASE_PLANE) + count_produced(trajectory, BARRACKS_PLANE)
    production_reward = min(PRODUCTION_REWARD_LIMIT,
                            RESOURCE_REWARD * resources_generated(trajectory)
                            + WORKER_REWARD * count_produced(trajectory, WORKER_PLANE)
                            + BUILDING_REWARD * buildings
                            + COMBAT_UNIT_REWARD * get_all_combat_units(trajectory))
    return result + production_reward


@dataclass
class EvalResult:
    fitness: float  # What the archive compares elites by (higher is better)
    descriptors: np.ndarray  # One score in [-1, 1] per metric: where the structure lands in the archive
    win_rate: float
    games: int
    mean_steps: float


class Evaluator:
    """Plays a structure's controller against every opponent, reps times each, on maps_per_eval maps drawn at random
    for each structure (None = every map).

    target_win_rate: None = fitness is the win rate (as in the paper). A value such as 0.5 makes fitness peak at
                     that win rate instead (1 at the target, falling linearly to 0 at the furthest possible win rate).
    use_game_fitness: fitness is the mean game_fitness of the structure's games instead (target_win_rate is ignored).
    """

    def __init__(self, representation, metrics=None, opponents=DEFAULT_OPPONENTS, map_paths=DEFAULT_MAPS, reps=1,
                 max_steps=1000, target_win_rate=None, maps_per_eval=1, seed=None, use_game_fitness=False):
        self.representation = representation  # Turns structures into controllers
        if metrics is None:  # One archive dimension per metric
            metrics = [HeavyVsLight(), RangedVsMelee(), WorkersVsCombatants(), EarlyEconomyVsLateEconomy()]
        self.metrics = list(metrics)
        self.opponents = list(opponents)  # Java bots from microrts_ai
        self.map_paths = list(map_paths)
        self.reps = reps  # Games per (map, opponent). Controllers and most bots are deterministic, so 1 is usual
        self.maps_per_eval = maps_per_eval  # Maps drawn for each structure; None = every map
        self.rng = np.random.default_rng(seed)  # Draws the maps
        self.max_steps = max_steps  # Step limit per game
        self.target_win_rate = target_win_rate
        self.use_game_fitness = use_game_fitness
        self.cache = {}  # Structure key -> EvalResult, so re-generated structures aren't replayed

    @property
    def games_per_eval(self):
        """How many games one structure plays."""
        num_maps = len(self.map_paths) if self.maps_per_eval is None else self.maps_per_eval
        return num_maps * len(self.opponents) * self.reps

    def sample_games(self):
        """The games for one structure, as (map path, opponent) pairs: every opponent on maps_per_eval random maps
        (drawn without replacement), or on every map if maps_per_eval is None."""
        maps = self.map_paths
        if self.maps_per_eval is not None:
            maps = [maps[i] for i in self.rng.choice(len(maps), size=self.maps_per_eval, replace=False)]
        return [(map_path, opponent) for map_path in maps for opponent in self.opponents for _ in range(self.reps)]

    def play_game(self, structure, map_path, opponent):
        """Play one game and return the controller's (Trajectory, opponent name); the controller is player 0."""
        agent = ControllerAgent(self.representation.decode(structure), horizon=self.max_steps)
        recorder = GameRecorder()
        winner = play(agent, opponent, map_path=map_path, max_steps=self.max_steps, render=False, verbose=False,
                      recorder=recorder)
        return recorder.trajectories(winner)[0], opponent.__name__

    def summarize(self, games):
        """The EvalResult of a structure's games, as (Trajectory, opponent name) pairs."""
        trajectories = [t for t, _ in games]
        score = sum(1.0 if t.won else 0.5 if t.winner is None else 0.0 for t in trajectories)
        win_rate = score / len(trajectories)
        return EvalResult(
            fitness=(float(np.mean([game_fitness(t, name) for t, name in games])) if self.use_game_fitness
                     else self.fitness(win_rate)),
            descriptors=np.array([m.score_games(trajectories) for m in self.metrics]),
            win_rate=win_rate,
            games=len(trajectories),
            mean_steps=float(np.mean([t.num_steps for t in trajectories])),
        )

    def evaluate(self, structure):
        """Play all games for one structure and return its EvalResult."""
        key = self.representation.key(structure)
        if key not in self.cache:
            self.cache[key] = self.summarize([self.play_game(structure, *game) for game in self.sample_games()])
        return self.cache[key]

    def fitness(self, win_rate):
        if self.target_win_rate is None:
            return win_rate
        return 1.0 - abs(win_rate - self.target_win_rate) / max(self.target_win_rate, 1.0 - self.target_win_rate)


_worker_evaluator = None  # Each pool worker's own Evaluator (and so its own JVM)


def _init_worker(representation, evaluator_kwargs):
    global _worker_evaluator
    _worker_evaluator = Evaluator(representation, **evaluator_kwargs)


def _play_in_worker(task):
    return _worker_evaluator.play_game(*task)


class EvaluatorPool:
    """Evaluates batches of structures in parallel worker processes. Each process can host only one JVM, so parallel
    games need processes, not threads. num_workers=0 evaluates in this process instead.

    Every game is a separate task, so all workers stay busy even when only one structure is being evaluated.
    """

    def __init__(self, representation, evaluator_kwargs=None, num_workers=1):
        evaluator_kwargs = evaluator_kwargs or {}
        self.local = Evaluator(representation, **evaluator_kwargs)  # Used directly when num_workers=0
        self.num_metrics = len(self.local.metrics)
        self.pool = None
        if num_workers > 0:
            # "spawn" starts each worker fresh, so no JVM state is copied from this process
            self.pool = mp.get_context("spawn").Pool(num_workers, _init_worker, (representation, evaluator_kwargs))
        self.cache = {}  # Structure key -> EvalResult, shared across workers
        self.evaluations = []  # (structure, EvalResult) of every structure evaluated, in order (saved by ppo.py and dqn.py)

    @property
    def num_evaluated(self):
        """Structures that have played their games. Cache hits play nothing, so they don't count."""
        return len(self.cache)

    def is_evaluated(self, structure):
        """True if this structure has played its games already (evaluate() would return the cached result)."""
        return self.local.representation.key(structure) in self.cache

    def evaluate(self, structures):
        """Returns one EvalResult per structure, in order. Structures seen before aren't replayed."""
        keys = [self.local.representation.key(s) for s in structures]
        todo = {k: s for k, s in zip(keys, structures) if k not in self.cache}  # Unique, unevaluated structures
        if self.pool is None:
            results = (self.local.evaluate(s) for s in todo.values())
        else:
            num_games = self.local.games_per_eval
            tasks = [(s, *game) for s in todo.values() for game in self.local.sample_games()]
            # imap returns games in task order, so each structure is scored as soon as its own games are back, and its
            # trajectories (several MB each) can be freed rather than held until the whole batch finishes
            games = self.pool.imap(_play_in_worker, tasks, chunksize=1)
            results = (self.local.summarize([next(games) for _ in range(num_games)]) for _ in todo)
        for (k, s), result in zip(todo.items(), results):
            self.cache[k] = result
            self.evaluations.append((s, result))
        return [self.cache[k] for k in keys]

    def close(self):
        if self.pool is not None:
            self.pool.terminate()  # Kill the workers outright: on macOS a JVM can hang while shutting down
