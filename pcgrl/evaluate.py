"""EvaluateIndividual (Algorithm 1, lines 1-8): play a structure's controller against the opponents on every map, then
score its fitness (win rate) and behaviour descriptors (diversity metrics)."""
import multiprocessing as mp
from dataclasses import dataclass

import numpy as np
from gym_microrts import microrts_ai

from agents import ControllerAgent
from diversity import GameRecorder, HeavyVsLight
from main import play

DEFAULT_MAPS = ("maps/8x8/basesWorkers8x8.xml",)
DEFAULT_OPPONENTS = (microrts_ai.workerRushAI, microrts_ai.lightRushAI)


@dataclass
class EvalResult:
    fitness: float  # What the archive compares elites by (higher is better)
    descriptors: np.ndarray  # One score in [-1, 1] per metric: where the structure lands in the archive
    win_rate: float
    games: int
    mean_steps: float


class Evaluator:
    """Plays a structure's controller against every opponent on every map, reps times each.

    target_win_rate: None = fitness is the win rate (as in the paper). A value such as 0.5 makes fitness peak at
                     that win rate instead (1 at the target, falling linearly to 0 at the furthest possible win rate).
    """

    def __init__(self, representation, metrics=None, opponents=DEFAULT_OPPONENTS, map_paths=DEFAULT_MAPS, reps=1,
                 max_steps=1000, target_win_rate=None):
        self.representation = representation  # Turns structures into controllers
        self.metrics = list(metrics) if metrics is not None else [HeavyVsLight()]
        self.opponents = list(opponents)  # Java bots from microrts_ai
        self.map_paths = list(map_paths)
        self.reps = reps  # Games per (map, opponent). Controllers and most bots are deterministic, so 1 is usual
        self.max_steps = max_steps  # Step limit per game
        self.target_win_rate = target_win_rate
        self.cache = {}  # Structure key -> EvalResult, so re-generated structures aren't replayed

    def evaluate(self, structure):
        """Play all games for one structure and return its EvalResult."""
        key = self.representation.key(structure)
        if key in self.cache:
            return self.cache[key]
        trajectories, score = [], 0.0
        for map_path in self.map_paths:
            for opponent in self.opponents:
                for _ in range(self.reps):
                    agent = ControllerAgent(self.representation.decode(structure), horizon=self.max_steps)
                    recorder = GameRecorder()
                    winner = play(agent, opponent, map_path=map_path, max_steps=self.max_steps, render=False,
                                  verbose=False, recorder=recorder)
                    trajectory = recorder.trajectories(winner)[0]  # The controller is player 0
                    trajectories.append(trajectory)
                    score += 1.0 if trajectory.won else 0.5 if winner is None else 0.0
        win_rate = score / len(trajectories)
        result = EvalResult(
            fitness=self.fitness(win_rate),
            descriptors=np.array([m.score_games(trajectories) for m in self.metrics]),
            win_rate=win_rate,
            games=len(trajectories),
            mean_steps=float(np.mean([t.num_steps for t in trajectories])),
        )
        self.cache[key] = result
        return result

    def fitness(self, win_rate):
        if self.target_win_rate is None:
            return win_rate
        return 1.0 - abs(win_rate - self.target_win_rate) / max(self.target_win_rate, 1.0 - self.target_win_rate)


_worker_evaluator = None  # Each pool worker's own Evaluator (and so its own JVM)


def _init_worker(representation, evaluator_kwargs):
    global _worker_evaluator
    _worker_evaluator = Evaluator(representation, **evaluator_kwargs)


def _evaluate_in_worker(structure):
    return _worker_evaluator.evaluate(structure)


class EvaluatorPool:
    """Evaluates batches of structures in parallel worker processes. Each process can host only one JVM, so parallel
    games need processes, not threads. num_workers=0 evaluates in this process instead."""

    def __init__(self, representation, evaluator_kwargs=None, num_workers=1):
        evaluator_kwargs = evaluator_kwargs or {}
        self.local = Evaluator(representation, **evaluator_kwargs)  # Used directly when num_workers=0
        self.num_metrics = len(self.local.metrics)
        self.pool = None
        if num_workers > 0:
            # "spawn" starts each worker fresh, so no JVM state is copied from this process
            self.pool = mp.get_context("spawn").Pool(num_workers, _init_worker, (representation, evaluator_kwargs))
        self.cache = {}  # Structure key -> EvalResult, shared across workers

    def evaluate(self, structures):
        """Returns one EvalResult per structure, in order. Structures seen before aren't replayed."""
        keys = [self.local.representation.key(s) for s in structures]
        todo = {k: s for k, s in zip(keys, structures) if k not in self.cache}  # Unique, unevaluated structures
        if self.pool is not None:
            results = self.pool.map(_evaluate_in_worker, list(todo.values()), chunksize=1)
        else:
            results = [self.local.evaluate(s) for s in todo.values()]
        self.cache.update(zip(todo, results))
        return [self.cache[k] for k in keys]

    def close(self):
        if self.pool is not None:
            self.pool.terminate()  # Kill the workers outright: on macOS a JVM can hang while shutting down
