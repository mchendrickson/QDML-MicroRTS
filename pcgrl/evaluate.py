"""EvaluateIndividual (Algorithm 1, lines 1-8): play a structure's controller against the opponents on every map, then
score its fitness (win rate) and behaviour descriptors (diversity metrics)."""
import multiprocessing as mp
from dataclasses import dataclass

import numpy as np
from gym_microrts import microrts_ai

from agents import ControllerAgent
from recorder import GameRecorder
from game import Game, GameConfig
from diversity.diversity_metrics import EarlyEconomyVsLateEconomy, HeavyVsLight, RangedVsMelee, WorkersVsCombatants

# Games against a bot are deterministic, so different maps (not reps) give different games: 10 maps = 10 games
# Variant A is skipped: it is identical to basesWorkers8x8.xml
DEFAULT_MAPS = tuple(f"maps/8x8/basesWorkers8x8{variant}.xml" for variant in ("", *"BCDEFGHIJ"))
DEFAULT_OPPONENTS = (microrts_ai.lightRushAI,)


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
        if metrics is None:  # One archive dimension per metric
            metrics = [HeavyVsLight(), RangedVsMelee(), WorkersVsCombatants(), EarlyEconomyVsLateEconomy()]
        self.metrics = list(metrics)
        self.opponents = list(opponents)  # Java bots from microrts_ai
        self.map_paths = list(map_paths)
        self.reps = reps  # Games per (map, opponent). Controllers and most bots are deterministic, so 1 is usual
        self.max_steps = max_steps  # Step limit per game
        self.target_win_rate = target_win_rate
        self.cache = {}  # Structure key -> EvalResult, so re-generated structures aren't replayed

    @property
    def games(self):
        """Every game a structure plays, as (map path, opponent) pairs."""
        return [(map_path, opponent) for map_path in self.map_paths for opponent in self.opponents
                for _ in range(self.reps)]

    def play_game(self, structure, game_index):
        """Play one of self.games and return the controller's Trajectory (it is player 0)."""

        map_path, opponent = self.games[game_index]
        agent = ControllerAgent(self.representation.decode(structure), horizon=self.max_steps)
        
        config = GameConfig(
            max_steps=self.max_steps,
            render=False,
            verbose=False,
        )
        
        game = Game(agent, opponent, map_path, config)
        recorder = GameRecorder()
        winner = game.play(recorder=recorder)
        
        return recorder.trajectories(winner)[0]

    def summarize(self, trajectories):
        """The EvalResult of a structure's games."""
        score = sum(1.0 if t.won else 0.5 if t.winner is None else 0.0 for t in trajectories)
        win_rate = score / len(trajectories)
        return EvalResult(
            fitness=self.fitness(win_rate),
            descriptors=np.array([m.score_games(trajectories) for m in self.metrics]),
            win_rate=win_rate,
            games=len(trajectories),
            mean_steps=float(np.mean([t.num_steps for t in trajectories])),
        )

    def evaluate(self, structure):
        """Play all games for one structure and return its EvalResult."""
        key = self.representation.key(structure)
        if key not in self.cache:
            self.cache[key] = self.summarize([self.play_game(structure, g) for g in range(len(self.games))])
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
    structure, game = task
    return _worker_evaluator.play_game(structure, game)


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
        self.evaluations = []  # (structure, EvalResult) of every structure evaluated, in order (saved by train.py)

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
            num_games = len(self.local.games)
            tasks = [(s, g) for s in todo.values() for g in range(num_games)]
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
