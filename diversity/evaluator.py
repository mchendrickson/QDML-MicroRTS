"""Plays games between two players, records them, and scores each player with a list of diversity metrics."""
import numpy as np  # Array maths for building the score vectors

from diversity.recorder import GameRecorder  # Records both players' games from the Java game state
from main import play  # Runs one game, calling the recorder before and after every step


class DiversityEvaluator:
    """Measures both players' diversity as vectors of scores in [-1, 1], one per metric.

    Usage:
        evaluator = DiversityEvaluator([MyMetric(), OtherMetric()])
        scores = evaluator.evaluate(RandomAgent(seed=0), microrts_ai.lightRushAI)  # shape (2, num_metrics)
        scores[0], scores[1]  # player 0's and player 1's score vectors
    """

    def __init__(self, metrics, num_games=1, map_path="maps/16x16/basesWorkers16x16.xml", max_steps=2000):
        self.metrics = list(metrics)  # Metric instances, in the order their scores appear in the output vectors
        self.num_games = num_games  # How many games to record per evaluation (more = less noisy scores)
        self.map_path = map_path  # Map every game is played on
        self.max_steps = max_steps  # Step limit per game

    @property
    def names(self):
        """Metric names, in the same order as the score vectors evaluate() returns."""
        return [m.name for m in self.metrics]

    def evaluate(self, player0, player1):
        """Play num_games games and return np.ndarray (2, num_metrics): row p is player p's scores in [-1, 1].

        Each player can be a Python Agent or a Java bot from microrts_ai (same rules as play()).
        """
        games = [self.record_game(player0, player1) for _ in range(self.num_games)]  # Each: (traj0, traj1)
        scores = np.array([[m.score_games([g[p] for g in games]) for m in self.metrics] for p in (0, 1)],
                          dtype=np.float64).reshape(2, len(self.metrics))
        for p in (0, 1):  # Catch metric bugs instead of silently passing bad values on
            for name, s in zip(self.names, scores[p]):
                if not -1.0 <= s <= 1.0:  # Also false for NaN
                    raise ValueError(f"Metric {name} returned {s} for player {p}, which is outside [-1, 1].")
        return scores

    def record_game(self, player0, player1):
        """Play one game and return it as (player 0's Trajectory, player 1's Trajectory)."""
        recorder = GameRecorder()
        winner = play(player0, player1, map_path=self.map_path, max_steps=self.max_steps,
                      render=False, verbose=False, recorder=recorder)
        return recorder.trajectories(winner)
