"""Diversity measurement for MicroRTS agents. Import new metrics here so `from diversity import X` works."""
from diversity.evaluator import DiversityEvaluator  # Plays and scores both players' games
from diversity.diversity_metrics import HeavyVsLight  # Example metric
from diversity.metric import Metric, Trajectory  # Base class for metrics, and the recorded game they score
from diversity.recorder import GameRecorder  # Records both players' games from the Java game state
