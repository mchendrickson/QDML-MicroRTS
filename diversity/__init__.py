"""Diversity measurement for MicroRTS agents. Import new metrics here so `from diversity import X` works."""
from diversity.evaluator import DiversityEvaluator  # Plays and scores both players' games
from diversity.diversity_metrics import HeavyVsLight  # Example metric
from diversity.metric import Metric  # Base class for metrics
from diversity.win_loss import WinLoss
