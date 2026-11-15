from diversity.metric import Metric
from recorder.trajectory import Trajectory


class WinLoss(Metric):
    """Return one for a win and zero for a loss or draw."""
    
    def score(self, trajectory: Trajectory) -> float:
        return 1.0 if trajectory.winner == trajectory.player else 0.0