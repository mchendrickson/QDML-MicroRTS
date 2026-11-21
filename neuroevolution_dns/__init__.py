"""Neural MicroRTS controllers and Dominated Novelty Search.

The main training command is:

    python -m neuroevolution_dns.train --generations 20 --popsize 8

By default, each candidate is evaluated against lightRushAI, POHeavyRush,
POWorkerRush, and PORangedRush. A custom opponent list can be supplied with:

    python -m neuroevolution_dns.train \
        --opponents lightRushAI POHeavyRush POWorkerRush PORangedRush

Useful training options include:

    --crossover
        Enable simulated binary crossover before Gaussian mutation.
    --num-actors N
        Evaluate independent candidates using N EvoTorch actors.
    --checkpoint PATH
        Save a resumable training checkpoint.
    --resume
        Resume from the checkpoint supplied by --checkpoint.
    --comparison-count N
        Compare N DNS-selected candidates after training.
    --comparison-file PATH
        Save per-candidate and per-opponent comparison results as JSON.
    --comparison-videos DIRECTORY
        Save candidate/opponent comparisons as GIF files.

For example:

    python -m neuroevolution_dns.train \
        --generations 20 \
        --popsize 8 \
        --crossover \
        --num-actors 2 \
        --checkpoint runs/dns.pt \
        --comparison-file runs/dns-comparison.json \
        --comparison-videos runs/dns-videos

To watch a saved policy:

    python -m neuroevolution_dns.watch_best \
        --load-checkpoint \
        --checkpoint runs/dns.pt

To watch the saved quality-diverse subset:

    python -m neuroevolution_dns.watch_best \
        --load-subset \
        --subset-checkpoint runs/conv_lstm_subset.pt

The most commonly used classes are exported here for convenient imports:

    from neuroevolution_dns import (
        ConvLSTMAgent,
        ConvLSTMPolicy,
        ConvLSTMProblem,
        DominatedNoveltySearch,
    )
"""

from neuroevolution_dns.convlstm_agent import ConvLSTMAgent
from neuroevolution_dns.convlstm_policy import ConvLSTMPolicy
from neuroevolution_dns.convlstm_problem import ConvLSTMProblem
from neuroevolution_dns.neuroevolution import DominatedNoveltySearch
from neuroevolution_dns.fitness_evaluator import FitnessEvaluator

__all__ = [
    "ConvLSTMAgent",
    "ConvLSTMPolicy",
    "ConvLSTMProblem",
    "DominatedNoveltySearch",
    "FitnessEvaluator",
]
