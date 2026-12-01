"""Neural MicroRTS controllers and Dominated Novelty Search.

The main training command is:

    python -m neuroevolution_dns.train --generations 20 --popsize 8

By default, candidates remain in persistent opponent buckets and selection is
performed within each bucket. ``--opponent-mode reshuffled`` randomizes balanced
matchups every generation while keeping selection opponent-specific.
``--opponent-mode mixed`` randomizes matchups and uses global selection; because
opponent difficulties differ, this can favor candidates evaluated against easier
opponents. A custom opponent list can be supplied with:

    python -m neuroevolution_dns.train \
        --opponents lightRushAI POHeavyRush coacAI self_play

To compare mixed matchups and global selection:

    python -m neuroevolution_dns.train \
        --opponent-mode mixed \
        --opponents lightRushAI POHeavyRush coacAI self_play

Useful training options include:

    --crossover
        Enable simulated binary crossover before Gaussian mutation.
    --num-actors N
        Evaluate jobs using N Ray workers. On Ray memory pressure, reduce worker
        count and retry unfinished work; use 0 for serial execution.
    --checkpoint PATH
        Save a resumable training checkpoint.
    --log-file PATH
        Append generation summaries, including per-opponent W/D/L totals, as JSON Lines.
    --resume
        Resume from the checkpoint supplied by --checkpoint.
    --comparison-count N
        Compare N DNS-selected candidates after training.
    --comparison-candidates INDEX [INDEX ...]
        Compare these zero-based population indices instead of DNS selection.
    --comparison-maps MAP [MAP ...]
        Limit comparison games and GIFs to these paths from --maps.
    --hidden-dim N
        Set the ConvLSTM width; use a different checkpoint for each width.
    --comparison-file PATH
        Save per-candidate and per-opponent comparison results as JSON.
    --comparison-videos DIRECTORY
        Save candidate/opponent/map comparisons as individual GIF files named
        candidate_<population-index>_<opponent>_<map-name>.gif. Open the GIF
        files individually in an image viewer.
    --skip-comparison-videos
        Run final comparisons and save JSON without capturing GIFs.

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
