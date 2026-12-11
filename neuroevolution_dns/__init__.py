"""Neural MicroRTS controllers and Dominated Novelty Search.

The main training command is:

    python -m neuroevolution_dns.train --generations 20 --popsize 8

By default, candidates remain in persistent opponent buckets and selection is
performed within each bucket. ``--opponent-mode reshuffled`` randomizes balanced
matchups every generation while keeping selection opponent-specific.
``--opponent-mode mixed`` randomizes matchups and uses global selection; because
opponent difficulties differ, this can favor candidates evaluated against easier
opponents. A custom opponent list can be supplied with:

``--opponent-mode all`` evaluates every candidate against every configured
opponent on every map and averages the per-opponent fitness before global DNS
selection. This is the closest training mode to an all-opponents evaluation
loop, while retaining the existing DNS algorithm.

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
    --archive-generations DIRECTORY
        Save each generation's full population as a separate resumable checkpoint.
    --log-file PATH
        Append generation summaries, including opponent outcomes, descriptor
        statistics, and descriptor-space coverage, as JSON Lines.
    --seed N
        Seed the run's Python, NumPy, and Torch random generators. New runs
        choose and report a seed automatically when this option is omitted.
    --coverage-bins N
        Use N uniform bins per descriptor when reporting occupied-cell coverage
        (default 3; descriptor scores currently range from -1 to 1).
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
        files individually in an image viewer. With --archive-generations, use
        --resume --generations 0 and an archived checkpoint to inspect an earlier
        generation.
    --skip-comparison-videos
        Run final comparisons and save JSON without capturing GIFs.

To reconstruct coverage from one run's saved generations without replaying games:

    python -m neuroevolution_dns.archive_analysis \
        --log-file runs/dns.jsonl \
        --archive-generations runs/dns/generations \
        --start-generation 1 \
        --end-generation 20 \
        --charts-dir runs/dns/charts \
        --output runs/dns/archive-analysis.json

The analysis reports per-generation and global descriptor statistics, including
mean pairwise distance as a percentage of the theoretical descriptor-space
diagonal (an upper bound based on declared ranges; unreachable corners can make
the percentage conservative). New generation logs also include map- and
opponent-specific W/D/L, fitness, and descriptor summaries. New logs also keep
per-survivor candidate/opponent/map outcomes and game lengths; older logs lack
those records, so matching comparison JSON contributes outcomes only for its
selected candidates. Interesting-candidate rankings use the comparison file
when available and otherwise report behavior-only rankings.

`--charts-dir` creates PNG training-trend charts and 2D descriptor projections
(the two most variable axes with grid bins, plus a continuous PCA view), along
with map difficulty/diversity and opponent-by-map win-rate charts when map data
is available. It also creates a fitness-colored scatter chart for every unique
descriptor pair by default. Use `--descriptor-pairs METRIC_X:METRIC_Y ...` to
select specific pairs, for example:

    --charts-dir runs/dns/charts \
    --descriptor-pairs WorkersVsCombatants:NumberOfBarracks

The pair names must match the logged descriptor names exactly. JSON remains the
canonical output; the charts are quick visual summaries. The chart directory
also contains a single opponent-by-descriptor strategy grid and individual
opponent charts. Use `--opponent-strategy-combined` to additionally create one
all-descriptor mean±standard-deviation chart per opponent.

The flattened archive charts are generation-specific for fitness and win rate,
and archive-wide counterparts include unique policies from all selected
generations. With the five standard descriptors and three bins, each uses the
requested three-panel layout of 243 cells; shading and counts show cell
coverage, while dots show within-cell positions. The adjacent-neighbor chart
links the closest policies across face-adjacent cells and colors links by their
full descriptor-space distance. The chart directory also contains the
self-contained `candidate_browser.html`. The browser filters fitness, each
descriptor, W/D/L rates, opponent/map, generation, game duration, and
generation-relative pairwise distance. It can export selected
`GENERATION:INDEX` values for video reruns.

Map-win-rate charts include policy-level bootstrap 95% confidence intervals when candidate/map outcomes
are available. `map_pairwise_inference.png` and the analysis JSON report paired
sign-flip permutation tests with Holm correction across map pairs. These
describe variation among policies within one analyzed generation/run; they do
not establish generalization across training seeds.
`--generate-videos DIRECTORY` reruns selected interesting candidates and records
GIFs; by default it tries candidate-ranked maps against the hardest fixed
opponents (excluding sampled self-play). `--video-win-attempts N` caps retries
per candidate/opponent and stops at the first win; the resulting
`video_attempts.json` distinguishes a found win from an exhausted attempt limit.
These win-seeking retries are illustrative, not an unbiased win-rate estimate.
Use `--video-candidates GENERATION:INDEX ...` to video browser-selected
candidates instead of automatic recommendations. Use `--video-opponents` and
`--video-maps` to change targets, and
`--video-candidate-limit` to cap the number of controllers. For human browsing,
keep JSON as the source of truth and use the PNG charts for quick trends; a
small static HTML report with filterable candidate/map tables and links to GIFs
is a low-dependency next step if interactive exploration is needed. The global
archive statistics count repeated survivor snapshots repeatedly. Uniform grid
bins use each metric's declared [-1, 1] range; verify bounds and bin boundaries
against another implementation before comparing coverage percentages.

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
        ProductionOutcomeFitness,
    )
"""

from neuroevolution_dns.convlstm_agent import ConvLSTMAgent
from neuroevolution_dns.convlstm_policy import ConvLSTMPolicy
from neuroevolution_dns.convlstm_problem import ConvLSTMProblem
from neuroevolution_dns.neuroevolution import DominatedNoveltySearch
from neuroevolution_dns.fitness_evaluator import FitnessEvaluator
from neuroevolution_dns.fitness_evaluator import ProductionOutcomeFitness

__all__ = [
    "ConvLSTMAgent",
    "ConvLSTMPolicy",
    "ConvLSTMProblem",
    "DominatedNoveltySearch",
    "FitnessEvaluator",
    "ProductionOutcomeFitness",
]
