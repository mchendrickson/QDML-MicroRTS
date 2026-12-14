# QDML-MicroRTS

Procedural content generation via machine learning (PCGML) experiments in
[MicroRTS](https://github.com/Farama-Foundation/MicroRTS), using its Python binding,
[gym-microrts](https://github.com/Farama-Foundation/MicroRTS-Py).

## Overview

This project investigates how to generate novel, behaviorally diverse game-playing agents. The
target is agents that win roughly 50% of their games against a set of baseline agents. Such agents
are competitive without dominating.

We compare four agent-generation approaches:

- two reinforcement learning (RL) methods
- two neuroevolution methods

Quality-diversity (QD) algorithms such as MAP-Elites are used to search for a broad set of distinct
agents across a range of win rates, rather than a single optimal policy.

## Example gameplay

Selected 16x16 DNS replays; candidate IDs are `generation:index`. These
win-seeking examples illustrate individual games, not estimated win rates.

| Heavy units: 346:1 vs heavy rush, map H | Ranged units: 377:11 vs worker rush, map J | Light units: 404:10 vs coacAI, map H |
|---|---|---|
| <img src="docs/gifs/346-1-heavy-rush.gif" alt="Candidate 346:1 versus heavy rush" width="260"> | <img src="docs/gifs/377-11-worker-rush.gif" alt="Candidate 377:11 versus worker rush" width="260"> | <img src="docs/gifs/404-10-coacai.gif" alt="Candidate 404:10 versus coacAI" width="260"> |

## Setup

The DNS controller uses Python 3.10 and Java 8+ (a JVM available to JPype).
Run the commands below from the repository root. `gym-microrts` declares
Python <3.10, so its version check must be overridden; Python 3.10 is the
environment used for these experiments, not an officially supported version of
that package. A plain `pip install -r requirements.txt` will therefore fail
on Python 3.10.

Create and activate a Python 3.10 environment:

```sh
# Linux/macOS
python3.10 -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell use `py -3.10 -m venv .venv` and
`.venv\Scripts\Activate.ps1` instead. The multiline run commands below use
shell `\` continuations: use Git Bash/WSL on Windows, or replace them with
PowerShell backticks (or put each command on one line).

Install the older build tools needed by Gym, then PyTorch:

```sh
python -m pip install "pip<24.1" "setuptools==65.5.0" "wheel==0.38.4"
# CPU PyTorch on Linux/Windows:
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
# On macOS, use: python -m pip install torch
```

For NVIDIA CUDA or AMD ROCm, select the appropriate OS, GPU and driver build
from [PyTorch's installation guide](https://pytorch.org/get-started/locally/)
instead of the CPU PyTorch command. Then install the remaining dependencies:

```sh
python -m pip install "gym==0.21.0" "JPype1==1.7.1" "numpy<2" pillow "qdpy==0.1.2.2" "matplotlib~=3.5.3" tensorboard pyyaml evotorch conv-lstm
python -m pip install --ignore-requires-python "gym-microrts==0.6.0"
```

CPU is recommended: parallel CPU evaluation can be faster for these small
games and networks. GPU performance depends on hardware; GPU/Ray combinations
may encounter device or resource-allocation problems. With `--device cuda`,
parallel evaluation also requires `--num-gpus-per-actor`; use `--num-actors 0`
for serial evaluation. Reduce actor count if memory is tight.

## DNS training and analysis

DNS evolves convolutional LSTM controllers for MicroRTS using fitness and five
behavior descriptors. `--opponent-mode all` evaluates each controller against
every selected opponent on every selected map. Self-play uses another sampled
population member. For other project approaches, see [pcgrl/README.md](pcgrl/README.md).

Example training run:

```sh
python -m neuroevolution_dns.train --generations 20 --popsize 8 \
  --opponent-mode all --fitness-evaluator equal_challenge --crossover \
  --num-actors 2 --checkpoint runs/example/model.pt \
  --subset-checkpoint runs/example/subset.pt \
  --archive-generations runs/example/archive --log-file runs/example/log.json \
  --comparison-count 4 --comparison-file runs/example/comparison.json \
  --comparison-videos runs/example/comparison-videos
```

This saves a checkpoint per generation, a JSON Lines log, a final comparison
JSON, and comparison GIFs. Add `--maps MAP1 MAP2 ...` to choose maps;
`--skip-comparison-videos` omits GIFs and `--skip-comparison` skips the final
comparison. See `python -m neuroevolution_dns.train --help` for all options.

Resume with `--resume --checkpoint PATH` and the **same training settings**;
`--generations` specifies additional generations. Training writes the checkpoint
path, so copy an archived checkpoint to a new path before resuming if the
original must be preserved. Use a new archive directory to avoid overwriting
existing generation files.

To compare an existing example checkpoint without training more generations:

```sh
python -m neuroevolution_dns.train --resume --generations 0 --popsize 8 \
  --opponent-mode all --fitness-evaluator equal_challenge --crossover \
  --num-actors 2 --checkpoint runs/example/model.pt \
  --subset-checkpoint runs/example/comparison-subset.pt \
  --comparison-candidates 0 1 --comparison-file runs/example/recomparison.json \
  --comparison-videos runs/example/recomparison-videos
```

Use the original run's population, maps, opponents and other training settings
when resuming. `--comparison-candidates` selects zero-based population indices.
The command also writes a subset checkpoint, hence the separate path above.

Analyze archived generations and create charts and a filterable candidate browser:

```sh
python -m neuroevolution_dns.archive_analysis \
  --log-file runs/example/log.json --archive-generations runs/example/archive \
  --charts-dir runs/example/charts --output runs/example/analysis.json
```

Open `runs/example/charts/candidate_browser.html` in a browser to explore the
saved populations:

- Search by `generation:index` or filter by generation, fitness, descriptors,
  win/draw/loss rates, mean game duration and mean distance to generation peers.
  Rates use 0-1; duration is a percentage of the maximum game steps.
- Choose an opponent and/or map to scope the displayed W/D/L and duration.
  Fitness and descriptor filters still use the candidate's overall values.
  The summary shows the number of matching candidates and aggregate statistics.
- Select individual candidates or **Select all visible**, then copy the
  generated `--video-candidates` option into the analysis command. Only the
  first 1,000 matching rows are displayed, but **Select all visible** selects
  all matching candidates; narrow the filters to inspect or select fewer.

Repeated survivors appear as separate rows; outcome data may be unavailable in
older logs. Add `--start-generation` / `--end-generation` to restrict the
analysis range, or `--opponent-strategy-combined` for combined strategy charts.
To rerun selected candidates and save GIFs, add for example:

```sh
  --video-candidates 10:0 20:1 --video-opponents lightRushAI coacAI \
  --video-win-attempts 5 --generate-videos runs/example/videos
```

Append these options to the analysis command above. Attempts stop at the first
win; these selected replays illustrate behavior, not unbiased win rates.
Use `python -m neuroevolution_dns.archive_analysis --help` for more options.

## Paper experiment commands

The following are the supplied DNS experiment and analysis commands. They can
take substantial time and storage. The 8x8 analysis selects only the first 100
generations; omit or change `--end-generation` to analyze a different range.
The training commands do not fix a seed; the chosen seed is recorded in the log.
Use new output paths for a fresh run: existing logs are appended to and
checkpoints or generation files at the same paths can be overwritten.

```sh
python -m neuroevolution_dns.train --generations 404 --popsize 20 --max-steps 2000 --hidden-dim 16 --checkpoint runs/20261212_eq_ch_8x/model.pt --device cpu --opponents lightRushAI POHeavyRush PORangedRush POWorkerRush coacAI self_play --opponent-mode all --outcome-weight 0.5 --fitness-evaluator equal_challenge --checkpoint-every 10000 --archive-generations runs/20261212_eq_ch_8x/archive --coverage-bins 3 --log-every 1 --log-file runs/20261212_eq_ch_8x/log.json --k 7 --q 3 --num-actors 19 --crossover --comparison-count 20 --comparison-file runs/20261212_eq_ch_8x/comparison.json --skip-comparison-videos --maps \
    maps/8x8/basesWorkers8x8.xml \
    maps/8x8/basesWorkers8x8B.xml \
    maps/8x8/basesWorkers8x8C.xml \
    maps/8x8/basesWorkers8x8D.xml \
    maps/8x8/basesWorkers8x8E.xml \
    maps/8x8/basesWorkers8x8F.xml \
    maps/8x8/basesWorkers8x8G.xml \
    maps/8x8/basesWorkers8x8H.xml \
    maps/8x8/basesWorkers8x8I.xml \
    maps/8x8/basesWorkers8x8J.xml \
    maps/8x8/basesWorkers8x8Obstacle.xml

python -m neuroevolution_dns.archive_analysis --log-file runs/20261212_eq_ch_8x/log.json --archive-generations runs/20261212_eq_ch_8x/archive --charts-dir runs/20261212_eq_ch_8x/to_100/charts --output runs/20261212_eq_ch_8x/to_100/analysis.json --opponent-strategy-combined --end-generation 100

python -m neuroevolution_dns.train --generations 600 --popsize 20 --max-steps 2500 --hidden-dim 16 --checkpoint runs/20261202_eq_ch_16x/model.pt --device cpu --opponents lightRushAI POHeavyRush PORangedRush POWorkerRush coacAI self_play --opponent-mode all --outcome-weight 0.5 --fitness-evaluator equal_challenge --checkpoint-every 10000 --archive-generations runs/20261202_eq_ch_16x/archive --coverage-bins 3 --log-every 1 --log-file runs/20261202_eq_ch_16x/log.json --k 7 --q 3 --num-actors 18 --crossover --comparison-count 20 --comparison-file runs/20261202_eq_ch_16x/comparison.json --skip-comparison-videos --maps "maps/16x16/basesWorkers16x16.xml" "maps/16x16/basesWorkers16x16B.xml" "maps/16x16/basesWorkers16x16C.xml" "maps/16x16/basesWorkers16x16D.xml" "maps/16x16/basesWorkers16x16E.xml" "maps/16x16/basesWorkers16x16F.xml" "maps/16x16/basesWorkers16x16G.xml" "maps/16x16/basesWorkers16x16H.xml" "maps/16x16/basesWorkers16x16I.xml" "maps/16x16/basesWorkers16x16J.xml" "maps/16x16/basesWorkers16x16K.xml"

python -m neuroevolution_dns.archive_analysis --log-file runs/20261202_eq_ch_16x/log.json --archive-generations runs/20261202_eq_ch_16x/archive --charts-dir runs/20261202_eq_ch_16x/charts --output runs/20261202_eq_ch_16x/analysis.json --generate-videos runs/20261202_eq_ch_16x/videos --video-opponents lightRushAI PORangedRush POWorkerRush coacAI

python -m neuroevolution_dns.archive_analysis \
  --log-file runs/20261202_eq_ch_16x/log.json \
  --archive-generations runs/20261202_eq_ch_16x/archive \
  --start-generation 301 \
  --video-candidates 377:11 301:10 404:18 404:10 404:0 346:1 335:15 358:7 384:0 \
  --video-opponents POHeavyRush POWorkerRush lightRushAI coacAI \
  --video-maps maps/16x16/basesWorkers16x16H.xml maps/16x16/basesWorkers16x16J.xml maps/16x16/basesWorkers16x16I.xml \
  --video-win-attempts 5 \
  --generate-videos runs/20261202_eq_ch_16x/videos_to_400s/combat-candidates
```

For the original interactive demo, run `python main.py`.

## Notes

- Call `envs.get_action_mask()` before every `envs.step()`; `step()` depends on state it sets.
- `envs.render(mode="rgb_array")` returns a 640x640 RGB frame instead of opening a window.

## Disclaimer

AI tools were used to assist with some boilerplate functionality, syntax, and testing in this project.
