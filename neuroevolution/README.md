# neuroevolution: evolving MicroRTS agents with EvoTorch

Evolves the weights of a fixed network with EvoTorch and plays it against baseline agents:

```
(h, w, 27) → 3x3 conv → 3x3 conv → 1x1 conv → (h, w, 78) → 78 scores per cell → one legal action per unit
```

This is the Gridnet design from Gym-µRTS (Huang et al., 2021): the map keeps its size (8x8 or 16x16) through every
layer, so each unit's scores come from the 5x5 square around it. The weights don't depend on the map's size, so a
network trained on 8x8 maps also plays 16x16 ones, and the other way round. `--filters` sets the channels in the 3x3 layers (default 16). EvoTorch evolves
one flat vector of weights (7,550 with the defaults), so the network's shape never changes.

## MAP-Elites

Training uses MAP-Elites to search for networks that play in different styles instead of one best network. Each
`--metrics` entry (the name of a `Metric` class in `diversity/diversity_metrics.py`; leave `--metrics` out, or give it
no names, to use every metric defined there) is an axis of a grid, its [-1, 1] range split into `--bins` equal bins
(default 5), so the grid has `bins ** metrics` cells. A network's metric scores come from all of its games, and pick its
cell; its fitness decides whether it takes the cell from the network there.

Every generation, `--children` children (default 24; must be even) are bred with genetic-algorithm operators: two
parents picked by tournament (the fittest of `--tournament-size` elites drawn at random from the filled cells only;
the default, 1, picks parents uniformly, as standard MAP-Elites does), simulated binary crossover (spread set by
`--crossover-eta`, default 8; higher keeps children closer to their parents), then Gaussian mutation of size
`--stdev-init`. A generation costs `--children` networks' games; a multiple of `--num-workers` keeps every worker busy.
Generation 1 also scores the starting networks, one per cell (243 with 3 bins over 5 metrics), each a freshly
initialized network, so they start out genuinely different rather than as copies of one network. Elites keep the score they won their cell with rather than replaying their games,
so with noisy games a lucky network can hold a cell on one good score.

```
.venv/Scripts/python -m neuroevolution.train --metrics HeavyVsLight WorkersVsCombatants --bins 5
.venv/Scripts/python -m neuroevolution.play --network neuroevolution/runs/<run name>/elites/cell_2_0.pt
```

Early networks rarely build anything, and most metrics score 0 when there's nothing to count, so expect the cells
around 0 to fill first.

## Quick start

Run from the repository root (on Linux/macOS use `.venv/bin/python`):

```
.venv/Scripts/python -m neuroevolution.train --metrics HeavyVsLight WorkersVsCombatants --generations 20
.venv/Scripts/python -m neuroevolution.play --network neuroevolution/runs/<run name>/best_network.pt --opponent workerRushAI --games 5
.venv/Scripts/python -m neuroevolution.train --map-size 16 --generations 20
```

Each training run writes to `neuroevolution/runs/<exp-name>__<seed>__<time>/` (or `--runs-dir`):
- `args.json`, every setting the run used;
- `history.csv`, each generation's best and average fitness and duration;
- `history.csv` also records how many cells are filled and the QD score, the sum of the elites' fitness;
- `best_network.pt`, the fittest elite seen so far, updated during the run;
- `elites/cell_<bin of each metric>.pt`, one network per filled cell (bin 0 is the one nearest -1);
- `archive.csv`, listing each filled cell's bins, metric scores and fitness, whether its elite beat any scripted
  bot (`beat_scripted_bot`), and which ones, as games won out of games played (`bots_beaten`, e.g.
  `lightRushAI 1/2`).

`--resume <run folder>` continues a run from its last finished generation, in the same folder: a stopped run finishes
its `--generations`, and `--generations 300` runs one longer. The elites come back from `elites/` and `archive.csv`
with the scores they were saved with, so nothing is replayed, and `history.csv` carries on from the next generation.
Every other setting comes from the run's `args.json`; only `--generations` and `--num-workers` come from the command.

```
.venv/Scripts/python -m neuroevolution.train --resume neuroevolution/runs/<run name> --generations 300
```

Add `--wandb` to also log each generation's fitness to Weights & Biases (project `--wandb-project`, default
`qdml-microrts-neuroevolution`; run `wandb login` once first). The run is named after its folder, its config is every
setting, and the networks and `history.csv` are uploaded when training ends or stops.

Training plays the 11 built-in `maps/8x8/basesWorkers8x8*.xml` maps by default. `--map-size 16` switches to the 11
`maps/16x16/basesWorkers16x16*.xml` maps (the plain map and B–K; there's no 16x16 Obstacle map). `--maps` replaces the
built-in set, and every map in it must match `--map-size`. `play` takes `--map-size` too, to pick a random built-in map
of that size, or `--map` for one map of any size. On 16x16 maps the bases are 11 columns apart instead of 3–5, so games
run longer, and each unit's 5x5 view sees less of the map. Opponents are `random` (the Python `RandomAgent`), the name of a bot in `gym_microrts.microrts_ai`, or (training only)
`self`. Training's default is `lightRushAI POHeavyRush POWorkerRush PORangedRush coacAI self`, weighted equally. `play` shows the game at 50 steps per second; set `--step-speed`
to change that (lower is slower, 0 is as fast as possible), or use `--no-render` to hide the game window.
Add `--record` to save each game as an animated GIF in `recordings/` (or `--record <dir>`), played back at
`--record-fps` steps per second (default 20).

## Files

| File | Contents |
|---|---|
| `network.py` | `GridObsNetwork`, `GridObsNetworkAgent`, `outputs_to_actions`, and saving and loading networks. |
| `evaluate.py` | `game_fitness`, `evaluate_params` and `GameProblem`, the EvoTorch problem that plays a generation's games in parallel. |
| `train.py` | The training script: the MAP-Elites grid and searcher, logging, and the self-play pool. |
| `play.py` | The script that plays a network against a baseline agent. |

## Fitness

A network plays every opponent on `--maps-per-network` maps, drawn at random from `--maps` for each network
without repeats; 0 (the default) plays them all. Its fitness averages over maps and is weighted over opponents by
`--opponent-weights` (equal by default; `--opponents lightRushAI POHeavyRush coacAI --opponent-weights 0.8 0.1 0.1`
makes `lightRushAI` count for 80%). Each game scores (the constants are at the top of `evaluate.py`):

```
result (win +20, or +60 against coacAI; draw +10; loss 0)
+ production, capped at 8: 0.1 per resource harvested + 0.1 per worker produced + 0.5 per building constructed
  + 4 per combat unit produced
```

A win against coacAI, the 2020 µRTS competition winner, is worth 3x a win against any other opponent, so a network that
beats it is less likely to lose its cell to one that only builds more. The production cap (`PRODUCTION_REWARD_LIMIT`) is
below the 10-point gap between results, so within a game any win outscores any draw and any draw any loss: production
only separates games with the same result. Two combat units reach the cap on their own.

### Self-play

Add `self` to `--opponents` to also play the current elites:

```
.venv/Scripts/python -m neuroevolution.train --opponents workerRushAI lightRushAI POHeavyRush coacAI randomBiasedAI self --self-play-min 10
```

After every generation, the self-play pool becomes every filled cell's elite with positive fitness. If that's fewer
than `--self-play-min` networks (default 10), random starting networks from generation 1 make up the difference, picked
again each generation. Generation 1 plays `--self-play-min` of the starting networks. On each map, a network
meets one pool network picked at random, so `self` costs one game per map like any other opponent, and
`--opponent-weights` weights it like one too. The network being scored is always player 0.

Fitness against the pool isn't stable: the pool gets stronger as evolution goes on. Elites aren't replayed, so an elite keeps the score it earned against the older, usually weaker, pool it met.

## Notes and limitations

- **Games run in a process pool, not EvoTorch's ray actors.** Each process can host only one JVM. `GameProblem` sends
  each worker a plain array of weights.
- **Each unit only sees nearby cells.** A cell's scores come from the 5x5 square around it, so a unit can't react to
  anything further away, such as the enemy base across the map.
- **Runs from the old network don't load.** Networks saved before the Gridnet change have a `hidden` setting that
  `GridObsNetwork` doesn't take.
- **Fitness is noisy.** Against a random bot, `best_network.pt` may just have been lucky.
- **It rewards winning and producing.** The project's target of about a 50% win rate isn't built into the fitness.
