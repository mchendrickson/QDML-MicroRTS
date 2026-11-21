# neuroevolution: evolving MicroRTS agents with EvoTorch

Evolves the weights of a fixed network with EvoTorch and plays it against baseline agents:

```
(8, 8, 27) → convolution unit → (4, 4, filters) → flatten → hidden layers → 78 scores → one legal action per unit
```

`--hidden` sets the hidden layer sizes (default `32 32 32`). EvoTorch evolves one flat vector of weights (about 7,200
with the defaults), so the network's shape never changes.

## Search algorithms

`--algorithm` picks one; they are listed in the `Algorithm` enum in `algorithms.py`, which also sets each one up.

| `--algorithm` | Kind | What it does |
|---|---|---|
| `snes` (default) | distribution | Separable natural evolution strategy: one spread per weight, natural-gradient updates. |
| `pgpe` | distribution | Policy gradients with parameter-based exploration, with the ClipUp optimiser. |
| `cem` | distribution | Cross-entropy method: refits the Gaussian to the fittest quarter of each generation. |
| `cmaes` | distribution | CMA-ES, separable (diagonal): a full covariance matrix is too big for thousands of weights. |
| `ga` | population | Genetic algorithm: tournament selection, simulated binary crossover, Gaussian mutation, elitism. |
| `cosyne` | population | Cooperative synapse neuroevolution: a GA that also shuffles single weights between networks. |
| `map-elites` | quality-diversity | MAP-Elites: a grid over diversity-metric scores, keeping the fittest network in each cell. |

Distribution-based algorithms keep a Gaussian over the weights, starting at PyTorch's initial weights with spread
`--stdev-init`. Population-based ones keep a population of networks; their first population is sampled from that same
Gaussian, and `--stdev-init` is also their mutation size.

A generation costs `--population` networks' games, except that `ga` also scores its first population once, and
`cosyne` scores about 1.5 times `--population` every generation. `ga` doesn't replay surviving parents' games, so with
noisy games a lucky parent can survive on one good score.

### MAP-Elites

`map-elites` searches for networks that play in different styles instead of one best network. Each `--metrics` entry
(the name of a `Metric` class in `diversity/example_metrics.py`; leave `--metrics` out, or give it no names, to use
every metric defined there) is an axis of a grid, its [-1, 1] range split into `--bins` equal bins (default 5), so the
grid has `bins ** metrics` cells. A network's metric scores come from all of its games, and pick its cell; its fitness
(the same as the other algorithms') decides whether it takes the cell from the network there. Every generation, each
cell's network is mutated with Gaussian noise of size `--stdev-init` and the children are scored, so a generation costs
one network's games per cell (twice that in generation 1, which also scores the starting networks), and `--population`
is ignored. Like `ga`, elites keep the score they won their cell with.

```
.venv/Scripts/python -m neuroevolution.train --algorithm map-elites --metrics HeavyVsLight WorkersVsCombatants --bins 5
.venv/Scripts/python -m neuroevolution.play --network runs/<run name>/elites/cell_2_0.pt
```

Besides `best_network.pt` (the fittest elite), the run folder gets `elites/cell_<bin of each metric>.pt`, one network per
filled cell (bin 0 is the one nearest -1), and `archive.csv`, listing each filled cell's bins, metric scores and
fitness. `history.csv` also records how many cells are filled and the QD score, the sum of the elites' fitness.

Early networks rarely build anything, and most metrics score 0 when there's nothing to count, so expect the cells
around 0 to fill first.

## Quick start

Run from the repository root (on Linux/macOS use `.venv/bin/python`):

```
.venv/Scripts/python -m neuroevolution.train --population 20 --generations 20
.venv/Scripts/python -m neuroevolution.play --network runs/<run name>/best_network.pt --opponent workerRushAI --games 5
```

Each training run writes to `runs/<exp-name>__<seed>__<time>/`:
- `args.json`, every setting the run used;
- `history.csv`, each generation's best and average fitness and duration;
- `best_network.pt`, the fittest network seen so far, updated during the run;
- `center_network.pt` (distribution-based algorithms only), the centre of the search distribution after the latest
  generation. It's never scored itself, but it averages over many networks, so it's less likely than `best_network.pt`
  to owe its fitness to luck.

Add `--wandb` to also log each generation's fitness to Weights & Biases (project `--wandb-project`, default
`qdml-microrts-neuroevolution`; run `wandb login` once first). The run is named after its folder, its config is every
setting, and the networks and `history.csv` are uploaded when training ends or stops.

Games are on `maps/8x8/basesWorkers8x8.xml` by default, and `--maps`/`--map` must be 8x8 maps: the
convolution reads 2x2 patches, so the map becomes a 4x4 grid. Opponents are `random` (the Python `RandomAgent`) or the name of a bot in `gym_microrts.microrts_ai`. The default is
`randomBiasedAI`. `play` shows the game at 50 steps per second; set `--step-speed`
to change that (lower is slower, 0 is as fast as possible), or use `--no-render` to hide the game window.
Add `--record` to save each game as an animated GIF in `recordings/` (or `--record <dir>`), played back at
`--record-fps` steps per second (default 20).

## Files

| File | Contents |
|---|---|
| `network.py` | `ObsNetwork`, `ObsNetworkAgent`, `outputs_to_actions`, and saving and loading networks. |
| `algorithms.py` | The `Algorithm` enum and `make_searcher`, which sets up each EvoTorch search algorithm. |
| `evaluate.py` | `game_fitness`, `evaluate_params` and `GameProblem`, the EvoTorch problem that plays a generation's games in parallel. |
| `train.py` | The training script. |
| `play.py` | The script that plays a network against a baseline agent. |

## Fitness

A network plays every opponent on every map. Its fitness averages over maps and is weighted over opponents by
`--opponent-weights` (equal by default; `--opponents lightRushAI POHeavyRush coacAI --opponent-weights 0.8 0.1 0.1`
makes `lightRushAI` count for 80%). Each game scores:

```
result (win 1, draw 0.5, loss 0) + 0.1 · (resources gathered / 20 + units produced / 10 + opponent units lost / 10)
```

Each of the three progress terms is capped at 1, so they add at most 0.3 and a better result always beats more
progress.

### Self-play

Add `self` to `--opponents` to also play the current elites:

```
.venv/Scripts/python -m neuroevolution.train --opponents workerRushAI lightRushAI POHeavyRush coacAI randomBiasedAI self --self-play-top 0.2
```

After every generation, the self-play pool becomes the fittest `--self-play-top` fraction of networks: the filled cells'
elites for `map-elites`, the latest population for the other algorithms. The default, 0, keeps only the single fittest
network. Generation 1 plays the starting network. On each map, a network meets one pool network picked at random, so
`self` costs one game per map like any other opponent, and `--opponent-weights` weights it like one too. The network
being scored is always player 0.

Fitness against the pool isn't stable: the pool gets stronger as evolution goes on. `ga` and `map-elites` don't replay
old networks, so an elite keeps the score it earned against the older, usually weaker, pool it met.

## Notes and limitations

- **Games run in a process pool, not EvoTorch's ray actors.** Each process can host only one JVM. `GameProblem` sends
  each worker a plain array of weights.
- **All units share one set of scores.** The network sees the whole map once per step, so units only choose differently
  when different options are legal for them.
- **Fitness is noisy.** Against a random bot, `best_network.pt` may just have been lucky; `center_network.pt` is the
  steadier choice.
- **It maximises winning.** The project's target of about a 50% win rate isn't built into the fitness.
