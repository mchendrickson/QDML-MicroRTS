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

Distribution-based algorithms keep a Gaussian over the weights, starting at PyTorch's initial weights with spread
`--stdev-init`. Population-based ones keep a population of networks; their first population is sampled from that same
Gaussian, and `--stdev-init` is also their mutation size.

A generation costs `--population` networks' games, except that `ga` also scores its first population once, and
`cosyne` scores about 1.5 times `--population` every generation. `ga` doesn't replay surviving parents' games, so with
noisy games a lucky parent can survive on one good score.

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

Games are on `maps/8x8/basesWorkers8x8.xml` by default, and `--maps`/`--map` must be 8x8 maps: the
convolution reads 2x2 patches, so the map becomes a 4x4 grid. Opponents are `random` (the Python `RandomAgent`) or the name of a bot in `gym_microrts.microrts_ai`. The default is
`randomBiasedAI`. `play` shows the game at 50 steps per second; set `--step-speed`
to change that (lower is slower, 0 is as fast as possible), or use `--no-render` to hide the game window.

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

## Notes and limitations

- **Games run in a process pool, not EvoTorch's ray actors.** Each process can host only one JVM. `GameProblem` sends
  each worker a plain array of weights.
- **All units share one set of scores.** The network sees the whole map once per step, so units only choose differently
  when different options are legal for them.
- **Fitness is noisy.** Against a random bot, `best_network.pt` may just have been lucky; `center_network.pt` is the
  steadier choice.
- **It maximises winning.** The project's target of about a 50% win rate isn't built into the fitness.
