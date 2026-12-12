# pcgrl: generating diverse MicroRTS controllers

A quality-diversity pipeline modelled on *Generating Diverse and Competitive Play-Styles for Strategy Games*
(arXiv 2104.08641), with two changes:

- **No search at play time.** The paper plays with P-MCTS guided by a weight vector. Here a controller (e.g. a
  finite-state machine) plays directly through `agents.ControllerAgent`.
- **PCGRL replaces `Mutate()`.** Instead of adding random noise to an elite, a PPO-trained generator *builds* the
  controller's structure with edit actions (add node, add edge, delete node, ..., stop), aiming at a requested
  archive cell.

Seeding, the MAP-Elites archive and `EvaluateIndividual` work as in the paper. Every structure the generator finishes
is evaluated and offered to the archive, so training the generator *is* the MAP-Elites main loop.

## Quick start

Run from the repository root:

```
.venv/bin/python -m pcgrl.ppo --num-envs 4 --total-evaluations 20000
.venv/bin/tensorboard --logdir runs
```

To log to [Weights & Biases](https://wandb.ai) instead, run `.venv/bin/wandb login` once, then add
`--logger wandb` (and optionally `--wandb-project`, default `pcgrl`, and `--wandb-entity`). The run's settings become the wandb config, the run is tagged with its algorithm (`ppo` or `dqn`) and representation,
and `archive_by_evals/` metrics are plotted against `evaluations`.

Smoke test (about 15 s):

```
.venv/bin/python -m pcgrl.ppo --max-edits 16 --total-evaluations 40 --random-init 8
```

Settings can also come from a YAML file. `pcgrl/configs/ppo.yaml` lists every setting with its default; copy
it for an experiment and edit the copy. Flags given on the command line override the file, and a misspelled key is
an error:

```
.venv/bin/python -m pcgrl.ppo --config pcgrl/configs/ppo.yaml --seed 2
```

A run stops after an evaluation budget (`--total-evaluations`, default 20000) rather than a number of edit steps, so
different methods and seeds play the same number of games. A generator that learns shorter episodes would otherwise
get more evaluations from the same edit steps. To stop after edit steps instead:

```
.venv/bin/python -m pcgrl.ppo --total-evaluations none --total-timesteps 50000
```

Each run writes to `runs/<exp-name>__<algorithm>__<representation>__<map-size>__<seed>__<time>/`:
- TensorBoard logs, or with `--logger wandb` the local wandb files (`wandb/`);
- `args.json`, every setting the run used;
- `evaluations.pkl`, every evaluated structure with its `EvalResult`, in order. `Archive.from_evaluations` rebuilds
  an archive from it with another `min_win_rate` or `bins_per_dim`, to report how sensitive results are to them
  without re-running (the generator still learned under the run's own settings);
- `generator.pt`, the generator network's weights;
- `archive.pkl`, the archive (`Archive.load`);
- with `--total-evaluations`, `archive_<count>.pkl`: the archive after `<count>` evaluations, at `--snapshots`
  (default 10) evenly spaced points of the budget.

`generator.pt` and `archive.pkl` are saved every PPO iteration.

## How it works

```
Generator ──edit action──▶ Representation.apply ──structure──▶ (repeat until stop / edit budget)
    ▲                                                                    │ finished structure
    │ reward                                                             ▼
ControllerGenVecEnv ◀──fitness, descriptors── EvaluatorPool ──▶ worker per game: decode → ControllerAgent → main.play
    │                                                                    │
    └────────── insert / random_elite / sample_target ─────────▶ Archive ◀┘
```

1. **Seed** (Algorithm 1, lines 13–19). The representation's `seed_structures()` ("pure" styles) and `--random-init`
   random structures are evaluated and inserted into the archive.
2. **Generator episode** (replaces lines 21–22). Start from a random elite (80%) or a random structure, plus a target
   cell (50% of the time an empty one). The generator chooses masked edit actions until it picks `stop` or uses up
   `--max-edits`.
3. **Evaluate** (lines 1–8). The finished structure is decoded into a `Controller` and played as player 0 against
   every opponent on one map drawn at random for it (`--maps-per-eval`; `none` = every map). A structure that was
   evaluated before keeps its first result, so it isn't replayed on a new map. Its win rate counts a draw as half a
   win. The descriptors are the diversity metrics' scores, in [-1, 1].
4. **Insert and reward** (lines 9–10). By default, fitness is the win rate, as in the paper: a controller enters if
   its cell is empty or it wins more often than the cell's elite (a tie keeps the elite). With `--min-win-rate θ`
   (e.g. 0.5), a controller instead needs a win rate of at least θ to enter the archive: the archive holds styles
   that are good enough, not the strongest ones. Its fitness is then its *centrality*, 1 at the centre of its cell
   and 0 at the corners (distance in bin widths). It enters if its cell is empty or it is more central than the
   cell's elite, so a stronger controller never replaces one just for being stronger. The final reward is
   `−distance(descriptors, target) + 0.5·[archive improved]`, and each non-stop edit costs `0.01`. The win rate is
   not a reward term; it only matters through the archive (entering a cell, or replacing its elite). A structure
   that was evaluated before (e.g. an elite submitted unchanged) gets a final reward of `−1` instead, and isn't
   re-offered to the archive: otherwise stopping at once on a good elite earns more than editing, and the generator
   learns to copy rather than create.
5. **PPO update.** CleanRL-style PPO with invalid-action masking.

## Files

| File | Contents |
|---|---|
| `representation.py` | The `Representation` interface: what gets built and the edits that build it. |
| `fsm.py` | Example representation: an FSM with up to 4 states and 714 edit actions. |
| `archive.py` | `Archive`, the MAP-Elites grid (`insert`, `random_elite`, `sample_target`, `coverage`, `qd_score`, save/load). |
| `evaluate.py` | `Evaluator` plays and scores one structure's games. `EvaluatorPool` plays every game as a separate task in parallel processes, with a cache. |
| `pcgrl_env.py` | `ControllerGenVecEnv`, the vectorised generator env (gym 0.21 API, with `get_action_mask()`). |
| `generator.py` | `Generator`, the actor-critic MLP with masked action sampling. |
| `ppo.py` | Train the generator with PPO: seeding, the PPO loop and checkpoints. |
| `dqn.py` | The same with DQN instead of PPO (`QNetwork`, replay buffer). |
| `common.py` | Shared by `ppo.py` and `dqn.py`: built-in `REPRESENTATIONS`, option types, loading a representation, TensorBoard/wandb logging. |
| `configs/ppo.yaml` | Every `ppo.py` setting with its default, for `--config`. |
| `configs/dqn.yaml` | The same for `dqn.py`. |

Outside this folder:
- `agents/controller_agent.py` executes a controller in the game. Each tick it computes `FEATURES` (9 numbers in
  [0, 1]) from the Java game state, calls `controller.decide(features)` to get an `Intent`, and gives orders through
  Java's `AbstractionLayerAI`, which handles pathfinding.
- `main.py`'s `play()` runs one game.

## The FSM representation

- **State (node):** an `Intent`: train workers?, build barracks?, which unit the barracks train
  (none/light/heavy/ranged), whether workers harvest or attack, and whether the army attacks or defends.
- **Edge i → j:** a condition `feature >|< threshold` (thresholds 0.25, 0.5 and 0.75).
- **Playing:** start in state 0. Each tick, follow the first outgoing edge whose condition holds, then play that
  state's Intent.
- **Edits:** `add_node`, `delete_node(i)` (never the start node), `set(i, attribute, value)`,
  `add_edge(i, j, feature, op, threshold)`, `delete_edge(i, j)`, `stop`. The action mask allows only edits that
  change the structure.

## Adding a representation

Write a new `Representation` subclass in its own file (e.g. `pcgrl/decision_tree.py`) and
select it with `--representation module:Class` (or add it to `REPRESENTATIONS` in `common.py` to give it a short name):

```
.venv/bin/python -m pcgrl.ppo --representation pcgrl.decision_tree:DecisionTreeRepresentation --exp-name tree
```

The subclass must provide:

| Member | Requirement |
|---|---|
| `num_actions`, `obs_size` | Fixed sizes, so give the structure a maximum size. |
| `empty()`, `random(rng)`, `seed_structures()` | Starting structures and archive seeds. |
| `apply(s, a) -> (s', stop)` | Return a new structure. An illegal action leaves the structure unchanged; it doesn't raise. |
| `action_mask(s)` | Bool array of the legal edits. |
| `observe(s)` | Float32 vector of length `obs_size`. |
| `key(s)` | Hashable identity, used by the evaluation cache. |
| `decode(s)` / `encode(c)` | Convert between a structure and a `Controller` (`reset()`, `decide(features) -> Intent`). `decode` must accept any structure `apply` can produce. |

Structures must be picklable, because they're sent to the worker processes. No other file needs changing. New
features or Intent fields belong in `agents/controller_agent.py` and are shared by every representation. A run's
`generator.pt` and `archive.pkl` only work with the representation that produced them.

## Main options

| Flag | Default | Meaning |
|---|---|---|
| `--representation` | `fsm` | What to build: `fsm`, `utility`, or `module:Class`. |
| `--map-size` | 8 | `8`: `basesWorkers8x8`, variants B–J and `basesWorkers8x8Obstacle`, 1000 steps per game (variant A is left out because it is identical to `basesWorkers8x8`). `16`: `basesWorkers16x16` and variants B–K, 2000 steps per game. The size is also in the run name and a wandb tag. |
| `--maps` | the `--map-size` set | Maps to draw from, in place of the `--map-size` set. |
| `--maps-per-eval` | 1 | Maps drawn at random for each structure; it plays every opponent on each (1 map × 1 opponent = 1 game by default). `none` = every map. |
| `--opponents` | `lightRushAI` | `microrts_ai` bots to play against. |
| `--reps`, `--max-steps` | 1, by `--map-size` | Games per (map, opponent), and the step limit per game (default 1000 on 8x8, 2000 on 16x16). |
| `--archive` | `neuro` | `neuro`: the GridNet-NeuroEvolution-Map-Elites branch archive, equal bins over all 5 metrics (3⁵ = 243 cells with `--bins 3`), fitness the mean game fitness. `pcgrl`: 4 metrics with bins centred on −1, 0 and 1 (81 cells), fitness the win rate. |
| `--min-win-rate` | none | none = elites are compared by win rate. A value is the win rate needed to enter the archive; above it, elites are compared by centrality. |
| `--target-win-rate` | none | Make fitness peak at this win rate instead of the maximum (only with `--min-win-rate none`). |
| `--bins`, `--random-init`, `--max-edits` | 3, 20, 32 | Bins per descriptor (odd; see below), random seeds, and edits per episode. |
| `--num-envs`, `--num-workers` | 4, CPU cores | Parallel generator episodes, and processes playing games (each game is a separate task; 0 = play in the main process). |
| `--total-evaluations`, `--snapshots` | 20000, 10 | Stop after this many structures have been evaluated (seeds included; `none` = use `--total-timesteps`), and how many archive snapshots to save over that budget. |
| `--total-timesteps`, `--num-steps` | 50000, 2·max-edits | Total edit steps (only with `--total-evaluations none`) and the rollout length. |

`python -m pcgrl.ppo --help` lists the full set, including the PPO hyperparameters.

## Logged metrics

| Prefix | Metrics |
|---|---|
| `archive/` | `coverage`, `qd_score`, `max_fitness`, `evaluations`, against edit steps. |
| `archive_by_evals/` | `coverage`, `qd_score`, `max_fitness`, against the number of evaluations: the axis to compare methods and seeds on. |
| `eval/` | Per finished structure: `fitness`, `win_rate`, `dist` to the target, `mean_steps`, `improved`, `repeat` (1 = evaluated before; its mean is the repeat rate). |
| `charts/` | Episodic return and length, learning rate, steps per second. |
| `losses/` | PPO losses, KL, clip fraction, explained variance. |

## Notes and limitations

- **One JVM per process.** Games run in spawn-context worker processes. On macOS the script ends with `os._exit(0)`
  so the JVM doesn't hang at exit.
- **Evaluation blocks.** Envs that finish on the same step are evaluated as one parallel batch, and the rest wait.
- **The archive is 5D.** `--archive neuro` has one dimension per metric in `diversity/diversity_metrics.py`:
  `HeavyVsLight`, `RangedVsMelee`, `WorkersVsCombatants`, `EarlyEconomyVsLateEconomy` and `NumberOfBarracks`. With
  `--bins 3` that is 3⁵ = 243 cells. `--archive pcgrl` leaves out `NumberOfBarracks`: 3⁴ = 81 cells.
- **Bin centres include −1, 0 and 1.** Centres are evenly spaced from −1 to 1 (with 3 bins: −1, 0, 1), so
  pure styles (a metric at exactly ±1) and "neither, or balanced" (exactly 0) sit at a cell centre rather than on a
  cell edge, where the centrality rule would penalise them. The two outer bins are half as wide inside [−1, 1].
  `--bins` must be odd so that 0 is a centre.
- **Evaluation is cached** by `key`, so a structure that's generated again isn't replayed. Only structures that
  actually play their games count towards `--total-evaluations`.
- **Evaluation budgets can overshoot slightly.** Envs that finish on the same step are evaluated together, so a run
  (or a snapshot) can end up to `--num-envs` − 1 evaluations past its count. When the budget runs out mid-rollout,
  that rollout's PPO update is skipped.
- **The generator is a flat MLP** over the representation's one-hot observation. Larger structures may need a graph or attention network.
