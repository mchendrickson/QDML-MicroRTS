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
.venv/bin/python -m pcgrl.train --num-envs 4 --total-timesteps 50000
.venv/bin/tensorboard --logdir runs
```

Smoke test (about 15 s):

```
.venv/bin/python -m pcgrl.train --max-edits 16 --total-timesteps 512 --random-init 8
```

Each run writes to `runs/<exp-name>__<seed>__<time>/`:
- TensorBoard logs;
- `generator.pt`, the generator network's weights;
- `archive.pkl`, the archive (`Archive.load`).

Both files are saved every PPO iteration.

## How it works

```
Generator ──edit action──▶ Representation.apply ──structure──▶ (repeat until stop / edit budget)
    ▲                                                                    │ finished structure
    │ reward                                                             ▼
ControllerGenVecEnv ◀──fitness, descriptors── EvaluatorPool ──▶ worker: decode → ControllerAgent → main.play × games
    │                                                                    │
    └────────── insert / random_elite / sample_target ─────────▶ Archive ◀┘
```

1. **Seed** (Algorithm 1, lines 13–19). The representation's `seed_structures()` ("pure" styles) and `--random-init`
   random structures are evaluated and inserted into the archive.
2. **Generator episode** (replaces lines 21–22). Start from a random elite (80%) or a random structure, plus a target
   cell (50% of the time an empty one). The generator chooses masked edit actions until it picks `stop` or uses up
   `--max-edits`.
3. **Evaluate** (lines 1–8). The finished structure is decoded into a `Controller` and played as player 0 against
   every opponent on every map. Fitness is the win rate (a draw counts half). The descriptors are the diversity
   metrics' scores, in [-1, 1].
4. **Insert and reward** (lines 9–10). The structure enters the archive if its cell is empty or it beats that cell's
   elite. The final reward is `−distance(descriptors, target) + 0.5·fitness + 0.5·[archive improved]`, and each
   non-stop edit costs `0.01`.
5. **PPO update.** CleanRL-style PPO with invalid-action masking.

## Files

| File | Contents |
|---|---|
| `representation.py` | The `Representation` interface: what gets built and the edits that build it. |
| `fsm.py` | Example representation: an FSM with up to 4 states and 714 edit actions. |
| `archive.py` | `Archive`, the MAP-Elites grid (`insert`, `random_elite`, `sample_target`, `coverage`, `qd_score`, save/load). |
| `evaluate.py` | `Evaluator` plays one structure's games. `EvaluatorPool` runs evaluators in parallel processes, with a cache. |
| `pcgrl_env.py` | `ControllerGenVecEnv`, the vectorised generator env (gym 0.21 API, with `get_action_mask()`). |
| `generator.py` | `Generator`, the actor-critic MLP with masked action sampling. |
| `train.py` | Seeding, the PPO loop, logging and checkpoints. |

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
select it with `--representation module:Class`:

```
.venv/bin/python -m pcgrl.train --representation pcgrl.decision_tree:DecisionTreeRepresentation --exp-name tree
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
| `--representation` | `pcgrl.fsm:FSMRepresentation` | What to build. |
| `--maps` | `maps/8x8/basesWorkers8x8.xml` | Maps every structure plays. |
| `--opponents` | `workerRushAI lightRushAI` | `microrts_ai` bots to play against. |
| `--reps`, `--max-steps` | 1, 1000 | Games per (map, opponent), and the step limit per game. |
| `--target-win-rate` | none | Make fitness peak at this win rate instead of the maximum. |
| `--bins`, `--random-init`, `--max-edits` | 10, 20, 32 | Bins per descriptor, random seeds, and edits per episode. |
| `--num-envs`, `--num-workers` | 4, = num-envs | Parallel generator episodes and game-playing processes (0 = play in the main process). |
| `--total-timesteps`, `--num-steps` | 50000, 2·max-edits | Total edit steps and the rollout length. |

`python -m pcgrl.train --help` lists the full set, including the PPO hyperparameters.

## Logged metrics

| Prefix | Metrics |
|---|---|
| `archive/` | `coverage`, `qd_score`, `max_fitness`, `evaluations`. |
| `eval/` | Per finished structure: `fitness`, `win_rate`, `dist` to the target, `mean_steps`, `improved`. |
| `charts/` | Episodic return and length, learning rate, steps per second. |
| `losses/` | PPO losses, KL, clip fraction, explained variance. |

## Notes and limitations

- **One JVM per process.** Games run in spawn-context worker processes. On macOS the script ends with `os._exit(0)`
  so the JVM doesn't hang at exit.
- **Evaluation blocks.** Envs that finish on the same step are evaluated as one parallel batch, and the rest wait.
- **The archive is 1D for now.** It has one dimension per diversity metric, and only `HeavyVsLight` is used. Adding a second metric to `Evaluator(metrics=...)` gives the paper's 2D map.
- **Evaluation is cached** by `key`, so a structure that's generated again isn't replayed.
- **The generator is a flat MLP** over the representation's one-hot observation. Larger structures may need a graph or attention network.
