# neuroevolution: evolving MicroRTS agents with NEAT

Evolves a network with NEvoPy and plays it against baseline agents:

```
(16, 16, 27) → convolution unit → (4, 4, filters) → flatten → NEAT network → 78 scores → one legal action per unit
```

NEvoPy's `FixTopNeatGenome` evolves the convolution's weights along with the NEAT network.

## Quick start

Run from the repository root (on Linux/macOS use `.venv/bin/python`):

```
.venv/Scripts/python -m neuroevolution.train --population 20 --generations 20
.venv/Scripts/python -m neuroevolution.play --genome runs/<run name>/best_genome.pkl --opponent workerRushAI --games 5
```

Each training run writes to `runs/<exp-name>__<seed>__<time>/`:
- `args.json`, every setting the run used;
- `history.csv`, each generation's best and average fitness, largest hidden node count and duration;
- `best_genome.pkl`, the fittest genome seen so far, updated during the run.

Opponents are `random` (the Python `RandomAgent`) or the name of a bot in `gym_microrts.microrts_ai`. The default is
`randomBiasedAI`. Use `--no-render` with `play` to hide the game window.

## Files

| File | Contents |
|---|---|
| `network.py` | `ObsNeatNetwork`, `ObsNeatAgent`, `outputs_to_actions`, and saving and loading genomes. |
| `evaluate.py` | `game_fitness`, `evaluate_state` and `GameScheduler`, which plays a generation's games in parallel. |
| `train.py` | The training script. |
| `play.py` | The script that plays a genome against a baseline agent. |

## Fitness

A genome's fitness is its mean over its games of:

```
result (win 1, draw 0.5, loss 0) + 0.1 · (resources gathered / 20 + units produced / 10 + opponent units lost / 10)
```

Each of the three progress terms is capped at 1, so they add at most 0.3 and a better result always beats more
progress. Fitness is never negative, because NEvoPy shares out offspring in proportion to it.

## Notes and limitations

- **Genomes can't be pickled.** Their nodes and connections point at each other, and at this size pickle fails with a
  `RecursionError`. `genome.save()` and anything else that pickles a genome are affected, so `genome_state()` turns a
  genome into plain data for saving and for sending to worker processes.
- **Use `best_genome.pkl`, not `population.fittest()`.** After `evolve()` finishes, the population holds offspring that
  haven't been scored.
- **All units share one set of scores.** The network sees the whole map once per step, so units only choose differently
  when different options are legal for them.
- **Training is slow.** The NEAT network starts with 4992 connections and is evaluated in Python on every step.
- **It maximises winning.** The project's target of about a 50% win rate isn't built into the fitness.
