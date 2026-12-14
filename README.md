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

## Requirements

- **Python 3.9** (gym-microrts supports `>=3.7.1,<3.10`)
- **Java 8+** on `PATH` (the game engine runs in a JVM via JPype)

## Setup

```sh
# Create a Python 3.9 virtual environment (e.g. with uv)
uv python install 3.9
uv venv --seed --python 3.9 .venv

# gym 0.21's setup.py is rejected by newer build tools, so pin these first
.venv/Scripts/python -m pip install "pip<24.1" "setuptools==65.5.0" "wheel==0.38.4"
.venv/Scripts/python -m pip install -r requirements.txt
```

On Linux/macOS use `.venv/bin/python` instead of `.venv/Scripts/python`.

## Running

```sh
.venv/Scripts/python main.py
```

This opens a MicroRTS window showing a random agent (sampling only valid actions from the action
mask) playing against the CoacAI bot on a 16x16 map.

## Notes

- Call `envs.get_action_mask()` before every `envs.step()`; `step()` depends on state it sets.
- `envs.render(mode="rgb_array")` returns a 640x640 RGB frame instead of opening a window.

## Disclaimer

AI tools were used to assist with some boilerplate functionality, syntax, and testing in this project.

## Methods by Branch
This repository explores different ways to generate a diverse set of game-playing controllers that play at a similar level of strength. Each approach lives on its own branch:

rl-pipeline: Combines a PCGRL-style method with MAP-Elites. The generation process is treated as a reinforcement learning problem, and MAP-Elites keeps an archive of high-performing solutions spread across a grid of behavioral descriptors.

brain-cell-evolution: Uses neuroevolution with Dominated Novelty Search. Network weights are evolved directly, and selection rewards individuals that are both competitive and behaviorally novel compared to the rest of the population.

GridNet-NeuroEvolution-Map-Elites: Uses neuroevolution with MAP-Elites on a GridNet-style policy architecture. Evolved networks are placed into a MAP-Elites archive so that the final set covers many distinct playstyles.

main is the default branch. QD and NeuroEvolution-MAP-Elites hold earlier or supporting quality-diversity experiments.
