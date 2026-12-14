# QDML-MicroRTS

Procedural content generation via machine learning (PCGML) experiments in
[MicroRTS](https://github.com/Farama-Foundation/MicroRTS), using its Python binding,
[gym-microrts](https://github.com/Farama-Foundation/MicroRTS-Py).

![A MicroRTS game between two agents on a 16x16 map](assets/microrts-game.gif)

## Overview

This project investigates how to generate novel, behaviorally diverse game-playing agents. The
target is agents that win roughly 50% of their games against a set of baseline agents. Such agents
are competitive without dominating.

We compare four agent-generation approaches:

- two reinforcement learning (RL) methods
- two neuroevolution methods

Quality-diversity (QD) algorithms such as MAP-Elites are used to search for a broad set of distinct
agents across a range of win rates, rather than a single optimal policy.

## Running and evaluating the models

Each approach lives on its own branch. To train or evaluate a model, switch to its branch, follow the
setup steps in that branch's README, then use the guide linked below.

| Branch | Approach | Guide |
|---|---|---|
| [`PCGRL`](https://github.com/mchendrickson/QDML-MicroRTS/tree/PCGRL) | RL (PPO or DQN) with MAP-Elites | [pcgrl/README.md](https://github.com/mchendrickson/QDML-MicroRTS/blob/PCGRL/pcgrl/README.md) |
| [`Neuroevolution-Map-Elites`](https://github.com/mchendrickson/QDML-MicroRTS/tree/Neuroevolution-Map-Elites) | Neuroevolution with MAP-Elites | [neuroevolution/README.md](https://github.com/mchendrickson/QDML-MicroRTS/blob/Neuroevolution-Map-Elites/neuroevolution/README.md) |
| [`Neuroevolution-Dominated-Novelty-Search`](https://github.com/mchendrickson/QDML-MicroRTS/tree/Neuroevolution-Dominated-Novelty-Search) | Neuroevolution with Dominated Novelty Search | [Usage notes in neuroevolution_dns/train.py](https://github.com/mchendrickson/QDML-MicroRTS/blob/Neuroevolution-Dominated-Novelty-Search/neuroevolution_dns/train.py) |

For example:

```sh
git clone https://github.com/mchendrickson/QDML-MicroRTS.git
cd QDML-MicroRTS
git checkout PCGRL
```

### PCGRL

Treats controller generation as a reinforcement learning problem: a generator trained with PPO or DQN
builds controllers through edit actions, and MAP-Elites keeps an archive of high-performing solutions
spread across a grid of behavioral descriptors.

- Train: `pcgrl.ppo` or `pcgrl.dqn`
- Evaluate: `pcgrl.evaluate_archive` replays every elite in a run's archive and reports win rates

### Neuroevolution-Map-Elites

Evolves the weights of a GridNet-style policy network. Evolved networks are placed into a MAP-Elites
archive so that the final set covers many distinct playstyles.

- Train: `neuroevolution.train`
- Evaluate: `neuroevolution.play` plays a saved network against a baseline agent

### Neuroevolution-Dominated-Novelty-Search

Evolves the weights of a ConvLSTM policy network. Selection rewards individuals that are both competitive
and behaviorally novel compared to the rest of the population.

- Train: `neuroevolution_dns.train`
- Evaluate: `neuroevolution_dns.watch_best` plays saved policies in a game window, and
  `neuroevolution_dns.archive_analysis` analyzes a run's saved generations

## Notes

- Call `envs.get_action_mask()` before every `envs.step()`; `step()` depends on state it sets.
- `envs.render(mode="rgb_array")` returns a 640x640 RGB frame instead of opening a window.

## Disclaimer

AI tools were used to assist with some boilerplate functionality, syntax, and testing in this project.
