"""Utility-AI content for pcgrl.py: what the generator builds, and the PCGRL MDP it learns in.

The generated AI is the Java bot `ai.utility.UtilityAI` (gym_microrts/microrts/src/ai/utility/UtilityAI.java). Its
behaviour is a grid of tiles (the genome):

    rows 0..6    MACRO  - wait / train worker, light, heavy, ranged / build barracks, base
    rows 7..42   MICRO  - per unit class (worker, light, heavy, ranged) x 9 options
                          (idle, gather, attack_nearest, attack_weakest, harass_workers, attack_buildings,
                           defend, retreat, kite)
    10 columns   the considerations (features) each option is scored on

Every tile is a (weight, response curve) pair: weight in {-1, -2/3, ..., +1}, curve in
{linear, quadratic, sqrt, logistic, inverse}. A row's utility is sum_j weight * curve(feature_j).

The MDP (PCGRL, conditioned on a target win rate), in one of two representations (--representation):
    wide (default)
        state        the genome and the target win rate
        observation  per cell one-hot weight (7) + one-hot curve (5), plus the target and the genome's last
                     measured win rate: 5162 floats
        action       one of 430 cells x 35 tiles = 15050: which cell to edit and the tile written into it
        transition   the chosen cell gets the chosen tile; an episode is `episode_steps` edits
    narrow
        state        the genome, the cell being edited and the target win rate
        observation  as wide, plus a "current cell" flag per cell: 5592 floats
        action       one of 35 tiles (7 weights x 5 curves), written into the current cell
        transition   cells are visited row by row; an episode is `sweeps` passes over the 430 cells
    reward           every `eval_every` edits (and at the end) the genomes' win rates are measured by the evaluator;
                     reward = reward_scale * change of 1 - |win rate - target|, otherwise 0. At the end of an episode
                     there is also a penalty of final_penalty * |win rate - target|, so finishing far from the target
                     costs reward no matter where the genome started.

Run it with:  python pcgrl.py --content utilityAI
"""
import json
import os
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import List, Literal, Optional

import gym
import numpy as np
import torch


@dataclass
class ContentArgs:
    # PCGRL environment
    representation: Literal["wide", "narrow"] = "wide"
    """wide: the agent picks the cell and the tile; narrow: cells are visited in order and the agent picks the tile"""
    eval_every: int = 20
    """tile edits between win-rate evaluations (each evaluation is a reward)"""
    episode_steps: int = 100
    """wide: tile edits per episode"""
    sweeps: int = 1
    """narrow: passes over the grid per episode"""
    init: Literal["random", "baseline"] = "baseline"
    """genome each episode starts from: the hand-made baseline AI, or random tiles"""
    target: Optional[float] = 0.5
    """fixed target win rate of every episode; a negative value (e.g. -1) samples it per episode from target_range"""
    target_range: List[float] = field(default_factory=lambda: [0.1, 0.9])
    """range the target win rate is sampled from"""
    reward_scale: float = 10.0
    """multiplier of the change in 1 - |win rate - target|"""
    final_penalty: float = 10.0
    """at the end of each episode, reward -final_penalty * |win rate - target| (0 turns it off)"""

    # generate
    targets: List[float] = field(default_factory=lambda: [0.5])
    """generate: target win rates (keep them to what the generator was trained on)"""
    n_per_target: int = 2
    """generate: genomes per target"""
    greedy: bool = False
    """generate: take the most likely tile instead of sampling"""


# ---------------------------------------------------------------------------------------------------------------------
# Genome layout (must match the static arrays in UtilityAI.java; see check())
# ---------------------------------------------------------------------------------------------------------------------

MACRO_OPTIONS = ["wait", "train_worker", "train_light", "train_heavy", "train_ranged", "build_barracks", "build_base"]
MACRO_FEATURES = ["bias", "resources", "my_workers", "my_army", "enemy_army", "enemy_workers", "my_barracks",
                  "army_adv", "enemy_heavy_share", "time"]
MICRO_CLASSES = ["worker", "light", "heavy", "ranged"]
MICRO_OPTIONS = ["idle", "gather", "attack_nearest", "attack_weakest", "harass_workers", "attack_buildings",
                 "defend", "retreat", "kite"]
MICRO_FEATURES = ["bias", "enemy_close", "hp", "enemies_near", "allies_near", "carrying", "enemy_in_range",
                  "base_threat", "nearest_enemy_weak", "home_close"]
CURVES = ["linear", "quadratic", "sqrt", "logistic", "inverse"]

N_FEATURES = len(MACRO_FEATURES)
N_MACRO_ROWS = len(MACRO_OPTIONS)
N_ROWS = N_MACRO_ROWS + len(MICRO_CLASSES) * len(MICRO_OPTIONS)
GRID_SHAPE = (N_ROWS, N_FEATURES)
N_CELLS = N_ROWS * N_FEATURES

WEIGHT_VALUES = np.linspace(-1.0, 1.0, 7)
N_WEIGHTS, N_CURVES = len(WEIGHT_VALUES), len(CURVES)
N_TILES = N_WEIGHTS * N_CURVES  # tile = weight_index * N_CURVES + curve_index

def is_narrow(args):
    return args.representation == "narrow"


def spaces(args):
    """Observation and action spaces, for building the PPO agent without an env."""
    obs_dim = N_CELLS * (N_WEIGHTS + N_CURVES + is_narrow(args)) + 2  # + target + last measured win rate
    return SimpleNamespace(
        single_observation_space=gym.spaces.Box(0.0, 1.0, (obs_dim,), dtype=np.float32),
        single_action_space=gym.spaces.Discrete(N_TILES if is_narrow(args) else N_CELLS * N_TILES),
    )


def episode_length(args):
    return N_CELLS * args.sweeps if is_narrow(args) else args.episode_steps


def apply_actions(genomes, actions, step_i, args):
    """Write each env's chosen tile into its genome (step_i: per-env step counters). narrow: into cell step_i;
    wide: the action also picks the cell (action = cell * N_TILES + tile)."""
    actions = np.asarray(actions)
    if is_narrow(args):
        cell, tiles = np.asarray(step_i) % N_CELLS, actions
    else:
        cell, tiles = np.divmod(actions, N_TILES)
    r, c = np.divmod(cell, N_FEATURES)
    genomes[np.arange(len(genomes)), r, c] = tiles


def initial_genomes(n, args, rng):
    if args.init == "baseline":
        return np.repeat(baseline_tiles()[None], n, 0)
    return rng.integers(0, N_TILES, size=(n, *GRID_SHAPE))


def row_names():
    return MACRO_OPTIONS + [f"{c}:{o}" for c in MICRO_CLASSES for o in MICRO_OPTIONS]


def tile(weight, curve="linear"):
    return int(np.abs(WEIGHT_VALUES - weight).argmin()) * N_CURVES + CURVES.index(curve)


def decode(tiles):
    tiles = np.asarray(tiles)
    return WEIGHT_VALUES[tiles // N_CURVES], tiles % N_CURVES


def baseline_tiles():
    g = np.full(GRID_SHAPE, tile(0.0))
    macro = {
        "train_worker": {"bias": 1, "my_workers": -1},
        "train_light": {"bias": 2 / 3, "enemy_army": 1 / 3},
        "train_heavy": {"bias": 1 / 3, "enemy_army": 2 / 3},
        "train_ranged": {"bias": 2 / 3, "enemy_heavy_share": 1 / 3},
        "build_barracks": {"bias": 1, "my_barracks": -1},
        "build_base": {"bias": -1},
    }
    army = {
        "idle": {"bias": -1},
        "attack_nearest": {"bias": 2 / 3},
        "attack_weakest": {"bias": 1 / 3, "enemy_in_range": 2 / 3},
        "defend": {"base_threat": 1},
        "retreat": {"bias": -1 / 3, "hp": (2 / 3, "inverse")},
    }
    micro = {
        "worker": {"idle": {"bias": -1}, "gather": {"bias": 2 / 3}, "attack_nearest": {"enemy_in_range": 1}},
        "light": army,
        "heavy": army,
        "ranged": dict(army, kite={"bias": 1}),
    }
    for o, feats in macro.items():
        for f, v in feats.items():
            g[MACRO_OPTIONS.index(o), MACRO_FEATURES.index(f)] = tile(*v) if isinstance(v, tuple) else tile(v)
    for ci, cls in enumerate(MICRO_CLASSES):
        for o, feats in micro[cls].items():
            for f, v in feats.items():
                r = N_MACRO_ROWS + ci * len(MICRO_OPTIONS) + MICRO_OPTIONS.index(o)
                g[r, MICRO_FEATURES.index(f)] = tile(*v) if isinstance(v, tuple) else tile(v)
    return g


def save_genome(path, tiles, extra=None):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    weights, curves = decode(tiles)
    data = {
        "weights": weights.tolist(),
        "curves": curves.tolist(),
        "tiles": np.asarray(tiles).tolist(),
        "rows": row_names(),
        "macro_features": MACRO_FEATURES,
        "micro_features": MICRO_FEATURES,
        "curve_names": CURVES,
    }
    data.update(extra or {})
    with open(path, "w") as f:
        json.dump(data, f, indent=1)


def load_genome(path):
    with open(path) as f:
        tiles = np.array(json.load(f)["tiles"], dtype=np.int64)
    assert tiles.shape == GRID_SHAPE, f"genome shape {tiles.shape} != {GRID_SHAPE}"
    return tiles


def genome_file(name, out_dir):
    """Path of a genome to play: a JSON file, or 'baseline' (written to out_dir first)."""
    if name != "baseline":
        return name
    path = os.path.join(out_dir, "baseline.json")
    save_genome(path, baseline_tiles())
    return path


def make_player(main, path):
    """The player main.win_rate() / main.play() use for a genome file: the Java UtilityAI bot."""
    return main.utility_player(path)


def check():
    """Make sure the genome layout matches the Java UtilityAI (needs the JVM, i.e. after the first game)."""
    from ai.utility import UtilityAI

    for name, ours in [("MACRO_OPTIONS", MACRO_OPTIONS), ("MACRO_FEATURES", MACRO_FEATURES),
                       ("MICRO_CLASSES", MICRO_CLASSES), ("MICRO_OPTIONS", MICRO_OPTIONS),
                       ("MICRO_FEATURES", MICRO_FEATURES), ("CURVES", CURVES)]:
        theirs = [str(s) for s in getattr(UtilityAI, name)]
        assert theirs == ours, f"UtilityAI.{name} {theirs} != {ours}; rebuild microrts.jar with build.sh"


# ---------------------------------------------------------------------------------------------------------------------
# The MDP: wide or narrow PCGRL env, conditioned on a target win rate, vectorised over genomes.
# Follows the gymnasium vector-env step API used by CleanRL: (obs, reward, terminations, truncations, infos).
# ---------------------------------------------------------------------------------------------------------------------


def make_obs(genomes, step_i, targets, win_rates, args):
    """step_i: per-env step counters (only used by narrow, for the "current cell" flag); win_rates: each genome's
    last measured win rate, so the generator can tell whether it is too weak, too strong or on target."""
    n = len(genomes)
    w, c = genomes.reshape(n, -1) // N_CURVES, genomes.reshape(n, -1) % N_CURVES
    parts = [np.eye(N_WEIGHTS, dtype=np.float32)[w], np.eye(N_CURVES, dtype=np.float32)[c]]
    if is_narrow(args):
        pos = np.zeros((n, N_CELLS, 1), dtype=np.float32)
        pos[np.arange(n), np.asarray(step_i) % N_CELLS] = 1
        parts.append(pos)
    cells = np.concatenate(parts, -1)
    scalars = np.stack([np.asarray(targets, dtype=np.float32), np.asarray(win_rates, dtype=np.float32)], 1)
    return np.concatenate([cells.reshape(n, -1), scalars], 1)


class Env:
    """Each env keeps its own step counter and episode; an episode ends after episode_length(args) edits."""

    def __init__(self, args, evaluator, on_eval=None):
        self.args = args
        self.single_observation_space = spaces(args).single_observation_space
        self.single_action_space = spaces(args).single_action_space
        self.ev = evaluator
        self.num_envs = args.num_envs
        self.eval_every = args.eval_every
        self.ep_len = episode_length(args)
        self.target = None if args.target is None or args.target < 0 else args.target
        self.target_range = tuple(args.target_range)
        self.reward_scale = args.reward_scale
        self.final_penalty = args.final_penalty
        self.on_eval = on_eval or (lambda genomes, win_rates: None)
        self.rng = np.random.default_rng(args.seed)

    def _evaluate(self, idx):
        """Measure the win rate of the genomes idx; returns their fitness 1 - |win rate - target|."""
        self.win_rate[idx] = self.ev.evaluate(self.genomes[idx])
        self.on_eval(self.genomes[idx], self.win_rate[idx])
        return 1.0 - np.abs(self.win_rate[idx] - self.targets[idx])

    def _reset(self, idx):
        """Start new episodes for the envs idx."""
        self.genomes[idx] = initial_genomes(len(idx), self.args, self.rng)
        self.targets[idx] = self.rng.uniform(*self.target_range, size=len(idx)) if self.target is None else self.target
        self.step_i[idx] = 0
        self.episode_return[idx] = 0
        self.fitness[idx] = self._evaluate(idx)

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        n = self.num_envs
        self.genomes = np.zeros((n, *GRID_SHAPE), dtype=np.int64)
        self.targets, self.win_rate, self.fitness, self.episode_return = (np.zeros(n) for _ in range(4))
        self.step_i = np.zeros(n, dtype=np.int64)
        self._reset(np.arange(n))
        return make_obs(self.genomes, self.step_i, self.targets, self.win_rate, self.args), {}

    def step(self, actions):
        n = self.num_envs
        apply_actions(self.genomes, actions, self.step_i, self.args)
        self.step_i += 1
        done = self.step_i >= self.ep_len
        evaluate = np.flatnonzero(done | (self.step_i % self.eval_every == 0))
        reward = np.zeros(n, dtype=np.float32)
        infos = {}
        if len(evaluate):
            new_fitness = self._evaluate(evaluate)
            reward[evaluate] = (new_fitness - self.fitness[evaluate]) * self.reward_scale
            self.fitness[evaluate] = new_fitness
            infos["eval"] = {"win_rate": self.win_rate[evaluate].copy(),
                             "target_error": np.abs(self.win_rate[evaluate] - self.targets[evaluate])}
        # finishing far from the target costs reward, wherever the genome started
        reward[done] -= self.final_penalty * np.abs(self.win_rate[done] - self.targets[done])
        self.episode_return += reward
        if done.any():
            infos["final_info"] = [
                {"episode": {"r": self.episode_return[i], "l": self.step_i[i]},
                 "target": self.targets[i], "win_rate": self.win_rate[i],
                 "final_target_error": abs(self.win_rate[i] - self.targets[i])}
                if done[i] else None
                for i in range(n)
            ]
            self._reset(np.flatnonzero(done))
        next_obs = make_obs(self.genomes, self.step_i, self.targets, self.win_rate, self.args)
        return next_obs, reward, done, np.zeros(n, dtype=bool), infos

    def close(self):
        self.ev.close()


# ---------------------------------------------------------------------------------------------------------------------
# generate mode
# ---------------------------------------------------------------------------------------------------------------------


def generate(agent, args, evaluator):
    """Run the trained generator for each target win rate, measure the results and save them to args.out_dir.

    As in training, each genome's win rate is measured at the start and every eval_every edits, because the generator
    sees the last measured win rate in its observation."""
    targets = np.repeat(args.targets, args.n_per_target)
    rng = np.random.default_rng(args.seed)
    genomes = initial_genomes(len(targets), args, rng)
    win_rates = evaluator.evaluate(genomes)
    steps = np.zeros(len(targets), dtype=np.int64)
    with torch.no_grad():
        for _ in range(episode_length(args)):
            obs = torch.tensor(make_obs(genomes, steps, targets, win_rates, args))
            action = agent.actor(obs).argmax(-1) if args.greedy else agent.get_action_and_value(obs)[0]
            apply_actions(genomes, action.numpy(), steps, args)
            steps += 1
            if steps[0] % args.eval_every == 0:
                win_rates = evaluator.evaluate(genomes)
    win_rates = evaluator.evaluate(genomes)
    for i, (t, w) in enumerate(zip(targets, win_rates)):
        path = os.path.join(args.out_dir, f"target_{t:.2f}_{i % args.n_per_target:02d}.json")
        save_genome(path, genomes[i], {"target": float(t), "win_rate": float(w), "opponent": args.opponent})
        print(f"{path}  target {t:.2f}  win rate vs {args.opponent} {w:.3f}")
