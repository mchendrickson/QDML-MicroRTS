"""The PCGRL environment that replaces MAP-Elites' Mutate() (Algorithm 1, lines 21-23).

Each episode: start from a random elite (or a random structure) and a target archive cell, then build the controller
with the representation's edit actions (e.g. add node, add edge, delete node) until the generator chooses "stop" or
the edit budget runs out. The finished structure is played (EvaluateIndividual) and rewarded for landing near the
target cell, its quality, and improving the archive. Every evaluated structure is offered to the archive, so training
the generator *is* the MAP-Elites main loop.

The envs are vectorised in this process: edits are cheap, and the archive stays in one place. Only the games are
played in parallel, by an EvaluatorPool. The structures of all envs that finish on the same step are evaluated as
one parallel batch.
"""
import gym
import numpy as np


class ControllerGenVecEnv:
    """num_envs generator episodes run side by side, with the gym 0.21 vector env API CleanRL expects:
    reset() -> obs; step(actions) -> (obs, rewards, dones, infos), and finished envs reset automatically.
    get_action_mask() gives the legal edits for each env's current structure (call it after reset() and step()).

    Observation: the representation's view of the structure, the target descriptors, and the fraction of the edit
    budget used. Action: one of the representation's edit actions.

    max_edits:       edits allowed per episode before the build is stopped.
    edit_penalty:    reward lost per edit, so the generator learns to stop once the controller is good.
    fitness_weight:  weight of the structure's quality in the final reward: its fitness or, when the archive has a
                     min_win_rate, min(win_rate / min_win_rate, 1), which rises until the controller is good enough
                     and is flat above that.
    improve_bonus:   extra final reward when the structure fills or improves an archive cell.
    repeat_penalty:  final reward for a structure that was evaluated before (e.g. an elite submitted unchanged),
                     instead of the distance, quality and improvement terms. Without it, stopping at once on a good
                     elite earns more than editing, and the generator learns to copy rather than create.
    p_start_elite:   chance an episode starts from an elite rather than a random structure (once any exist).
    """

    def __init__(self, representation, archive, evaluator, num_envs, max_edits=32, edit_penalty=0.01,
                 fitness_weight=0.5, improve_bonus=0.5, repeat_penalty=1.0, p_start_elite=0.8, seed=None):
        self.representation, self.archive, self.evaluator = representation, archive, evaluator
        self.num_envs = num_envs
        self.max_edits = max_edits
        self.edit_penalty, self.fitness_weight, self.improve_bonus = edit_penalty, fitness_weight, improve_bonus
        self.repeat_penalty = repeat_penalty
        self.p_start_elite = p_start_elite
        self.rng = np.random.default_rng(seed)
        obs_size = representation.obs_size + archive.num_dims + 1
        self.single_observation_space = gym.spaces.Box(-1.0, 1.0, shape=(obs_size,), dtype=np.float32)
        self.single_action_space = gym.spaces.Discrete(representation.num_actions)
        self.structures = [None] * num_envs
        self.targets = np.zeros((num_envs, archive.num_dims))
        self.steps = np.zeros(num_envs, dtype=np.int64)
        self.episode_return = np.zeros(num_envs)

    def reset(self):
        for i in range(self.num_envs):
            self._start(i)
        return self._obs()

    def _start(self, i):
        """Begin a new episode in env i."""
        start = self.archive.random_elite(self.rng) if self.rng.random() < self.p_start_elite else None
        self.structures[i] = start if start is not None else self.representation.random(self.rng)
        self.targets[i] = self.archive.sample_target(self.rng)
        self.steps[i] = 0
        self.episode_return[i] = 0.0

    def step(self, actions):
        rewards = np.zeros(self.num_envs, dtype=np.float32)
        dones = np.zeros(self.num_envs, dtype=bool)
        for i, action in enumerate(actions):
            self.structures[i], stop = self.representation.apply(self.structures[i], int(action))
            self.steps[i] += 1
            if not stop:
                rewards[i] -= self.edit_penalty
            dones[i] = stop or self.steps[i] >= self.max_edits
        infos = [{} for _ in range(self.num_envs)]
        finished = np.flatnonzero(dones)
        if len(finished):
            structures = [self.structures[i] for i in finished]
            # A structure counts as a repeat if it was evaluated before, or another env finished it earlier this step
            repeats, keys = [], set()
            for structure in structures:
                key = self.representation.key(structure)
                repeats.append(self.evaluator.is_evaluated(structure) or key in keys)
                keys.add(key)
            results = self.evaluator.evaluate(structures)
            for i, structure, result, repeat in zip(finished, structures, results, repeats):
                quality = (result.fitness if self.archive.min_win_rate is None
                           else min(result.win_rate / self.archive.min_win_rate, 1.0))
                # Distance to the target, scaled to [0, 1] by the longest possible distance in descriptor space
                span = self.archive.high - self.archive.low
                dist = np.linalg.norm(result.descriptors - self.targets[i]) / (span * np.sqrt(self.archive.num_dims))
                if repeat:  # Already offered to the archive when it was first evaluated
                    status = None
                    rewards[i] -= self.repeat_penalty
                else:
                    status = self.archive.insert(structure, result)
                    rewards[i] += -dist + self.fitness_weight * quality + self.improve_bonus * (status is not None)
                infos[i]["eval"] = dict(fitness=result.fitness, win_rate=result.win_rate, quality=quality, dist=dist,
                                        mean_steps=result.mean_steps, improved=float(status is not None),
                                        repeat=float(repeat))
        self.episode_return += rewards
        for i in finished:
            infos[i]["episode"] = {"r": self.episode_return[i], "l": self.steps[i]}
            self._start(i)
        return self._obs(), rewards, dones, infos

    def get_action_mask(self):
        """bool array (num_envs, num_actions): legal edits for each env's current structure."""
        return np.stack([self.representation.action_mask(s) for s in self.structures])

    def _obs(self):
        return np.stack([
            np.concatenate([self.representation.observe(s), self.targets[i], [self.steps[i] / self.max_edits]])
            for i, s in enumerate(self.structures)
        ]).astype(np.float32)

    def close(self):
        self.evaluator.close()
