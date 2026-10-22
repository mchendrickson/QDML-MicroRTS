"""Render a MicroRTS game: a random agent (masked to valid actions) vs. the CoacAI bot."""
import os
import sys

import numpy as np
from gym_microrts import microrts_ai
from gym_microrts.envs.vec_env import MicroRTSGridModeVecEnv

# Sizes of the 7 components of each per-cell action:
# action type, move dir, harvest dir, return dir, produce dir, produce unit type, attack target
ACTION_SPLITS = np.cumsum([6, 4, 4, 4, 4, 7, 49])[:-1]


def sample_valid_action(mask, rng):
    """Pick a random valid value for each component of each cell's action."""
    num_envs, num_cells, _ = mask.shape
    action = np.zeros((num_envs, num_cells, 7), dtype=np.int32)
    for e in range(num_envs):
        for c in range(num_cells):
            for k, component_mask in enumerate(np.split(mask[e, c], ACTION_SPLITS)):
                valid = np.flatnonzero(component_mask)
                if len(valid):
                    action[e, c, k] = rng.choice(valid)
    return action.reshape(num_envs, -1)


def main():
    envs = MicroRTSGridModeVecEnv(
        num_selfplay_envs=0,
        num_bot_envs=1,
        max_steps=2000,
        render_theme=2,
        ai2s=[microrts_ai.coacAI],
        map_paths=["maps/16x16/basesWorkers16x16.xml"],
        reward_weight=np.array([10.0, 1.0, 1.0, 0.2, 1.0, 4.0]),
    )
    rng = np.random.default_rng(0)
    envs.reset()
    total_reward = 0.0
    for step in range(2000):
        envs.render()  # opens/updates the MicroRTS game window
        action = sample_valid_action(envs.get_action_mask(), rng)
        _, reward, done, _ = envs.step(action)
        total_reward += reward.sum()
        if done.any():
            print(f"Game over after {step + 1} steps, total reward: {total_reward:.1f}")
            break
    if sys.platform == "darwin":
        sys.stdout.flush()
        os._exit(0)
    envs.close()


if __name__ == '__main__':
    main()
