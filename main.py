"""Render a MicroRTS game between any two players: Python agents (see agents.py) or built-in Java bots."""
import os  # Used for os._exit() to hard-exit on macOS (see end of main)
import sys  # Used to detect the platform and flush stdout before exiting
import time  # Used to slow rendered games down to step_speed steps per second

import numpy as np  # Array maths for observations, masks, actions and rewards
from gym_microrts import microrts_ai  # Collection of built-in scripted MicroRTS bots (opponents)
from gym_microrts.envs.vec_env import MicroRTSBotVecEnv, MicroRTSGridModeVecEnv  # Bot-vs-bot env and agent env

from agents import Agent, RandomAgent  # Base class for our Python agents, and the agents themselves

# Weights applied to the 6 raw reward signals, in this order:
#   [win/loss, resources gathered, workers produced, buildings produced, attacks/damage, combat units produced]
# The reward a Python agent receives each step is the dot product of the raw rewards with these weights.
REWARD_WEIGHT = np.array([10.0, 1.0, 1.0, 0.2, 1.0, 4.0])


def is_python_agent(player):
    """Python agents subclass Agent; Java bots are plain functions from microrts_ai."""
    return isinstance(player, Agent)


def make_env(player0, player1, map_path, max_steps):
    """Build the env that matches the kinds of players given."""
    common = dict(max_steps=max_steps, render_theme=2, map_paths=[map_path], reward_weight=REWARD_WEIGHT)
    if is_python_agent(player0) and is_python_agent(player1):
        # Self-play: one game takes two env slots, slot 0 = player 0, slot 1 = player 1
        return MicroRTSGridModeVecEnv(num_selfplay_envs=2, num_bot_envs=0, ai2s=[], **common)
    if is_python_agent(player0):
        # Python agent vs. Java bot: one env slot for the agent, the bot plays player 1 inside Java
        return MicroRTSGridModeVecEnv(num_selfplay_envs=0, num_bot_envs=1, ai2s=[player1], **common)
    if is_python_agent(player1):
        # The agent env only supports a Java bot as player 1, so the Python agent has to be player 0
        raise ValueError("A Python agent playing a Java bot must be player 0; swap the arguments.")
    # Both Java bots: the env runs both sides itself and ignores the actions passed to step()
    return MicroRTSBotVecEnv(ai1s=[player0], ai2s=[player1], **common)


def play(player0, player1, map_path="maps/16x16/basesWorkers16x16.xml", max_steps=2000, render=True,
         step_speed=0.0, verbose=True, on_step=None):
    """Play one game between player0 and player1 and return the winner (0, 1, or None for a draw/timeout).

    step_speed: when rendering, the maximum number of steps played per second (0 = as fast as possible).
                Ignored when render is False.
    verbose:    print the result when the game ends.
    on_step:    optional function called after every step as on_step(obs, mask, action, reward, infos), where
                obs/mask/action are what each Python agent saw and chose this step (mask/action are None for
                bot-vs-bot) and reward/infos are what step() returned. Used to record games, e.g. for diversity.
    """
    envs = make_env(player0, player1, map_path, max_steps)  # Create the env for this pair of players
    # Python agents in this game, paired with their env slot (one slot per Python agent, in player order)
    agents = [p for p in (player0, player1) if is_python_agent(p)]
    # Start a new game. Returns observations of shape (num_envs, 16, 16, 27), one per Python agent's slot
    # (dummy values for bot-vs-bot)
    obs = envs.reset()
    total_rewards = np.zeros(envs.num_envs)  # Sum of each slot's weighted rewards over the game
    winner = None  # Stays None if the game ends in a draw or hits max_steps
    for step in range(max_steps):  # Run at most max_steps steps
        if render:
            envs.render()  # opens/updates the MicroRTS game window
            step_start = time.monotonic()  # When this frame was drawn, to time the step from here
        if agents:
            # AI INPUT: get_action_mask() returns shape (num_envs, 256, 78), which says which options are legal for
            # each slot's player. It also stores which cells hold units step() can command, so call it every step.
            mask = envs.get_action_mask()
            # AI OUTPUT: each agent returns (1792,) for its own slot; stacked to (num_envs, 1792) for step()
            action = np.stack([agent.act(obs[i], mask[i]) for i, agent in enumerate(agents)])
        else:
            mask, action = None, [[]]  # Bot-vs-bot: the Java bots choose their own actions, so pass nothing
        prev_obs = obs  # Keep the observation the agents just acted on, for on_step
        # Advance the game one tick. Any Java bot picks its own moves internally.
        # Returns: obs (num_envs, 16, 16, 27) - next observation for each slot
        #          reward (num_envs,)         - weighted reward for this step, from each slot's point of view
        #          done (num_envs,)           - True when the game ended (win/loss/max_steps)
        #          infos (list of dicts)      - info["raw_rewards"] holds the 6 unweighted reward signals
        obs, reward, done, infos = envs.step(action)
        total_rewards += reward  # Add this step's reward to each slot's total
        if on_step is not None:
            on_step(prev_obs, mask, None if not agents else action, reward, infos)  # Report this step to the caller
        if done.any():  # Stop as soon as the game is over
            # Slot 0 is always player 0's point of view: win/loss is +1 if player 0 won, -1 if player 1 won
            win_loss = infos[0]["raw_rewards"][0]
            winner = 0 if win_loss > 0 else 1 if win_loss < 0 else None
            if verbose:
                print(f"Game over after {step + 1} steps, winner: {'draw' if winner is None else f'player {winner}'}")
                print(f"Total reward per slot: {np.round(total_rewards, 1)}")  # Only meaningful for Python agents
            break  # Leave the game loop
        if render and step_speed > 0:
            # Each step should take 1/step_speed seconds: wait out whatever is left after the agents and env did their
            # work, then draw the next frame
            time.sleep(max(0.0, 1.0 / step_speed - (time.monotonic() - step_start)))
    # Close only the Java game client. envs.close() would also shut down the JVM, which can't be restarted in the
    # same process, so it would make every later game in this process fail. The JVM shuts down at process exit.
    envs.vec_client.close()
    return winner


if __name__ == '__main__':  # Only run when executed as a script, not when imported
    # Pick the two players here. Each can be a Python Agent subclass (e.g. RandomAgent(seed=0)) or a Java bot from
    # microrts_ai (e.g. microrts_ai.coacAI, microrts_ai.workerRushAI, microrts_ai.lightRushAI).
    play(RandomAgent(seed=0), microrts_ai.coacAI, step_speed=50)
    if sys.platform == "darwin":  # On macOS, shutting down the JVM at exit can hang
        sys.stdout.flush()  # Make sure the printed result appears before the hard exit
        os._exit(0)  # Kill the process right away, skipping the JVM shutdown
