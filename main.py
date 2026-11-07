"""Render a MicroRTS game between any two players: Python agents (see agents.py) or built-in Java bots."""
import os
import sys
import time

import numpy as np
from gym_microrts import microrts_ai
from gym_microrts.envs.vec_env import MicroRTSBotVecEnv, MicroRTSGridModeVecEnv  # Bot-vs-bot env and agent env

from agents import Agent, JavaBotAgent, RandomAgent

# Py agents receive dot prod of raw rewards with these signal weights:
#   [win/loss, resources gathered, workers produced, buildings produced, attacks/damage, combat units produced]
REWARD_WEIGHT = np.array([10.0, 1.0, 1.0, 0.2, 1.0, 4.0])


def make_env(player0, player1, map_path, max_steps):
    """Build the env that matches the kinds of players given."""
    
    common = dict(max_steps=max_steps, render_theme=2, map_paths=[map_path], reward_weight=REWARD_WEIGHT)
    
    # Self-play: one game takes two env slots, slot 0 = player 0, slot 1 = player 1. If player 0 is a Java bot,
    # play() wraps it in a JavaBotAgent, since the env can only seat Java bots as player 1
    if Agent.is_py(player1):
        return MicroRTSGridModeVecEnv(num_selfplay_envs=2, num_bot_envs=0, ai2s=[], **common)
    
    # Python agent vs. Java bot: one env slot for the agent, the bot plays player 1 inside Java
    if Agent.is_py(player0):
        return MicroRTSGridModeVecEnv(num_selfplay_envs=0, num_bot_envs=1, ai2s=[player1], **common)
    
    # Both Java bots: the env runs both sides itself and ignores the actions passed to step()
    return MicroRTSBotVecEnv(ai1s=[player0], ai2s=[player1], **common)


def play(player0, player1, map_path="maps/16x16/basesWorkers16x16.xml", max_steps=2000,
                                            render=True, step_speed=0.0, verbose=True, recorder=None):
    """
    Play one game between player0 and player1 and return the winner (0, 1, or None for a draw/timeout).

    step_speed: Max steps per second when rendering (0 = as fast as possible). Ignored when render is False.
    verbose:    print the result when the game ends.
    recorder:   optional object with before_step(client) and after_step(client) methods, called around every
                step with the Java game client, e.g. a diversity.GameRecorder to record the game.
    """
    envs = make_env(player0, player1, map_path, max_steps)
    
    # Java bot vs. Python agent: the bot plays player 0 through a Python wrapper in the self-play env
    if not Agent.is_py(player0) and Agent.is_py(player1):  
        player0 = JavaBotAgent(player0, envs.render_client, envs.real_utt, player=0)
    
    # Agents that read the Java game state (e.g. ControllerAgent) need the client
    for p, player in enumerate((player0, player1)):
        if hasattr(player, "bind"):
            player.bind(envs.render_client, envs.real_utt, player=p)
            
    # Python agents in this game, paired with their env slot (one slot per Python agent, in player order)
    agents = [p for p in (player0, player1) if Agent.is_py(p)]
    
    # Start a new game. Returns observations of shape (num_envs, 16, 16, 27), one per Python agent's slot
    # (dummy values for bot-vs-bot)
    obs = envs.reset()
    total_rewards = np.zeros(envs.num_envs)  # Sum of each slot's weighted rewards over the game
    winner = None  # Stays None if the game ends in a draw or hits max_steps
    
    for step in range(max_steps):
        if render:
            envs.render()  # opens/updates the MicroRTS game window
            step_start = time.monotonic()
            
        if agents:
            # AI INPUT: get_action_mask() returns shape (num_envs, 256, 78), which says which options are legal for
            # each slot's player. It also stores which cells hold units step() can command, so call it every step.
            mask = envs.get_action_mask()
            
            # AI OUTPUT: each agent returns (1792,) for its own slot; stacked to (num_envs, 1792) for step()
            action = np.stack([agent.act(obs[i], mask[i]) for i, agent in enumerate(agents)])
        else:
            action = [[]]  # Bot-vs-bot: the Java bots choose their own actions, so pass nothing
            
        if recorder is not None:
            recorder.before_step(envs.render_client)  # Let the recorder see the game before this step
            
        # Advance the game one tick. Any Java bot picks its own moves internally.
        # Returns: obs (num_envs, 16, 16, 27) - next observation for each slot
        #          reward (num_envs,)         - weighted reward for this step, from each slot's point of view
        #          done (num_envs,)           - True when the game ended (win/loss/max_steps)
        #          infos (list of dicts)      - info["raw_rewards"] holds the 6 unweighted reward signals
        obs, reward, done, infos = envs.step(action)
        
        total_rewards += reward

        if recorder is not None:
            recorder.after_step(envs.render_client)  # Let the recorder see which actions this step started
            
        if done.any():
            # Slot 0 is always player 0's point of view: win/loss is +1 if player 0 won, -1 if player 1 won
            win_loss = infos[0]["raw_rewards"][0]
            winner = 0 if win_loss > 0 else 1 if win_loss < 0 else None
            
            if verbose:
                print(f"Game over after {step + 1} steps, winner: {'draw' if winner is None else f'player {winner}'}")
                print(f"Total reward per slot: {np.round(total_rewards, 1)}")  # Only meaningful for Python agents
                
            break
        
        # Guarantee each step takes at least 1/step_speed seconds when rendering.
        if render and step_speed > 0:
            time.sleep(max(0.0, 1.0 / step_speed - (time.monotonic() - step_start)))
            
    # Close only the Java game client. envs.close() would also shut down the JVM, which can't be restarted in the
    # same process, so it would make every later game in this process fail. The JVM shuts down at process exit.
    envs.vec_client.close()
    
    return winner


def evaluate_diversity(player0, player1, metrics=None, num_games=2, verbose=True, **evaluator_kwargs):
    """
    Measure both players' diversity by playing num_games unrendered games between them.

    player0, player1: each a Python Agent or a Java bot from microrts_ai.
    metrics:          list of Metric instances; defaults to [HeavyVsLight()].
    Extra keyword arguments (map_path, max_steps) are passed on to DiversityEvaluator.
    Returns np.ndarray of shape (2, num_metrics): row p is player p's scores in [-1, 1], in the order of metrics.
    """
    # Imported here because diversity.evaluator imports play() from this file
    from diversity import DiversityEvaluator, HeavyVsLight
    from diversity.example_metrics import EarlyEconomyVsLateEconomy, RangedVsMelee, WorkersVsCombatants
    
    # Default metrics; one score per metric, in this order
    if metrics is None:
        metrics = [HeavyVsLight(), RangedVsMelee(), WorkersVsCombatants(), EarlyEconomyVsLateEconomy()]
        
    # Play and record the games, then score both players    
    evaluator = DiversityEvaluator(metrics, num_games=num_games, **evaluator_kwargs)
    scores = evaluator.evaluate(player0, player1) 
    
    # Print each player's metric names next to their scores
    if verbose:
        for p, player in enumerate((player0, player1)):
            print(f"Player {p} ({Agent.name(player)}):")
            
            for name, score in zip(evaluator.names, scores[p]):
                print(f"  {name:>15}: {score:+.3f}")
                
    return scores


if __name__ == '__main__':
    # Pick the two players here. Each can be a Python Agent subclass (e.g. RandomAgent(seed=0)) or a Java bot from
    # microrts_ai (e.g. microrts_ai.coacAI, microrts_ai.workerRushAI, microrts_ai.lightRushAI).
    # play(microrts_ai.lightRushAI, microrts_ai.lightRushAI, step_speed=50)

    # Measure both players' diversity from games between them, and print each player's scores
    evaluate_diversity(microrts_ai.lightRushAI, microrts_ai.lightRushAI, num_games=5, verbose=True)
    
    # On macOS, shutting down the JVM at exit can hang
    if sys.platform == "darwin":  
        sys.stdout.flush()  # Make sure the printed result appears before the hard exit
        os._exit(0)  # Kill the process right away, skipping the JVM shutdown
