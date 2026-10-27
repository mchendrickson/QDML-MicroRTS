"""Render a MicroRTS game between any two players: Python agents (see agents.py) or built-in Java bots."""
import os  # Used for os._exit() to hard-exit on macOS (see end of main)
import sys  # Used to detect the platform and flush stdout before exiting
import subprocess  # Used to compile UtilityAI.java (see compile_utility_ai)
import time  # Used to slow rendered games down to step_speed steps per second
from functools import partial  # Used to bind a genome file to the utility AI's factory function

import gym_microrts  # Used to find microrts.jar, which UtilityAI.java is compiled against
import jpype  # Used to add the compiled UtilityAI to the JVM's classpath
import numpy as np  # Array maths for observations, masks, actions and rewards
from gym_microrts import microrts_ai  # Collection of built-in scripted MicroRTS bots (opponents)
from gym_microrts.envs.vec_env import MicroRTSBotVecEnv, MicroRTSGridModeVecEnv  # Bot-vs-bot env and agent env

import agents  # Our Python agents, looked up by name in make_player()
from agents import Agent, JavaBotAgent, RandomAgent  # Base class for our Python agents, and the agents themselves

# Weights applied to the 6 raw reward signals, in this order:
#   [win/loss, resources gathered, workers produced, buildings produced, attacks/damage, combat units produced]
# The reward a Python agent receives each step is the dot product of the raw rewards with these weights.
REWARD_WEIGHT = np.array([10.0, 1.0, 1.0, 0.2, 1.0, 4.0])

# The utility AI's source lives in this directory; every other Java bot comes from microrts.jar
UTILITY_AI_SOURCE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "UtilityAI.java")
JAVA_BUILD_DIR = os.path.join(os.path.dirname(UTILITY_AI_SOURCE), "java_build")  # Where its compiled classes go


def is_python_agent(player):
    """Python agents subclass Agent; Java bots are plain functions from microrts_ai."""
    return isinstance(player, Agent)


def compile_utility_ai():
    """Compile UtilityAI.java (this directory) and put it on the JVM's classpath.

    Must run before the first env starts the JVM. It is only recompiled when UtilityAI.java has changed. It comes
    before microrts.jar on the classpath, so it replaces any copy of ai.utility.UtilityAI inside the jar.
    """
    if jpype.isJVMStarted():
        return  # Too late to change the classpath; the class from the first call is already on it
    stamp = os.path.join(JAVA_BUILD_DIR, ".stamp")  # Touched after every successful compile
    if not os.path.exists(stamp) or os.path.getmtime(UTILITY_AI_SOURCE) > os.path.getmtime(stamp):
        jar = os.path.join(gym_microrts.__path__[0], "microrts", "microrts.jar")
        print(f"compiling {os.path.basename(UTILITY_AI_SOURCE)}...")
        # --release 8: class files any Java 8+ JVM can load, since JPype may start an older JVM than this javac
        subprocess.run(["javac", "--release", "8", "-Xlint:-options", "-nowarn", "-d", JAVA_BUILD_DIR, "-cp", jar,
                        UTILITY_AI_SOURCE], check=True)
        open(stamp, "w").close()
    jpype.addClassPath(JAVA_BUILD_DIR)


def make_env(player0, player1, map_path, max_steps, autobuild=True):
    """Build the env that matches the kinds of players given.

    autobuild: rebuild microrts.jar before starting. Turn it off when playing many games in one process.
    """
    compile_utility_ai()  # Before the env starts the JVM
    common = dict(max_steps=max_steps, render_theme=2, map_paths=[map_path], reward_weight=REWARD_WEIGHT,
                  autobuild=autobuild)
    if is_python_agent(player1):
        # Self-play: one game takes two env slots, slot 0 = player 0, slot 1 = player 1. If player 0 is a Java bot,
        # play() wraps it in a JavaBotAgent, since the env can only seat Java bots as player 1
        return MicroRTSGridModeVecEnv(num_selfplay_envs=2, num_bot_envs=0, ai2s=[], **common)
    if is_python_agent(player0):
        # Python agent vs. Java bot: one env slot for the agent, the bot plays player 1 inside Java
        return MicroRTSGridModeVecEnv(num_selfplay_envs=0, num_bot_envs=1, ai2s=[player1], **common)
    # Both Java bots: the env runs both sides itself and ignores the actions passed to step()
    return MicroRTSBotVecEnv(ai1s=[player0], ai2s=[player1], **common)


def play(player0, player1, map_path="maps/16x16/basesWorkers16x16.xml", max_steps=2000, render=True,
         step_speed=0.0, verbose=True, recorder=None, autobuild=True):
    """Play one game between player0 and player1 and return the winner (0, 1, or None for a draw/timeout).

    step_speed: when rendering, the maximum number of steps played per second (0 = as fast as possible).
                Ignored when render is False.
    verbose:    print the result when the game ends.
    recorder:   optional object with before_step(client) and after_step(client) methods, called around every
                step with the Java game client, e.g. a diversity.GameRecorder to record the game.
    autobuild:  rebuild microrts.jar before the game (see make_env).
    """
    envs = make_env(player0, player1, map_path, max_steps, autobuild)  # Create the env for this pair of players
    if not is_python_agent(player0) and is_python_agent(player1):
        # Java bot vs. Python agent: the bot plays player 0 through a Python wrapper in the self-play env
        player0 = JavaBotAgent(player0, envs.render_client, envs.real_utt, player=0)
    # Python agents in this game, paired with their env slot (one slot per Python agent, in player order)
    agents = [p for p in (player0, player1) if is_python_agent(p)]
    # Start a new game. Returns observations of shape (num_envs, 16, 16, 29), one per Python agent's slot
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
            action = [[]]  # Bot-vs-bot: the Java bots choose their own actions, so pass nothing
        if recorder is not None:
            recorder.before_step(envs.render_client)  # Let the recorder see the game before this step
        # Advance the game one tick. Any Java bot picks its own moves internally.
        # Returns: obs (num_envs, 16, 16, 29) - next observation for each slot
        #          reward (num_envs,)         - weighted reward for this step, from each slot's point of view
        #          done (num_envs,)           - True when the game ended (win/loss/max_steps)
        #          infos (list of dicts)      - info["raw_rewards"] holds the 6 unweighted reward signals
        obs, reward, done, infos = envs.step(action)
        total_rewards += reward  # Add this step's reward to each slot's total
        if recorder is not None:
            recorder.after_step(envs.render_client)  # Let the recorder see which actions this step started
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


def player_name(player):
    """Readable name for a player: the Java bot's function name or the Python agent's class name."""
    return getattr(player, "__name__", type(player).__name__)


def utility_player(genome_path):
    """The Java UtilityAI bot (UtilityAI.java) driven by a genome JSON file written by utilityAI.py, usable like any
    Java bot."""
    player = partial(microrts_ai.utilityAI, genome_path=genome_path)  # Factory the envs call with the unit type table
    player.__name__ = f"utilityAI({os.path.basename(genome_path)})"  # So player_name() can print it
    return player


def make_player(name):
    """Look up a player by name: a Java bot function in microrts_ai, or a Python Agent class in agents.py."""
    if hasattr(microrts_ai, name):
        return getattr(microrts_ai, name)  # Java bot, e.g. "lightRushAI"
    return getattr(agents, name)()  # Python agent, e.g. "RandomAgent", created with its default arguments


def win_rate(player, opponent, num_games=8, map_paths=("maps/8x8/basesWorkers8x8.xml",), max_steps=1000,
             sides=(0, 1), draw_score=0.0, verbose=False):
    """Play num_games unrendered games between a generated AI and an opponent; return the AI's win fraction.

    player:      the generated AI: a Python Agent or a Java bot, or a utility-AI genome JSON path (see utility_player).
    opponent:    a Python Agent, a Java bot from microrts_ai, or the name of either (see make_player).
    map_paths:   the maps are cycled through, one per game.
    sides:       which player the generated AI is, cycled one per game. (0, 1) alternates so neither starting position
                 is favoured; a Java bot can only be player 0 against a Python agent through JavaBotAgent.
    draw_score:  how much a draw or timeout counts (0 = only wins count).
    Returns a float in [0, 1]: (wins + draw_score * draws) / num_games.
    """
    if isinstance(opponent, str):
        opponent = make_player(opponent)  # Turn a name into the actual player
    if isinstance(player, str):
        player = utility_player(player)  # A genome file: play it with the Java UtilityAI
    score = 0.0  # Wins plus partial credit for draws
    for game in range(num_games):
        side = sides[game % len(sides)]  # Which player the generated AI is in this game
        players = (player, opponent) if side == 0 else (opponent, player)
        map_path = map_paths[game % len(map_paths)]  # Cycle through the maps
        winner = play(*players, map_path=map_path, max_steps=max_steps, render=False, verbose=False, autobuild=False)
        if winner == side:
            score += 1.0  # The generated AI won
        elif winner is None:
            score += draw_score  # Draw or timeout
        if verbose:
            print(f"Game {game + 1}/{num_games} on {map_path}: generated AI is player {side}, "
                  f"winner: {'draw' if winner is None else f'player {winner}'}")
    return score / num_games


def evaluate_diversity(player0, player1, metrics=None, num_games=2, verbose=True, **evaluator_kwargs):
    """Measure both players' diversity by playing num_games unrendered games between them.

    player0, player1: each a Python Agent or a Java bot from microrts_ai.
    metrics:          list of Metric instances; defaults to [HeavyVsLight()].
    Extra keyword arguments (map_path, max_steps) are passed on to DiversityEvaluator.
    Returns np.ndarray of shape (2, num_metrics): row p is player p's scores in [-1, 1], in the order of metrics.
    """
    # Imported here because diversity.evaluator imports play() from this file
    from diversity import DiversityEvaluator, HeavyVsLight
    if metrics is None:
        metrics = [HeavyVsLight()]  # Default metrics; one score per metric, in this order
    evaluator = DiversityEvaluator(metrics, num_games=num_games, **evaluator_kwargs)
    scores = evaluator.evaluate(player0, player1)  # Play and record the games, then score both players
    if verbose:
        for p, player in enumerate((player0, player1)):  # Print each player's metric names next to their scores
            print(f"Player {p} ({player_name(player)}):")
            for name, score in zip(evaluator.names, scores[p]):
                print(f"  {name:>15}: {score:+.3f}")
    return scores


if __name__ == '__main__':  # Only run when executed as a script, not when imported
    # Pick the two players here. Each can be a Python Agent subclass (e.g. RandomAgent(seed=0)) or a Java bot from
    # microrts_ai (e.g. microrts_ai.coacAI, microrts_ai.workerRushAI, microrts_ai.lightRushAI).
    #play(RandomAgent(seed=0), microrts_ai.coacAI, step_speed=50)

    # A utility AI generated by pcgrl.py (--content utilityAI) plays like any Java bot:
    #play(utility_player("runs/<run>/archive/win_rate_0.55.json"), microrts_ai.lightRushAI,
    #     map_path="maps/8x8/basesWorkers8x8.xml", step_speed=50)
    #print(win_rate("runs/<run>/archive/win_rate_0.55.json", "lightRushAI", verbose=True))

    # Measure both players' diversity from games between them, and print each player's scores
    evaluate_diversity(RandomAgent(), microrts_ai.POHeavyRush, num_games=5, verbose=True)
    if sys.platform == "darwin":  # On macOS, shutting down the JVM at exit can hang
        sys.stdout.flush()  # Make sure the printed result appears before the hard exit
        os._exit(0)  # Kill the process right away, skipping the JVM shutdown
