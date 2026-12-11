"""
Render a MicroRTS game between any two players: Python agents (see agents.py) or built-in Java bots.
"""

import os
import subprocess
import sys

from gym_microrts import microrts_ai
from agents import Agent
from game import Game, GameConfig
from diversity import DiversityEvaluator, HeavyVsLight
from diversity.diversity_metrics import EarlyEconomyVsLateEconomy, RangedVsMelee, WorkersVsCombatants

from neuroevolution_dns.convlstm_agent import ConvLSTMAgent
from agents import RandomAgent


def conv_lstm_example():
    """Render an untrained ConvLSTM agent against a random agent."""
    agent = ConvLSTMAgent()
    foe = RandomAgent(seed=0)

    game = Game(
        agent,
        foe,
        # microrts_ai.lightRushAI,
        # "maps/4x4/base4x4.xml",
        "maps/8x8/basesWorkers8x8Obstacle.xml",
        GameConfig(render=True, verbose=True, max_steps=2000),
    )

    game.play()


def run_conv_lstm_train_example():
    """Run a short EvoTorch training example and save its checkpoint."""
    command = [
        sys.executable,
        "-m",
        "neuroevolution_dns.train",
        "--generations", "2",
        "--popsize", "4",
        "--max-steps", "100",
        "--map", "maps/8x8/basesWorkers8x8Obstacle.xml",
        "--checkpoint", "runs/main_conv_lstm.pt",
    ]
    subprocess.run(command, check=True)


def run_diversity_example():
    # Pick the two players here. Each can be a Python Agent subclass (e.g. RandomAgent(seed=0)) or a
    # Java bot from microrts_ai (e.g. microrts_ai.coacAI, microrts_ai.workerRushAI,
    # microrts_ai.lightRushAI). play(microrts_ai.lightRushAI, microrts_ai.lightRushAI,
    # step_speed=50)
    import neuroevolution_dns.convlstm_agent
    config = GameConfig(render=True, verbose=False, max_steps=10000)#, step_speed=10)
    game = Game(
        # microrts_ai.lightRushAI, 
        neuroevolution_dns.convlstm_agent.ConvLSTMAgent(),
                # microrts_ai.lightRushAI,
                microrts_ai.coacAI,
                # microrts_ai.POWorkerRush,
                                                        #  "maps/16x16/basesWorkers16x16.xml", config)
                                                        # "maps/4x4/base4x4.xml", config)
                                                        # "maps/BroodWar/(2)Benzene.scxA.xml", config)
                                                        # "maps/BroodWar/(4)BloodBath.scmF.xml", config)
                                                        # "maps/BWDistantResources32x32.xml", config)
                                                        # "maps/chambers32x32.xml", config)
                                                        "maps/DoubleGame24x24.xml", config)
                                                        # "maps/8x8/basesWorkers8x8Obstacle.xml", config)
                                                        # "maps/BWDistantResources32x32.xml", config)
    
    # Default metrics; one score per metric, in this order
    metrics = [HeavyVsLight(), RangedVsMelee(), WorkersVsCombatants(), EarlyEconomyVsLateEconomy()]
    
    # Measure both players' diversity from games between them, and print each player's scores 
    evaluator = DiversityEvaluator(metrics, num_games=1)
    scores = evaluator.evaluate(game)
    for p, player in enumerate((game.p0, game.p1)):
        print(f"Player {p} ({Agent.name(player)}):")
        
        for name, score in zip(evaluator.names, scores[p]):
            print(f"  {name:>15}: {score:+.3f}")


def run_pcgrl_train_example():
    """
    Run a small PCGRL training test.
    
    runs 10 evaluations with one map, 100-step games, no multiprocessing, and no random
    initialization. It uses subprocess.run(..., check=True), so failures are surfaced instead of
    silently ignored.
    """
    command = [
        sys.executable,
        "-m",
        "pcgrl.train",
        "--total-evaluations", "10",
        "--random-init", "0",
        "--num-workers", "0",
        "--maps", "maps/8x8/basesWorkers8x8.xml",
        "--max-steps", "100",
        "--num-envs", "1",
        "--max-edits", "8",
        "--snapshots", "1",
        "--exp-name", "main_example",
    ]
    subprocess.run(command, check=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else "diversity"
    if mode == "diversity":
        run_diversity_example()
    elif mode == "pcgrl":
        run_pcgrl_train_example()
    elif mode == "conv_lstm":
        conv_lstm_example()
    elif mode == "conv_lstm_train":
        run_conv_lstm_train_example()
    else:
        raise SystemExit(
            f"unknown mode {mode!r}; choose 'diversity', 'pcgrl', "
            "'conv_lstm', or 'conv_lstm_train'"
        )

    # On macOS, shutting down the JVM at exit can hang
    if sys.platform == "darwin":  
        sys.stdout.flush()  # Make sure the printed result appears before the hard exit
        os._exit(0)  # Kill the process right away, skipping the JVM shutdown
