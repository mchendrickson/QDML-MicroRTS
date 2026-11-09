"""Play a trained network against a baseline agent and report its record. Run from the repository root:

    .venv/Scripts/python -m neuroevolution.play --network runs/<run name>/best_network.pt --opponent workerRushAI

Without --network, an untrained network plays.
"""
import argparse
import os
import sys

from main import play
from neuroevolution.evaluate import DEFAULT_MAP, DEFAULT_OPPONENT, make_opponent
from neuroevolution.network import ObsNetwork, ObsNetworkAgent, load_network


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--network", default=None,
                        help="best_network.pt or center_network.pt from a training run (default: untrained)")
    parser.add_argument("--opponent", default=DEFAULT_OPPONENT,
                        help="\"random\" (Python RandomAgent) or a microrts_ai bot name")
    parser.add_argument("--games", type=int, default=1)
    parser.add_argument("--map", default=DEFAULT_MAP, help="An 8x8 map")
    parser.add_argument("--max-steps", type=int, default=2000, help="Step limit per game")
    parser.add_argument("--no-render", dest="render", action="store_false", help="Don't show the game window")
    parser.add_argument("--step-speed", type=float, default=50.0,
                        help="When rendering, the most steps per second (lower = slower; 0 = as fast as possible)")
    return parser.parse_args()


def main():
    args = parse_args()
    make_opponent(args.opponent)  # Stop on a misspelled opponent before loading anything else
    network = load_network(args.network) if args.network else ObsNetwork()
    agent = ObsNetworkAgent(network)
    results = {"wins": 0, "draws": 0, "losses": 0}
    for game in range(args.games):
        winner = play(agent, make_opponent(args.opponent, seed=game), map_path=args.map, max_steps=args.max_steps,
                      render=args.render, step_speed=args.step_speed, verbose=False)
        result = "draws" if winner is None else "wins" if winner == 0 else "losses"  # The network is always player 0
        results[result] += 1
        print(f"Game {game + 1}/{args.games}: {result[:-1] if result != 'losses' else 'loss'}", flush=True)
    print(f"Against {args.opponent}: {results['wins']} wins, {results['draws']} draws, {results['losses']} losses")


if __name__ == "__main__":
    main()
    if sys.platform == "darwin":  # On macOS, shutting down the JVM at exit can hang
        sys.stdout.flush()
        os._exit(0)
