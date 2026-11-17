"""Measure neural-agent MicroRTS evaluation throughput.

Example:
    python -m neuroevolution_dns.benchmark --games 10 --max-steps 1000
"""
import argparse
import time

from gym_microrts import microrts_ai

from game import Game, GameConfig
from neuroevolution_dns.convlstm_agent import ConvLSTMAgent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=10, help="Number of games to run.")
    parser.add_argument("--max-steps", type=int, default=200, help="Step limit per game.")
    parser.add_argument(
        "--map",
        default="maps/8x8/basesWorkers8x8.xml",
        dest="map_path",
        help="MicroRTS map path.",
    )
    args = parser.parse_args()

    agent = ConvLSTMAgent(device="cuda")
    wins = draws = losses = 0
    steps = 0
    started = time.perf_counter()

    for _ in range(args.games):
        game = Game(
            agent,
            # microrts_ai.lightRushAI,
            microrts_ai.coacAI,
            args.map_path,
            GameConfig(render=False, verbose=False, max_steps=args.max_steps),
        )
        winner = game.play()
        if winner == 0:
            wins += 1
        elif winner == 1:
            losses += 1
        else:
            draws += 1
        steps += args.max_steps

    elapsed = time.perf_counter() - started
    print(f"games: {args.games}")
    print(f"wins/draws/losses: {wins}/{draws}/{losses}")
    print(f"elapsed_seconds: {elapsed:.2f}")
    print(f"games_per_minute: {args.games / elapsed * 60:.2f}")
    print(f"configured_steps_per_second: {steps / elapsed:.2f}")


if __name__ == "__main__":
    main()
