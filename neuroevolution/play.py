"""Play a trained network against a baseline agent and report its record. Run from the repository root:

    .venv/Scripts/python -m neuroevolution.play --network runs/<run name>/best_network.pt --opponent workerRushAI

Without --opponent, it plays each of DEFAULT_OPPONENTS in turn (--games games against each).

Without --network, it plays the best_network.pt of the most recent training run (see RUNS_DIRS), or an untrained network
if there are no runs. With --record, each game is also saved as an animated GIF.
"""
import argparse
import glob
import os
import random
import sys

import numpy as np
from PIL import Image

from main import play
from neuroevolution.evaluate import DEFAULT_MAPS, make_opponent
from neuroevolution.network import ObsNetwork, ObsNetworkAgent, load_network

DEFAULT_OPPONENTS = ["lightRushAI", "POHeavyRush", "POWorkerRush", "PORangedRush"]

PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
# Where training runs may be: train.py writes to runs/ under whatever directory it was started from
RUNS_DIRS = [os.path.join(PACKAGE_DIR, "runs"), os.path.join(os.path.dirname(PACKAGE_DIR), "runs"),
             os.path.join(os.getcwd(), "runs")]


class FrameRecorder:
    """Pass to play(recorder=...) to keep a frame of the board after every step, then save() them as a GIF."""
    SIZE = 320  # Frames are kept at this width and height (the game renders 640x640) to limit memory and file size

    def __init__(self):
        self.frames = []

    def _grab(self, client):
        raw = np.array(client.render(True))  # The rendered game as 640x640 BGR bytes
        b, g, r = Image.frombytes("RGB", (640, 640), raw).split()
        frame = Image.merge("RGB", (r, g, b)).resize((self.SIZE, self.SIZE))
        self.frames.append(frame.quantize())  # Palette images take a third of the memory

    def before_step(self, client):
        if not self.frames:  # Also keep the board before the first move
            self._grab(client)

    def after_step(self, client):
        self._grab(client)

    def save(self, path, fps):
        self.frames[0].save(path, save_all=True, append_images=self.frames[1:], duration=round(1000 / fps), loop=0)


def run_label(path):
    """The training run a network file belongs to: its folder, or for a MAP-Elites elite, the folder above elites/."""
    folder = os.path.dirname(path)
    if os.path.basename(folder) == "elites":
        folder = os.path.dirname(folder)
    return os.path.basename(folder)


def latest_best_network():
    """Path of the most recently saved best_network.pt in any of RUNS_DIRS, or None if there is none."""
    paths = {os.path.normcase(os.path.abspath(p)): p for d in RUNS_DIRS
             for p in glob.glob(os.path.join(d, "*", "best_network.pt"))}
    return max(paths.values(), key=os.path.getmtime, default=None)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--network", default=None,
                        help="best_network.pt or center_network.pt from a training run "
                             "(default: the latest run's best_network.pt, or untrained if there are no runs)")
    parser.add_argument("--opponent", nargs="+", default=DEFAULT_OPPONENTS,
                        help="One or more of \"random\" (Python RandomAgent) or a microrts_ai bot name "
                             f"(default: {' '.join(DEFAULT_OPPONENTS)})")
    parser.add_argument("--games", type=int, default=1, help="Games against each opponent")
    parser.add_argument("--map", default=random.choice(DEFAULT_MAPS), help="An 8x8 map")
    parser.add_argument("--max-steps", type=int, default=2000, help="Step limit per game")
    parser.add_argument("--no-render", dest="render", action="store_false", help="Don't show the game window")
    parser.add_argument("--step-speed", type=float, default=50.0,
                        help="When rendering, the most steps per second (lower = slower; 0 = as fast as possible)")
    parser.add_argument("--record", nargs="?", const="recordings", default=None, metavar="DIR",
                        help="Save each game as a GIF in DIR (default: recordings)")
    parser.add_argument("--record-fps", type=float, default=20.0, help="Steps per second in the saved GIFs")
    return parser.parse_args()


def main():
    args = parse_args()
    for name in args.opponent:
        make_opponent(name)  # Stop on a misspelled opponent before loading anything else
    network_path = args.network or latest_best_network()
    if network_path:
        path = os.path.abspath(network_path)
        latest = "" if args.network else ", latest run"
        print(f"Run: {run_label(path)} ({os.path.basename(path)}{latest})", flush=True)
        network = load_network(network_path)
    else:
        print("Run: none (untrained network)", flush=True)
        network = ObsNetwork()
    agent = ObsNetworkAgent(network)
    run_name = run_label(os.path.abspath(network_path)) if network_path else "untrained"
    if network_path and os.path.basename(os.path.dirname(os.path.abspath(network_path))) == "elites":
        run_name += "_" + os.path.splitext(os.path.basename(network_path))[0]  # Which MAP-Elites cell
    if args.record:
        os.makedirs(args.record, exist_ok=True)
    for opponent in args.opponent:
        play_opponent(agent, opponent, args, run_name)


def play_opponent(agent, opponent, args, run_name):
    """Play args.games games against opponent, printing each result and then the record."""
    results = {"wins": 0, "draws": 0, "losses": 0}
    for game in range(args.games):
        recorder = FrameRecorder() if args.record else None
        winner = play(agent, make_opponent(opponent, seed=game), map_path=args.map, max_steps=args.max_steps,
                      render=args.render, step_speed=args.step_speed, verbose=False, recorder=recorder)
        result = "draws" if winner is None else "wins" if winner == 0 else "losses"  # The network is always player 0 (top left corner)
        results[result] += 1
        outcome = result[:-1] if result != "losses" else "loss"
        saved = ""
        if recorder is not None:
            gif_path = os.path.join(args.record, f"{run_name}_vs_{opponent}_game{game + 1}_{outcome}.gif")
            recorder.save(gif_path, args.record_fps)
            saved = f" (saved {gif_path})"
        print(f"{opponent} game {game + 1}/{args.games}: {outcome}{saved}", flush=True)
    print(f"Against {opponent}: {results['wins']} wins, {results['draws']} draws, {results['losses']} losses",
          flush=True)


if __name__ == "__main__":
    main()
    if sys.platform == "darwin":  # On macOS, shutting down the JVM at exit can hang
        sys.stdout.flush()
        os._exit(0)
