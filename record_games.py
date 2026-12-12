"""Generate AIs with a trained PCGRL agent and record videos of them playing an opponent.

The settings the agent was trained with (representation, episode length, eval_every, ...) are read from the
config.json next to agent.pt, so generation matches training. Games are played with main.play() and every frame is
piped to ffmpeg, giving one .mp4 per game.

Usage (from the repo root, inside the poetry env):

    # generate 5 AIs with a trained agent and record 16 games of each one against lightRushAI
    python record_games.py --policy-path runs/<run_name>/agent.pt --n 5 --opponent lightRushAI

    # record genomes you already have (no generation)
    python record_games.py --genomes runs/<run_name>/archive/win_rate_0.55.json baseline --opponent lightRushAI

    # record named bots against each other (any Java bot in microrts_ai.py or Python Agent)
    python record_games.py --players heavyRushAI --opponent lightRushAI --games 2

Videos go to videos/ (one per AI and game), e.g.
videos/1792965673_target_0.50_00_vs_lightRushAI_g00_basesWorkers8x8A_p0.mp4 (1792965673: the pcgrl run the AI comes from)
does not work on mac
"""
import argparse
import dataclasses
import glob
import json
import os
import subprocess
import sys

import numpy as np

import pcgrl


class VideoRecorder:
    """main.play() recorder that sends a frame of the game to ffmpeg before every step."""

    def __init__(self, path, fps):
        self.path = path
        self.fps = fps
        self.ffmpeg = None

    def before_step(self, client):
        frame = bytes(client.render(True))  # BGR pixels of the game window
        if self.ffmpeg is None:
            side = int(round((len(frame) / 3) ** 0.5))  # the window is square (640 x 640)
            self.ffmpeg = subprocess.Popen(
                ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{side}x{side}",
                 "-r", str(self.fps), "-i", "-", "-vcodec", "libx264", "-pix_fmt", "yuv420p", self.path],
                stdin=subprocess.PIPE,
            )
        self.ffmpeg.stdin.write(frame)

    def after_step(self, client):
        pass  # after the last step the client has already reset to a new game, so frames are taken before steps

    def close(self):
        if self.ffmpeg is not None:
            self.ffmpeg.stdin.close()
            self.ffmpeg.wait()


def training_args(policy_path):
    """Rebuild pcgrl.py's arguments from the config.json the agent was trained with."""
    with open(os.path.join(os.path.dirname(os.path.abspath(policy_path)), "config.json")) as f:
        config = json.load(f)
    content = pcgrl.load_content(config["content"])
    AllArgs = dataclasses.make_dataclass("Args", [], bases=(content.ContentArgs, pcgrl.Args))
    names = {f.name for f in dataclasses.fields(AllArgs)}
    return AllArgs(**{k: v for k, v in config.items() if k in names}), content


def genome_name(path):
    """Video name of a genome file, prefixed with the number of the pcgrl run it comes from (the last part of e.g.
    runs/utilityAI__pcgrl__1__1792965673/generated/target_0.50_00.json gives 1792965673_target_0.50_00)."""
    name = os.path.splitext(os.path.basename(path))[0]
    for part in reversed(os.path.dirname(os.path.abspath(path)).split(os.sep)):
        run_id = part.split("__")[-1]
        if "__" in part and run_id.isdigit():
            return f"{run_id}_{name}"
    return name  # not inside a pcgrl run directory, e.g. baseline


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--policy-path", help="trained agent.pt; its run's config.json supplies the training settings")
    p.add_argument("--genomes", nargs="+", help="record these genome files (or 'baseline') instead of generating")
    p.add_argument("--players", nargs="+", help="record these Java bots / Python Agents (by name, e.g. heavyRushAI) "
                                                "against the opponent instead of generated AIs")
    p.add_argument("--n", type=int, default=5, help="number of AIs to generate")
    p.add_argument("--target", type=float, default=None, help="target win rate to generate for (default: training's)")
    p.add_argument("--opponent", default="lightRushAI", help="Java bot or Python Agent the AIs play against")
    p.add_argument("--games", type=int, default=16, help="recorded games per AI: every map is played on each side "
                                                         "before any (map, side) pair repeats")
    p.add_argument("--maps", nargs="+", default=None, help="maps to record on (default: training's maps)")
    p.add_argument("--max-steps", type=int, default=None, help="maximum game length (default: training's)")
    p.add_argument("--fps", type=int, default=30, help="video frames per second (1 frame = 1 game tick)")
    p.add_argument("--out-dir", default="videos", help="where the videos are written")
    p.add_argument("--seed", type=int, default=0, help="seed for generation")
    a = p.parse_args()
    if not a.policy_path and not a.genomes and not a.players:
        p.error("give --policy-path (to generate AIs), --genomes (to record existing ones) or --players (named bots)")

    if a.policy_path:
        args, content = training_args(a.policy_path)
    else:
        content = pcgrl.load_content("utilityAI")
        args = dataclasses.make_dataclass("Args", [], bases=(content.ContentArgs, pcgrl.Args))()  # pcgrl defaults
    args.opponent = a.opponent
    args.maps = a.maps or args.maps
    args.max_steps = a.max_steps or args.max_steps
    args.seed = a.seed

    # 1. generate the AIs
    genomes = []
    if a.genomes:
        genomes = [content.genome_file(g, args.out_dir) for g in a.genomes]
    elif a.policy_path:
        args.mode, args.policy_path = "generate", a.policy_path
        args.targets = [a.target if a.target is not None else (args.target if args.target >= 0 else 0.5)]
        args.n_per_target = a.n
        args.out_dir = os.path.join(os.path.dirname(os.path.abspath(a.policy_path)), "generated")
        print(f"generating {a.n} AIs for target win rate {args.targets[0]} (win rates measured vs {a.opponent}, "
              f"{args.num_games} games each)...")
        pcgrl.generate(args, content)
        genomes = sorted(glob.glob(os.path.join(args.out_dir, f"target_{args.targets[0]:.2f}_*.json")))[: a.n]

    # 2. record each AI's games
    main_module = pcgrl.load_main(args)
    opponent = main_module.make_player(a.opponent)
    os.makedirs(a.out_dir, exist_ok=True)
    entries = [(genome_name(path), content.make_player(main_module, path)) for path in genomes]
    entries += [(name, main_module.make_player(name)) for name in a.players or []]
    results = []
    for name, player in entries:
        sides = pcgrl.playable_sides(main_module, player, opponent, args.both_sides)
        for game in range(a.games):
            side = sides[game % len(sides)]
            map_path = args.maps[game // len(sides) % len(args.maps)]  # each map on every side, then the next map
            players = (player, opponent) if side == 0 else (opponent, player)
            video = os.path.join(a.out_dir, f"{name}_vs_{a.opponent}_g{game:02d}_"
                                            f"{os.path.splitext(os.path.basename(map_path))[0]}_p{side}.mp4")
            recorder = VideoRecorder(video, a.fps)
            try:
                winner = main_module.play(*players, map_path=map_path, max_steps=args.max_steps, render=False,
                                          verbose=False, recorder=recorder, autobuild=False)
            finally:
                recorder.close()
            result = "draw" if winner is None else "win" if winner == side else "loss"
            results.append((name, result, video))
            print(f"{name}: {result} vs {a.opponent} on {map_path} (as player {side}) -> {video}")

    wins = sum(r == "win" for _, r, _ in results)
    draws = sum(r == "draw" for _, r, _ in results)
    print(f"\n{len(results)} games recorded in {a.out_dir}/: {wins} wins, {draws} draws, "
          f"{len(results) - wins - draws} losses vs {a.opponent}")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)  # skip the JVM shutdown, which can hang after rendering
