"""Train briefly with DNS, then watch the best evolved policy play a rendered game.

Examples:
    python -m neuroevolution_dns.watch_best --generations 10
    python -m neuroevolution_dns.watch_best --load-checkpoint \
        --checkpoint runs/conv_lstm_best.pt --step-speed 10
    python -m neuroevolution_dns.watch_best --load-subset \
        --subset-checkpoint runs/conv_lstm_subset.pt
"""
import argparse

from gym_microrts import microrts_ai

from game import Game, GameConfig
from neuroevolution_dns.checkpoint import (
    load_best,
    save_quality_diverse_checkpoint,
    save_training_checkpoint,
)
from neuroevolution_dns.neuroevolution import ConvLSTMAgent, ConvLSTMProblem
from neuroevolution_dns.train import make_searcher, resolve_device, resolve_opponent


def watch_policy(problem, parameters, map_path, opponent, play_steps, step_speed, label, device):
    policy = problem.parameterize_net(parameters)
    agent = ConvLSTMAgent(policy=policy, device=device)
    print(f"Watching {label}...")
    game = Game(
        agent,
        opponent,
        map_path,
        GameConfig(
            render=True,
            step_speed=step_speed,
            verbose=True,
            max_steps=play_steps,
        ),
    )
    game.play()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--generations", type=int, default=5, help="Generations to train.")
    parser.add_argument("--popsize", type=int, default=8, help="Population size.")
    parser.add_argument("--train-steps", type=int, default=1000, help="Training game limit.")
    parser.add_argument("--play-steps", type=int, default=1000, help="Viewing game limit.")
    parser.add_argument("--step-speed", type=float, default=30.0, help="Rendered steps per second.")
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--opponent", default="lightRushAI", help="microrts_ai opponent name.")
    parser.add_argument("--checkpoint", default="runs/conv_lstm_best.pt", help="Checkpoint path.")
    parser.add_argument(
        "--subset-checkpoint",
        default="runs/conv_lstm_subset.pt",
        help="Quality-diverse subset checkpoint.",
    )
    parser.add_argument("--map", dest="map_path", help="Map path; checkpoint map is used when omitted.")
    parser.add_argument("--k", type=int, default=5, help="Nearest neighbors used for novelty.")
    parser.add_argument("--archive-threshold", type=float, default=0.1)
    parser.add_argument(
        "--policy-index",
        type=int,
        help="Only watch this zero-based policy index from the subset.",
    )
    parser.add_argument(
        "--load-checkpoint",
        action="store_true",
        help="Load the checkpoint instead of training a new population.",
    )
    parser.add_argument(
        "--load-subset",
        action="store_true",
        help="Watch every policy in the quality-diverse subset.",
    )
    args = parser.parse_args()
    device = resolve_device(args.device)
    opponent = resolve_opponent(args.opponent)
    if args.load_checkpoint and args.load_subset:
        parser.error("--load-checkpoint and --load-subset are mutually exclusive")

    checkpoint = None
    subset = None
    if args.load_subset:
        subset = load_best(args.subset_checkpoint)
        if subset.get("format_version") != 4:
            raise ValueError("Checkpoint is not a quality-diverse subset")
        if subset.get("algorithm") != "DominatedNoveltySearch":
            raise ValueError("Subset was not created by DominatedNoveltySearch")
        map_path = args.map_path or subset["map_path"]
        train_steps = subset["max_steps"]
    elif args.load_checkpoint:
        checkpoint = load_best(args.checkpoint)
        if checkpoint.get("algorithm") != "DominatedNoveltySearch":
            raise ValueError("Checkpoint was not created by DominatedNoveltySearch")
        map_path = args.map_path or checkpoint["map_path"]
        train_steps = checkpoint["max_steps"]
    else:
        map_path = args.map_path or "maps/8x8/basesWorkers8x8Obstacle.xml"
        train_steps = args.train_steps

    problem = ConvLSTMProblem(
        map_path=map_path,
        max_steps=train_steps,
        opponent=opponent,
        device=device,
    )

    if args.load_subset:
        parameters = subset["parameters"]
        if args.policy_index is not None:
            if not 0 <= args.policy_index < len(parameters):
                raise ValueError("--policy-index is outside the subset")
            indices = [args.policy_index]
        else:
            indices = range(len(parameters))

        for index in indices:
            print(
                f"subset_index={index} "
                f"fitness={subset['fitness'][index].item():.3f} "
                f"novelty={subset['novelty'][index].item():.3f}"
            )
            watch_policy(
                problem,
                parameters[index],
                map_path,
                opponent,
                args.play_steps,
                args.step_speed,
                f"subset policy {index}",
                device,
            )
        return
    elif args.load_checkpoint:
        best_parameters = checkpoint["parameters"]
        print(
            f"Loaded generation {checkpoint['generation']} "
            f"with fitness {checkpoint['fitness']:.3f}"
        )
    else:
        searcher = make_searcher(
            problem,
            args.popsize,
            args.k,
            args.archive_threshold,
        )

        for generation in range(1, args.generations + 1):
            searcher.step()
            fitness = searcher.population.evals[:, 0]
            best_index = searcher.population.argbest()
            save_training_checkpoint(
                args.checkpoint,
                searcher,
                generation,
                map_path,
                args.train_steps,
            )
            print(
                f"generation={generation} "
                f"population_best={fitness.max().item():.3f} "
                f"population_mean={fitness.mean().item():.3f} "
                f"archive_size={searcher.desc_archive.shape[0]}"
            )

        save_quality_diverse_checkpoint(
            args.subset_checkpoint,
            searcher,
            min(4, args.popsize),
            map_path,
            args.train_steps,
        )
        best_parameters = searcher.population.values[best_index].clone()

    watch_policy(
        problem,
        best_parameters,
        map_path,
        opponent,
        args.play_steps,
        args.step_speed,
        "the best policy",
        device,
    )


if __name__ == "__main__":
    main()
