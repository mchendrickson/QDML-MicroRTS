"""Train briefly with DNS, then watch the best evolved policy play a rendered game.

Examples:
    python -m neuroevolution_dns.watch_best --generations 10
    python -m neuroevolution_dns.watch_best --load-checkpoint \
        --checkpoint runs/conv_lstm_best.pt --step-speed 10
    python -m neuroevolution_dns.watch_best --load-subset \
        --subset-checkpoint runs/conv_lstm_subset.pt
"""
import argparse

from game import Game, GameConfig
from neuroevolution_dns.checkpoint import (
    load_best,
    save_quality_diverse_checkpoint,
    save_training_checkpoint,
)
from neuroevolution_dns.convlstm_agent import ConvLSTMAgent
from neuroevolution_dns.convlstm_problem import ConvLSTMProblem
from neuroevolution_dns.convlstm_problem import SELF_PLAY_OPPONENT
from neuroevolution_dns.train import (
    DEFAULT_MAP,
    DEFAULT_OPPONENTS,
    make_searcher,
    resolve_device,
    resolve_opponents,
)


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
    parser.add_argument(
        "--hidden-dim",
        type=int,
        help="ConvLSTM channel width for a new run; loaded checkpoints supply their saved width.",
    )
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--opponents", nargs="+", default=list(DEFAULT_OPPONENTS))
    parser.add_argument("--opponent", dest="single_opponent",
                        help="Deprecated single-opponent alias for --opponents.")
    parser.add_argument("--checkpoint", default="runs/conv_lstm_best.pt", help="Checkpoint path.")
    parser.add_argument(
        "--subset-checkpoint",
        default="runs/conv_lstm_subset.pt",
        help="Quality-diverse subset checkpoint.",
    )
    parser.add_argument("--maps", nargs="+", help="Maps used for training.")
    parser.add_argument(
        "--map",
        dest="map_path",
        help="Single-map alias; checkpoint maps are used when omitted.",
    )
    parser.add_argument("--k", type=int, default=5, help="Nearest neighbors used for novelty.")
    parser.add_argument(
        "--crossover",
        action="store_true",
        help="Use crossover when training a new population.",
    )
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
    opponent_names = [args.single_opponent] if args.single_opponent else args.opponents
    opponents = resolve_opponents(opponent_names)
    if args.load_checkpoint and args.load_subset:
        parser.error("--load-checkpoint and --load-subset are mutually exclusive")
    if args.maps and args.map_path:
        parser.error("use either --maps or --map, not both")

    checkpoint = None
    subset = None
    saved_hidden_dim = 16
    if args.load_subset:
        subset = load_best(args.subset_checkpoint)
        if subset.get("format_version") not in (4, 5, 6):
            raise ValueError("Checkpoint is not a quality-diverse subset")
        if subset.get("algorithm") != "DominatedNoveltySearch":
            raise ValueError("Subset was not created by DominatedNoveltySearch")
        saved_map_paths = subset.get("map_paths", [subset["map_path"]])
        map_paths = args.maps or ([args.map_path] if args.map_path else saved_map_paths)
        train_steps = subset["max_steps"]
        saved_hidden_dim = int(subset.get("hidden_dim", 16))
    elif args.load_checkpoint:
        checkpoint = load_best(args.checkpoint)
        if checkpoint.get("algorithm") != "DominatedNoveltySearch":
            raise ValueError("Checkpoint was not created by DominatedNoveltySearch")
        saved_map_paths = checkpoint.get("map_paths", [checkpoint["map_path"]])
        map_paths = args.maps or ([args.map_path] if args.map_path else saved_map_paths)
        train_steps = checkpoint["max_steps"]
        saved_hidden_dim = int(checkpoint.get("hidden_dim", 16))
    else:
        map_paths = args.maps or [args.map_path or DEFAULT_MAP]
        train_steps = args.train_steps

    if args.hidden_dim is not None and args.hidden_dim < 1:
        parser.error("--hidden-dim must be positive")
    if (
        (args.load_checkpoint or args.load_subset)
        and args.hidden_dim is not None
        and args.hidden_dim != saved_hidden_dim
    ):
        parser.error("--hidden-dim does not match the loaded checkpoint")
    hidden_dim = (
        saved_hidden_dim if args.load_checkpoint or args.load_subset
        else args.hidden_dim or 16
    )

    map_path = map_paths[0]
    game = Game(
        p0=None,
        p1=None,
        map_path=map_path,
        config=GameConfig(
            render=False,
            verbose=False,
            max_steps=train_steps,
        ),
    )
    problem = ConvLSTMProblem(
        game=game,
        opponents=opponents,
        device=device,
        map_paths=map_paths,
        hidden_dim=hidden_dim,
        population_size=(
            args.popsize
            if not args.load_checkpoint and not args.load_subset
            else None
        ),
    )
    watch_opponent = next(
        (opponent for opponent in opponents if opponent is not SELF_PLAY_OPPONENT),
        None,
    )
    if watch_opponent is None:
        parser.error("watching requires at least one non-self-play opponent")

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
                watch_opponent,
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
            args.crossover,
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
                args.crossover,
                opponent_names,
                map_paths=map_paths,
                training_config={
                    "k": args.k,
                    "q": 1,
                    "fitness_evaluator": "win_or_maximal_dominance",
                    "outcome_weight": 0.5,
                    "device": device,
                    "num_actors": 0,
                    "num_gpus_per_actor": None,
                    "map_paths": map_paths,
                    "opponent_mode": "persistent",
                    "hidden_dim": hidden_dim,
                },
            )
            print(
                f"generation={generation} "
                f"population_best={fitness.max().item():.3f} "
                f"population_mean={fitness.mean().item():.3f}"
            )

        save_quality_diverse_checkpoint(
            args.subset_checkpoint,
            searcher,
            min(4, args.popsize),
            map_path,
            args.train_steps,
            map_paths=map_paths,
            hidden_dim=hidden_dim,
        )
        best_parameters = searcher.population.values[best_index].clone()

    watch_policy(
        problem,
        best_parameters,
        map_path,
        watch_opponent,
        args.play_steps,
        args.step_speed,
        "the best policy",
        device,
    )


if __name__ == "__main__":
    main()
