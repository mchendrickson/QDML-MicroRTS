"""Train briefly, then watch the best evolved policy play a rendered game.

Examples:
    python -m neuroevolution_dns.watch_best --generations 10
    python -m neuroevolution_dns.watch_best --load-checkpoint \
        --checkpoint runs/conv_lstm_best.pt --step-speed 10
"""
import argparse

from evotorch.algorithms import GeneticAlgorithm
from evotorch.operators import GaussianMutation
from gym_microrts import microrts_ai

from game import Game, GameConfig
from neuroevolution_dns.checkpoint import load_best
from neuroevolution_dns.neuroevolution import ConvLSTMAgent, ConvLSTMProblem


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--generations", type=int, default=5, help="Generations to train.")
    parser.add_argument("--popsize", type=int, default=8, help="Population size.")
    parser.add_argument("--train-steps", type=int, default=1000, help="Training game limit.")
    parser.add_argument("--play-steps", type=int, default=1000, help="Viewing game limit.")
    parser.add_argument("--step-speed", type=float, default=30.0, help="Rendered steps per second.")
    parser.add_argument("--checkpoint", default="runs/conv_lstm_best.pt", help="Checkpoint path.")
    parser.add_argument("--map", dest="map_path", help="Map path; checkpoint map is used when omitted.")
    parser.add_argument(
        "--load-checkpoint",
        action="store_true",
        help="Load the checkpoint instead of training a new population.",
    )
    args = parser.parse_args()

    checkpoint = None
    if args.load_checkpoint:
        checkpoint = load_best(args.checkpoint)
        map_path = args.map_path or checkpoint["map_path"]
    else:
        map_path = args.map_path or "maps/8x8/basesWorkers8x8.xml"

    problem = ConvLSTMProblem(
        map_path=map_path,
        max_steps=args.train_steps,
    )

    if args.load_checkpoint:
        best_parameters = checkpoint["parameters"]
        print(
            f"Loaded generation {checkpoint['generation']} "
            f"with fitness {checkpoint['fitness']:.3f}"
        )
    else:
        searcher = GeneticAlgorithm(
            problem,
            operators=[
                GaussianMutation(
                    problem,
                    stdev=0.02,
                    mutation_probability=0.05,
                )
            ],
            popsize=args.popsize,
            elitist=True,
            re_evaluate=False,
        )

        for generation in range(1, args.generations + 1):
            searcher.step()
            fitness = searcher.population.evals.flatten()
            best_index = searcher.population.argbest()
            print(
                f"generation={generation} "
                f"population_best={fitness.max().item():.3f} "
                f"population_mean={fitness.mean().item():.3f}"
            )

        best_parameters = searcher.population.values[best_index].clone()

    best_policy = problem.parameterize_net(best_parameters)
    best_agent = ConvLSTMAgent(policy=best_policy)

    print("Watching the best policy...")
    game = Game(
        best_agent,
        microrts_ai.lightRushAI,
        map_path,
        GameConfig(
            render=True,
            step_speed=args.step_speed,
            verbose=True,
            max_steps=args.play_steps,
        ),
    )
    game.play()


if __name__ == "__main__":
    main()
