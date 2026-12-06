"""Helpers shared by the PCGRL trainers (ppo.py and dqn.py): command-line value types, loading a representation,
and logging to TensorBoard or wandb."""
import importlib
import os
import time

from torch.utils.tensorboard import SummaryWriter

from diversity import diversity_metrics
from pcgrl.archive import Archive, NeuroArchive
from pcgrl.evaluate import EvaluatorPool

# --map-size: the maps every structure plays and the step limit per game (16x16 games run longer than 8x8). The 8x8
# set leaves out variant A, which is identical to basesWorkers8x8
MAP_SETS = {
    8: [f"maps/8x8/basesWorkers8x8{variant}.xml" for variant in ("", *"BCDEFGHIJ", "Obstacle")],
    16: [f"maps/16x16/basesWorkers16x16{variant}.xml" for variant in ("", *"BCDEFGHIJK")],
}
MAP_MAX_STEPS = {8: 1000, 16: 2000}

# The built-in representations, by short --representation name
REPRESENTATIONS = {
    "fsm": "pcgrl.fsm:FSMRepresentation",
    "utility": "pcgrl.utility:UtilityRepresentation",
}


ARCHIVE_HELP = ("pcgrl: bins centred on -1, 0 and 1 over 4 metrics, fitness from win rate. neuro: the "
                "GridNet-NeuroEvolution-Map-Elites branch's MAP-Elites, equal bins over every metric in "
                "diversity/diversity_metrics.py, fitness the mean game_fitness")


def add_map_args(parser):
    """--map-size, and --maps and --max-steps to override the map set and step limit it picks."""
    parser.add_argument("--map-size", type=int, choices=sorted(MAP_SETS), default=8,
                        help="8: basesWorkers8x8 and variants B-J and Obstacle, 1000 steps per game. 16: "
                             "basesWorkers16x16 and variants B-K, 2000 steps per game")
    parser.add_argument("--maps", nargs="+", default=None,
                        help="Maps every structure plays (default: the --map-size set)")
    parser.add_argument("--max-steps", type=optional_int, default=None,
                        help="Step limit per game (default: 1000 with --map-size 8, 2000 with --map-size 16)")


def resolve_map_args(args):
    """Fill in --maps and --max-steps from --map-size where they weren't given."""
    if args.maps is None:
        args.maps = list(MAP_SETS[args.map_size])
    if args.max_steps is None:
        args.max_steps = MAP_MAX_STEPS[args.map_size]


def make_run_name(args):
    """The run folder and wandb run name."""
    return (f"{args.exp_name}__{args.algorithm}__{args.generator}__{args.map_size}x{args.map_size}__{args.seed}__"
            f"{int(time.time())}")


def check_archive_args(parser, args):
    """parser.error() for --archive settings that don't go together."""
    if args.archive == "neuro" and (args.min_win_rate is not None or args.target_win_rate is not None):
        parser.error("--min-win-rate and --target-win-rate only apply with --archive pcgrl")
    if args.archive == "pcgrl" and (args.bins < 3 or args.bins % 2 == 0):
        parser.error("--bins must be odd and at least 3")


def make_archive(args, representation, evaluator_kwargs):
    """The EvaluatorPool and the empty archive for --archive."""
    if args.archive == "neuro":
        evaluator_kwargs = dict(evaluator_kwargs, use_game_fitness=True,
                                metrics=[cls() for cls in vars(diversity_metrics).values()
                                         if isinstance(cls, type) and issubclass(cls, diversity_metrics.Metric)
                                         and cls.__module__ == diversity_metrics.__name__])
    evaluator = EvaluatorPool(representation, evaluator_kwargs, num_workers=args.num_workers)
    if args.archive == "neuro":
        return evaluator, NeuroArchive(evaluator.num_metrics, bins_per_dim=args.bins)
    return evaluator, Archive(evaluator.num_metrics, bins_per_dim=args.bins, min_win_rate=args.min_win_rate)


def optional_float(value):
    """A float, or None for "none"/"null" (to turn an option off from the command line)."""
    return None if value.lower() in ("none", "null") else float(value)


def optional_int(value):
    """An int, or None for "none"/"null"."""
    return None if value.lower() in ("none", "null") else int(value)


def load_representation(path):
    """Create the Representation named by "module:Class"."""
    module, _, name = path.partition(":")
    return getattr(importlib.import_module(module), name)()


class WandbWriter:
    """The part of SummaryWriter's interface the trainers use, logging to Weights & Biases instead. Each metric is
    plotted against its own x-axis: archive_by_evals/ against evaluations, everything else against global_step."""

    def __init__(self, args, run_name, run_dir):
        import wandb
        self.wandb = wandb
        wandb.init(project=args.wandb_project, entity=args.wandb_entity, name=run_name, dir=run_dir,
                   config=vars(args), tags=[args.algorithm, args.generator, f"{args.map_size}x{args.map_size}"])
        wandb.define_metric("global_step")
        wandb.define_metric("evaluations")
        wandb.define_metric("archive_by_evals/*", step_metric="evaluations")
        wandb.define_metric("*", step_metric="global_step")

    def add_scalar(self, tag, value, step):
        x_axis = "evaluations" if tag.startswith("archive_by_evals/") else "global_step"
        self.wandb.log({tag: value, x_axis: step})

    def add_text(self, tag, text):
        pass  # The settings are already the run's config

    def close(self):
        self.wandb.finish()


def make_writer(args, run_name, run_dir):
    if args.logger == "wandb":
        os.makedirs(run_dir, exist_ok=True)
        return WandbWriter(args, run_name, run_dir)
    return SummaryWriter(run_dir)


def log_archive(writer, archive, global_step, evaluations):
    """Log the archive against edit steps (archive/) and against evaluations (archive_by_evals/), the axis to compare
    methods on."""
    for name, value in (("coverage", archive.coverage), ("qd_score", archive.qd_score),
                        ("max_fitness", archive.max_fitness)):
        writer.add_scalar(f"archive/{name}", value, global_step)
        writer.add_scalar(f"archive_by_evals/{name}", value, evaluations)
    writer.add_scalar("archive/evaluations", evaluations, global_step)
