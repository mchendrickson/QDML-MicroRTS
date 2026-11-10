"""Train the PCGRL controller generator with PPO while it fills a MAP-Elites archive
PPO follows CleanRL's single-file ppo.py (https://docs.cleanrl.dev/rl-algorithms/ppo/).
Run from the repository root:

    .venv/bin/python -m pcgrl.train --config pcgrl/configs/default.yaml
    .venv/bin/tensorboard --logdir runs
    .venv/bin/python -m pcgrl.train --config pcgrl/configs/default.yaml --logger wandb   # log to Weights & Biases
    .venv/bin/python -m pcgrl.train --representation utility   # build utility systems instead of FSMs

Writes TensorBoard or wandb logs, the settings (args.json), the generator (generator.pt), the archive (archive.pkl) and every
evaluated structure (evaluations.pkl) to runs/<run name>/.
"""
import argparse
import importlib
import json
import os
import pickle
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import yaml
from gym_microrts import microrts_ai
from torch.utils.tensorboard import SummaryWriter

from pcgrl.archive import Archive
from pcgrl.evaluate import DEFAULT_MAPS, EvaluatorPool
from pcgrl.generator import Generator
from pcgrl.pcgrl_env import ControllerGenVecEnv

# The built-in representations, by short --representation name
REPRESENTATIONS = {
    "fsm": "pcgrl.fsm:FSMRepresentation",
    "utility": "pcgrl.utility:UtilityRepresentation",
}


def optional_float(value):
    """A float, or None for "none"/"null" (to turn an option off from the command line)."""
    return None if value.lower() in ("none", "null") else float(value)


def optional_int(value):
    """An int, or None for "none"/"null"."""
    return None if value.lower() in ("none", "null") else int(value)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    flag = argparse.BooleanOptionalAction
    parser.add_argument("--config", default=None,
                        help="YAML file of settings (e.g. pcgrl/configs/default.yaml); flags given here override it")
    parser.add_argument("--exp-name", default="pcgrl", help="Name used in the run folder")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--torch-deterministic", action=flag, default=True)
    parser.add_argument("--cuda", action=flag, default=True, help="Use the GPU if one is available")
    parser.add_argument("--runs-dir", default="runs", help="Where run folders are written")
    parser.add_argument("--logger", choices=["tensorboard", "wandb"], default="tensorboard",
                        help="Where metrics are logged")
    parser.add_argument("--wandb-project", default="pcgrl", help="wandb project (with --logger wandb)")
    parser.add_argument("--wandb-entity", default=None, help="wandb team or user (default: your default entity)")
    parser.add_argument("--representation", default="fsm",
                        help=f"Representation to build controllers with: {', '.join(REPRESENTATIONS)}, or a "
                             "Representation subclass as module:Class")

    # Evaluation (EvaluateIndividual)
    parser.add_argument("--num-workers", type=int, default=None,
                        help="Processes playing games in parallel (default: one per CPU core; 0 = play in this "
                             "process)")
    parser.add_argument("--maps", nargs="+", default=list(DEFAULT_MAPS),
                        help="Maps every structure plays (default: basesWorkers8x8 and its variants B-J)")
    parser.add_argument("--opponents", nargs="+", default=["lightRushAI"],
                        help="microrts_ai bot names every structure plays against")
    parser.add_argument("--reps", type=int, default=1, help="Games per (map, opponent)")
    parser.add_argument("--max-steps", type=int, default=1000, help="Step limit per game")
    parser.add_argument("--min-win-rate", type=optional_float, default=0.5,
                        help="Win rate a controller needs to enter the archive; above it, elites are compared by how "
                             "central they are in their cell, not by strength (none = compare by win rate)")
    parser.add_argument("--target-win-rate", type=optional_float, default=None,
                        help="Make fitness peak at this win rate instead of rewarding the highest win rate (needs "
                             "--min-win-rate none)")

    # MAP-Elites and the generator env
    parser.add_argument("--bins", type=int, default=5,
                        help="Archive bins per descriptor; odd, so that bin centres include -1, 0 and 1")
    parser.add_argument("--random-init", type=int, default=20, help="Random structures to seed the archive with (R_M)")
    parser.add_argument("--max-edits", type=int, default=32, help="Edit actions allowed per episode")

    # Run length
    parser.add_argument("--total-evaluations", type=optional_int, default=5000,
                        help="Stop after this many structures have been evaluated, seeds included, so methods and "
                             "seeds are compared on the same budget of games (none = stop after --total-timesteps)")
    parser.add_argument("--snapshots", type=int, default=10,
                        help="With --total-evaluations: save the archive this many times, evenly spaced over the "
                             "budget")

    # PPO (CleanRL defaults unless noted)
    parser.add_argument("--total-timesteps", type=int, default=50_000,
                        help="Total edit steps, over all envs (only with --total-evaluations none)")
    parser.add_argument("--learning-rate", type=float, default=2.5e-4)
    parser.add_argument("--num-envs", type=int, default=4, help="Genomes generated side by side")
    parser.add_argument("--num-steps", type=int, default=None,
                        help="Steps per env per rollout (default: 2 * --max-edits, so every rollout has evaluations)")
    parser.add_argument("--anneal-lr", action=flag, default=True)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--num-minibatches", type=int, default=4)
    parser.add_argument("--update-epochs", type=int, default=4)
    parser.add_argument("--norm-adv", action=flag, default=True)
    parser.add_argument("--clip-coef", type=float, default=0.2)
    parser.add_argument("--clip-vloss", action=flag, default=True)
    parser.add_argument("--ent-coef", type=float, default=0.01)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--target-kl", type=float, default=None)
    parser.add_argument("--hidden-size", type=int, default=256, help="Width of the actor and critic (CleanRL: 64)")
    config_path = parser.parse_known_args()[0].config
    if config_path is not None:
        # The file's values replace the defaults, so flags on the command line still win
        with open(config_path) as f:
            config = {key.replace("-", "_"): value for key, value in (yaml.safe_load(f) or {}).items()}
        unknown = set(config) - {action.dest for action in parser._actions}
        if unknown:
            parser.error(f"unknown settings in {config_path}: {', '.join(sorted(unknown))}")
        parser.set_defaults(**config)
    args = parser.parse_args()
    if args.min_win_rate is not None and args.target_win_rate is not None:
        parser.error("--target-win-rate only applies with --min-win-rate none")
    if args.min_win_rate is not None and not 0 < args.min_win_rate <= 1:
        parser.error("--min-win-rate must be in (0, 1]")
    if args.bins < 3 or args.bins % 2 == 0:
        parser.error("--bins must be odd and at least 3")
    if args.num_workers is None:
        args.num_workers = os.cpu_count()
    # generator names the representation in the run name and wandb tags
    paths = {path: name for name, path in REPRESENTATIONS.items()}
    if args.representation in REPRESENTATIONS:
        args.generator = args.representation
        args.representation = REPRESENTATIONS[args.generator]
    elif ":" in args.representation:
        args.generator = paths.get(args.representation, args.representation.rpartition(":")[2])
    else:
        parser.error(f"--representation must be one of {', '.join(REPRESENTATIONS)} or module:Class")
    return args


def load_representation(path):
    """Create the Representation named by "module:Class"."""
    module, _, name = path.partition(":")
    return getattr(importlib.import_module(module), name)()


class WandbWriter:
    """The part of SummaryWriter's interface train.py uses, logging to Weights & Biases instead. Each metric is
    plotted against its own x-axis: archive_by_evals/ against evaluations, everything else against global_step."""

    def __init__(self, args, run_name, run_dir):
        import wandb
        self.wandb = wandb
        wandb.init(project=args.wandb_project, entity=args.wandb_entity, name=run_name, dir=run_dir,
                   config=vars(args), tags=[args.generator])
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


def main():
    args = parse_args()
    run_name = f"{args.exp_name}__{args.generator}__{args.seed}__{int(time.time())}"
    run_dir = os.path.join(args.runs_dir, run_name)
    writer = make_writer(args, run_name, run_dir)
    writer.add_text("hyperparameters",
                    "|param|value|\n|-|-|\n%s" % "\n".join(f"|{k}|{v}|" for k, v in vars(args).items()))
    with open(os.path.join(run_dir, "args.json"), "w") as f:  # Every setting the run used
        json.dump(vars(args), f, indent=2)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic
    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")

    representation = load_representation(args.representation)
    evaluator_kwargs = dict(opponents=[getattr(microrts_ai, name) for name in args.opponents], map_paths=args.maps,
                            reps=args.reps, max_steps=args.max_steps, target_win_rate=args.target_win_rate)
    evaluator = EvaluatorPool(representation, evaluator_kwargs, num_workers=args.num_workers)
    archive = Archive(evaluator.num_metrics, bins_per_dim=args.bins, min_win_rate=args.min_win_rate)
    archive_path = os.path.join(run_dir, "archive.pkl")

    def save_evaluations():
        """Every evaluated structure and its EvalResult, for Archive.from_evaluations."""
        with open(os.path.join(run_dir, "evaluations.pkl"), "wb") as f:
            pickle.dump(evaluator.evaluations, f)

    rng = np.random.default_rng(args.seed)
    structures = representation.seed_structures() + [representation.random(rng) for _ in range(args.random_init)]
    for structure, result in zip(structures, evaluator.evaluate(structures)):
        archive.insert(structure, result)
    num_cells = archive.bins_per_dim ** archive.num_dims
    print(f"Seeded archive with {len(structures)} structures: coverage {len(archive.elites)}/{num_cells} cells, "
          f"max fitness {archive.max_fitness:.2f}")
    seed_evaluations = evaluator.num_evaluated
    log_archive(writer, archive, 0, seed_evaluations)

    # With an evaluation budget, the archive is saved at evenly spaced evaluation counts (archive_<count>.pkl), so
    # runs and methods can be compared at the same points. A snapshot is taken at the first step that reaches its count
    snapshots = []
    if args.total_evaluations is not None:
        snapshots = [round(args.total_evaluations * k / args.snapshots) for k in range(1, args.snapshots + 1)]

    def save_snapshots():
        while snapshots and evaluator.num_evaluated >= snapshots[0]:
            archive.save(os.path.join(run_dir, f"archive_{snapshots.pop(0)}.pkl"))

    def budget_used():
        """Fraction of the run done, for annealing the learning rate."""
        if args.total_evaluations is None:
            return (iteration - 1) / args.num_iterations
        return (evaluator.num_evaluated - seed_evaluations) / max(args.total_evaluations - seed_evaluations, 1)

    def out_of_budget():
        if args.total_evaluations is None:
            return iteration >= args.num_iterations
        return evaluator.num_evaluated >= args.total_evaluations

    save_snapshots()

    # Every generator episode edits an elite and evaluates the result
    envs = ControllerGenVecEnv(representation, archive, evaluator, args.num_envs, max_edits=args.max_edits,
                               seed=args.seed)
    if args.num_steps is None:
        args.num_steps = 2 * args.max_edits
    args.batch_size = args.num_envs * args.num_steps
    args.minibatch_size = args.batch_size // args.num_minibatches
    args.num_iterations = args.total_timesteps // args.batch_size

    agent = Generator(envs, args.hidden_size).to(device)
    optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5)

    # Storage setup
    obs = torch.zeros((args.num_steps, args.num_envs) + envs.single_observation_space.shape).to(device)
    actions = torch.zeros((args.num_steps, args.num_envs) + envs.single_action_space.shape).to(device)
    logprobs = torch.zeros((args.num_steps, args.num_envs)).to(device)
    rewards = torch.zeros((args.num_steps, args.num_envs)).to(device)
    dones = torch.zeros((args.num_steps, args.num_envs)).to(device)
    values = torch.zeros((args.num_steps, args.num_envs)).to(device)
    action_masks = torch.zeros((args.num_steps, args.num_envs, envs.single_action_space.n), dtype=torch.bool)
    action_masks = action_masks.to(device)

    global_step = 0
    iteration = 0
    start_time = time.time()
    next_obs = torch.Tensor(envs.reset()).to(device)
    next_done = torch.zeros(args.num_envs).to(device)

    while not out_of_budget():
        iteration += 1
        if args.anneal_lr:
            frac = 1.0 - budget_used()
            optimizer.param_groups[0]["lr"] = frac * args.learning_rate

        for step in range(args.num_steps):
            global_step += args.num_envs
            obs[step] = next_obs
            dones[step] = next_done
            action_masks[step] = torch.tensor(envs.get_action_mask()).to(device)

            with torch.no_grad():
                action, logprob, _, value = agent.get_action_and_value(next_obs, mask=action_masks[step])
                values[step] = value.flatten()
            actions[step] = action
            logprobs[step] = logprob

            next_obs, reward, done, infos = envs.step(action.cpu().numpy())
            rewards[step] = torch.tensor(reward).to(device).view(-1)
            next_obs, next_done = torch.Tensor(next_obs).to(device), torch.Tensor(done.astype(np.float32)).to(device)

            for info in infos:
                if "eval" in info:
                    for key, value in info["eval"].items():
                        writer.add_scalar(f"eval/{key}", value, global_step)
                if "episode" in info:
                    writer.add_scalar("charts/episodic_return", info["episode"]["r"], global_step)
                    writer.add_scalar("charts/episodic_length", info["episode"]["l"], global_step)
            if done.any():
                log_archive(writer, archive, global_step, evaluator.num_evaluated)
                save_snapshots()
                print(f"global_step={global_step}, evaluations={evaluator.num_evaluated}, "
                      f"cells={len(archive.elites)}, qd_score={archive.qd_score:.2f}, "
                      f"max_fitness={archive.max_fitness:.2f}")
                if args.total_evaluations is not None and out_of_budget():
                    break
        if args.total_evaluations is not None and out_of_budget():
            break  # The rollout is incomplete, so skip this iteration's PPO update

        # bootstrap value if not done
        with torch.no_grad():
            next_value = agent.get_value(next_obs).reshape(1, -1)
            advantages = torch.zeros_like(rewards).to(device)
            lastgaelam = 0
            for t in reversed(range(args.num_steps)):
                if t == args.num_steps - 1:
                    nextnonterminal = 1.0 - next_done
                    nextvalues = next_value
                else:
                    nextnonterminal = 1.0 - dones[t + 1]
                    nextvalues = values[t + 1]
                delta = rewards[t] + args.gamma * nextvalues * nextnonterminal - values[t]
                advantages[t] = lastgaelam = delta + args.gamma * args.gae_lambda * nextnonterminal * lastgaelam
            returns = advantages + values

        # flatten the batch
        b_obs = obs.reshape((-1,) + envs.single_observation_space.shape)
        b_logprobs = logprobs.reshape(-1)
        b_actions = actions.reshape((-1,) + envs.single_action_space.shape)
        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)
        b_values = values.reshape(-1)
        b_action_masks = action_masks.reshape((-1, envs.single_action_space.n))

        # Optimizing the policy and value network
        b_inds = np.arange(args.batch_size)
        clipfracs = []
        for epoch in range(args.update_epochs):
            np.random.shuffle(b_inds)
            for start in range(0, args.batch_size, args.minibatch_size):
                mb_inds = b_inds[start:start + args.minibatch_size]

                _, newlogprob, entropy, newvalue = agent.get_action_and_value(
                    b_obs[mb_inds], b_actions.long()[mb_inds], b_action_masks[mb_inds])
                logratio = newlogprob - b_logprobs[mb_inds]
                ratio = logratio.exp()

                with torch.no_grad():
                    # calculate approx_kl http://joschu.net/blog/kl-approx.html
                    old_approx_kl = (-logratio).mean()
                    approx_kl = ((ratio - 1) - logratio).mean()
                    clipfracs += [((ratio - 1.0).abs() > args.clip_coef).float().mean().item()]

                mb_advantages = b_advantages[mb_inds]
                if args.norm_adv:
                    mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)

                # Policy loss
                pg_loss1 = -mb_advantages * ratio
                pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                # Value loss
                newvalue = newvalue.view(-1)
                if args.clip_vloss:
                    v_loss_unclipped = (newvalue - b_returns[mb_inds]) ** 2
                    v_clipped = b_values[mb_inds] + torch.clamp(newvalue - b_values[mb_inds], -args.clip_coef,
                                                                args.clip_coef)
                    v_loss_clipped = (v_clipped - b_returns[mb_inds]) ** 2
                    v_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()
                else:
                    v_loss = 0.5 * ((newvalue - b_returns[mb_inds]) ** 2).mean()

                entropy_loss = entropy.mean()
                loss = pg_loss - args.ent_coef * entropy_loss + v_loss * args.vf_coef

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                optimizer.step()

            if args.target_kl is not None and approx_kl > args.target_kl:
                break

        y_pred, y_true = b_values.cpu().numpy(), b_returns.cpu().numpy()
        var_y = np.var(y_true)
        explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y

        writer.add_scalar("charts/learning_rate", optimizer.param_groups[0]["lr"], global_step)
        writer.add_scalar("losses/value_loss", v_loss.item(), global_step)
        writer.add_scalar("losses/policy_loss", pg_loss.item(), global_step)
        writer.add_scalar("losses/entropy", entropy_loss.item(), global_step)
        writer.add_scalar("losses/old_approx_kl", old_approx_kl.item(), global_step)
        writer.add_scalar("losses/approx_kl", approx_kl.item(), global_step)
        writer.add_scalar("losses/clipfrac", np.mean(clipfracs), global_step)
        writer.add_scalar("losses/explained_variance", explained_var, global_step)
        sps = int(global_step / (time.time() - start_time))
        print("SPS:", sps)
        writer.add_scalar("charts/SPS", sps, global_step)
        torch.save(agent.state_dict(), os.path.join(run_dir, "generator.pt"))
        archive.save(archive_path)
        save_evaluations()

    archive.save(archive_path)
    save_evaluations()
    print(f"Done after {evaluator.num_evaluated} evaluations: coverage {len(archive.elites)}/{num_cells} cells, "
          f"QD-score {archive.qd_score:.2f}, saved to {run_dir}")
    envs.close()
    writer.close()
    if sys.platform == "darwin":  # On macOS, shutting down the JVM at exit can hang
        sys.stdout.flush()
        os._exit(0)


if __name__ == "__main__":  # Required: the "spawn" evaluation workers re-import this module
    main()
