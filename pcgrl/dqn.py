"""Train the PCGRL controller generator with DQN while it fills a MAP-Elites archive
DQN follows CleanRL's single-file dqn.py (https://docs.cleanrl.dev/rl-algorithms/dqn/), with invalid action masking:
exploration samples only legal edits, and both the greedy action and the TD target's max are taken over legal edits.
Run from the repository root:

    .venv/bin/python -m pcgrl.dqn --config pcgrl/configs/dqn.yaml
    .venv/bin/tensorboard --logdir runs
    .venv/bin/python -m pcgrl.dqn --config pcgrl/configs/dqn.yaml --logger wandb   # log to Weights & Biases
    .venv/bin/python -m pcgrl.dqn --representation utility   # build utility systems instead of FSMs

Writes TensorBoard or wandb logs, the settings (args.json), the Q-network (generator.pt), the archive (archive.pkl) and
every evaluated structure (evaluations.pkl) to runs/<run name>/.
"""
import argparse
import json
import os
import pickle
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import yaml
from gym_microrts import microrts_ai

from pcgrl.evaluate import DEFAULT_MAPS
from pcgrl.pcgrl_env import ControllerGenVecEnv
from pcgrl.common import (ARCHIVE_HELP, REPRESENTATIONS, check_archive_args, load_representation, log_archive,
                          make_archive, make_writer, optional_float, optional_int)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    flag = argparse.BooleanOptionalAction
    parser.add_argument("--config", default=None,
                        help="YAML file of settings (e.g. pcgrl/configs/dqn.yaml); flags given here override it")
    parser.add_argument("--exp-name", default="pcgrl_dqn", help="Name used in the run folder")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--torch-deterministic", action=flag, default=True)
    parser.add_argument("--cuda", action=flag, default=True, help="Use the GPU if one is available")
    parser.add_argument("--runs-dir", default="runs", help="Where run folders are written")
    parser.add_argument("--logger", choices=["tensorboard", "wandb"], default="tensorboard",
                        help="Where metrics are logged")
    parser.add_argument("--wandb-project", default="qdml-microrts", help="wandb project (with --logger wandb)")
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
    parser.add_argument("--maps-per-eval", type=optional_int, default=1,
                        help="Maps drawn at random for each structure, where it plays every opponent (none = every "
                             "map)")
    parser.add_argument("--reps", type=int, default=1, help="Games per (map, opponent)")
    parser.add_argument("--max-steps", type=int, default=1000, help="Step limit per game")
    parser.add_argument("--min-win-rate", type=optional_float, default=None,
                        help="Win rate a controller needs to enter the archive; above it, elites are compared by how "
                             "central they are in their cell, not by strength (default none = compare by win rate)")
    parser.add_argument("--target-win-rate", type=optional_float, default=None,
                        help="Make fitness peak at this win rate instead of rewarding the highest win rate (needs "
                             "--min-win-rate none)")

    # MAP-Elites and the generator env
    parser.add_argument("--archive", choices=["pcgrl", "neuro"], default="pcgrl", help=ARCHIVE_HELP)
    parser.add_argument("--bins", type=int, default=3,
                        help="Archive bins per descriptor; odd, so that bin centres include -1, 0 and 1")
    parser.add_argument("--random-init", type=int, default=20, help="Random structures to seed the archive with (R_M)")
    parser.add_argument("--max-edits", type=int, default=32, help="Edit actions allowed per episode")

    # Run length
    parser.add_argument("--total-evaluations", type=optional_int, default=20000,
                        help="Stop after this many structures have been evaluated, seeds included, so methods and "
                             "seeds are compared on the same budget of games (none = stop after --total-timesteps)")
    parser.add_argument("--snapshots", type=int, default=10,
                        help="With --total-evaluations: save the archive this many times, evenly spaced over the "
                             "budget")
    parser.add_argument("--total-timesteps", type=int, default=50_000,
                        help="Total edit steps, over all envs (only with --total-evaluations none)")
    parser.add_argument("--save-interval", type=int, default=None,
                        help="Steps per env between saving the network, archive and evaluations, and logging SPS "
                             "(default: 2 * --max-edits, as often as ppo.py saves)")

    # DQN (CleanRL defaults unless noted)
    parser.add_argument("--learning-rate", type=float, default=2.5e-4)
    parser.add_argument("--num-envs", type=int, default=4,
                        help="Genomes generated side by side (CleanRL: 1); every env's transitions go to one buffer")
    parser.add_argument("--buffer-size", type=int, default=50_000, help="Replay buffer size (CleanRL: 10000)")
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--tau", type=float, default=1.0, help="Target network update rate (1 = hard copy)")
    parser.add_argument("--target-network-frequency", type=int, default=500,
                        help="Edit steps, over all envs, between target network updates")
    parser.add_argument("--batch-size", type=int, default=128, help="Transitions sampled per gradient step")
    parser.add_argument("--start-e", type=float, default=1.0, help="Starting epsilon for exploration")
    parser.add_argument("--end-e", type=float, default=0.05, help="Final epsilon for exploration")
    parser.add_argument("--exploration-fraction", type=float, default=0.5,
                        help="Fraction of the run (timesteps, or evaluations with --total-evaluations) over which "
                             "epsilon decays from --start-e to --end-e")
    parser.add_argument("--learning-starts", type=int, default=1_000,
                        help="Edit steps, over all envs, before learning starts (CleanRL: 10000)")
    parser.add_argument("--train-frequency", type=int, default=10,
                        help="Edit steps, over all envs, per gradient step")
    parser.add_argument("--hidden-size", type=int, default=256, help="Width of the Q-network (CleanRL: 120, 84)")
    parser.add_argument("--double-q", action=flag, default=True,
                        help="Double DQN: the online network picks the next action, the target network values it. "
                             "Curbs the overestimation that a max over thousands of edit actions causes (CleanRL: off)")
    parser.add_argument("--huber", action=flag, default=True, help="Huber loss instead of MSE (CleanRL: MSE)")
    parser.add_argument("--max-grad-norm", type=optional_float, default=10.0,
                        help="Gradient norm clip (none = no clipping; CleanRL: none)")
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
    check_archive_args(parser, args)
    if args.maps_per_eval is not None and not 1 <= args.maps_per_eval <= len(args.maps):
        parser.error(f"--maps-per-eval must be between 1 and the number of maps ({len(args.maps)}), or none")
    if args.num_workers is None:
        args.num_workers = os.cpu_count()
    if args.save_interval is None:
        args.save_interval = 2 * args.max_edits
    # generator names the representation in the run name and wandb tags
    paths = {path: name for name, path in REPRESENTATIONS.items()}
    if args.representation in REPRESENTATIONS:
        args.generator = args.representation
        args.representation = REPRESENTATIONS[args.generator]
    elif ":" in args.representation:
        args.generator = paths.get(args.representation, args.representation.rpartition(":")[2])
    else:
        parser.error(f"--representation must be one of {', '.join(REPRESENTATIONS)} or module:Class")
    args.algorithm = "dqn"  # Names the trainer in the run name, args.json and wandb config and tags
    return args


class QNetwork(nn.Module):
    """MLP from the generator env's observation to one Q-value per edit action."""

    def __init__(self, envs, hidden_size=256):
        super().__init__()
        obs_dim = int(np.prod(envs.single_observation_space.shape))
        self.network = nn.Sequential(
            nn.Linear(obs_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, envs.single_action_space.n),
        )

    def forward(self, x, mask=None):
        """mask: optional bool tensor (batch, num_actions); Q-values of illegal actions are set to -1e8, so argmax
        and max only consider legal edits."""
        q = self.network(x)
        if mask is not None:
            q = torch.where(mask, q, torch.tensor(-1e8, device=q.device))
        return q


class ReplayBuffer:
    """Circular buffer of transitions, keeping the next state's action mask for the masked TD target."""

    def __init__(self, size, obs_size, num_actions, device):
        self.size, self.device = size, device
        self.obs = np.zeros((size, obs_size), dtype=np.float32)
        self.next_obs = np.zeros((size, obs_size), dtype=np.float32)
        self.next_masks = np.zeros((size, num_actions), dtype=bool)
        self.actions = np.zeros(size, dtype=np.int64)
        self.rewards = np.zeros(size, dtype=np.float32)
        self.dones = np.zeros(size, dtype=np.float32)
        self.pos, self.full = 0, False

    def __len__(self):
        return self.size if self.full else self.pos

    def add(self, obs, next_obs, next_masks, actions, rewards, dones):
        for i in range(len(obs)):
            self.obs[self.pos] = obs[i]
            self.next_obs[self.pos] = next_obs[i]
            self.next_masks[self.pos] = next_masks[i]
            self.actions[self.pos] = actions[i]
            self.rewards[self.pos] = rewards[i]
            self.dones[self.pos] = dones[i]
            self.pos = (self.pos + 1) % self.size
            self.full = self.full or self.pos == 0

    def sample(self, batch_size):
        inds = np.random.randint(0, len(self), size=batch_size)
        as_tensor = lambda x: torch.as_tensor(x[inds], device=self.device)
        return (as_tensor(self.obs), as_tensor(self.next_obs), as_tensor(self.next_masks), as_tensor(self.actions),
                as_tensor(self.rewards), as_tensor(self.dones))


def main():
    args = parse_args()
    run_name = f"{args.exp_name}__{args.algorithm}__{args.generator}__{args.seed}__{int(time.time())}"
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
                            reps=args.reps, max_steps=args.max_steps, target_win_rate=args.target_win_rate,
                            maps_per_eval=args.maps_per_eval, seed=args.seed)
    evaluator, archive = make_archive(args, representation, evaluator_kwargs)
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
        """Fraction of the run done, for the epsilon schedule."""
        if args.total_evaluations is None:
            return global_step / args.total_timesteps
        return (evaluator.num_evaluated - seed_evaluations) / max(args.total_evaluations - seed_evaluations, 1)

    def out_of_budget():
        if args.total_evaluations is None:
            return global_step >= args.total_timesteps
        return evaluator.num_evaluated >= args.total_evaluations

    def save():
        torch.save(q_network.state_dict(), os.path.join(run_dir, "generator.pt"))
        archive.save(archive_path)
        save_evaluations()

    save_snapshots()

    # Every generator episode edits an elite and evaluates the result
    envs = ControllerGenVecEnv(representation, archive, evaluator, args.num_envs, max_edits=args.max_edits,
                               seed=args.seed)

    q_network = QNetwork(envs, args.hidden_size).to(device)
    optimizer = optim.Adam(q_network.parameters(), lr=args.learning_rate)
    target_network = QNetwork(envs, args.hidden_size).to(device)
    target_network.load_state_dict(q_network.state_dict())
    rb = ReplayBuffer(args.buffer_size, envs.single_observation_space.shape[0], envs.single_action_space.n, device)

    global_step = 0
    vec_step = 0
    next_train_step = args.learning_starts  # Edit steps (over all envs) at which the next gradient step is due
    next_target_step = args.learning_starts  # ... and the next target network update
    start_time = time.time()
    obs = envs.reset()
    masks = envs.get_action_mask()

    while not out_of_budget():
        global_step += args.num_envs
        vec_step += 1

        # Epsilon-greedy over legal edits only
        epsilon = max(args.start_e + (args.end_e - args.start_e) * budget_used() / args.exploration_fraction,
                      args.end_e)
        with torch.no_grad():
            q_values = q_network(torch.as_tensor(obs, device=device), torch.as_tensor(masks, device=device))
            actions = q_values.argmax(dim=1).cpu().numpy()
        for i in range(args.num_envs):
            if random.random() < epsilon:
                actions[i] = rng.choice(np.flatnonzero(masks[i]))

        next_obs, rewards, dones, infos = envs.step(actions)
        next_masks = envs.get_action_mask()
        # A finished env has already been reset, so next_obs[i] is the new episode's first observation. That is fine
        # for the buffer: every episode end is a true terminal (the build is stopped and evaluated; the edit budget
        # is part of the observation), so the TD target ignores the next state when done.
        rb.add(obs, next_obs, next_masks, actions, rewards, dones.astype(np.float32))
        obs, masks = next_obs, next_masks

        for info in infos:
            if "eval" in info:
                for key, value in info["eval"].items():
                    writer.add_scalar(f"eval/{key}", value, global_step)
            if "episode" in info:
                writer.add_scalar("charts/episodic_return", info["episode"]["r"], global_step)
                writer.add_scalar("charts/episodic_length", info["episode"]["l"], global_step)
        if dones.any():
            log_archive(writer, archive, global_step, evaluator.num_evaluated)
            writer.add_scalar("charts/epsilon", epsilon, global_step)
            save_snapshots()
            print(f"global_step={global_step}, evaluations={evaluator.num_evaluated}, "
                  f"cells={len(archive.elites)}, qd_score={archive.qd_score:.2f}, "
                  f"max_fitness={archive.max_fitness:.2f}, epsilon={epsilon:.3f}")

        # Training: one gradient step per train_frequency edit steps, once learning has started
        trained = False
        while global_step >= next_train_step and len(rb) >= args.batch_size:
            trained = True
            next_train_step += args.train_frequency
            b_obs, b_next_obs, b_next_masks, b_actions, b_rewards, b_dones = rb.sample(args.batch_size)
            with torch.no_grad():
                if args.double_q:
                    next_actions = q_network(b_next_obs, b_next_masks).argmax(dim=1, keepdim=True)
                    target_max = target_network(b_next_obs).gather(1, next_actions).squeeze(1)
                else:
                    target_max, _ = target_network(b_next_obs, b_next_masks).max(dim=1)
                td_target = b_rewards + args.gamma * target_max * (1 - b_dones)
            old_val = q_network(b_obs).gather(1, b_actions.unsqueeze(1)).squeeze(1)
            loss = F.smooth_l1_loss(old_val, td_target) if args.huber else F.mse_loss(old_val, td_target)

            optimizer.zero_grad()
            loss.backward()
            if args.max_grad_norm is not None:
                nn.utils.clip_grad_norm_(q_network.parameters(), args.max_grad_norm)
            optimizer.step()
        if trained:
            writer.add_scalar("losses/td_loss", loss.item(), global_step)
            writer.add_scalar("losses/q_values", old_val.mean().item(), global_step)

        # Update the target network
        if global_step >= next_target_step:
            next_target_step += args.target_network_frequency
            for target_param, q_param in zip(target_network.parameters(), q_network.parameters()):
                target_param.data.copy_(args.tau * q_param.data + (1.0 - args.tau) * target_param.data)

        if vec_step % args.save_interval == 0:
            sps = int(global_step / (time.time() - start_time))
            print("SPS:", sps)
            writer.add_scalar("charts/SPS", sps, global_step)
            save()

    save()
    print(f"Done after {evaluator.num_evaluated} evaluations: coverage {len(archive.elites)}/{num_cells} cells, "
          f"QD-score {archive.qd_score:.2f}, saved to {run_dir}")
    envs.close()
    writer.close()
    if sys.platform == "darwin":  # On macOS, shutting down the JVM at exit can hang
        sys.stdout.flush()
        os._exit(0)


if __name__ == "__main__":  # Required: the "spawn" evaluation workers re-import this module
    main()
