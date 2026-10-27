# PCGRL generator for MicroRTS AIs, trained with CleanRL-style PPO
# (PPO structure follows https://docs.cleanrl.dev/rl-algorithms/ppo/#ppopy)
"""
    python pcgrl.py --content utilityAI --num-envs 8 --opponent RandomAgent --total-timesteps 500000
    python pcgrl.py --content utilityAI --mode generate --policy-path runs/<run_name>/agent.pt
    python pcgrl.py --content utilityAI --mode play --genome runs/<run_name>/archive/win_rate_0.55.json
    tensorboard --logdir runs
"""
import argparse
import dataclasses
import importlib
import importlib.util
import json
import os
import random
import sys
import time
import typing
from dataclasses import dataclass, field
from types import ModuleType
from typing import List, Literal, Optional

import gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions.categorical import Categorical
from torch.utils.tensorboard import SummaryWriter


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    """the name of this experiment"""
    content: str = "utilityAI"
    """content module that defines what is generated and its MDP (e.g. utilityAI for utilityAI.py)"""
    mode: Literal["train", "generate", "play"] = "train"
    """train the generator, generate genomes with a trained generator, or play a genome against the opponent"""
    seed: int = 1
    """seed of the experiment"""
    torch_deterministic: bool = True
    """if toggled, `torch.backends.cudnn.deterministic=False`"""
    cuda: bool = True
    """if toggled, cuda will be enabled by default"""
    track: bool = False
    """if toggled, this experiment will be tracked with Weights and Biases"""
    wandb_project_name: str = "cleanRL"
    """the wandb's project name"""
    wandb_entity: Optional[str] = None
    """the entity (team) of wandb's project"""
    runs_dir: str = "runs"
    """where run folders (tensorboard logs, agent.pt, archive/) are written"""

    # Win-rate evaluation (games are played by the main file)
    main_dir: str = "."
    """directory of the main file"""
    main_module: str = "main"
    """module name of the main file"""
    opponent: str = "RandomAgent"
    """the win rate is measured against this Java bot (gym_microrts.microrts_ai, e.g. lightRushAI) or Python Agent
    class from the agents package (e.g. RandomAgent from agents/random_agent.py)"""
    num_games: int = 16
    """games per evaluated genome; the win rate is a multiple of 1 / num_games"""
    maps: List[str] = field(default_factory=lambda: [f"maps/8x8/basesWorkers8x8{s}.xml" for s in "ABCDEFGH"])
    """maps cycled through, one per game (deterministic bots give the same result on the same map)"""
    max_steps: int = 2000
    """maximum game length; unfinished games are draws"""
    both_sides: bool = True
    """alternate which player the generated AI is (a Java bot can only be player 0 against a Python agent through
    agents.JavaBotAgent; without it the other side is used)"""
    draw_score: float = 0.0
    """how much a draw counts towards the win rate"""

    # Algorithm specific arguments
    total_timesteps: int = 1000000
    """total timesteps (environment steps) of the experiments"""
    learning_rate: float = 1e-4
    """the learning rate of the optimizer"""
    num_envs: int = 8
    """the number of genomes generated in parallel"""
    num_steps: int = 128
    """the number of steps to run in each environment per policy rollout"""
    anneal_lr: bool = True
    """Toggle learning rate annealing for policy and value networks"""
    gamma: float = 0.99
    """the discount factor gamma"""
    gae_lambda: float = 0.95
    """the lambda for the general advantage estimation"""
    num_minibatches: int = 4
    """the number of mini-batches"""
    update_epochs: int = 4
    """the K epochs to update the policy"""
    norm_adv: bool = True
    """Toggles advantages normalization"""
    clip_coef: float = 0.2
    """the surrogate clipping coefficient"""
    clip_vloss: bool = True
    """Toggles whether or not to use a clipped loss for the value function, as per the paper."""
    ent_coef: float = 0.01
    """coefficient of the entropy"""
    vf_coef: float = 0.5
    """coefficient of the value function"""
    max_grad_norm: float = 0.5
    """the maximum norm for the gradient clipping"""
    target_kl: Optional[float] = 0.02
    """the target KL divergence threshold"""
    hidden_size: int = 256
    """width of the actor and critic MLPs"""
    resume: str = ""
    """agent.pt of an earlier run to continue training from (needs the same --content, --representation and
    --hidden-size); its optimizer.pt is loaded too if it exists. The new run gets its own folder and step count"""

    # generate / play
    policy_path: str = ""
    """generate: agent.pt of a trained generator"""
    out_dir: str = "runs/generated"
    """generate / play: where generated (or baseline) genomes are written"""
    genome: str = "baseline"
    """play: genome file, or a name the content understands (e.g. 'baseline')"""
    step_speed: float = 50.0
    """play: maximum steps per second of the rendered game (0 = as fast as possible)"""

    # to be filled in runtime
    batch_size: int = 0
    """the batch size (computed in runtime)"""
    minibatch_size: int = 0
    """the mini-batch size (computed in runtime)"""
    num_iterations: int = 0
    """the number of iterations (computed in runtime)"""


def load_content(name):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    return importlib.import_module(name)


def parse_args():
    """Load the --content module, merge its ContentArgs into Args, then parse the command line.

    Uses tyro.cli when tyro is installed, otherwise an equivalent argparse CLI built from the dataclass."""
    peek = argparse.ArgumentParser(add_help=False)
    peek.add_argument("--content", default=Args.content)
    content = load_content(peek.parse_known_args()[0].content)
    clash = {f.name for f in dataclasses.fields(Args)} & {f.name for f in dataclasses.fields(content.ContentArgs)}
    assert not clash, f"{content.__name__}.ContentArgs redefines {clash}"
    AllArgs = dataclasses.make_dataclass("Args", [], bases=(content.ContentArgs, Args))
    try:
        import tyro

        return tyro.cli(AllArgs), content
    except ImportError:
        pass
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for f in dataclasses.fields(AllArgs):
        default = f.default_factory() if f.default is dataclasses.MISSING else f.default
        name = "--" + f.name.replace("_", "-")
        origin, type_args = typing.get_origin(f.type), typing.get_args(f.type)
        if f.type is bool:
            parser.add_argument(name, action=argparse.BooleanOptionalAction, default=default)
        elif origin is Literal:
            parser.add_argument(name, choices=type_args, default=default)
        elif origin is list:
            parser.add_argument(name, nargs="+", type=type_args[0], default=default)
        elif origin is typing.Union:  # Optional[x]
            parser.add_argument(name, type=type_args[0], default=default)
        else:
            parser.add_argument(name, type=f.type, default=default)
    return AllArgs(**vars(parser.parse_args())), content


# ---------------------------------------------------------------------------------------------------------------------
# Win rate: hand each genome to the main file, which plays it and returns its win percentage
# ---------------------------------------------------------------------------------------------------------------------





# agent files not loaded when microrts_java is not available: java_bot.py imports it
SKIPPED_AGENT_FILES = {"java_bot.py"}


def load_agents():
    """Load the agents package. If microrts_java.py is not on the path, agents/__init__.py (which imports java_bot.py)
    fails, so every agents/*.py file except SKIPPED_AGENT_FILES is imported on its own instead, so e.g. RandomAgent
    works. JavaBotAgent is then replaced by a placeholder; it is only needed to seat a Java bot as player 0 against a
    Python agent, which playable_sides() avoids."""
    if "agents" in sys.modules:
        return sys.modules["agents"]
    try:
        return importlib.import_module("agents")  # the full package, including the real JavaBotAgent
    except ImportError:
        sys.modules.pop("agents", None)  # drop the half-imported package and fall back to loading files one by one
    spec = importlib.util.find_spec("agents")
    if spec is None or not spec.submodule_search_locations:
        raise ImportError("the agents package was not found (it should be in the repo root)")
    agents_dir = list(spec.submodule_search_locations)[0]
    pkg = ModuleType("agents")  # stand-in for the package that doesn't run agents/__init__.py
    pkg.__path__ = [agents_dir]
    sys.modules["agents"] = pkg
    for file in sorted(os.listdir(agents_dir)):
        if not file.endswith(".py") or file == "__init__.py" or file in SKIPPED_AGENT_FILES:
            continue
        module = importlib.import_module(f"agents.{file[:-3]}")
        for name in dir(module):
            if not name.startswith("_"):
                setattr(pkg, name, getattr(module, name))

    class JavaBotAgent:
        unavailable = True

        def __init__(self, *args, **kwargs):
            raise ImportError("agents.JavaBotAgent is not loaded (agents/java_bot.py is skipped)")

    pkg.JavaBotAgent = JavaBotAgent
    return pkg


def load_main(args):
    agents = load_agents()
    sys.path.insert(0, os.path.abspath(args.main_dir))
    main = importlib.import_module(args.main_module)
    main.java_bot_available = not getattr(agents.JavaBotAgent, "unavailable", False)
    return main


def playable_sides(main, player, opponent, both_sides):
    """Which player the generated AI is in each game. main.play() can only seat a Java bot as player 0 against a
    Python agent through agents.JavaBotAgent, so without it those sides are skipped."""
    wanted = (0, 1) if both_sides else (0,)
    if main.java_bot_available:
        return wanted

    def playable(side):
        p0, p1 = (player, opponent) if side == 0 else (opponent, player)
        return main.is_python_agent(p0) or not main.is_python_agent(p1)

    sides = tuple(s for s in wanted if playable(s)) or tuple(s for s in (0, 1) if playable(s))
    if sides != wanted:
        print(f"note: the generated AI plays as player {' and '.join(map(str, sides))} vs {main.player_name(opponent)} "
              "(seating it as the other player needs agents/java_bot.py, which is skipped)")
    return sides


class WinRateEvaluator:
    """Writes genomes to files and asks the main file for each one's win percentage against the opponent."""

    def __init__(self, args, content, genome_dir):
        self.args = args
        self.content = content
        self.genome_dir = genome_dir
        self.main = load_main(args)
        self.opponent = self.main.make_player(args.opponent)
        self.sides = None
        self.games_played = 0

    def evaluate(self, genomes):
        """genomes: one per env, in the content's format. Returns the win rate of each genome."""
        a = self.args
        rates = np.zeros(len(genomes))
        for i, g in enumerate(genomes):
            path = os.path.join(self.genome_dir, f"genome_{i:02d}.json")
            self.content.save_genome(path, g)
            player = self.content.make_player(self.main, path)
            if self.sides is None:
                self.sides = playable_sides(self.main, player, self.opponent, a.both_sides)
            rates[i] = self.main.win_rate(player, self.opponent, num_games=a.num_games, map_paths=a.maps,
                                          max_steps=a.max_steps, sides=self.sides, draw_score=a.draw_score)
            if self.games_played == 0 and hasattr(self.content, "check"):
                self.content.check()
            self.games_played += a.num_games
        return rates

    def close(self):
        pass  # the main file closes each game's client itself; the JVM shuts down at process exit


class Archive:
    """Keeps, per win-rate bin, the genome measured closest to the bin centre."""

    def __init__(self, out_dir, content, opponent, bin_width=0.1):
        self.dir = os.path.join(out_dir, "archive")
        self.content = content
        self.opponent = opponent
        self.bin_width = bin_width
        self.best = {}

    def add(self, genomes, win_rates):
        for g, r in enumerate(win_rates):
            b = min(int(r / self.bin_width), int(round(1 / self.bin_width)) - 1)
            centre = (b + 0.5) * self.bin_width
            if b not in self.best or abs(r - centre) < abs(self.best[b] - centre):
                self.best[b] = r
                self.content.save_genome(os.path.join(self.dir, f"win_rate_{centre:.2f}.json"), genomes[g],
                                         {"win_rate": float(r), "opponent": self.opponent})


# ---------------------------------------------------------------------------------------------------------------------
# PPO agent
# ---------------------------------------------------------------------------------------------------------------------


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


class Agent(nn.Module):
    def __init__(self, envs, hidden_size=256):
        super().__init__()
        obs_dim = np.array(envs.single_observation_space.shape).prod()
        self.critic = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden_size)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_size, hidden_size)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_size, 1), std=1.0),
        )
        self.actor = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden_size)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_size, hidden_size)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_size, envs.single_action_space.n), std=0.01),
        )

    def get_value(self, x):
        return self.critic(x)

    def get_action_and_value(self, x, action=None):
        logits = self.actor(x)
        probs = Categorical(logits=logits)
        if action is None:
            action = probs.sample()
        return action, probs.log_prob(action), probs.entropy(), self.critic(x)


# ---------------------------------------------------------------------------------------------------------------------
# generate / play
# ---------------------------------------------------------------------------------------------------------------------


def generate(args, content):
    """Create genomes with a trained generator; the content decides how and saves them."""
    agent = Agent(content.spaces(args), args.hidden_size)
    agent.load_state_dict(torch.load(args.policy_path, map_location="cpu"))
    evaluator = WinRateEvaluator(args, content, os.path.join(args.out_dir, "tmp"))
    content.generate(agent, args, evaluator)
    evaluator.close()


def play(args, content):
    """Watch a genome play the opponent through the main file, then print its win rate."""
    main = load_main(args)
    player = content.make_player(main, content.genome_file(args.genome, args.out_dir))
    opponent = main.make_player(args.opponent)
    sides = playable_sides(main, player, opponent, args.both_sides)
    players = (player, opponent) if sides[0] == 0 else (opponent, player)
    main.play(*players, map_path=args.maps[0], max_steps=args.max_steps, render=True, step_speed=args.step_speed,
              autobuild=False)
    rate = main.win_rate(player, opponent, num_games=args.num_games, map_paths=args.maps, max_steps=args.max_steps,
                         sides=sides, draw_score=args.draw_score)
    print(f"{args.genome}: win rate vs {args.opponent} {rate:.3f}")


if __name__ == "__main__":
    args, content = parse_args()
    if args.mode == "generate":
        generate(args, content)
        raise SystemExit
    if args.mode == "play":
        play(args, content)
        raise SystemExit

    args.batch_size = int(args.num_envs * args.num_steps)
    args.minibatch_size = int(args.batch_size // args.num_minibatches)
    args.num_iterations = args.total_timesteps // args.batch_size
    run_name = f"{args.content}__{args.exp_name}__{args.seed}__{int(time.time())}"
    run_dir = os.path.join(args.runs_dir, run_name)
    if args.track:
        import wandb

        wandb.init(
            project=args.wandb_project_name,
            entity=args.wandb_entity,
            sync_tensorboard=True,
            config=vars(args),
            name=run_name,
            save_code=True,
        )
    writer = SummaryWriter(run_dir)
    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n%s" % ("\n".join([f"|{key}|{value}|" for key, value in vars(args).items()])),
    )
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=1)

    # TRY NOT TO MODIFY: seeding
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic
    #add mps
    if torch.cuda.is_available() and args.cuda:
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    # env setup: the content's MDP, rewarded with win rates measured by the main file
    archive = Archive(run_dir, content, args.opponent)
    evaluator = WinRateEvaluator(args, content, os.path.join(run_dir, "tmp"))
    envs = content.Env(args, evaluator, on_eval=archive.add)
    assert isinstance(envs.single_action_space, gym.spaces.Discrete), "only discrete action space is supported"

    agent = Agent(envs, args.hidden_size).to(device)
    optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5)
    if args.resume:
        agent.load_state_dict(torch.load(args.resume, map_location=device))
        optimizer_path = os.path.join(os.path.dirname(args.resume), "optimizer.pt")
        if os.path.exists(optimizer_path):
            optimizer.load_state_dict(torch.load(optimizer_path, map_location=device))
        print(f"continuing training from {args.resume}"
              + ("" if os.path.exists(optimizer_path) else " (no optimizer.pt next to it: optimizer starts fresh)"))

    # ALGO Logic: Storage setup
    obs = torch.zeros((args.num_steps, args.num_envs) + envs.single_observation_space.shape).to(device)
    actions = torch.zeros((args.num_steps, args.num_envs) + envs.single_action_space.shape).to(device)
    logprobs = torch.zeros((args.num_steps, args.num_envs)).to(device)
    rewards = torch.zeros((args.num_steps, args.num_envs)).to(device)
    dones = torch.zeros((args.num_steps, args.num_envs)).to(device)
    values = torch.zeros((args.num_steps, args.num_envs)).to(device)

    # TRY NOT TO MODIFY: start the game
    global_step = 0
    start_time = time.time()
    next_obs, _ = envs.reset(seed=args.seed)
    next_obs = torch.Tensor(next_obs).to(device)
    next_done = torch.zeros(args.num_envs).to(device)

    for iteration in range(1, args.num_iterations + 1):
        # Annealing the rate if instructed to do so.
        if args.anneal_lr:
            frac = 1.0 - (iteration - 1.0) / args.num_iterations
            lrnow = frac * args.learning_rate
            optimizer.param_groups[0]["lr"] = lrnow

        for step in range(0, args.num_steps):
            global_step += args.num_envs
            obs[step] = next_obs
            dones[step] = next_done

            # ALGO LOGIC: action logic
            with torch.no_grad():
                action, logprob, _, value = agent.get_action_and_value(next_obs)
                values[step] = value.flatten()
            actions[step] = action
            logprobs[step] = logprob

            # TRY NOT TO MODIFY: execute the game and log data.
            next_obs, reward, terminations, truncations, infos = envs.step(action.cpu().numpy())
            next_done = np.logical_or(terminations, truncations)
            rewards[step] = torch.tensor(reward).to(device).view(-1)
            next_obs, next_done = torch.Tensor(next_obs).to(device), torch.Tensor(next_done).to(device)

            if "eval" in infos:
                for name, value in infos["eval"].items():
                    writer.add_scalar(f"pcgrl/{name}", np.mean(value), global_step)
                writer.add_scalar("pcgrl/archive_bins", len(archive.best), global_step)
                writer.add_scalar("pcgrl/games_played", evaluator.games_played, global_step)
            if "final_info" in infos:
                for info in infos["final_info"]:
                    if info and "episode" in info:
                        extra = {k: v for k, v in info.items() if k != "episode"}
                        print(f"global_step={global_step}, episodic_return={info['episode']['r']:.3f}, "
                              + ", ".join(f"{k}={v:.2f}" for k, v in extra.items()))
                        writer.add_scalar("charts/episodic_return", info["episode"]["r"], global_step)
                        writer.add_scalar("charts/episodic_length", info["episode"]["l"], global_step)
                        for k, v in extra.items():
                            writer.add_scalar(f"episode/{k}", v, global_step)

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

        # Optimizing the policy and value network
        b_inds = np.arange(args.batch_size)
        clipfracs = []
        for epoch in range(args.update_epochs):
            np.random.shuffle(b_inds)
            for start in range(0, args.batch_size, args.minibatch_size):
                end = start + args.minibatch_size
                mb_inds = b_inds[start:end]

                _, newlogprob, entropy, newvalue = agent.get_action_and_value(b_obs[mb_inds], b_actions.long()[mb_inds])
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
                    v_clipped = b_values[mb_inds] + torch.clamp(
                        newvalue - b_values[mb_inds],
                        -args.clip_coef,
                        args.clip_coef,
                    )
                    v_loss_clipped = (v_clipped - b_returns[mb_inds]) ** 2
                    v_loss_max = torch.max(v_loss_unclipped, v_loss_clipped)
                    v_loss = 0.5 * v_loss_max.mean()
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

        # TRY NOT TO MODIFY: record rewards for plotting purposes
        writer.add_scalar("charts/learning_rate", optimizer.param_groups[0]["lr"], global_step)
        writer.add_scalar("losses/value_loss", v_loss.item(), global_step)
        writer.add_scalar("losses/policy_loss", pg_loss.item(), global_step)
        writer.add_scalar("losses/entropy", entropy_loss.item(), global_step)
        writer.add_scalar("losses/old_approx_kl", old_approx_kl.item(), global_step)
        writer.add_scalar("losses/approx_kl", approx_kl.item(), global_step)
        writer.add_scalar("losses/clipfrac", np.mean(clipfracs), global_step)
        writer.add_scalar("losses/explained_variance", explained_var, global_step)
        print("SPS:", int(global_step / (time.time() - start_time)))
        writer.add_scalar("charts/SPS", int(global_step / (time.time() - start_time)), global_step)
        torch.save(agent.state_dict(), os.path.join(run_dir, "agent.pt"))
        torch.save(optimizer.state_dict(), os.path.join(run_dir, "optimizer.pt"))  # for --resume

    envs.close()
    writer.close()
