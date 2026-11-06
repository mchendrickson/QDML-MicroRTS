"""The PCGRL generator network: an actor-critic over the generator env's observation (CleanRL ppo.py's Agent)."""
import numpy as np
import torch
import torch.nn as nn
from torch.distributions.categorical import Categorical


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


class Generator(nn.Module):
    """Separate actor and critic MLPs. The actor picks the next genome edit; the critic estimates the return.

    envs: anything with single_observation_space and single_action_space (e.g. ControllerGenVecEnv).
    """

    def __init__(self, envs, hidden_size=256):
        super().__init__()
        obs_dim = int(np.prod(envs.single_observation_space.shape))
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

    def get_action_and_value(self, x, action=None, mask=None):
        """mask: optional bool tensor (batch, num_actions); actions where it's False are never sampled (invalid
        action masking, as in CleanRL's ppo_gridnet / Gym-µRTS)."""
        logits = self.actor(x)
        if mask is not None:
            logits = torch.where(mask, logits, torch.tensor(-1e8, device=logits.device))
        probs = Categorical(logits=logits)
        if action is None:
            action = probs.sample()
        return action, probs.log_prob(action), probs.entropy(), self.critic(x)
