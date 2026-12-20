"""Actor-critic networks and sync-free categorical sampling.

`torch.distributions.Categorical` validates arguments and allocates per call; at 1M envs
and tiny MLPs that overhead shows up, so sampling here is Gumbel-max plus log_softmax,
which never forces a host sync.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _layer(layer: nn.Module, std: float = math.sqrt(2), bias: float = 0.0) -> nn.Module:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias)
    return layer


class MLPActorCritic(nn.Module):
    """Separate 2x64 tanh actor and critic (the standard CleanRL CartPole setup)."""

    def __init__(self, obs_dim: int, num_actions: int, hidden: int = 64):
        super().__init__()
        self.actor = nn.Sequential(
            _layer(nn.Linear(obs_dim, hidden)), nn.Tanh(),
            _layer(nn.Linear(hidden, hidden)), nn.Tanh(),
            _layer(nn.Linear(hidden, num_actions), std=0.01),
        )
        self.critic = nn.Sequential(
            _layer(nn.Linear(obs_dim, hidden)), nn.Tanh(),
            _layer(nn.Linear(hidden, hidden)), nn.Tanh(),
            _layer(nn.Linear(hidden, 1), std=1.0),
        )

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.actor(obs), self.critic(obs).squeeze(-1)

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs).squeeze(-1)


class CNNActorCritic(nn.Module):
    """Small shared conv trunk for grid observations [B, C, N, N]."""

    def __init__(self, obs_shape: tuple[int, int, int], num_actions: int, hidden: int = 256):
        super().__init__()
        c, h, w = obs_shape
        self.trunk = nn.Sequential(
            _layer(nn.Conv2d(c, 32, 3, padding=1)), nn.ReLU(),
            _layer(nn.Conv2d(32, 64, 3, padding=1)), nn.ReLU(),
            nn.Flatten(),
            _layer(nn.Linear(64 * h * w, hidden)), nn.ReLU(),
        )
        self.pi = _layer(nn.Linear(hidden, num_actions), std=0.01)
        self.v = _layer(nn.Linear(hidden, 1), std=1.0)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.trunk(obs)
        return self.pi(z), self.v(z).squeeze(-1)

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.v(self.trunk(obs)).squeeze(-1)


def make_agent(obs_shape: tuple[int, ...], num_actions: int) -> nn.Module:
    if len(obs_shape) == 1:
        return MLPActorCritic(obs_shape[0], num_actions)
    return CNNActorCritic(obs_shape, num_actions)  # type: ignore[arg-type]


def sample(logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Gumbel-max sample. Returns (actions int64 [B], log_prob [B])."""
    u = torch.rand_like(logits).clamp_(min=1e-20)
    actions = (logits - torch.log(-torch.log(u))).argmax(dim=-1)
    logp = F.log_softmax(logits, dim=-1).gather(-1, actions.unsqueeze(-1)).squeeze(-1)
    return actions, logp


def log_prob_entropy(logits: torch.Tensor, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    logp_all = F.log_softmax(logits, dim=-1)
    logp = logp_all.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
    entropy = -(logp_all.exp() * logp_all).sum(-1)
    return logp, entropy
