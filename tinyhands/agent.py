"""Text-conditioned actor-critic.

Vision: a small CNN over the canvas plus CoordConv channels (x, y planes) and a
progress plane, so the network knows *where* it is drawing and *how many*
strokes it has left. Language: the prompt's CLIP text embedding modulates the
visual features through FiLM (feature-wise linear modulation), so a single
policy draws every training prompt. It accepts any text embedding, but it does
not generalise to words outside the training set (see README, Failure #2).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
from torch.distributions import Normal

from .renderer import ACTION_DIM


def layer_init(layer, std=math.sqrt(2), bias=0.0):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias)
    return layer


class Agent(nn.Module):
    def __init__(self, embed_dim: int, action_dim: int = ACTION_DIM, hidden: int = 256, init_logstd: float = -0.7):
        super().__init__()
        self.config = {"embed_dim": embed_dim, "action_dim": action_dim, "hidden": hidden}
        self.cnn = nn.Sequential(
            layer_init(nn.Conv2d(6, 32, 4, 2, 1)), nn.ReLU(),
            layer_init(nn.Conv2d(32, 64, 4, 2, 1)), nn.ReLU(),
            layer_init(nn.Conv2d(64, 64, 4, 2, 1)), nn.ReLU(),
            layer_init(nn.Conv2d(64, 128, 4, 2, 1)), nn.ReLU(),
            nn.AdaptiveAvgPool2d(4), nn.Flatten(),
            layer_init(nn.Linear(128 * 16, hidden)), nn.ReLU(),
        )
        self.text = nn.Sequential(nn.LayerNorm(embed_dim), layer_init(nn.Linear(embed_dim, hidden)), nn.ReLU())
        self.film = layer_init(nn.Linear(hidden, 2 * hidden), std=0.1)
        self.actor = nn.Sequential(
            layer_init(nn.Linear(hidden + 1, hidden)), nn.ReLU(),
            layer_init(nn.Linear(hidden, action_dim), std=0.01),
        )
        self.critic = nn.Sequential(
            layer_init(nn.Linear(hidden + 1, hidden)), nn.ReLU(),
            layer_init(nn.Linear(hidden, 1), std=1.0),
        )
        self.logstd = nn.Parameter(torch.full((action_dim,), init_logstd))

    def features(self, obs):
        canvas, progress = obs["canvas"], obs["progress"]
        B, _, H, W = canvas.shape
        ys = torch.linspace(-1, 1, H, device=canvas.device).view(1, 1, H, 1).expand(B, 1, H, W)
        xs = torch.linspace(-1, 1, W, device=canvas.device).view(1, 1, 1, W).expand(B, 1, H, W)
        prog = progress.view(B, 1, 1, 1).expand(B, 1, H, W)
        img = self.cnn(torch.cat([canvas * 2 - 1, xs, ys, prog], 1))
        gamma, beta = self.film(self.text(obs["prompt"])).chunk(2, -1)
        h = torch.relu(img * (1 + gamma) + beta)
        return torch.cat([h, progress], -1)

    def get_value(self, obs):
        return self.critic(self.features(obs)).squeeze(-1)

    def get_action_and_value(self, obs, action=None, deterministic=False):
        h = self.features(obs)
        mean = torch.tanh(self.actor(h))
        dist = Normal(mean, self.logstd.exp().expand_as(mean))
        if action is None:
            action = mean if deterministic else dist.sample()
        return action, dist.log_prob(action).sum(-1), dist.entropy().sum(-1), self.critic(h).squeeze(-1)

    @torch.no_grad()
    def act(self, obs, deterministic=True):
        return self.get_action_and_value(obs, deterministic=deterministic)[0]
