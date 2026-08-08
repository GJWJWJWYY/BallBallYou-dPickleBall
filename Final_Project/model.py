"""IMPALA-style CNN actor-critic for dPickleBall signed mask stacks.

Implementation lineage and third-party license notices are recorded in the repository NOTICE.
"""

from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical


def layer_init(layer: nn.Module, std: float = np.sqrt(2), bias_const: float = 0.0) -> nn.Module:
    if isinstance(layer, (nn.Linear, nn.Conv2d)):
        nn.init.orthogonal_(layer.weight, std)
        if layer.bias is not None:
            nn.init.constant_(layer.bias, bias_const)
    return layer


class ResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv0 = layer_init(nn.Conv2d(channels, channels, kernel_size=3, padding=1))
        self.conv1 = layer_init(nn.Conv2d(channels, channels, kernel_size=3, padding=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = F.relu(x)
        x = self.conv0(x)
        x = F.relu(x)
        x = self.conv1(x)
        return x + residual


class ConvSequence(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = layer_init(nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1))
        self.res0 = ResidualBlock(out_channels)
        self.res1 = ResidualBlock(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = F.max_pool2d(x, kernel_size=3, stride=2, padding=1)
        x = self.res0(x)
        x = self.res1(x)
        return x


class ImpalaCNN(nn.Module):
    def __init__(
        self,
        input_shape: Sequence[int] = (32, 51, 131),
        channels: Sequence[int] = (32, 64, 64),
        hidden_dim: int = 512,
    ) -> None:
        super().__init__()
        in_channels = int(input_shape[0])
        layers = []
        for out_channels in channels:
            layers.append(ConvSequence(in_channels, int(out_channels)))
            in_channels = int(out_channels)
        self.conv = nn.Sequential(*layers)
        with torch.no_grad():
            sample = torch.zeros(1, *tuple(input_shape), dtype=torch.float32)
            out = self.conv(sample)
            flat_dim = int(np.prod(out.shape[1:]))
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.ReLU(),
            layer_init(nn.Linear(flat_dim, int(hidden_dim))),
            nn.ReLU(),
        )
        self.output_dim = int(hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.conv(x.float()))


class Agent(nn.Module):
    """Three-head MultiDiscrete actor with two critic heads."""

    def __init__(
        self,
        input_shape: Sequence[int] = (32, 51, 131),
        impala_channels: Sequence[int] = (32, 64, 64),
        hidden_dim: int = 512,
    ) -> None:
        super().__init__()
        self.input_shape = tuple(int(v) for v in input_shape)
        self.encoder = ImpalaCNN(self.input_shape, impala_channels, hidden_dim)
        self.actor = nn.ModuleList([layer_init(nn.Linear(hidden_dim, 3), std=0.01) for _ in range(3)])
        self.score_critic = layer_init(nn.Linear(hidden_dim, 1), std=1.0)
        self.shape_critic = layer_init(nn.Linear(hidden_dim, 1), std=1.0)

    def features(self, obs: torch.Tensor) -> torch.Tensor:
        if obs.ndim != 4:
            raise ValueError(f"Expected obs [B,C,H,W], got {obs.shape}")
        return self.encoder(obs)

    def forward(self, obs: torch.Tensor) -> Dict[str, torch.Tensor]:
        feat = self.features(obs)
        logits = torch.stack([head(feat) for head in self.actor], dim=1)
        return {
            "logits": logits,
            "score_value": self.score_critic(feat).squeeze(-1),
            "shape_value": self.shape_critic(feat).squeeze(-1),
        }

    @staticmethod
    def distribution(logits: torch.Tensor) -> Categorical:
        return Categorical(logits=logits.float())

    def get_value(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        out = self.forward(obs)
        return out["score_value"], out["shape_value"]

    def get_action_and_value(
        self,
        obs: torch.Tensor,
        action: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.forward(obs)
        dist = self.distribution(out["logits"])
        if action is None:
            if deterministic:
                action = out["logits"].argmax(dim=-1)
            else:
                action = dist.sample()
        action = action.long().clamp(0, 2)
        logprob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return action, logprob, entropy, out["score_value"], out["shape_value"]


def action_ce_loss(logits: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
    actions = actions.long().clamp(0, 2)
    return sum(F.cross_entropy(logits[:, dim].float(), actions[:, dim]) for dim in range(3)) / 3.0


def action_ce_loss_per_sample(logits: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
    """Per-sample mean cross-entropy over the three action heads. Shape [B]."""
    actions = actions.long().clamp(0, 2)
    losses = [F.cross_entropy(logits[:, dim].float(), actions[:, dim], reduction="none") for dim in range(3)]
    return torch.stack(losses, dim=0).mean(dim=0)


def categorical_kl(logits_p: torch.Tensor, logits_q: torch.Tensor) -> torch.Tensor:
    """KL(p || q) for MultiDiscrete logits [B, heads, classes], summed over heads. Shape [B]."""
    log_p = F.log_softmax(logits_p.float(), dim=-1)
    log_q = F.log_softmax(logits_q.float(), dim=-1)
    p = log_p.exp()
    return (p * (log_p - log_q)).sum(dim=-1).sum(dim=-1)


def count_parameters(model: nn.Module) -> int:
    return int(sum(parameter.numel() for parameter in model.parameters()))


def resolve_device(device: str = "auto") -> torch.device:
    if str(device) == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(str(device))
