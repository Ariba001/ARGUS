"""Graph neural network policy that works on a network of any size.

Every host is processed by the same weights, so what the agent learns about one host
applies to any host on any map. It has three stages:

1. Embed: turn each host's features into a vector.
2. Message passing: each host mixes in the average of its neighbours, repeatedly, so it
   learns about hosts further away with every round.
3. Heads: score six actions per host, plus NOOP and the state value for the whole map.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from env.graph_observation import HOST_FEATURES, MAX_HOSTS, NUM_ACTION_TYPES


class MessagePassing(nn.Module):
    """One round of neighbours telling each other what they know."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.own = nn.Linear(hidden_dim, hidden_dim)
        self.neighbours = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, hosts: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        degree = adjacency.sum(dim=-1, keepdim=True).clamp(min=1)
        messages = adjacency @ hosts / degree
        return self.norm(hosts + F.relu(self.own(hosts) + self.neighbours(messages)))


class GNNActorCritic(nn.Module):
    """Actor-critic over the observation built by ``GraphObservation``."""

    def __init__(self, hidden_dim: int = 64, num_layers: int = 3) -> None:
        super().__init__()
        self.embed = nn.Linear(HOST_FEATURES + 1, hidden_dim)  # +1 for elapsed time
        self.layers = nn.ModuleList(MessagePassing(hidden_dim) for _ in range(num_layers))
        # Each host is scored with a summary of the whole map beside it
        self.host_actions = nn.Sequential(
            nn.Linear(3 * hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, NUM_ACTION_TYPES)
        )
        self.noop = nn.Sequential(nn.Linear(2 * hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1))
        self.value = nn.Sequential(nn.Linear(2 * hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1))
        # Start close to a uniform policy, so early exploration is even
        for head in (self.host_actions, self.noop):
            nn.init.orthogonal_(head[-1].weight, gain=0.01)
            nn.init.zeros_(head[-1].bias)

    def forward(
        self, obs: torch.Tensor, action_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return action logits (batch, actions) and state values (batch, 1)."""
        batch, n = obs.shape[0], MAX_HOSTS
        status, details, adjacency, present, progress = obs.split(
            [4 * n, (HOST_FEATURES - 4) * n, n * n, n, 1], dim=-1
        )
        adjacency = adjacency.view(batch, n, n)
        present = present.unsqueeze(-1)
        features = torch.cat(
            [
                status.view(batch, n, 4),
                details.view(batch, n, HOST_FEATURES - 4),
                progress.unsqueeze(1).expand(batch, n, 1),
            ],
            dim=-1,
        )

        hosts = F.relu(self.embed(features))
        for layer in self.layers:
            hosts = layer(hosts, adjacency)

        # Summarise the real hosts only: the average, and the strongest signal
        average = (hosts * present).sum(dim=1) / present.sum(dim=1).clamp(min=1)
        strongest = hosts.masked_fill(present == 0, -1e8).amax(dim=1)
        summary = torch.cat([average, strongest], dim=-1)

        beside = summary.unsqueeze(1).expand(batch, n, summary.shape[-1])
        per_host = self.host_actions(torch.cat([hosts, beside], dim=-1))  # (batch, host, kind)
        # Action ids count through the hosts within each action kind
        logits = torch.cat([self.noop(summary), per_host.transpose(1, 2).flatten(1)], dim=-1)
        if action_mask is not None:
            logits = logits.masked_fill(~action_mask, -1e8)
        return logits, self.value(summary)
