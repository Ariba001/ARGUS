"""GNN Encoder (GATv2) for ARGUS Network Defence Environment.

This module implements a Graph Attention Network (GATv2) encoder that processes
the network topology as a graph, replacing the MLP backbone in the PPO agent.
The GNN leverages the network's adjacency structure for better generalization
across different network topologies.

Features:
- GATv2Conv layers (PyTorch Geometric)
- Graph structure derived from network adjacency
- Node features = 4 dimensions per host (compromise, availability, alert, honeyfile)
- Global pooling for policy/value heads
- Deterministic behavior with seeded RNG
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv, global_mean_pool


class GATv2Encoder(nn.Module):
    """GATv2 encoder for network graph processing.

    The encoder processes the network as a graph where:
    - Nodes = hosts (5 nodes for original topology)
    - Edges = adjacency defined in network.py
    - Node features = 4-dimensional observation per host
    - Output = fixed-size graph embedding
    """

    def __init__(
        self,
        node_features: int = 4,
        hidden_dim: int = 128,
        num_layers: int = 3,
        heads: int = 4,
        dropout: float = 0.1,
        edge_index: list[list[int]] | None = None,
    ) -> None:
        """Initialize GATv2 encoder.

        Args:
            node_features: Input features per node (default 4: compromise, availability, alert, honeyfile)
            hidden_dim: Hidden dimension per layer
            num_layers: Number of GATv2 layers
            heads: Number of attention heads per layer
            dropout: Dropout rate
            edge_index: Graph edge indices as list of [source, target] pairs
        """
        super().__init__()

        self.node_features = node_features
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.heads = heads
        self.dropout = dropout

        # Default edge index for ARGUS 5-host network (undirected)
        if edge_index is None:
            # From env/network.py ADJACENCY:
            # 0: [1], 1: [0,2,3], 2: [1], 3: [1,4], 4: [3]
            edge_index = [
                [0, 1], [1, 0],  # Internet ↔ Firewall
                [1, 2], [2, 1],  # Firewall ↔ Workstation
                [1, 3], [3, 1],  # Firewall ↔ Server
                [3, 4], [4, 3],  # Server ↔ DB
            ]

        self.register_buffer('edge_index', torch.tensor(edge_index, dtype=torch.long).t().contiguous())

        # Input projection
        self.input_proj = nn.Linear(node_features, hidden_dim * heads)

        # GATv2 layers
        self.gat_layers = nn.ModuleList()
        for i in range(num_layers):
            in_dim = hidden_dim * heads if i > 0 else hidden_dim * heads
            out_dim = hidden_dim
            self.gat_layers.append(
                GATv2Conv(
                    in_channels=in_dim,
                    out_channels=out_dim,
                    heads=heads,
                    dropout=dropout,
                    add_self_loops=True,
                    edge_dim=None,
                )
            )

        # Output projection
        self.output_proj = nn.Linear(hidden_dim * heads, hidden_dim)

        # Layer normalization
        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(hidden_dim * heads) for _ in range(num_layers)
        ])

        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize weights."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=nn.init.calculate_gain('relu'))
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

    def forward(self, x: torch.Tensor, batch: torch.Tensor | None = None) -> torch.Tensor:
        """Forward pass through GATv2 encoder.

        Args:
            x: Node features of shape (num_nodes, node_features) or (batch_size, num_nodes, node_features)
            batch: Batch assignment for each node (optional, defaults to single graph)

        Returns:
            Graph embedding of shape (batch_size, hidden_dim) or (hidden_dim,)
        """
        # Handle batched input
        if x.dim() == 3:
            # Batched: (batch, nodes, features) -> (batch * nodes, features)
            batch_size, num_nodes, feat_dim = x.shape
            x = x.view(-1, feat_dim)

            # Create batch tensor for PyG
            if batch is None:
                batch = torch.arange(batch_size, device=x.device).repeat_interleave(num_nodes)

        # Input projection
        x = self.input_proj(x)
        x = F.relu(x)

        # GATv2 layers with residual connections
        for i, (gat, norm) in enumerate(zip(self.gat_layers, self.layer_norms)):
            x_res = x
            x = gat(x, self.edge_index.to(x.device))
            x = norm(x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)

            # Residual connection (skip connection)
            if i > 0:
                x = x + x_res

        # Output projection
        x = self.output_proj(x)

        # Global pooling to get graph embedding
        if batch is not None:
            # Batched case: pool each graph separately
            x = global_mean_pool(x, batch)
        else:
            # Single graph: mean pool all nodes
            x = x.mean(dim=0, keepdim=True)

        return x


class GNNActorCritic(nn.Module):
    """Actor-Critic network with GATv2 encoder.

    Replaces the MLPNetwork backbone with GATv2 encoder.
    """

    def __init__(
        self,
        obs_dim: int = 20,  # 5 hosts * 4 features
        action_dim: int = 31,  # NOOP + 6 actions * 5 hosts
        hidden_dim: int = 256,
        gnn_hidden_dim: int = 128,
        gnn_num_layers: int = 3,
        gnn_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim

        # GATv2 encoder
        self.encoder = GATv2Encoder(
            node_features=4,  # 4 features per host
            hidden_dim=gnn_hidden_dim,
            num_layers=gnn_num_layers,
            heads=gnn_heads,
            dropout=dropout,
        )

        # Policy head (outputs action logits)
        self.policy_head = nn.Linear(gnn_hidden_dim, action_dim)

        # Value head (outputs state value)
        self.value_head = nn.Linear(gnn_hidden_dim, 1)

        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize weights."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=nn.init.calculate_gain('relu'))
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

    def forward(
        self,
        obs: torch.Tensor,
        action_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            obs: Observation tensor of shape (batch, obs_dim)
            action_mask: Optional boolean mask of shape (batch, action_dim)

        Returns:
            logits: Action logits of shape (batch, action_dim)
            value: State value of shape (batch, 1)
        """
        # Reshape obs from (batch, 20) to (batch, 5, 4) for GNN
        batch_size = obs.shape[0]
        obs_reshaped = obs.view(batch_size, 5, 4)  # 5 hosts, 4 features each

        # Encode with GNN
        graph_emb = self.encoder(obs_reshaped)  # (batch, gnn_hidden_dim)

        # Policy and value heads
        logits = self.policy_head(graph_emb)
        value = self.value_head(graph_emb)

        # Apply action mask if provided
        if action_mask is not None:
            logits = logits.masked_fill(~action_mask, -1e8)

        return logits, value