"""PPO Agent with MLP Policy for ARGUS Network Defence Environment.

This module implements a Proximal Policy Optimization (PPO) agent with MLP-based
policy and value networks for the ARGUS environment. The agent consumes the
defender's flat int32 observation vector (length 20) and produces actions
from the Discrete(31) action space while respecting legal action masks.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical

from agents.gnn_encoder import GNNActorCritic
from env.flexible_network import FlexibleNetworkDefenceEnv, TopologyConfig
from env.game_maps import CLASSIC, GameMap, map_collection
from env.graph_observation import BASE_SIZE, HISTORY_FEATURES, GraphObservation, ManyNetworks
from env.network import NetworkDefenceEnv
from env.red_scripted import ATTACK_ROUTES
from env.reward import load_reward_config

@dataclass
class PPOConfig:
    """Configuration for PPO training."""

    # Network architecture
    hidden_dim: int = 256
    num_layers: int = 2
    use_gnn: bool = False  # Use GNN encoder instead of MLP
    gnn_hidden_dim: int = 64
    gnn_num_layers: int = 3
    # Observe any network in one common layout, map included; use_gnn implies this
    graph_obs: bool = False

    # Remember evidence and learn to guess the attack; needs use_gnn and a designed attacker
    decode_attacks: bool = False
    decode_loss_coef: float = 0.2
    # Practise most on the designed attacks that currently win most
    focus_on_losses: bool = False

    # PPO hyperparameters
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.2
    value_loss_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5
    # Rewards are multiplied by this for learning only, so that returns span about 35.
    # Lower it when the loss penalty in configs/reward.yaml grows. Unscaled returns reach the
    # thousands, and their value loss drowns the policy gradient in the shared network.
    reward_scale: float = 0.0027

    # Training loop
    num_steps: int = 2048  # Steps per rollout
    num_epochs: int = 10   # Epochs per update
    minibatch_size: int = 64

    # Logging/checkpointing
    log_interval: int = 10
    checkpoint_interval: int = 100
    eval_interval: int = 50

    # Environment
    max_episode_steps: int = 15
    # Points for losing the crown jewel; None uses configs/reward.yaml
    loss_reward: float | None = None
    # "scripted" (fixed path), "varying", "designed" (route and tricks), or "new"
    # (designs kept out of training)
    attacker: str = "scripted"
    observe_progress: bool = False  # Also observe elapsed time and monitored hosts
    demo_episodes: int = 0  # HoneyfileDefender episodes to copy before PPO; 0 = none
    teacher: str = "HoneyfileReact"  # Baseline to copy; see make_baselines
    seed: int = 42

    # Device
    device: str = "auto"  # "auto", "cpu", "cuda"


class MLPNetwork(nn.Module):
    """MLP network for policy or value function.

    Args:
        input_dim: Input dimension (observation size = 20)
        output_dim: Output dimension (action size = 31 for policy, 1 for value)
        hidden_dim: Hidden layer dimension
        num_layers: Number of hidden layers
        activation: Activation function
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: int = 256,
        num_layers: int = 2,
        activation: nn.Module = nn.ReLU,
    ) -> None:
        super().__init__()

        layers = []
        prev_dim = input_dim

        for _ in range(num_layers):
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(activation())
            prev_dim = hidden_dim

        layers.append(nn.Linear(prev_dim, output_dim))

        self.network = nn.Sequential(*layers)

        # Initialize weights
        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize network weights using orthogonal initialization."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
                nn.init.constant_(module.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class ActorCritic(nn.Module):
    """Combined Actor-Critic network with shared backbone.

    The network shares lower layers and has separate heads for policy and value.
    Supports both MLP and GNN backbones.
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        num_layers: int = 2,
        use_gnn: bool = False,
        gnn_hidden_dim: int = 64,
        gnn_num_layers: int = 3,
        decode_attacks: bool = False,
    ) -> None:
        super().__init__()

        self.use_gnn = use_gnn
        self.obs_dim = obs_dim
        self.action_dim = action_dim

        if use_gnn:
            self.backbone = GNNActorCritic(gnn_hidden_dim, gnn_num_layers, decode_attacks)
            # No separate heads needed - GNNActorCritic includes them
            self.policy_head = None
            self.value_head = None
        else:
            # MLP backbone (original)
            backbone_layers = []
            prev_dim = obs_dim
            for _ in range(num_layers):
                backbone_layers.append(nn.Linear(prev_dim, hidden_dim))
                backbone_layers.append(nn.ReLU())
                prev_dim = hidden_dim

            self.backbone = nn.Sequential(*backbone_layers)

            # Policy head
            self.policy_head = nn.Linear(hidden_dim, action_dim)

            # Value head
            self.value_head = nn.Linear(hidden_dim, 1)

            # Initialize heads
            nn.init.orthogonal_(self.policy_head.weight, gain=0.01)
            nn.init.constant_(self.policy_head.bias, 0.0)
            nn.init.orthogonal_(self.value_head.weight, gain=1.0)
            nn.init.constant_(self.value_head.bias, 0.0)

    def forward(
        self,
        obs: torch.Tensor,
        action_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass returning logits and value.

        Args:
            obs: Observation tensor of shape (batch, obs_dim)
            action_mask: Optional boolean mask of shape (batch, action_dim)
                        True = legal action, False = illegal action

        Returns:
            logits: Action logits of shape (batch, action_dim)
            value: State value of shape (batch, 1)
        """
        if self.use_gnn:
            # GNNActorCritic.forward returns (logits, value) directly
            logits, value = self.backbone(obs, action_mask)
        else:
            # MLP path
            features = self.backbone(obs)
            logits = self.policy_head(features)
            value = self.value_head(features)

            # Apply action mask if provided
            if action_mask is not None:
                # Set illegal actions to large negative value
                logits = logits.masked_fill(~action_mask, -1e8)

        return logits, value

    def get_action(
        self,
        obs: torch.Tensor,
        action_mask: torch.Tensor | None = None,
        deterministic: bool = False
    ) -> tuple[int, torch.Tensor, torch.Tensor]:
        """Sample action from policy.

        Returns:
            action: Sampled action index
            log_prob: Log probability of the action
            value: State value estimate
        """
        logits, value = self.forward(obs, action_mask)

        if deterministic:
            action = logits.argmax(dim=-1)
            # Compute log_prob for the deterministic action
            dist = Categorical(logits=logits)
            log_prob = dist.log_prob(action)
        else:
            dist = Categorical(logits=logits)
            action = dist.sample()
            log_prob = dist.log_prob(action)

        return action.item(), log_prob, value.squeeze(-1)

    def evaluate_actions(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        action_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate log probs, entropy, and values for given actions.

        Returns:
            log_probs: Log probabilities of actions
            entropy: Entropy of the policy
            values: State values
        """
        logits, values = self.forward(obs, action_mask)
        dist = Categorical(logits=logits)
        log_probs = dist.log_prob(actions)
        entropy = dist.entropy()
        return log_probs, entropy, values.squeeze(-1)


@dataclass
class RolloutBuffer:
    """Buffer for storing rollout data for PPO updates."""

    obs: list[np.ndarray]
    actions: list[int]
    log_probs: list[float]
    rewards: list[float]
    values: list[float]
    dones: list[bool]
    action_masks: list[np.ndarray | None]
    attack_labels: list[np.ndarray]  # Only filled when decoding attacks

    def __init__(self) -> None:
        self.obs = []
        self.actions = []
        self.log_probs = []
        self.rewards = []
        self.values = []
        self.dones = []
        self.action_masks = []
        self.attack_labels = []

    def add(
        self,
        obs: np.ndarray,
        action: int,
        log_prob: float,
        reward: float,
        value: float,
        done: bool,
        action_mask: np.ndarray | None = None,
    ) -> None:
        self.obs.append(obs)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.values.append(value)
        self.dones.append(done)
        self.action_masks.append(action_mask)

    def clear(self) -> None:
        self.obs.clear()
        self.actions.clear()
        self.log_probs.clear()
        self.rewards.clear()
        self.values.clear()
        self.dones.clear()
        self.action_masks.clear()
        self.attack_labels.clear()

    def __len__(self) -> int:
        return len(self.obs)

    def to_tensors(self, device: torch.device) -> dict[str, torch.Tensor]:
        """Convert buffer to tensors for training."""
        return {
            "obs": torch.tensor(np.array(self.obs), dtype=torch.float32, device=device),
            "actions": torch.tensor(self.actions, dtype=torch.long, device=device),
            "log_probs": torch.tensor(self.log_probs, dtype=torch.float32, device=device),
            "rewards": torch.tensor(self.rewards, dtype=torch.float32, device=device),
            "values": torch.tensor(self.values, dtype=torch.float32, device=device),
            "dones": torch.tensor(self.dones, dtype=torch.float32, device=device),
            "action_masks": torch.tensor(
                np.array([m if m is not None else np.ones(31, dtype=bool) for m in self.action_masks]),
                dtype=torch.bool,
                device=device,
            ),
        }


def legal_action_mask(env: NetworkDefenceEnv) -> np.ndarray:
    """Return the environment's action mask, or all-legal if it has none."""
    if hasattr(env, "get_action_mask"):
        return env.get_action_mask()
    return np.ones(env.action_space.n, dtype=bool)


class PPOAgent:
    """PPO Agent for ARGUS Network Defence Environment."""

    def __init__(
        self,
        obs_dim: int = 20,
        action_dim: int = 31,
        config: PPOConfig | None = None,
    ) -> None:
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.config = config or PPOConfig()

        # Device setup
        if self.config.device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(self.config.device)

        # Network
        self.actor_critic = ActorCritic(
            obs_dim=obs_dim,
            action_dim=action_dim,
            hidden_dim=self.config.hidden_dim,
            num_layers=self.config.num_layers,
            use_gnn=self.config.use_gnn,
            gnn_hidden_dim=self.config.gnn_hidden_dim,
            gnn_num_layers=self.config.gnn_num_layers,
            decode_attacks=self.config.decode_attacks,
        ).to(self.device)

        # Optimizer
        self.optimizer = optim.Adam(
            self.actor_critic.parameters(),
            lr=self.config.learning_rate,
            eps=1e-5,
        )

        # Rollout buffer
        self.buffer = RolloutBuffer()

        # Training state
        self.global_step = 0
        self.episode_count = 0
        self.episode_rewards: list[float] = []
        self.episode_lengths: list[int] = []

        # Metrics tracking
        self.metrics: dict[str, list[float]] = {
            "policy_loss": [],
            "value_loss": [],
            "entropy": [],
            "total_loss": [],
            "approx_kl": [],
            "clip_fraction": [],
        }

    def get_action_mask(self, env: NetworkDefenceEnv) -> np.ndarray:
        """Get the environment's legal action mask.

        Returns:
            Boolean array of shape (action_dim,) where True = legal action
        """
        return legal_action_mask(env)

    def select_action(
        self,
        obs: np.ndarray,
        action_mask: np.ndarray | None = None,
        deterministic: bool = False,
    ) -> tuple[int, float, float]:
        """Select action using current policy.

        Args:
            obs: Observation array of shape (20,)
            action_mask: Optional legal action mask
            deterministic: Whether to use deterministic policy

        Returns:
            action: Selected action index
            log_prob: Log probability of action
            value: Value estimate
        """
        obs_tensor = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)

        if action_mask is not None:
            mask_tensor = torch.tensor(action_mask, dtype=torch.bool, device=self.device).unsqueeze(0)
        else:
            mask_tensor = None

        with torch.no_grad():
            action, log_prob, value = self.actor_critic.get_action(
                obs_tensor, mask_tensor, deterministic
            )

        return action, log_prob.item(), value.item()

    def store_transition(
        self,
        obs: np.ndarray,
        action: int,
        log_prob: float,
        reward: float,
        value: float,
        done: bool,
        action_mask: np.ndarray | None = None,
    ) -> None:
        """Store transition in rollout buffer."""
        self.buffer.add(obs, action, log_prob, reward, value, done, action_mask)
        self.global_step += 1

    def compute_gae(
        self,
        rewards: torch.Tensor,
        values: torch.Tensor,
        dones: torch.Tensor,
        next_value: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute Generalized Advantage Estimation (GAE).

        Returns:
            advantages: GAE advantages
            returns: Discounted returns (advantages + values)
        """
        advantages = torch.zeros_like(rewards)
        last_gae = 0.0

        # Extend values with next_value for computation
        values_extended = torch.cat([values, torch.tensor([next_value], device=self.device)])

        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_val = next_value
            else:
                next_val = values[t + 1].item()

            delta = rewards[t] + self.config.gamma * next_val * (1 - dones[t]) - values[t]
            last_gae = delta + self.config.gamma * self.config.gae_lambda * (1 - dones[t]) * last_gae
            advantages[t] = last_gae

        returns = advantages + values
        return advantages, returns

    def update(self, next_value: float = 0.0) -> dict[str, float]:
        """Perform PPO update on collected rollout.

        Args:
            next_value: Value estimate for the state after the last step

        Returns:
            Dictionary of training metrics
        """
        if len(self.buffer) == 0:
            return {}

        # Convert buffer to tensors
        data = self.buffer.to_tensors(self.device)
        labels = torch.tensor(np.array(self.buffer.attack_labels), dtype=torch.float32, device=self.device)

        # Compute advantages and returns
        advantages, returns = self.compute_gae(
            data["rewards"] * self.config.reward_scale, data["values"], data["dones"], next_value
        )

        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # PPO epochs
        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_entropy = 0.0
        total_approx_kl = 0.0
        total_clip_frac = 0.0
        num_updates = 0

        for _ in range(self.config.num_epochs):
            # Create minibatches
            indices = torch.randperm(len(self.buffer), device=self.device)

            for start in range(0, len(self.buffer), self.config.minibatch_size):
                end = min(start + self.config.minibatch_size, len(self.buffer))
                mb_indices = indices[start:end]

                mb_obs = data["obs"][mb_indices]
                mb_actions = data["actions"][mb_indices]
                mb_old_log_probs = data["log_probs"][mb_indices]
                mb_advantages = advantages[mb_indices]
                mb_returns = returns[mb_indices]
                mb_action_masks = data["action_masks"][mb_indices]

                # Evaluate current policy
                new_log_probs, entropy, new_values = self.actor_critic.evaluate_actions(
                    mb_obs, mb_actions, mb_action_masks
                )

                # Compute ratio
                ratio = torch.exp(new_log_probs - mb_old_log_probs)

                # Clipped surrogate objective
                surr1 = ratio * mb_advantages
                surr2 = torch.clamp(
                    ratio,
                    1 - self.config.clip_epsilon,
                    1 + self.config.clip_epsilon
                ) * mb_advantages
                policy_loss = -torch.min(surr1, surr2).mean()

                # Value loss
                value_loss = F.mse_loss(new_values, mb_returns)

                # Entropy bonus
                entropy_loss = -entropy.mean()

                # Total loss
                decode_loss = 0.0
                if self.config.decode_attacks:
                    decode_loss = self.actor_critic.backbone.decode_loss(mb_obs, labels[mb_indices])
                loss = (
                    policy_loss
                    + self.config.value_loss_coef * value_loss
                    + self.config.entropy_coef * entropy_loss
                    + self.config.decode_loss_coef * decode_loss
                )

                # Optimize
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    self.actor_critic.parameters(),
                    self.config.max_grad_norm
                )
                self.optimizer.step()

                # Track metrics
                with torch.no_grad():
                    approx_kl = ((ratio - 1) - (new_log_probs - mb_old_log_probs)).mean()
                    clip_frac = ((ratio - 1).abs() > self.config.clip_epsilon).float().mean()

                    total_policy_loss += policy_loss.item()
                    total_value_loss += value_loss.item()
                    total_entropy += entropy.mean().item()
                    total_approx_kl += approx_kl.item()
                    total_clip_frac += clip_frac.item()
                    num_updates += 1

        # Average metrics
        metrics = {
            "policy_loss": total_policy_loss / num_updates,
            "value_loss": total_value_loss / num_updates,
            "entropy": total_entropy / num_updates,
            "approx_kl": total_approx_kl / num_updates,
            "clip_fraction": total_clip_frac / num_updates,
        }

        # Clear buffer
        self.buffer.clear()

        # Store metrics
        for key, value in metrics.items():
            self.metrics[key].append(value)

        return metrics

    def save_checkpoint(self, path: str | Path) -> None:
        """Save model checkpoint."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        checkpoint = {
            "model_state_dict": self.actor_critic.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "config": self.config,
            "global_step": self.global_step,
            "episode_count": self.episode_count,
            "episode_rewards": self.episode_rewards,
            "episode_lengths": self.episode_lengths,
            "metrics": self.metrics,
        }

        torch.save(checkpoint, path)

    def load_checkpoint(self, path: str | Path) -> None:
        """Load model checkpoint."""
        # Use weights_only=False for compatibility with checkpoints containing PPOConfig
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)

        self.actor_critic.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.global_step = checkpoint.get("global_step", 0)
        self.episode_count = checkpoint.get("episode_count", 0)
        self.episode_rewards = checkpoint.get("episode_rewards", [])
        self.episode_lengths = checkpoint.get("episode_lengths", [])
        self.metrics = checkpoint.get("metrics", {
            "policy_loss": [],
            "value_loss": [],
            "entropy": [],
            "approx_kl": [],
            "clip_fraction": [],
        })

    def set_training_mode(self, training: bool = True) -> None:
        """Set training/eval mode."""
        self.actor_critic.train(training)

    def get_action_probabilities(
        self,
        obs: np.ndarray,
        action_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Get action probabilities for analysis."""
        obs_tensor = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)

        if action_mask is not None:
            mask_tensor = torch.tensor(action_mask, dtype=torch.bool, device=self.device).unsqueeze(0)
        else:
            mask_tensor = None

        with torch.no_grad():
            logits, _ = self.actor_critic.forward(obs_tensor, mask_tensor)
            probs = F.softmax(logits, dim=-1)

        return probs.squeeze(0).cpu().numpy()


# Random networks used for training on many maps; test on seeds outside this range
TRAINING_NETWORKS = range(100)


def make_env(
    config: PPOConfig | None = None,
    seed: int | None = None,
    topology: str | GameMap = "original",
    topology_seed: int = 42,
) -> NetworkDefenceEnv | FlexibleNetworkDefenceEnv | GraphObservation | ManyNetworks:
    """Create the environment for a topology.

    Args:
        config: Episode length, attacker and observation settings
        seed: Environment seed (defaults to ``config.seed``)
        topology: "original"/"5-host", "enterprise"/"7-host", "random", or "many": a
            different one of the ``TRAINING_NETWORKS`` random networks every episode, or
            "game": a different training map of the browser game, or one ``GameMap``
        topology_seed: Which random network to build, for ``topology="random"``
    """
    cfg = config or PPOConfig()
    env_seed = seed if seed is not None else cfg.seed
    graph_obs = cfg.graph_obs or cfg.use_gnn
    if topology == "game":
        # The original map comes up more often than each generated one
        maps = [CLASSIC] * 10 + map_collection()[0]
        return ManyNetworks([make_env(cfg, env_seed, game_map) for game_map in maps])
    if topology == "many":
        if not graph_obs:
            raise ValueError('topology="many" needs graph_obs or use_gnn: network sizes differ')
        return ManyNetworks(
            [make_env(cfg, env_seed, "random", network) for network in TRAINING_NETWORKS]
        )

    settings: dict[str, Any] = {
        "max_steps": cfg.max_episode_steps,
        "blue_seed": env_seed,
        "red_seed": env_seed + 1 if env_seed is not None else None,
        "attacker": cfg.attacker,
        "observe_progress": cfg.observe_progress or graph_obs,
    }
    if cfg.loss_reward is not None:
        settings["reward_config"] = replace(load_reward_config(), terminal_db_compromise=cfg.loss_reward)
    if isinstance(topology, GameMap):
        env = NetworkDefenceEnv(game_map=topology, **settings)
    elif topology in ("original", "5-host"):
        env = NetworkDefenceEnv(**settings)
    elif topology in ("enterprise", "7-host"):
        env = FlexibleNetworkDefenceEnv(topology="enterprise", **settings)
    elif topology == "random":
        env = FlexibleNetworkDefenceEnv(topology_config=TopologyConfig(seed=topology_seed), **settings)
    else:
        raise ValueError(f"Unknown topology: {topology}")
    return GraphObservation(env, history=cfg.decode_attacks) if graph_obs else env


def score_policy(
    choose_action: Callable[[np.ndarray, np.ndarray, dict], int],
    env: NetworkDefenceEnv,
    num_episodes: int,
    seed: int | None = None,
    on_reset: Callable[[], None] | None = None,
) -> dict[str, float]:
    """Play episodes and return the metrics shared by agents and baselines.

    Args:
        choose_action: Picks an action from (observation, legal-action mask, info)
        env: Environment to play in; a copy is used, so the caller's is untouched
        num_episodes: Number of episodes, seeded ``seed``, ``seed + 1``, ...
        seed: First episode seed, or None for random episodes
        on_reset: Called at the start of each episode

    Returns:
        - mean_reward, std_reward: Episode reward
        - crown_jewel_survival: Fraction of episodes where the crown jewel survives
        - mean_detection_time: Average step of the first alert
        - mean_containment_time: Average step when a compromised host is isolated
        - network_availability: Average fraction of hosts online at the end
    """
    env = copy.deepcopy(env)
    rewards, survived, detection_times, containment_times, availability = [], [], [], [], []

    for episode in range(num_episodes):
        obs, info = env.reset(seed=None if seed is None else seed + episode)
        num_hosts = len(info["compromised"])
        if on_reset is not None:
            on_reset()

        episode_reward = 0.0
        crown_lost = False
        first_detection = None
        first_containment = None
        step = 0
        done = False
        while not done:
            action = choose_action(obs, legal_action_mask(env), info)
            obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            step += 1
            done = terminated or truncated

            crown_lost = crown_lost or info["compromised"][env.crown_jewel_host] == 1
            if first_detection is None and any(obs[4 * h + 2] > 0 for h in range(num_hosts)):
                first_detection = step
            if first_containment is None and np.any(info["isolated"] & info["compromised"]):
                first_containment = step

        rewards.append(episode_reward)
        survived.append(0.0 if crown_lost else 1.0)
        availability.append(np.sum(info["availability"] == 0) / num_hosts)
        if first_detection is not None:
            detection_times.append(first_detection)
        if first_containment is not None:
            containment_times.append(first_containment)

    return {
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "crown_jewel_survival": float(np.mean(survived)),
        "mean_detection_time": float(np.mean(detection_times)) if detection_times else float("inf"),
        "mean_containment_time": float(np.mean(containment_times)) if containment_times else float("inf"),
        "network_availability": float(np.mean(availability)),
    }


def evaluate_agent(
    agent: PPOAgent,
    env: NetworkDefenceEnv,
    num_episodes: int = 10,
    deterministic: bool = True,
    seed: int | None = None,
) -> dict[str, float]:
    """Evaluate a trained agent; see :func:`score_policy` for the metrics."""
    return score_policy(
        lambda obs, mask, info: agent.select_action(obs, mask, deterministic)[0],
        env,
        num_episodes,
        seed,
    )


def hosts_by_distance(routes: list[list[int]]) -> dict[int, int]:
    """Map each host on an attack route to its fewest hops from the crown jewel."""
    distance: dict[int, int] = {}
    for route in routes:
        for hops, host in enumerate(reversed(route)):
            distance[host] = min(hops, distance.get(host, hops))
    return distance


class RandomDefender:
    """Random action baseline defender."""

    def __init__(self, action_dim: int = 31, seed: int = 42) -> None:
        self.action_dim = action_dim
        self.rng = np.random.default_rng(seed)

    def select_action(self, obs: np.ndarray, action_mask: np.ndarray | None = None) -> int:
        if action_mask is not None:
            legal_actions = np.where(action_mask)[0]
            return int(self.rng.choice(legal_actions))
        return int(self.rng.integers(0, self.action_dim))


class DoNothingDefender:
    """Do-nothing (NOOP only) baseline defender."""

    def select_action(self, obs: np.ndarray, action_mask: np.ndarray | None = None) -> int:
        return 0  # NOOP


class IsolateHostDefender:
    """Isolate one fixed host on step 1, then NOOP.

    This shows how much of an agent's score needs no learning at all.
    """

    def __init__(self, host: int, num_hosts: int = 5) -> None:
        self.action = 1 + 4 * num_hosts + host  # ISOLATE_HOST(host)
        self.step_count = 0

    def reset(self) -> None:
        self.step_count = 0

    def select_action(self, obs: np.ndarray, action_mask: np.ndarray | None = None) -> int:
        self.step_count += 1
        legal = action_mask is None or action_mask[self.action]
        return self.action if self.step_count == 1 and legal else 0


class HoneyfileDefender:
    """Hand-written defence that reacts to where Red is.

    Plant honeyfiles on the hosts Red can reach first, wait, then isolate the first
    host that looks compromised, preferring the one nearest the crown jewel.
    """

    def __init__(self, routes: list[list[int]] = ATTACK_ROUTES, num_hosts: int = 5) -> None:
        distance = hosts_by_distance(routes)
        entry, crown = routes[0][0], routes[0][-1]
        self.watched = sorted(set(distance) - {entry, crown}, key=lambda h: (distance[h], h))
        first_hops = {route[1] for route in routes}
        self.decoys = [host for host in self.watched if host in first_hops]
        self.last_line = [host for host in self.watched if distance[host] == 1]
        self.num_hosts = num_hosts

    def select_action(self, obs: np.ndarray, action_mask: np.ndarray | None = None) -> int:
        if any(obs[4 * host + 1] == 1 for host in self.watched):
            return 0  # Something is isolated already: hold
        for host in self.watched:
            isolate = 1 + 4 * self.num_hosts + host
            if obs[4 * host] != 0 and (action_mask is None or action_mask[isolate]):
                return isolate
        for host in self.decoys:
            if obs[4 * host + 3] == 0:
                return 1 + 2 * self.num_hosts + host  # DEPLOY_HONEYFILE
        return 0


class KillDefender(HoneyfileDefender):
    """Find Red with honeyfiles and throw it out, so every host stays online.

    Next to the crown jewel a failed kill could lose the game, so there it isolates.
    """

    def select_action(self, obs: np.ndarray, action_mask: np.ndarray | None = None) -> int:
        n = self.num_hosts
        for host in self.watched:
            if obs[4 * host] == 0 or obs[4 * host + 1] == 1:
                continue
            isolate, kill = 1 + 4 * n + host, 1 + 3 * n + host
            if host in self.last_line and (action_mask is None or action_mask[isolate]):
                return isolate
            return kill
        for host in self.decoys:
            if obs[4 * host + 3] == 0 and obs[4 * host + 1] != 1:
                return 1 + 2 * n + host  # DEPLOY_HONEYFILE
        return 0


class EvidenceDefender(KillDefender):
    """Kills Red where it appears, but isolates once kills miss or Red keeps coming back.

    It also monitors, because some attackers never touch a honeyfile. Needs the
    evidence history that ``GraphObservation(history=True)`` adds.
    """

    def select_action(self, obs: np.ndarray, action_mask: np.ndarray | None = None) -> int:
        n = self.num_hosts
        misses, found = obs[BASE_SIZE :: HISTORY_FEATURES] * 4, obs[BASE_SIZE + 1 :: HISTORY_FEATURES] * 4
        for host in self.watched:
            if obs[4 * host] == 0 or obs[4 * host + 1] == 1:
                continue
            kill, isolate = 1 + 3 * n + host, 1 + 4 * n + host
            kill_fails = misses[host] >= 2 or found[host] >= 3
            return isolate if host in self.last_line or kill_fails else kill
        reachable = [h for h in self.watched if obs[4 * h + 1] != 1]
        for host in reachable:
            if host in self.decoys and obs[4 * host + 3] == 0:
                return 1 + 2 * n + host  # DEPLOY_HONEYFILE
        for host in reachable:
            if obs[4 * n + 6 * host] == 0:
                return 1 + host  # MONITOR
        return 0


class CutOffDefender(HoneyfileDefender):
    """Isolate every host next to the crown jewel, and again if one comes back online.

    The simplest safe plan on any map: it needs no detection, but the hosts stop earning.
    """

    def select_action(self, obs: np.ndarray, action_mask: np.ndarray | None = None) -> int:
        for host in self.watched:
            if host in self.last_line and obs[4 * host + 1] == 0:
                return 1 + 4 * self.num_hosts + host  # ISOLATE_HOST
        return 0


class RuleBasedSOARDefender:
    """Rule-based SOAR (Security Orchestration, Automation and Response) defender.

    Implements a simple but reasonable defensive strategy:
    - Monitor all hosts continuously
    - Deploy honeyfiles on critical hosts
    - Scan when alerts detected
    - Kill process on confirmed compromise
    - Isolate if escalation detected
    - Restore from backup after isolation
    """

    def __init__(
        self, seed: int = 42, routes: list[list[int]] = ATTACK_ROUTES, num_hosts: int = 5
    ) -> None:
        # The three hosts nearest the crown jewel, starting with the crown jewel itself
        distance = hosts_by_distance(routes)
        self.critical_hosts = sorted(distance, key=lambda h: (distance[h], -h))[:3]
        self.num_hosts = num_hosts
        self.rng = np.random.default_rng(seed)
        self.host_states: dict[int, dict] = {}
        self.step_count = 0

    def reset(self) -> None:
        self.host_states = {}
        self.step_count = 0

    def select_action(
        self,
        obs: np.ndarray,
        action_mask: np.ndarray | None = None,
    ) -> int:
        self.step_count += 1
        n = self.num_hosts

        # Extract observations per host
        # obs format: [compromise_state, availability, alert_level, honeyfile] per host
        compromised_hosts = []
        alert_hosts = []
        honeyfile_hosts = []
        isolated_hosts = []

        for i in range(n):
            comp_state = obs[4 * i]
            availability = obs[4 * i + 1]
            alert_level = obs[4 * i + 2]
            honeyfile = obs[4 * i + 3]

            if comp_state != 0:  # Not CLEAN
                compromised_hosts.append(i)
            if alert_level > 0:
                alert_hosts.append(i)
            if honeyfile == 1:
                honeyfile_hosts.append(i)
            if availability == 1:  # ISOLATED
                isolated_hosts.append(i)

        # Priority 1: If a critical host is compromised and not isolated -> ISOLATE
        for host in self.critical_hosts[:2]:
            isolate = 1 + 4 * n + host
            legal = action_mask is None or action_mask[isolate]
            if legal and host in compromised_hosts and host not in isolated_hosts:
                return isolate

        # Priority 2: If any other host looks compromised -> KILL_PROCESS
        for host in compromised_hosts:
            kill = 1 + 3 * n + host
            if host not in isolated_hosts and (action_mask is None or action_mask[kill]):
                return kill

        # Priority 3: Deploy honeyfile on critical hosts if not present
        for host in self.critical_hosts:
            if host not in honeyfile_hosts and host not in isolated_hosts:
                return 1 + 2 * n + host  # DEPLOY_HONEYFILE

        # Priority 4: Deep scan on alerting hosts
        for host in alert_hosts:
            if host not in isolated_hosts:
                return 1 + n + host  # DEEP_HOST_SCAN

        # Priority 5: Monitor all non-isolated hosts (round-robin)
        non_isolated = [
            h
            for h in range(n)
            if h not in isolated_hosts and (action_mask is None or action_mask[1 + h])
        ]
        if non_isolated:
            host = non_isolated[self.step_count % len(non_isolated)]
            return 1 + host  # MONITOR

        # Default: NOOP
        return 0


def make_baselines(env: NetworkDefenceEnv, seed: int = 42) -> dict[str, Any]:
    """Create every baseline defender, fitted to the environment's hosts and routes."""
    routes, num_hosts = env.attack_routes, (int(env.action_space.n) - 1) // 6
    baselines: dict[str, Any] = {
        "Random": RandomDefender(action_dim=int(env.action_space.n), seed=seed),
        "DoNothing": DoNothingDefender(),
        "RuleBasedSOAR": RuleBasedSOARDefender(seed=seed, routes=routes, num_hosts=num_hosts),
    }
    distance = hosts_by_distance(routes)
    for host in sorted(set(distance) - {routes[0][0], env.crown_jewel_host}, reverse=True):
        name = env.get_host_name(host).capitalize()
        baselines[f"Isolate{name}"] = IsolateHostDefender(host, num_hosts)
    baselines["HoneyfileReact"] = HoneyfileDefender(routes, num_hosts)
    baselines["HoneyfileKill"] = KillDefender(routes, num_hosts)
    if getattr(env, "history", False):
        baselines["Evidence"] = EvidenceDefender(routes, num_hosts)
        baselines["CutOffDatabase"] = CutOffDefender(routes, num_hosts)
    return baselines


class TeacherForEveryMap:
    """One hand-written defender per map, using the one that fits the map being played."""

    def __init__(self, env: ManyNetworks, name: str) -> None:
        self.env = env
        self.defenders = {id(network): make_baselines(network)[name] for network in env.networks}

    def select_action(self, obs: np.ndarray, action_mask: np.ndarray | None = None) -> int:
        return self.defenders[id(self.env.current)].select_action(obs, action_mask)


def run_baseline_evaluation(
    env: NetworkDefenceEnv,
    num_episodes: int = 20,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Run evaluation for all baselines, on the same seeds as evaluate_agent.

    Returns:
        Dictionary with baseline names as keys and metrics as values.
    """
    results = {}
    for name, defender in make_baselines(env, seed).items():
        results[name] = score_policy(
            lambda obs, mask, info, d=defender: d.select_action(obs, mask),
            env,
            num_episodes,
            seed,
            on_reset=getattr(defender, "reset", None),
        )
    return results
