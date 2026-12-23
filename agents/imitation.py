"""Warm-start a PPO agent by copying a hand-written defender (behaviour cloning)."""

from __future__ import annotations

from typing import Protocol

import numpy as np
import torch
import torch.nn.functional as F

from agents.ppo_agent import PPOAgent, legal_action_mask
from env.network import NetworkDefenceEnv


class Teacher(Protocol):
    """Anything that picks an action from an observation and a legal-action mask."""

    def select_action(self, obs: np.ndarray, action_mask: np.ndarray | None = None) -> int: ...


def collect_demonstrations(
    env: NetworkDefenceEnv, teacher: Teacher, episodes: int, seed: int, gamma: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Play ``episodes`` with the teacher.

    Returns:
        Observations, action masks, the teacher's actions, the discounted return that
        followed each step, and attack labels (empty unless the env records history).
    """
    all_obs, masks, actions, returns, labels = [], [], [], [], []
    for episode in range(episodes):
        obs, _ = env.reset(seed=seed + episode)
        rewards: list[float] = []
        done = False
        while not done:
            mask = legal_action_mask(env)
            action = teacher.select_action(obs, mask)
            all_obs.append(obs)
            masks.append(mask)
            actions.append(action)
            if getattr(env, "history", False):
                labels.append(env.attack_label())
            obs, reward, terminated, truncated, _ = env.step(action)
            rewards.append(reward)
            done = terminated or truncated

        future = 0.0
        episode_returns = []
        for reward in reversed(rewards):
            future = reward + gamma * future
            episode_returns.append(future)
        returns.extend(reversed(episode_returns))
    return np.array(all_obs), np.array(masks), np.array(actions), np.array(returns), np.array(labels)


def imitate(
    agent: PPOAgent,
    env: NetworkDefenceEnv,
    teacher: Teacher,
    episodes: int,
    seed: int,
    epochs: int = 10,
) -> float:
    """Train the policy to copy the teacher and the value head to predict its returns.

    The value head matters: PPO judges actions against its predictions, so starting
    from a random one would quickly undo the copied policy.

    Returns:
        Fraction of demonstration steps where the agent now picks the teacher's action.
    """
    data = collect_demonstrations(env, teacher, episodes, seed, agent.config.gamma)
    obs = torch.tensor(data[0], dtype=torch.float32, device=agent.device)
    masks = torch.tensor(data[1], dtype=torch.bool, device=agent.device)
    actions = torch.tensor(data[2], dtype=torch.long, device=agent.device)
    returns = torch.tensor(data[3], dtype=torch.float32, device=agent.device)
    returns = returns * agent.config.reward_scale
    labels = torch.tensor(data[4], dtype=torch.float32, device=agent.device)

    for _ in range(epochs):
        for batch in torch.randperm(len(obs), device=agent.device).split(256):
            logits, values = agent.actor_critic(obs[batch], masks[batch])
            loss = F.cross_entropy(logits, actions[batch])
            loss = loss + agent.config.value_loss_coef * F.mse_loss(values.squeeze(-1), returns[batch])
            if agent.config.decode_attacks:
                decode_loss = agent.actor_critic.backbone.decode_loss(obs[batch], labels[batch])
                loss = loss + agent.config.decode_loss_coef * decode_loss
            agent.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                agent.actor_critic.parameters(), agent.config.max_grad_norm
            )
            agent.optimizer.step()

    with torch.no_grad():
        logits, _ = agent.actor_critic(obs, masks)
    return float((logits.argmax(dim=-1) == actions).float().mean())
