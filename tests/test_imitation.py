"""Tests for warm-starting the agent from a hand-written defender."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from agents.imitation import collect_demonstrations, imitate
from agents.ppo_agent import HoneyfileDefender, PPOAgent, PPOConfig, make_env


def test_returns_are_discounted_sums_of_later_rewards() -> None:
    env = make_env(PPOConfig())
    env.reset(seed=0)
    teacher = HoneyfileDefender()
    _, masks, actions, returns, _ = collect_demonstrations(env, teacher, 1, seed=0, gamma=0.5)
    assert masks[np.arange(len(actions)), actions].all(), "the teacher must play legal moves"

    obs, _ = env.reset(seed=0)
    rewards = []
    for _ in actions:
        obs, reward, *_ = env.step(teacher.select_action(obs))
        rewards.append(reward)
    expected = sum(reward * 0.5**i for i, reward in enumerate(rewards))
    assert returns[0] == pytest.approx(expected)
    assert returns[-1] == pytest.approx(rewards[-1])


def test_agent_learns_to_copy_the_teacher() -> None:
    torch.manual_seed(0)
    config = PPOConfig(device="cpu", attacker="varying", observe_progress=True)
    env = make_env(config)
    agent = PPOAgent(obs_dim=env.observation_space.shape[0], config=config)
    assert imitate(agent, env, HoneyfileDefender(), episodes=500, seed=0) > 0.9
