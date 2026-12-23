"""Regression tests for containment, the containment bonus and evaluation."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("torch")

from agents.ppo_agent import PPOAgent, PPOConfig, evaluate_agent, run_baseline_evaluation
from env.network import DB, FIREWALL, INTERNET, SERVER, NetworkDefenceEnv
from env.red_scripted import ScriptedRed

ISOLATE = 21  # ISOLATE_HOST(host) = 21 + host


def _play(actions: dict[int, int], max_steps: int = 15) -> tuple[NetworkDefenceEnv, dict, bool]:
    """Play one episode, using NOOP on any step not listed in ``actions``."""
    env = NetworkDefenceEnv(max_steps=max_steps)
    env.reset(seed=0)
    for step in range(1, max_steps + 1):
        _, _, terminated, truncated, info = env.step(actions.get(step, 0))
        if terminated or truncated:
            break
    return env, info, terminated


@pytest.mark.parametrize(("host", "step"), [(FIREWALL, 3), (SERVER, 7)])
def test_isolating_host_red_is_on_contains_red(host: int, step: int) -> None:
    env, info, terminated = _play({step: ISOLATE + host})
    assert not terminated
    assert info["compromised"][host] == 1, "Red should already be on this host"
    assert info["compromised"][DB] == 0
    assert env._red.current_host == host


def test_isolating_the_internet_does_not_trap_red() -> None:
    _, info, terminated = _play({1: ISOLATE + INTERNET})
    assert terminated
    assert info["compromised"][DB] == 1


def test_info_reports_availability() -> None:
    _, info, _ = _play({1: ISOLATE + SERVER})
    np.testing.assert_array_equal(info["availability"], [0, 0, 0, 1, 0])


def test_red_waiting_is_not_blocked() -> None:
    red = ScriptedRed()
    nothing = np.zeros(5, dtype=int)
    red.act(nothing.copy(), nothing)  # Red only advances every second step
    assert red.current_host == 0
    assert not red.last_move_blocked


def test_containment_bonus_requires_a_blocked_move() -> None:
    env, _, _ = _play({}, max_steps=5)
    assert not env._red_contained_before_db
    env, _, _ = _play({1: ISOLATE + SERVER})
    assert env._red_contained_before_db


def test_agent_cannot_isolate_db() -> None:
    env = NetworkDefenceEnv()
    env.reset(seed=0)
    mask = PPOAgent(config=PPOConfig(device="cpu")).get_action_mask(env)
    assert not mask[ISOLATE + DB]
    assert mask[ISOLATE + SERVER]


def test_evaluation_leaves_training_env_untouched() -> None:
    env = NetworkDefenceEnv()
    env.reset(seed=0)
    env.step(0)
    before = env._get_obs()
    evaluate_agent(PPOAgent(config=PPOConfig(device="cpu")), env, num_episodes=2, seed=0)
    run_baseline_evaluation(env, num_episodes=2, seed=0)
    assert env._step_count == 1
    np.testing.assert_array_equal(env._get_obs(), before)
