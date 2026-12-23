"""Cleaning the host Red is on must throw Red out of it."""

import numpy as np
import pytest

from env.flexible_network import FlexibleNetworkDefenceEnv
from env.network import NetworkDefenceEnv
from env.red_scripted import ScriptedRed

KILL, RESTORE = 3, 5


def _advance(red: ScriptedRed, compromised: np.ndarray, steps: int) -> None:
    for _ in range(steps):
        red.act(compromised, np.zeros(5, dtype=int))


def test_red_falls_back_when_its_host_is_cleaned() -> None:
    red, compromised = ScriptedRed(), np.array([1, 0, 0, 0, 0])
    _advance(red, compromised, 4)
    assert red.current_host == 2
    compromised[2] = 0
    _advance(red, compromised, 1)
    assert red.evicted and red.current_host == 1
    _advance(red, compromised, 1)
    assert not red.evicted and red.current_host == 2  # It can attack again


def test_red_falls_back_past_hosts_already_cleaned() -> None:
    red, compromised = ScriptedRed(), np.array([1, 0, 0, 0, 0])
    _advance(red, compromised, 4)
    compromised[[1, 2]] = 0
    _advance(red, compromised, 1)
    assert red.current_host == 0


def test_cleaning_a_host_red_has_left_does_not_move_it() -> None:
    red, compromised = ScriptedRed(), np.array([1, 0, 0, 0, 0])
    _advance(red, compromised, 4)
    compromised[1] = 0
    _advance(red, compromised, 1)
    assert not red.evicted and red.current_host == 2


@pytest.mark.parametrize("make_env", [NetworkDefenceEnv, FlexibleNetworkDefenceEnv])
def test_kill_evicts_red_in_the_game(make_env) -> None:
    for seed in range(20):
        env = make_env(attacker="varying")
        _, info = env.reset(seed=seed)
        n = len(info["compromised"])
        entry = info["red_position"]
        while info["red_position"] == entry:
            _, _, _, _, info = env.step(0)
        taken = info["red_position"]
        env._blue.rng = np.random.default_rng(3)  # First roll is 0.09: the kill succeeds
        _, _, _, _, info = env.step(1 + KILL * n + taken)
        assert info["red_position"] == entry
        assert info["compromised"].sum() == 1


@pytest.mark.parametrize("make_env", [NetworkDefenceEnv, FlexibleNetworkDefenceEnv])
@pytest.mark.parametrize("kind", [KILL, RESTORE])
def test_the_entry_point_cannot_be_cleaned(make_env, kind: int) -> None:
    env = make_env()
    _, info = env.reset(seed=0)
    entry, n = info["red_position"], len(info["compromised"])
    action = 1 + kind * n + entry
    assert not env.get_action_mask()[action]
    for _ in range(6):
        _, _, _, _, info = env.step(action)
    assert info["compromised"][entry] == 1
