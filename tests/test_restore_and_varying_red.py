"""Tests for restore completion, one-time detection rewards and the varying attacker."""

from __future__ import annotations

import numpy as np
import pytest

from env.enterprise_network import EnterpriseNetworkDefenceEnv
from env.flexible_network import FlexibleNetworkDefenceEnv
from env.models.host import AvailabilityStatus, CompromiseState
from env.network import ADJACENCY, FIREWALL, INTERNET, SERVER, NetworkDefenceEnv
from env.red_scripted import ATTACK_PATH, ATTACK_ROUTES

NOOP = 0


def _action(kind: int, host: int, num_hosts: int = 5) -> int:
    return 1 + kind * num_hosts + host


SCAN, HONEYFILE, ISOLATE, RESTORE = 1, 2, 4, 5


@pytest.mark.parametrize(
    "make_env", [NetworkDefenceEnv, FlexibleNetworkDefenceEnv, EnterpriseNetworkDefenceEnv]
)
def test_restore_completes_while_waiting(make_env) -> None:
    env = make_env(max_steps=30)
    env.reset(seed=0)
    n = env.observation_space.shape[0] // 4
    env.step(_action(ISOLATE, FIREWALL, n))  # Red never gets past the firewall
    env.step(_action(RESTORE, FIREWALL, n))
    host = env._hosts[FIREWALL]
    assert host.availability_status == AvailabilityStatus.DEGRADED
    for _ in range(4):
        env.step(NOOP)
    assert host.availability_status == AvailabilityStatus.ONLINE
    assert host.compromise_state == CompromiseState.CLEAN or env._red.current_host == FIREWALL


def test_restore_penalties_stop_and_isolation_interrupts() -> None:
    env = NetworkDefenceEnv(max_steps=30)
    env.reset(seed=0)
    env.step(_action(ISOLATE, SERVER))
    env.step(_action(RESTORE, INTERNET))
    for _ in range(5):
        env.step(NOOP)
    before = env._get_info()["reward_breakdown"]["restoration_downtime"]
    env.step(NOOP)
    assert env._get_info()["reward_breakdown"]["restoration_downtime"] == before

    env.reset(seed=0)
    env.step(_action(RESTORE, SERVER))
    env.step(_action(ISOLATE, SERVER))
    for _ in range(8):
        env.step(NOOP)
    assert env._hosts[SERVER].availability_status == AvailabilityStatus.ISOLATED


@pytest.mark.parametrize("kind", [SCAN, HONEYFILE])
def test_repeat_detection_is_rewarded_once(kind: int) -> None:
    env = NetworkDefenceEnv(max_steps=15)
    env.reset(seed=0)
    env.step(_action(ISOLATE, SERVER))
    for _ in range(10):
        env.step(_action(kind, INTERNET))
    earned = env._get_info()["reward_breakdown"]["detection_containment"]
    assert 0 < earned <= 20


def test_every_attack_step_is_an_edge() -> None:
    for path in [ATTACK_PATH, *ATTACK_ROUTES]:
        assert all(dst in ADJACENCY[src] for src, dst in zip(path, path[1:]))
    assert all(src in ADJACENCY[dst] for src in ADJACENCY for dst in ADJACENCY[src])


def _red_positions(env: NetworkDefenceEnv, seed: int | None) -> tuple[int, ...]:
    env.reset(seed=seed)
    positions = []
    done = False
    while not done:
        _, _, terminated, truncated, info = env.step(NOOP)
        positions.append(info["red_position"])
        done = terminated or truncated
    return tuple(positions)


def test_varying_red_varies_but_repeats_with_a_seed() -> None:
    env = NetworkDefenceEnv(attacker="varying")
    runs = [_red_positions(env, seed) for seed in range(60)]
    assert runs == [_red_positions(env, seed) for seed in range(60)]
    routes = {tuple(dict.fromkeys((0, *run))) for run in runs}
    assert routes == {tuple(route) for route in ATTACK_ROUTES}
    assert len(set(runs)) > len(ATTACK_ROUTES), "timing should vary too"
    assert all(run[-1] == 4 for run in runs), "undefended, every route reaches the DB"


def test_unseeded_resets_differ() -> None:
    env = NetworkDefenceEnv(attacker="varying")
    env.reset(seed=0)
    assert len({_red_positions(env, None) for _ in range(20)}) > 1


def test_progress_observation_only_appends() -> None:
    plain = NetworkDefenceEnv()
    extended = NetworkDefenceEnv(observe_progress=True)
    plain.reset(seed=0)
    extended.reset(seed=0)
    for action in (1 + FIREWALL, NOOP, NOOP):  # MONITOR(FIREWALL), then wait
        before, *_ = plain.step(action)
        after, *_ = extended.step(action)
        np.testing.assert_array_equal(after[:20], before)
    np.testing.assert_array_equal(after[20:25], [0, 1, 0, 0, 0])
    assert after[25] == pytest.approx(3 / 15)
    assert extended.observation_space.contains(after)
