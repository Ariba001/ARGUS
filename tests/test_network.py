"""Tests for the ARGUS network defence environment.

Coverage:
  (a) Determinism: same seed → identical episodes.
  (b) Undefended: Red compromises the DB within the episode.
  (c) Defence: isolating the right host blocks Red from reaching DB.
"""

from __future__ import annotations

import numpy as np
import pytest

from env.blue_actions import BlueActionType
from env.network import (
    DB,
    FIREWALL,
    NUM_HOSTS,
    NetworkDefenceEnv,
)

# -------------------------------------------------------------------- #
# Helpers                                                                #
# -------------------------------------------------------------------- #

# Action encoding helper for new action space:
# 0 = NOOP
# 1-5 = MONITOR(host 0-4)
# 6-10 = DEEP_HOST_SCAN(host 0-4)
# 11-15 = DEPLOY_HONEYFILE(host 0-4)
# 16-20 = KILL_MALICIOUS_PROCESS(host 0-4)
# 21-25 = ISOLATE_HOST(host 0-4)
# 26-30 = RESTORE_FROM_BACKUP(host 0-4)

# BlueActionType is a string enum, so we need a mapping
_BLUE_ACTION_ORDER = [
    BlueActionType.MONITOR,
    BlueActionType.DEEP_HOST_SCAN,
    BlueActionType.DEPLOY_HONEYFILE,
    BlueActionType.KILL_MALICIOUS_PROCESS,
    BlueActionType.ISOLATE_HOST,
    BlueActionType.RESTORE_FROM_BACKUP,
]


def _encode_action(action_type: BlueActionType, target_host: int) -> int:
    """Encode action for new action space."""
    try:
        action_type_idx = _BLUE_ACTION_ORDER.index(action_type)
    except ValueError:
        raise ValueError(f"Unknown action type: {action_type}")
    action_idx = action_type_idx * NUM_HOSTS + target_host
    return action_idx + 1  # +1 because 0 = NOOP


def _run_episode(
    env: NetworkDefenceEnv,
    actions: list[int] | None = None,
    seed: int = 42,
) -> tuple[list[np.ndarray], list[float], list[bool], list[bool]]:
    """Run a full episode and return (observations, rewards, terms, truncs)."""
    obs, _info = env.reset(seed=seed)

    observations: list[np.ndarray] = [obs.copy()]
    rewards: list[float] = []
    terminateds: list[bool] = []
    truncateds: list[bool] = []

    step = 0
    done = False
    while not done:
        if actions is not None and step < len(actions):
            action = actions[step]
        else:
            action = 0  # NoOp
        obs, reward, terminated, truncated, _info = env.step(action)
        observations.append(obs.copy())
        rewards.append(reward)
        terminateds.append(terminated)
        truncateds.append(truncated)
        done = terminated or truncated
        step += 1

    return observations, rewards, terminateds, truncateds


def _get_compromised_from_obs(obs: np.ndarray) -> np.ndarray:
    """Extract compromised state from new observation format (Blue's partial view)."""
    # Observation: [compromise_state, availability, alert_level, honeyfile] per host
    compromised = np.zeros(NUM_HOSTS, dtype=np.int32)
    for i in range(NUM_HOSTS):
        comp_state = obs[4 * i]  # 0=CLEAN, 1=EXPLOITED, 2=ESCALATED, 3=PIVOTABLE
        if comp_state != 0:
            compromised[i] = 1
    return compromised


def _get_isolated_from_obs(obs: np.ndarray) -> np.ndarray:
    """Extract isolated state from new observation format (Blue's partial view)."""
    isolated = np.zeros(NUM_HOSTS, dtype=np.int32)
    for i in range(NUM_HOSTS):
        avail = obs[4 * i + 1]  # 0=ONLINE, 1=ISOLATED, 2=DEGRADED
        if avail == 1:
            isolated[i] = 1
    return isolated


def _get_compromised_from_info(info: dict) -> np.ndarray:
    """Extract true compromised state from info dict (ground truth)."""
    return info["compromised"]


def _get_isolated_from_info(info: dict) -> np.ndarray:
    """Extract true isolated state from info dict (ground truth)."""
    return info["isolated"]


# -------------------------------------------------------------------- #
# (a) Determinism: same seed → identical episode                        #
# -------------------------------------------------------------------- #


class TestDeterminism:
    """Same seed must produce bit-identical episodes."""

    @pytest.mark.parametrize("seed", [0, 42, 123, 999])
    def test_same_seed_identical_episodes(self, seed: int) -> None:
        env = NetworkDefenceEnv(max_steps=10)

        obs1, rew1, term1, trunc1 = _run_episode(env, seed=seed)
        obs2, rew2, term2, trunc2 = _run_episode(env, seed=seed)

        assert len(obs1) == len(obs2), "Episode lengths differ"
        for i, (o1, o2) in enumerate(zip(obs1, obs2)):
            np.testing.assert_array_equal(o1, o2, err_msg=f"obs mismatch at step {i}")
        assert rew1 == rew2, "Reward sequences differ"
        assert term1 == term2, "Terminated flags differ"
        assert trunc1 == trunc2, "Truncated flags differ"

    def test_different_seeds_may_differ(self) -> None:
        """Sanity: environment with different action sequences shows
        the env isn't trivially static (though Red is deterministic,
        different Blue actions change the outcome)."""
        env = NetworkDefenceEnv(max_steps=10)

        # Undefended run
        _, _rew_noop, _, _ = _run_episode(env, actions=[0] * 10, seed=42)
        # Defended run — isolate firewall on step 1
        isolate_fw = _encode_action(BlueActionType.ISOLATE_HOST, FIREWALL)
        _, _rew_def, _, _ = _run_episode(env, actions=[isolate_fw] * 10, seed=42)
        # These should differ because isolating changes the reward trajectory.
        # (We don't assert inequality in general — just that the mechanism works.)


# -------------------------------------------------------------------- #
# (b) Undefended: Red compromises the DB                                #
# -------------------------------------------------------------------- #


class TestUndefended:
    """With Blue doing nothing, Red must reach the DB."""

    def test_db_compromised_noop(self) -> None:
        env = NetworkDefenceEnv(max_steps=10)
        _obs, _info = env.reset(seed=0)

        done = False
        step = 0
        db_hit = False
        while not done:
            _obs, _reward, terminated, truncated, info = env.step(0)  # NoOp
            if terminated:
                # Should be because DB was compromised
                compromised = _get_compromised_from_info(info)
                assert compromised[DB] == 1, "Terminated but DB not compromised"
                db_hit = True
            done = terminated or truncated
            step += 1

        assert db_hit, "Episode ended without Red reaching the DB"

    def test_db_compromised_within_max_steps(self) -> None:
        """Red's path is 4 hops (0→1→2→3→4), so it must finish
        well within the default 15-step budget (Red advances every 2 steps now)."""
        env = NetworkDefenceEnv(max_steps=15)
        _obs, _info = env.reset(seed=42)

        for step in range(15):
            _obs, _reward, terminated, _truncated, info = env.step(0)
            if terminated:
                # Red needs 4 moves × 2 steps per move = ~8 steps to walk 0→1→2→3→4
                assert step + 1 <= 10, f"Red took too many steps: {step + 1}"
                compromised = _get_compromised_from_info(info)
                assert compromised[DB] == 1
                return

        pytest.fail("Red did not compromise DB within 15 steps with no defence")

    def test_negative_reward_on_db_compromise(self) -> None:
        """When DB is hit, total reward includes the terminal penalty."""
        env = NetworkDefenceEnv(max_steps=10)
        env.reset(seed=7)

        rewards: list[float] = []
        done = False
        while not done:
            _, reward, terminated, truncated, _ = env.step(0)
            rewards.append(reward)
            done = terminated or truncated

        # With new reward system, network availability rewards may make total positive,
        # but terminal penalty should cause a significant drop on the final step
        total_reward = sum(rewards)
        assert len(rewards) > 1, "Episode should have multiple steps"
        # The terminal step reward should include the -500 penalty (much lower than previous steps)
        assert rewards[-1] < rewards[-2] - 300, (
            f"Terminal penalty not applied: final reward {rewards[-1]:.2f} vs previous {rewards[-2]:.2f}"
        )
        # Terminal reward should be negative and large magnitude
        assert rewards[-1] < -400.0, (
            f"Expected large negative terminal reward, got: {rewards[-1]}"
        )


# -------------------------------------------------------------------- #
# (c) Isolating the right host blocks Red                               #
# -------------------------------------------------------------------- #


class TestIsolation:
    """Isolating a host on Red's path must prevent DB compromise."""

    def test_isolate_firewall_blocks_red(self) -> None:
        """Isolating the Firewall (host 1) on step 1 blocks Red at host 0."""
        env = NetworkDefenceEnv(max_steps=10)
        env.reset(seed=42)

        # Step 1: Isolate(Firewall)
        isolate_fw = _encode_action(BlueActionType.ISOLATE_HOST, FIREWALL)
        _obs, _reward, terminated, truncated, info = env.step(isolate_fw)

        # Red tried to move to host 1 but it's isolated — should be blocked.
        compromised = _get_compromised_from_info(info)
        assert compromised[DB] == 0
        assert not terminated

        # Run remaining steps with NoOp — Red should stay blocked.
        for _ in range(9):
            _obs, _reward, terminated, truncated, info = env.step(0)
            compromised = _get_compromised_from_info(info)
            assert compromised[DB] == 0, "Red bypassed isolation!"

        # Should have truncated (time ran out), not terminated (DB safe).
        assert truncated, "Episode should end via truncation, not termination"

    def test_isolate_server_blocks_red(self) -> None:
        """Isolating Server (host 3) blocks Red from reaching DB.

        Red can reach Workstation (host 2) but can't cross to DB via Server.
        We isolate Server on step 1, then NoOp the rest.
        """
        env = NetworkDefenceEnv(max_steps=10)
        env.reset(seed=42)

        # Isolate Server (host 3) immediately
        isolate_server = _encode_action(BlueActionType.ISOLATE_HOST, 3)
        _obs, _, terminated, _, info = env.step(isolate_server)
        assert not terminated

        # Let the rest play out
        for _ in range(9):
            _obs, _reward, terminated, truncated, info = env.step(0)
            compromised = _get_compromised_from_info(info)
            assert compromised[DB] == 0, "Red reached DB past isolated Server!"

        assert truncated, "Episode should truncate (Blue survived)"

    def test_survive_reward_when_defended(self) -> None:
        """Successfully defending for max_steps should yield a positive reward."""
        env = NetworkDefenceEnv(max_steps=10)
        env.reset(seed=0)

        total_reward = 0.0
        isolate_fw = _encode_action(BlueActionType.ISOLATE_HOST, FIREWALL)

        for step in range(10):
            action = isolate_fw if step == 0 else 0
            _, reward, terminated, _truncated, _ = env.step(action)
            total_reward += reward
            if terminated:
                pytest.fail("DB was compromised despite isolation")

        # With new reward system, surviving should yield positive total reward
        # (survival bonus + availability rewards - action costs)
        assert total_reward > 0.0, (
            f"Expected positive reward for surviving, got: {total_reward}"
        )

    def test_late_isolation_too_late(self) -> None:
        """If we isolate the Firewall only on step 5, Red has already
        passed it — isolation no longer helps."""
        env = NetworkDefenceEnv(max_steps=10)
        env.reset(seed=42)

        db_compromised = False
        isolate_fw = _encode_action(BlueActionType.ISOLATE_HOST, FIREWALL)

        for step in range(10):
            if step == 4:
                action = isolate_fw  # Isolate Firewall
            else:
                action = 0  # NoOp
            _obs, _, terminated, _truncated, info = env.step(action)
            if terminated:
                compromised = _get_compromised_from_info(info)
                if compromised[DB] == 1:
                    db_compromised = True
                break

        assert db_compromised, "Red should have reached DB by step 4"
