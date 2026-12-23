"""Tests for the shared observation layout and the graph network."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from agents.ppo_agent import PPOAgent, PPOConfig, evaluate_agent, make_env
from env.graph_observation import HOST_FEATURES, MAX_HOSTS, NUM_ACTION_TYPES

GNN = PPOConfig(device="cpu", use_gnn=True, attacker="varying")


def _agent(env) -> PPOAgent:
    torch.manual_seed(0)
    return PPOAgent(env.observation_space.shape[0], int(env.action_space.n), GNN)


@pytest.mark.parametrize("topology", ["original", "enterprise", "random", "many"])
def test_one_agent_plays_every_network(topology: str) -> None:
    env = make_env(GNN, topology=topology, topology_seed=1)
    obs, _ = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    assert np.isfinite(evaluate_agent(_agent(env), env, 3, seed=0)["mean_reward"])


@pytest.mark.parametrize("topology", ["original", "enterprise"])
def test_padding_does_not_change_the_game(topology: str) -> None:
    plain = make_env(PPOConfig(attacker="varying"), topology=topology)
    padded = make_env(GNN, topology=topology)
    n = padded.num_hosts
    plain.reset(seed=3)
    padded.reset(seed=3)
    for kind, host in [(2, 1), (1, 2), (4, 2), (0, 0)]:
        before, reward, *_ = plain.step(1 + kind * n + host)
        after, padded_reward, *_ = padded.step(1 + kind * MAX_HOSTS + host)
        assert reward == padded_reward
        np.testing.assert_array_equal(after[: 4 * n], before)
        assert plain.get_action_mask().sum() == padded.get_action_mask().sum()


def test_renumbering_hosts_renumbers_the_actions() -> None:
    """The network must depend on the map, never on which number a host happens to have."""
    env = make_env(GNN, topology="random", topology_seed=1)  # Uses all ten host slots
    obs, _ = env.reset(seed=0)
    obs, *_ = env.step(1 + 2 * MAX_HOSTS + 3)
    n, extra = MAX_HOSTS, HOST_FEATURES - 4
    order = np.random.default_rng(0).permutation(n)
    status, details, adjacency, rest = np.split(obs, [4 * n, 4 * n + extra * n, 4 * n + extra * n + n * n])
    shuffled = np.concatenate([
        status.reshape(n, 4)[order].ravel(),
        details.reshape(n, extra)[order].ravel(),
        adjacency.reshape(n, n)[np.ix_(order, order)].ravel(),
        rest,
    ])
    network = _agent(env).actor_critic
    with torch.no_grad():
        logits, value = network(torch.tensor(obs)[None])
        new_logits, new_value = network(torch.tensor(shuffled)[None])
    torch.testing.assert_close(value, new_value)
    torch.testing.assert_close(logits[0, 0], new_logits[0, 0])
    by_kind = logits[0, 1:].view(NUM_ACTION_TYPES, n)
    torch.testing.assert_close(by_kind[:, order], new_logits[0, 1:].view(NUM_ACTION_TYPES, n))


def test_many_networks_changes_map_and_repeats_with_a_seed() -> None:
    env = make_env(GNN, topology="many")

    def network_for(seed: int) -> int:
        env.reset(seed=seed)
        return env.networks.index(env.current)

    picks = [network_for(seed) for seed in range(20)]
    assert len(set(picks)) > 5
    assert picks == [network_for(seed) for seed in range(20)]
