"""Tests that Red, scoring and baselines work on networks other than the 5-host one."""

import networkx as nx
import numpy as np
import pytest

pytest.importorskip("torch")

from agents.ppo_agent import PPOAgent, PPOConfig, evaluate_agent, make_env, run_baseline_evaluation
from env.random_topology import TopologyConfig, generate_random_topology


def _env(topology: str, topology_seed: int = 0, **config):
    return make_env(PPOConfig(device="cpu", **config), topology=topology, topology_seed=topology_seed)


def test_enterprise_is_the_seven_host_network() -> None:
    env = _env("enterprise")
    assert env.action_space.n == 1 + 6 * 7
    assert env.get_host_name(env.crown_jewel_host) == "crown-0"
    assert env.attack_routes == [[0, 4, 6], [0, 2, 4, 6]]


@pytest.mark.parametrize("attacker", ["scripted", "varying"])
@pytest.mark.parametrize("topology,seed", [("enterprise", 0), *(("random", s) for s in range(20))])
def test_undefended_red_takes_the_crown_jewel(topology: str, seed: int, attacker: str) -> None:
    env = _env(topology, seed, attacker=attacker)
    env.reset(seed=0)
    terminated = truncated = False
    while not (terminated or truncated):
        _, _, terminated, truncated, info = env.step(0)
    assert terminated
    assert info["compromised"][env.crown_jewel_host] == 1


def test_every_random_network_has_an_attack_route() -> None:
    for seed in range(200):
        net = generate_random_topology(TopologyConfig(seed=seed))
        assert nx.has_path(net.graph, net.entry_point_host, net.crown_jewel_host), seed


@pytest.mark.parametrize("topology", ["enterprise", "random"])
def test_scoring_works_with_extended_observations(topology: str) -> None:
    env = _env(topology, attacker="varying", observe_progress=True)
    obs, _ = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    agent = PPOAgent(obs.size, int(env.action_space.n), PPOConfig(device="cpu"))
    assert np.isfinite(evaluate_agent(agent, env, 2, seed=0)["mean_reward"])
    scores = run_baseline_evaluation(env, 20, seed=0)
    assert scores["DoNothing"]["crown_jewel_survival"] == 0
    assert scores["HoneyfileReact"]["crown_jewel_survival"] > 0.5
