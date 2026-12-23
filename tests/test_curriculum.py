"""Tests for the curriculum script and the random networks it trains on."""

import subprocess
import sys
from pathlib import Path

import pytest

from agents.train_curriculum import DEFAULT_CURRICULUM, create_env_for_stage, parse_stage
from env.random_topology import TopologyConfig, generate_random_topology

ROOT = Path(__file__).parent.parent


def test_stage_names_choose_topology_attacker_and_size() -> None:
    stage = parse_stage("random_8_meander:300000")
    assert (stage.topology, stage.attacker, stage.num_hosts, stage.steps) == ("random", "meander", 8, 300000)


@pytest.mark.parametrize("num_hosts", range(5, 11))
def test_random_networks_have_the_requested_size_and_a_crown_jewel(num_hosts: int) -> None:
    for seed in range(60):
        topology = generate_random_topology(TopologyConfig(min_hosts=num_hosts, max_hosts=num_hosts, seed=seed))
        assert topology.num_hosts == topology.graph.number_of_nodes() == num_hosts
        assert topology.crown_jewel_host is not None


@pytest.mark.parametrize("stage", DEFAULT_CURRICULUM, ids=lambda stage: stage.name)
def test_every_default_stage_can_be_played(stage) -> None:
    env = create_env_for_stage(stage, seed=0, max_episode_steps=20)
    env.reset(seed=0)
    env.step(0)
    assert env.unwrapped.attacker == ("varying" if stage.attacker == "meander" else "scripted")


def test_curriculum_runs_across_network_sizes(tmp_path: Path) -> None:
    stages = ["original:64", "enterprise_meander:64", "random_8:64"]
    command = [sys.executable, "agents/train_curriculum.py", "--stages", *stages, "--eval-episodes", "1"]
    subprocess.run([*command, "--log-dir", str(tmp_path)], cwd=ROOT, check=True, capture_output=True)
    assert (tmp_path / "checkpoints" / "ppo_curriculum_final.pt").exists()
