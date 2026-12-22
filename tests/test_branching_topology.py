"""Tests for branching topology generator, seed variation, connectivity, and action masking."""

import pytest
import networkx as nx
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from env.graph import build_branching_network
from env.network import NetworkDefenceEnv


@pytest.mark.parametrize("seed", list(range(20)) + list(range(100, 110)))
def test_branching_topology_connectivity(seed):
    """Verify exact node connectivity >= 2 for train and held-out seeds."""
    g = build_branching_network(seed=seed)
    assert 9 in g.nodes
    assert 0 in g.nodes
    connectivity = nx.node_connectivity(g, 0, 9)
    assert connectivity >= 2, f"Seed {seed} connectivity {connectivity} < 2"


def test_topology_seed_variation():
    """Verify that build_branching_network varies with seed."""
    g0 = build_branching_network(seed=0)
    g1 = build_branching_network(seed=1)

    # Check that patch levels or latencies differ between seed 0 and 1
    patch_0 = g0.nodes[1]["host"].patch_level
    patch_1 = g1.nodes[1]["host"].patch_level
    lat_0 = g0.edges[0, 1]["attr"].latency_ms
    lat_1 = g1.edges[0, 1]["attr"].latency_ms

    # At least one attribute should vary across seeds
    assert (patch_0 != patch_1) or (lat_0 != lat_1), "Topology attributes must vary with seed"


def test_db_isolation_masked_out():
    """Verify that isolating the DB (host 4, business_criticality=5) is masked out (illegal action)."""
    env = NetworkDefenceEnv(max_steps=100)
    obs, info = env.reset(seed=0)
    action_mask = env.get_action_mask()

    # In NetworkDefenceEnv (5-host topology):
    # Host 4 is the DB with business_criticality=5 (crown jewel)
    # ISOLATE_HOST is action type index 4
    # Action encoding: 1 + action_type_idx * NUM_HOSTS + target_host
    # Action ID = 1 + 4 * 5 + 4 = 25
    db_isolate_action = 1 + 4 * 5 + 4  # 25 (isolate host 4)
    assert db_isolate_action < len(action_mask)
    assert not action_mask[db_isolate_action], "Isolating DB (host 4, crown jewel) must be masked out as illegal"
    env.close()
