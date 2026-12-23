"""Randomized topology generator for ARGUS network defense environment.

Generates variable network topologies for generalization testing of GNN vs MLP agents.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

import networkx as nx
import numpy as np

from env.graph import build_network, get_host
from env.models.host import Host, OSType, EdgeAttr
from env.models.subnet import SubnetID, SubnetSpec


@dataclass
class TopologyConfig:
    """Configuration for random topology generation."""
    min_hosts: int = 5
    max_hosts: int = 10
    min_subnets: int = 3
    max_subnets: int = 5
    seed: int | None = None
    ensure_connectivity: bool = True
    crown_jewel_subnet: str = "CROWN"
    entry_point_subnet: str = "DMZ"


@dataclass
class GeneratedTopology:
    """A generated network topology with metadata."""
    graph: nx.DiGraph
    num_hosts: int
    num_subnets: int
    crown_jewel_host: int
    entry_point_host: int
    adjacency: dict[int, list[int]]
    subnet_map: dict[int, str]
    specs: list[SubnetSpec]


def generate_random_topology(
    config: TopologyConfig | None = None,
) -> GeneratedTopology:
    """Generate a random network topology for generalization testing.

    Creates a variable network with:
    - Random number of subnets (3-5)
    - Random number of hosts per subnet (1-3)
    - Random inter-subnet connectivity
    - Designated entry point (DMZ) and crown jewel (CROWN) subnets
    - Deterministic generation via seed

    Args:
        config: TopologyConfig with generation parameters

    Returns:
        GeneratedTopology with graph and metadata
    """
    if config is None:
        config = TopologyConfig()

    rng = np.random.default_rng(config.seed)
    py_rng = random.Random(config.seed) if config.seed is not None else random

    # Define available subnet types
    subnet_types = [
        (SubnetID.DMZ, SubnetID.DMZ.value, ["22", "80", "443"], "linux", (1, 3), 0.7, (1, 5)),
        (SubnetID.USER_LAN, SubnetID.USER_LAN.value, ["80", "443", "3389"], "windows", (2, 4), 0.6, (1, 5)),
        (SubnetID.APP_TIER, SubnetID.APP_TIER.value, ["8080", "5432", "3306"], "linux", (2, 3), 0.8, (1, 5)),
        (SubnetID.CROWN, SubnetID.CROWN.value, ["5432"], "linux", (1, 1), 0.9, (5, 5)),
    ]

    # Always include DMZ and CROWN
    required_subnets = [SubnetID.DMZ, SubnetID.CROWN]
    optional_subnets = [SubnetID.USER_LAN, SubnetID.APP_TIER]

    # Determine number of subnets
    num_subnets = rng.integers(config.min_subnets, config.max_subnets + 1)
    selected_subnets = required_subnets[:]

    # Add optional subnets randomly
    num_optional = num_subnets - len(required_subnets)
    if num_optional > 0:
        additional = py_rng.sample(optional_subnets, min(num_optional, len(optional_subnets)))
        selected_subnets.extend(additional)

    # Shuffle to randomize order (but keep DMZ first, CROWN last for logical flow)
    middle_subnets = selected_subnets[1:-1] if len(selected_subnets) > 2 else []
    py_rng.shuffle(middle_subnets)
    selected_subnets = [selected_subnets[0]] + middle_subnets + [selected_subnets[-1]]

    # Create subnet specs with random host counts
    specs = []
    total_hosts = 0

    for index, subnet_id in enumerate(selected_subnets):
        # Find matching subnet type config
        type_config = next(t for t in subnet_types if t[0] == subnet_id)
        _, prefix, ports, os_str, host_range, patch, criticality = type_config

        # Special handling for CROWN - always 1 host
        if subnet_id == SubnetID.CROWN:
            host_count = 1
        else:
            host_count = rng.integers(host_range[0], host_range[1] + 1)

        # Leave room for one host in every subnet still to come, the crown jewel included
        still_to_come = len(selected_subnets) - index - 1
        host_count = max(1, min(host_count, config.max_hosts - total_hosts - still_to_come))

        # Assign VLAN tags
        vlan_map = {
            SubnetID.DMZ: 10,
            SubnetID.USER_LAN: 20,
            SubnetID.APP_TIER: 30,
            SubnetID.CROWN: 40,
        }

        spec = SubnetSpec(
            subnet_id=subnet_id,
            vlan_tag=vlan_map.get(subnet_id, 50),
            host_count=host_count,
            hostname_prefix=prefix,
            default_os=os_str,
            default_ports=ports,
            base_patch_level=patch,
            criticality_range=criticality,
        )
        specs.append(spec)
        total_hosts += host_count

    # Ensure minimum hosts
    while total_hosts < config.min_hosts:
        # Add hosts to non-CROWN subnets
        for spec in specs:
            if spec.subnet_id != SubnetID.CROWN and total_hosts < config.min_hosts:
                spec.host_count += 1
                total_hosts += 1

    # Build the network graph
    graph = build_network(specs=specs, seed=config.seed)

    # Map host IDs to subnets
    subnet_map = {}
    for node_id, data in graph.nodes(data=True):
        host: Host = data["host"]
        subnet_map[node_id] = host.subnet

        # Find crown jewel host (first host in CROWN subnet)
    crown_jewel_host = None
    for node_id, subnet in subnet_map.items():
        if subnet == SubnetID.CROWN.value:
            crown_jewel_host = node_id
            break

    # Find entry point host (first host in DMZ subnet)
    entry_point_host = None
    for node_id, subnet in subnet_map.items():
        if subnet == SubnetID.DMZ.value:
            entry_point_host = node_id
            break

    # Build adjacency dict
    adjacency = {}
    for node in graph.nodes():
        neighbors = list(graph.successors(node)) + list(graph.predecessors(node))
        adjacency[node] = list(set(neighbors))

    # Ensure connectivity if required
    if config.ensure_connectivity:
        # Add edges to ensure there's a path from entry to crown
        _ensure_connectivity(graph, entry_point_host, crown_jewel_host, rng)
        # Rebuild adjacency
        adjacency = {}
        for node in graph.nodes():
            neighbors = list(graph.successors(node)) + list(graph.predecessors(node))
            adjacency[node] = list(set(neighbors))

    return GeneratedTopology(
        graph=graph,
        num_hosts=total_hosts,
        num_subnets=len(specs),
        crown_jewel_host=crown_jewel_host,
        entry_point_host=entry_point_host,
        adjacency=adjacency,
        subnet_map=subnet_map,
        specs=specs,
    )


def _ensure_connectivity(
    graph: nx.DiGraph,
    entry_point: int,
    crown_jewel: int,
    rng: np.random.Generator,
) -> None:
    """Ensure there's a path from entry point to crown jewel."""
    try:
        # Check if path exists
        nx.shortest_path(graph, entry_point, crown_jewel)
    except nx.NetworkXNoPath:
        # Add a direct path through intermediate subnets
        # Find a path through the subnet hierarchy
        entry_host = get_host(graph, entry_point)
        crown_host = get_host(graph, crown_jewel)

        # Get all hosts by subnet
        hosts_by_subnet: dict[str, list[int]] = {}
        for node_id, data in graph.nodes(data=True):
            host: Host = data["host"]
            hosts_by_subnet.setdefault(host.subnet, []).append(node_id)

        # Create path: DMZ -> USER_LAN -> APP_TIER -> CROWN
        subnet_order = [
            subnet.value
            for subnet in (SubnetID.DMZ, SubnetID.USER_LAN, SubnetID.APP_TIER, SubnetID.CROWN)
        ]
        path = [entry_point]

        for subnet in subnet_order[1:]:
            if subnet in hosts_by_subnet:
                next_host = hosts_by_subnet[subnet][0]
                path.append(next_host)

        # Add edges along the path
        for i in range(len(path) - 1):
            src, dst = path[i], path[i + 1]
            if not graph.has_edge(src, dst):
                graph.add_edge(src, dst, attr=EdgeAttr(
                    latency_ms=5,
                    bandwidth="1gbps",
                    firewall_rules=["allow:all"],
                    is_monitored=False,
                    is_firewall=True,
                ))
            if not graph.has_edge(dst, src):
                graph.add_edge(dst, src, attr=EdgeAttr(
                    latency_ms=5,
                    bandwidth="1gbps",
                    firewall_rules=["allow:all"],
                    is_monitored=False,
                    is_firewall=True,
                ))


def generate_topology_suite(
    num_topologies: int = 10,
    base_seed: int = 42,
) -> list[GeneratedTopology]:
    """Generate a suite of diverse topologies for evaluation.

    Args:
        num_topologies: Number of topologies to generate
        base_seed: Base seed for reproducible generation

    Returns:
        List of GeneratedTopology objects
    """
    topologies = []
    for i in range(num_topologies):
        config = TopologyConfig(
            min_hosts=5,
            max_hosts=10,
            min_subnets=3,
            max_subnets=5,
            seed=base_seed + i * 1000,
        )
        topology = generate_random_topology(config)
        topologies.append(topology)
    return topologies


def topology_to_edge_index(topology: GeneratedTopology) -> list[list[int]]:
    """Convert topology adjacency to edge_index format for GNN.

    Args:
        topology: GeneratedTopology object

    Returns:
        Edge index as list of [source, target] pairs (undirected)
    """
    edges = []
    for src, neighbors in topology.adjacency.items():
        for dst in neighbors:
            edges.append([src, dst])
    return edges


if __name__ == "__main__":
    # Test generation
    print("Generating random topologies...")
    topologies = generate_topology_suite(num_topologies=5, base_seed=42)

    for i, topo in enumerate(topologies):
        print(f"\nTopology {i+1}:")
        print(f"  Hosts: {topo.num_hosts}, Subnets: {topo.num_subnets}")
        print(f"  Entry: {topo.entry_point_host} (DMZ), Crown: {topo.crown_jewel_host} (CROWN)")
        print(f"  Subnet map: {topo.subnet_map}")
        print(f"  Edges: {len(topo.graph.edges())}")
        print(f"  Adjacency: {topo.adjacency}")