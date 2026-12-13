"""NetworkX graph builder for the ARGUS enterprise network.

Constructs a deterministic directed graph from subnet specs.
Hosts are stored as node attributes; edges carry firewall/connectivity metadata.
"""

from __future__ import annotations

import networkx as nx
import numpy as np

from env.models.host import (
    EdgeAttr,
    Host,
    OSType,
)
from env.models.subnet import SubnetID, SubnetSpec, default_subnet_specs

# -------------------------------------------------------------------- #
# Inter-subnet connectivity rules                                       #
# -------------------------------------------------------------------- #

# Each tuple: (source_subnet, dest_subnet, firewall_rules, is_firewall)
# Edges are added in BOTH directions (DiGraph) unless noted otherwise.
_INTER_SUBNET_LINKS: list[tuple[SubnetID, SubnetID, list[str], bool]] = [
    (SubnetID.DMZ, SubnetID.USER_LAN, ["allow:443", "allow:80"], True),
    (SubnetID.DMZ, SubnetID.APP_TIER, ["allow:8080"], True),
    (SubnetID.USER_LAN, SubnetID.APP_TIER, ["allow:8080", "allow:5432"], True),
    (SubnetID.APP_TIER, SubnetID.CROWN, ["allow:5432"], True),
]


# -------------------------------------------------------------------- #
# Public API                                                             #
# -------------------------------------------------------------------- #


def build_network(
    specs: list[SubnetSpec] | None = None,
    seed: int = 0,
) -> nx.DiGraph:
    """Build the enterprise network as a NetworkX DiGraph.

    Args:
        specs: Subnet specifications. Defaults to the standard 4-subnet
               topology (7 hosts) from :func:`default_subnet_specs`.
        seed:  RNG seed for deterministic host attribute generation.

    Returns:
        A ``nx.DiGraph`` where each node key is a ``host_id`` (int) and
        node data contains a :class:`Host` instance under the ``"host"``
        key.  Edge data contains an :class:`EdgeAttr` instance under
        ``"attr"``.

    Raises:
        ValueError: If specs produce zero hosts or contain invalid data.
    """
    if specs is None:
        specs = default_subnet_specs()

    if not specs:
        raise ValueError("specs must be a non-empty list of SubnetSpec")

    rng = np.random.default_rng(seed)
    graph = nx.DiGraph()

    # ---- create hosts per subnet ---- #
    subnet_hosts: dict[SubnetID, list[int]] = {}
    host_id_counter = 0

    for spec in specs:
        host_ids: list[int] = []
        for i in range(spec.host_count):
            host = _make_host(host_id_counter, i, spec, rng)
            graph.add_node(host.host_id, host=host)
            host_ids.append(host.host_id)
            host_id_counter += 1
        subnet_hosts[spec.subnet_id] = host_ids

    # ---- intra-subnet edges (full mesh within each subnet) ---- #
    for spec in specs:
        ids = subnet_hosts[spec.subnet_id]
        for a in ids:
            for b in ids:
                if a != b:
                    attr = EdgeAttr(
                        latency_ms=1,
                        bandwidth="10gbps",
                        firewall_rules=[],
                        is_monitored=False,
                        is_firewall=False,
                    )
                    graph.add_edge(a, b, attr=attr)

    # ---- inter-subnet edges (gateway-to-gateway) ---- #
    for src_sub, dst_sub, fw_rules, is_fw in _INTER_SUBNET_LINKS:
        if src_sub not in subnet_hosts or dst_sub not in subnet_hosts:
            continue
        # Connect first host of each subnet (the "gateway" host)
        src_id = subnet_hosts[src_sub][0]
        dst_id = subnet_hosts[dst_sub][0]

        # Forward edge
        graph.add_edge(
            src_id,
            dst_id,
            attr=EdgeAttr(
                latency_ms=5,
                bandwidth="1gbps",
                firewall_rules=list(fw_rules),
                is_monitored=False,
                is_firewall=is_fw,
            ),
        )
        # Reverse edge (same rules, symmetric by default)
        graph.add_edge(
            dst_id,
            src_id,
            attr=EdgeAttr(
                latency_ms=5,
                bandwidth="1gbps",
                firewall_rules=list(fw_rules),
                is_monitored=False,
                is_firewall=is_fw,
            ),
        )

    return graph


def get_host(graph: nx.DiGraph, host_id: int) -> Host:
    """Retrieve the Host object for a given node.

    Raises:
        KeyError: If ``host_id`` is not in the graph.
    """
    if host_id not in graph.nodes:
        raise KeyError(f"host_id {host_id} not found in graph")
    return graph.nodes[host_id]["host"]


def get_edge_attr(graph: nx.DiGraph, src: int, dst: int) -> EdgeAttr:
    """Retrieve the EdgeAttr for a directed edge.

    Raises:
        KeyError: If the edge ``(src, dst)`` does not exist.
    """
    if not graph.has_edge(src, dst):
        raise KeyError(f"Edge ({src}, {dst}) not found in graph")
    return graph.edges[src, dst]["attr"]


def get_hosts_in_subnet(graph: nx.DiGraph, subnet: str) -> list[Host]:
    """Return all Host objects belonging to a subnet."""
    return [
        data["host"]
        for _, data in graph.nodes(data=True)
        if data["host"].subnet == subnet
    ]


def graph_summary(graph: nx.DiGraph) -> str:
    """Return a human-readable summary of the network graph."""
    lines: list[str] = []
    lines.append(
        f"Network: {graph.number_of_nodes()} hosts, {graph.number_of_edges()} edges"
    )
    lines.append("")

    # Group by subnet
    subnets: dict[str, list[Host]] = {}
    for _, data in graph.nodes(data=True):
        h: Host = data["host"]
        subnets.setdefault(h.subnet, []).append(h)

    for subnet_name in sorted(subnets):
        hosts = sorted(subnets[subnet_name], key=lambda h: h.host_id)
        lines.append(f"  Subnet: {subnet_name}")
        for h in hosts:
            lines.append(
                f"    [{h.host_id}] {h.hostname}  "
                f"os={h.os_type.value}  ports={h.open_ports}  "
                f"patch={h.patch_level:.2f}  crit={h.business_criticality}"
            )
    lines.append("")

    # Inter-subnet edges
    lines.append("  Inter-subnet edges:")
    seen: set[tuple[int, int]] = set()
    for u, v, data in graph.edges(data=True):
        attr: EdgeAttr = data["attr"]
        if attr.is_firewall and (u, v) not in seen:
            host_u = get_host(graph, u)
            host_v = get_host(graph, v)
            lines.append(
                f"    {host_u.hostname} ({host_u.subnet}) -> "
                f"{host_v.hostname} ({host_v.subnet})  "
                f"fw_rules={attr.firewall_rules}"
            )
            seen.add((u, v))

    return "\n".join(lines)


def build_branching_network(seed: int = 0) -> nx.DiGraph:
    """Build a branching network topology with 10 hosts (0-9) and min vertex cut >= 2.

    Varies host patch levels and edge latencies deterministically with seed.
    """
    rng = np.random.default_rng(seed)
    graph = nx.DiGraph()

    host_specs = [
        (0, "internet", "internet", [80], 0.9, 1),
        (1, "entry-1", "entry", [80, 443], 0.8, 2),
        (2, "entry-2", "entry", [80, 443], 0.8, 2),
        (3, "entry-3", "entry", [80, 443], 0.8, 2),
        (4, "middle-1", "middle", [8080], 0.7, 3),
        (5, "middle-2", "middle", [8080], 0.7, 3),
        (6, "gw-1", "gateway", [5432], 0.9, 4),
        (7, "gw-2", "gateway", [5432], 0.9, 4),
        (8, "gw-3", "gateway", [5432], 0.9, 4),
        (9, "db-crown", "crown", [5432], 0.95, 5),
    ]

    for hid, hname, subnet, ports, base_patch, crit in host_specs:
        jitter = rng.uniform(-0.15, 0.15)
        patch_level = float(np.clip(base_patch + jitter, 0.0, 1.0))
        host = Host(
            host_id=hid,
            hostname=hname,
            subnet=subnet,
            os_type=OSType.LINUX,
            open_ports=ports,
            patch_level=round(patch_level, 4),
            business_criticality=crit,
        )
        graph.add_node(hid, host=host)

    edge_list = []
    for entry in [1, 2, 3]:
        edge_list.append((0, entry))
        for mid in [4, 5]:
            edge_list.append((entry, mid))

    for mid in [4, 5]:
        for gw in [6, 7, 8]:
            edge_list.append((mid, gw))

    for gw in [6, 7, 8]:
        edge_list.append((gw, 9))

    for u, v in edge_list:
        latency = int(rng.integers(2, 11))
        attr = EdgeAttr(
            latency_ms=latency,
            bandwidth="1gbps",
            firewall_rules=["allow:all"],
            is_monitored=False,
            is_firewall=False,
        )
        graph.add_edge(u, v, attr=attr)
        graph.add_edge(v, u, attr=attr)

    return graph


# -------------------------------------------------------------------- #

# Internal helpers                                                       #
# -------------------------------------------------------------------- #


def _make_host(
    host_id: int,
    index_in_subnet: int,
    spec: SubnetSpec,
    rng: np.random.Generator,
) -> Host:
    """Create a single Host from a SubnetSpec with seeded randomness."""
    os_type = OSType(spec.default_os)
    hostname = f"{spec.hostname_prefix}-{index_in_subnet}"

    # Jitter patch level by ±0.1, clamped to [0, 1]
    jitter = rng.uniform(-0.1, 0.1)
    patch_level = float(np.clip(spec.base_patch_level + jitter, 0.0, 1.0))

    # Pick criticality uniformly from range
    lo, hi = spec.criticality_range
    criticality = int(rng.integers(lo, hi + 1))  # high is exclusive in numpy

    return Host(
        host_id=host_id,
        hostname=hostname,
        subnet=spec.subnet_id.value,
        os_type=os_type,
        open_ports=list(spec.default_ports),
        patch_level=round(patch_level, 4),
        business_criticality=criticality,
    )
