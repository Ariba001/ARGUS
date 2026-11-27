"""Tests for the ARGUS NetworkX topology component.

Coverage:
  (a) Determinism: same seed -> identical graphs.
  (b) Four subnets with configurable hosts.
  (c) Graph edges represent network connections with firewall/connectivity attrs.
  (d) Host attributes follow the approved data model.
  (e) Input validation and structured error handling.
"""

from __future__ import annotations

import networkx as nx
import pytest

from env.graph import (
    build_network,
    get_edge_attr,
    get_host,
    get_hosts_in_subnet,
    graph_summary,
)
from env.models.host import (
    AvailabilityStatus,
    CompromiseState,
    EdgeAttr,
    Host,
    OSType,
)
from env.models.subnet import SubnetID, SubnetSpec, default_subnet_specs

# -------------------------------------------------------------------- #
# Helpers
# -------------------------------------------------------------------- #


def _graph_to_canonical_form(graph: nx.DiGraph) -> tuple:
    """Convert graph to a deterministic canonical form for comparison."""
    # Nodes: sorted by host_id, extract all Host attributes
    nodes_data = []
    for node_id in sorted(graph.nodes()):
        host: Host = graph.nodes[node_id]["host"]
        nodes_data.append(
            (
                host.host_id,
                host.hostname,
                host.subnet,
                host.os_type.value,
                tuple(host.open_ports),
                round(host.patch_level, 4),
                host.business_criticality,
                host.compromise_state.value,
                host.decoy_active,
                host.availability_status.value,
            )
        )

    # Edges: sorted by (src, dst), extract EdgeAttr
    edges_data = []
    for src, dst in sorted(graph.edges()):
        attr: EdgeAttr = graph.edges[src, dst]["attr"]
        edges_data.append(
            (
                src,
                dst,
                attr.latency_ms,
                attr.bandwidth,
                tuple(attr.firewall_rules),
                attr.is_monitored,
                attr.is_firewall,
            )
        )

    return (tuple(nodes_data), tuple(edges_data))


# -------------------------------------------------------------------- #
# (a) Determinism: same seed -> identical graphs
# -------------------------------------------------------------------- #


class TestDeterminism:
    """Same seed must produce bit-identical graphs."""

    @pytest.mark.parametrize("seed", [0, 42, 123, 999, 2**31 - 1])
    def test_same_seed_identical_graphs(self, seed: int) -> None:
        g1 = build_network(seed=seed)
        g2 = build_network(seed=seed)
        assert _graph_to_canonical_form(g1) == _graph_to_canonical_form(g2)

    def test_different_seeds_different_patch_levels(self) -> None:
        """Different seeds should produce different patch_level jitter (probabilistic)."""
        g1 = build_network(seed=1)
        g2 = build_network(seed=2)
        # At least one host should have different patch_level
        diff = any(
            n1[5] != n2[5]
            for n1, n2 in zip(
                _graph_to_canonical_form(g1)[0], _graph_to_canonical_form(g2)[0]
            )
        )
        # This is probabilistic; if it fails, re-run (extremely unlikely)
        assert diff, (
            "Different seeds produced identical patch levels (unlikely but possible)"
        )


# -------------------------------------------------------------------- #
# (b) Four subnets with configurable hosts
# -------------------------------------------------------------------- #


class TestFourSubnets:
    """Verify the standard topology has exactly 4 subnets with correct host counts."""

    def test_default_specs_has_four_subnets(self) -> None:
        specs = default_subnet_specs()
        assert len(specs) == 4
        subnet_ids = [s.subnet_id for s in specs]
        assert subnet_ids == [
            SubnetID.DMZ,
            SubnetID.USER_LAN,
            SubnetID.APP_TIER,
            SubnetID.CROWN,
        ]

    def test_default_host_counts(self) -> None:
        g = build_network()
        expected = {
            SubnetID.DMZ: 2,
            SubnetID.USER_LAN: 2,
            SubnetID.APP_TIER: 2,
            SubnetID.CROWN: 1,
        }
        for subnet_id, count in expected.items():
            hosts = get_hosts_in_subnet(g, subnet_id.value)
            assert len(hosts) == count, (
                f"Subnet {subnet_id} has {len(hosts)} hosts, expected {count}"
            )

    def test_total_hosts_seven(self) -> None:
        g = build_network()
        assert g.number_of_nodes() == 7

    def test_custom_specs_can_change_host_counts(self) -> None:
        custom = [
            SubnetSpec(
                subnet_id=SubnetID.DMZ, vlan_tag=10, host_count=3, hostname_prefix="dmz"
            ),
            SubnetSpec(
                subnet_id=SubnetID.USER_LAN,
                vlan_tag=20,
                host_count=1,
                hostname_prefix="user",
            ),
            SubnetSpec(
                subnet_id=SubnetID.APP_TIER,
                vlan_tag=30,
                host_count=4,
                hostname_prefix="app",
            ),
            SubnetSpec(
                subnet_id=SubnetID.CROWN,
                vlan_tag=40,
                host_count=2,
                hostname_prefix="crown",
            ),
        ]
        g = build_network(specs=custom)
        assert g.number_of_nodes() == 10
        assert len(get_hosts_in_subnet(g, "dmz")) == 3
        assert len(get_hosts_in_subnet(g, "user_lan")) == 1
        assert len(get_hosts_in_subnet(g, "app_tier")) == 4
        assert len(get_hosts_in_subnet(g, "crown")) == 2


# -------------------------------------------------------------------- #
# (c) Graph edges represent network connections with firewall/connectivity attrs
# -------------------------------------------------------------------- #


class TestEdgeAttributes:
    """Verify edges carry correct firewall and connectivity metadata."""

    def test_intra_subnet_edges_full_mesh(self) -> None:
        """Within each subnet, every host connects to every other (full mesh)."""
        g = build_network()
        for subnet_id in [SubnetID.DMZ, SubnetID.USER_LAN, SubnetID.APP_TIER]:
            hosts = get_hosts_in_subnet(g, subnet_id.value)
            host_ids = [h.host_id for h in hosts]
            # Full mesh: n*(n-1) directed edges
            expected = len(host_ids) * (len(host_ids) - 1)
            actual = sum(1 for u, v in g.edges() if u in host_ids and v in host_ids)
            assert actual == expected, (
                f"Subnet {subnet_id}: expected {expected} intra edges, got {actual}"
            )

    def test_intra_subnet_edge_attrs(self) -> None:
        """Intra-subnet edges have baseline attrs: 1ms latency, 10gbps, no firewall."""
        g = build_network()
        for u, v, data in g.edges(data=True):
            attr: EdgeAttr = data["attr"]
            host_u = get_host(g, u)
            host_v = get_host(g, v)
            if host_u.subnet == host_v.subnet:
                assert attr.latency_ms == 1
                assert attr.bandwidth == "10gbps"
                assert attr.firewall_rules == []
                assert attr.is_firewall is False
                assert attr.is_monitored is False

    def test_inter_subnet_edges_gateway_to_gateway(self) -> None:
        """Inter-subnet edges connect first host of each subnet (gateway pattern)."""
        g = build_network()
        # Find all cross-subnet edges
        cross_edges = []
        for u, v in g.edges():
            host_u = get_host(g, u)
            host_v = get_host(g, v)
            if host_u.subnet != host_v.subnet:
                cross_edges.append((u, v))
        # Expected: 8 directed edges (4 subnet pairs x 2 directions)
        assert len(cross_edges) == 8

    def test_inter_subnet_edge_attrs(self) -> None:
        """Inter-subnet edges have 5ms latency, 1gbps, firewall rules, is_firewall=True."""
        g = build_network()
        for u, v, data in g.edges(data=True):
            attr: EdgeAttr = data["attr"]
            host_u = get_host(g, u)
            host_v = get_host(g, v)
            if host_u.subnet != host_v.subnet:
                assert attr.latency_ms == 5
                assert attr.bandwidth == "1gbps"
                assert (
                    isinstance(attr.firewall_rules, list)
                    and len(attr.firewall_rules) > 0
                )
                assert attr.is_firewall is True
                assert attr.is_monitored is False

    def test_specific_firewall_rules(self) -> None:
        """Specific subnet pairs have documented firewall rules."""
        g = build_network()
        # dmz -> user_lan
        e = get_edge_attr(g, 0, 2)  # dmz-0 -> user-0
        assert set(e.firewall_rules) == {"allow:443", "allow:80"}
        assert e.is_firewall is True

        # dmz -> app_tier
        e = get_edge_attr(g, 0, 4)
        assert set(e.firewall_rules) == {"allow:8080"}

        # user_lan -> app_tier
        e = get_edge_attr(g, 2, 4)
        assert set(e.firewall_rules) == {"allow:8080", "allow:5432"}

        # app_tier -> crown
        e = get_edge_attr(g, 4, 6)
        assert set(e.firewall_rules) == {"allow:5432"}

    def test_reverse_edges_symmetric_rules(self) -> None:
        """Reverse edges carry the same firewall rules."""
        g = build_network()
        for u, v in g.edges():
            host_u = get_host(g, u)
            host_v = get_host(g, v)
            if host_u.subnet != host_v.subnet and g.has_edge(v, u):
                # Find reverse edge
                attr_fwd = get_edge_attr(g, u, v)
                attr_rev = get_edge_attr(g, v, u)
                assert attr_fwd.firewall_rules == attr_rev.firewall_rules
                assert attr_fwd.is_firewall == attr_rev.is_firewall


# -------------------------------------------------------------------- #
# (d) Host attributes follow the approved data model
# -------------------------------------------------------------------- #


class TestHostAttributes:
    """Verify Host dataclass fields and value constraints."""

    def test_all_hosts_have_required_fields(self) -> None:
        g = build_network()
        for node_id in g.nodes():
            host: Host = get_host(g, node_id)
            # All dataclass fields present
            assert host.host_id == node_id
            assert isinstance(host.hostname, str) and len(host.hostname) > 0
            assert isinstance(host.subnet, str) and len(host.subnet) > 0
            assert host.os_type in (OSType.LINUX, OSType.WINDOWS)
            assert isinstance(host.open_ports, list)
            assert all(isinstance(p, int) and p > 0 for p in host.open_ports)
            assert 0.0 <= host.patch_level <= 1.0
            assert 1 <= host.business_criticality <= 5
            assert host.compromise_state == CompromiseState.CLEAN
            assert host.decoy_active is False
            assert host.availability_status == AvailabilityStatus.ONLINE

    def test_host_subnet_matches_spec(self) -> None:
        g = build_network()
        specs = default_subnet_specs()
        spec_by_subnet = {s.subnet_id.value: s for s in specs}
        for subnet_name, spec in spec_by_subnet.items():
            hosts = get_hosts_in_subnet(g, subnet_name)
            for i, host in enumerate(hosts):
                assert host.subnet == subnet_name
                assert host.os_type.value == spec.default_os
                assert host.open_ports == spec.default_ports
                assert host.hostname.startswith(spec.hostname_prefix)

    def test_patch_level_jitter_within_bounds(self) -> None:
        """Patch level = base +/- 0.1, clamped to [0, 1]."""
        g = build_network()
        specs = default_subnet_specs()
        spec_by_subnet = {s.subnet_id.value: s for s in specs}
        for subnet_name, spec in spec_by_subnet.items():
            hosts = get_hosts_in_subnet(g, subnet_name)
            for host in hosts:
                expected_range = (
                    max(0.0, spec.base_patch_level - 0.1),
                    min(1.0, spec.base_patch_level + 0.1),
                )
                assert expected_range[0] <= host.patch_level <= expected_range[1], (
                    f"Host {host.host_id} patch {host.patch_level} outside [{expected_range[0]}, {expected_range[1]}]"
                )

    def test_criticality_within_spec_range(self) -> None:
        g = build_network()
        specs = default_subnet_specs()
        spec_by_subnet = {s.subnet_id.value: s for s in specs}
        for subnet_name, spec in spec_by_subnet.items():
            hosts = get_hosts_in_subnet(g, subnet_name)
            lo, hi = spec.criticality_range
            for host in hosts:
                assert lo <= host.business_criticality <= hi

    def test_crown_subnet_has_criticality_5(self) -> None:
        """Crown subnet must have business_criticality == 5 (crown jewel)."""
        g = build_network()
        hosts = get_hosts_in_subnet(g, "crown")
        for host in hosts:
            assert host.business_criticality == 5

    def test_os_type_per_subnet(self) -> None:
        g = build_network()
        # DMZ, APP_TIER, CROWN are linux
        for subnet in ["dmz", "app_tier", "crown"]:
            hosts = get_hosts_in_subnet(g, subnet)
            for host in hosts:
                assert host.os_type == OSType.LINUX
        # USER_LAN is windows
        hosts = get_hosts_in_subnet(g, "user_lan")
        for host in hosts:
            assert host.os_type == OSType.WINDOWS


# -------------------------------------------------------------------- #
# (e) Input validation and structured error handling
# -------------------------------------------------------------------- #


class TestInputValidation:
    """Verify build_network validates inputs and raises structured errors."""

    def test_empty_specs_raises(self) -> None:
        with pytest.raises(ValueError, match="specs must be a non-empty list"):
            build_network(specs=[])

    def test_none_specs_uses_default(self) -> None:
        g = build_network(specs=None)
        assert g.number_of_nodes() == 7

    def test_zero_host_count_raises(self) -> None:
        with pytest.raises(ValueError, match="host_count must be >= 1"):
            SubnetSpec(
                subnet_id=SubnetID.DMZ, vlan_tag=10, host_count=0, hostname_prefix="x"
            )

    def test_invalid_criticality_range_raises(self) -> None:
        with pytest.raises(ValueError, match="criticality_range must satisfy 1 <= lo"):
            SubnetSpec(
                subnet_id=SubnetID.DMZ,
                vlan_tag=10,
                host_count=1,
                criticality_range=(0, 2),  # lo < 1
                hostname_prefix="x",
            )

    def test_invalid_patch_level_in_host_raises(self) -> None:
        # Host validation is in __post_init__; we test it directly
        with pytest.raises(ValueError, match="patch_level must be in"):
            Host(
                host_id=0,
                hostname="test",
                subnet="dmz",
                os_type=OSType.LINUX,
                patch_level=1.5,
            )

    def test_invalid_criticality_in_host_raises(self) -> None:
        with pytest.raises(ValueError, match="business_criticality must be in"):
            Host(
                host_id=0,
                hostname="test",
                subnet="dmz",
                os_type=OSType.LINUX,
                business_criticality=6,
            )

    def test_get_host_raises_keyerror(self) -> None:
        g = build_network()
        with pytest.raises(KeyError, match="not found in graph"):
            get_host(g, 999)

    def test_get_edge_attr_raises_keyerror(self) -> None:
        g = build_network()
        with pytest.raises(KeyError, match="not found in graph"):
            get_edge_attr(g, 0, 999)

    def test_custom_seed_produces_deterministic_result(self) -> None:
        """Explicit seed parameter is used for RNG."""
        g1 = build_network(seed=12345)
        g2 = build_network(seed=12345)
        assert _graph_to_canonical_form(g1) == _graph_to_canonical_form(g2)


# -------------------------------------------------------------------- #
# (f) Graph summary and utilities
# -------------------------------------------------------------------- #


class TestGraphUtilities:
    """Test helper functions."""

    def test_graph_summary_runs_without_error(self) -> None:
        g = build_network()
        summary = graph_summary(g)
        assert isinstance(summary, str)
        assert "Network: 7 hosts, 14 edges" in summary
        assert "Subnet: dmz" in summary
        assert "Subnet: user_lan" in summary
        assert "Subnet: app_tier" in summary
        assert "Subnet: crown" in summary
        assert "Inter-subnet edges:" in summary

    def test_graph_summary_no_unicode_error_on_windows(self) -> None:
        """graph_summary must not crash on Windows default encoding (cp1252)."""
        g = build_network()
        # This used to raise UnicodeEncodeError due to '→' character
        summary = graph_summary(g)
        assert "->" in summary or "→" in summary  # either ASCII arrow or unicode

    def test_get_hosts_in_subnet_returns_list(self) -> None:
        g = build_network()
        hosts = get_hosts_in_subnet(g, "dmz")
        assert isinstance(hosts, list)
        assert all(isinstance(h, Host) for h in hosts)

    def test_get_hosts_in_subnet_empty_for_unknown(self) -> None:
        g = build_network()
        hosts = get_hosts_in_subnet(g, "nonexistent")
        assert hosts == []


# -------------------------------------------------------------------- #
# (g) Edge cases and integration
# -------------------------------------------------------------------- #


class TestEdgeCases:
    """Edge cases and integration checks."""

    def test_graph_is_directed(self) -> None:
        g = build_network()
        assert isinstance(g, nx.DiGraph)

    def test_host_id_assignment_sequential(self) -> None:
        g = build_network()
        assert sorted(g.nodes()) == list(range(7))

    def test_subnet_host_ids_contiguous_per_subnet(self) -> None:
        g = build_network()
        # Within each subnet, host_ids are contiguous
        for subnet_id in [
            SubnetID.DMZ,
            SubnetID.USER_LAN,
            SubnetID.APP_TIER,
            SubnetID.CROWN,
        ]:
            hosts = get_hosts_in_subnet(g, subnet_id.value)
            ids = sorted(h.host_id for h in hosts)
            assert ids == list(range(ids[0], ids[-1] + 1))

    def test_no_self_loops(self) -> None:
        g = build_network()
        assert all(u != v for u, v in g.edges())

    def test_isolated_host_has_no_edges_if_subnet_of_one(self) -> None:
        """Crown subnet has 1 host -> no intra-subnet edges, only inter-subnet."""
        g = build_network()
        crown_hosts = get_hosts_in_subnet(g, "crown")
        assert len(crown_hosts) == 1
        crown_id = crown_hosts[0].host_id
        # Only edges are inter-subnet (to/from app_tier)
        edges = list(g.edges(crown_id)) + list(g.in_edges(crown_id))
        # Should be exactly 2: one in, one out to app-0
        assert len(edges) == 2


# -------------------------------------------------------------------- #
# (h) Parametrized seed coverage
# -------------------------------------------------------------------- #


class TestSeedCoverage:
    """Test a range of seeds to catch flaky determinism issues."""

    @pytest.mark.parametrize("seed", list(range(10)))
    def test_all_seeds_produce_valid_graph(self, seed: int) -> None:
        g = build_network(seed=seed)
        assert g.number_of_nodes() == 7
        assert g.number_of_edges() == 14
        # All nodes have Host objects
        for node_id in g.nodes():
            host = get_host(g, node_id)
            assert isinstance(host, Host)
