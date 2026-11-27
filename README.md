# ARGUS Network Topology Component

This directory contains the NetworkX-based enterprise network topology component for the ARGUS autonomous response system.

## Overview

The `env/graph.py` module provides:
- Four subnets: DMZ, USER_LAN, APP_TIER, and CROWN
- Configurable hosts per subnet with deterministic randomization
- Directed graph representation with firewall and connectivity attributes
- Helper functions for querying network topology

## Key Features

### Subnet Configuration
- **DMZ (2 hosts)**: Public-facing web servers (linux, ports 80, 443)
- **USER_LAN (2 hosts)**: Corporate workstations (windows, ports 445, 3389)
- **APP_TIER (2 hosts)**: Internal application servers (linux, ports 8080, 5432)
- **CROWN (1 host)**: Crown jewel DB (linux, port 5432)

### Deterministic Initialization
All host attributes are seeded via `np.random.Generator(seed)`:
- Patch level: base ±0.1, clamped to [0,1]
- Business criticality: uniform within spec range
- Hostname: `{prefix}-{index}`

### Edge Attributes
- **Intra-subnet**: Full mesh, 1ms latency, 10gbps, no firewall
- **Inter-subnet**: Gateway-to-gateway, 5ms latency, 1gbps, firewall rules

### Public API
```python
from env.graph import (
    build_network,  # main builder
    get_host,  # retrieve Host object
    get_edge_attr,  # retrieve EdgeAttr
    get_hosts_in_subnet,  # hosts in subnet
    graph_summary,  # human-readable summary
)
```

## Usage Examples

### Basic Network Construction
```python
from env.graph import build_network, graph_summary

# Default topology (deterministic with seed)
graph = build_network(seed=42)
summary = graph_summary(graph)
print(summary)
```

### Query Hosts by Subnet
```python
from env.graph import build_network, get_hosts_in_subnet

graph = build_network()
dmz_hosts = get_hosts_in_subnet(graph, "dmz")
for host in dmz_hosts:
    print(
        f"{host.hostname}: {host.os_type.value} criticality={host.business_criticality}"
    )
```

### Query Edge Firewall Rules
```python
from env.graph import build_network, get_edge_attr

graph = build_network()
attr = get_edge_attr(graph, 0, 2)  # dmz -> user_lan
print(f"Firewall rules: {attr.firewall_rules}")
print(f"Is firewall edge: {attr.is_firewall}")
```

### Custom Subnet Specifications
```python
from env.models.subnet import SubnetSpec, SubnetID
from env.graph import build_network

custom_specs = [
    SubnetSpec(
        subnet_id=SubnetID.DMZ,
        vlan_tag=10,
        host_count=3,
        hostname_prefix="dmz",
    ),
    SubnetSpec(
        subnet_id=SubnetID.USER_LAN,
        vlan_tag=20,
        host_count=1,
        hostname_prefix="user",
    ),
]
graph = build_network(specs=custom_specs)
```

## Tests

Run graph component tests:
```bash
pytest tests/test_graph.py -x -q
```

All tests pass with deterministic behavior and comprehensive coverage of:
- Determinism (same seed → identical graphs)
- Four subnets with configurable hosts
- Edge attributes with firewall/connectivity metadata
- Host attribute validation
- Input validation and error handling

## Design Notes

### Determinism
Every randomness flow through `np.random.default_rng(seed)` ensures reproducible network states across runs.

### Data Models
Hosts use the approved `Host` dataclass with fields:
- `compromise_state`: Kill-chain stage (CLEAN → PIVOTABLE)
- `availability_status`: Online / ISOLATED / DEGRADED

Edges use `EdgeAttr` with fields:
- `firewall_rules`: Rule descriptors like `"allow:443"`
- `is_firewall`: Whether edge crosses a firewall boundary

### Graph Properties
- Directed (DiGraph) for Red's attack path directionality
- Full mesh intra-subnet for complete Blue visibility
- Gateway-to-gateway inter-subnet for controlled communication

## Integration with ARGUS Environment

The graph component integrates with:
- `env/network.py`: Uses host IDs from the graph for environment constants
- `env/red_scripted.py`: Red follows deterministic path through host IDs
- Existing tests in `tests/test_network.py`: Verify the full environment behavior

## Requirements Status

✅ Four subnets created
✅ Configurable hosts per subnet
✅ Network connections via graph edges
✅ Firewall and connectivity attributes on edges
✅ Host attributes per approved data model
✅ Deterministic initialization with random seed
✅ Type hints
✅ Clear docstrings
✅ Input validation
✅ Structured error handling
✅ Unit tests with pytest
✅ Encoding fix for Windows compatibility

## Next Steps

The implemented component satisfies all requirements. Future work could include:
- Additional subnet topologies (e.g., additional tiers)
- More sophisticated firewall rule evaluation
- Integration with Red's directed attack path metadata
- Performance optimizations for larger networks