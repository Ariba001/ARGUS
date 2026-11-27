"""Host and edge data models for the ARGUS network simulation.

Pure data definitions — no simulation logic, no imports from the rest of env/.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

# -------------------------------------------------------------------- #
# Enums                                                                  #
# -------------------------------------------------------------------- #


class OSType(str, Enum):
    """Operating system types available in the simulation."""

    LINUX = "linux"
    WINDOWS = "windows"


class CompromiseState(str, Enum):
    """Kill-chain stages for host compromise.

    Progression: CLEAN → EXPLOITED → ESCALATED → PIVOTABLE
    """

    CLEAN = "clean"  # no attacker presence
    EXPLOITED = "exploited"  # initial foothold obtained
    ESCALATED = "escalated"  # privilege escalation achieved
    PIVOTABLE = "pivotable"  # can be used for lateral movement


class AvailabilityStatus(str, Enum):
    """Host availability from the network perspective."""

    ONLINE = "online"  # fully reachable
    ISOLATED = "isolated"  # Blue defender cut it off
    DEGRADED = "degraded"  # partial functionality (future use)


# -------------------------------------------------------------------- #
# Host                                                                   #
# -------------------------------------------------------------------- #


@dataclass
class Host:
    """A single network host in the simulation.

    Attributes:
        host_id:              Unique integer identifier (graph node key).
        hostname:             Human-readable name, e.g. ``"dmz-web-0"``.
        subnet:               Subnet this host belongs to, e.g. ``"dmz"``.
        os_type:              Operating system.
        open_ports:           List of open TCP port numbers.
        patch_level:          0.0 (unpatched) … 1.0 (fully patched).
                              Exploit probability = ``1 - patch_level``.
        business_criticality: 1 (low) – 5 (crown jewel).
        compromise_state:     Current kill-chain stage.
        decoy_active:         Whether a honeyfile/decoy is deployed (future).
        availability_status:  Online / isolated / degraded.
    """

    host_id: int
    hostname: str
    subnet: str
    os_type: OSType
    open_ports: list[int] = field(default_factory=list)
    patch_level: float = 1.0
    business_criticality: int = 1
    compromise_state: CompromiseState = CompromiseState.CLEAN
    decoy_active: bool = False
    availability_status: AvailabilityStatus = AvailabilityStatus.ONLINE

    def __post_init__(self) -> None:
        if not 0.0 <= self.patch_level <= 1.0:
            raise ValueError(
                f"patch_level must be in [0.0, 1.0], got {self.patch_level}"
            )
        if not 1 <= self.business_criticality <= 5:
            raise ValueError(
                f"business_criticality must be in [1, 5], got {self.business_criticality}"
            )


# -------------------------------------------------------------------- #
# Edge attributes                                                       #
# -------------------------------------------------------------------- #


@dataclass
class EdgeAttr:
    """Attributes on a network edge (connection between two hosts).

    Attributes:
        latency_ms:      Simulated latency in milliseconds.
        bandwidth:       Informational bandwidth label.
        firewall_rules:  List of rule descriptors (e.g. ``"allow:443"``).
        is_monitored:    Whether Blue has IDS on this link.
        is_firewall:     Whether this edge crosses a firewall boundary.
    """

    latency_ms: int = 1
    bandwidth: str = "1gbps"
    firewall_rules: list[str] = field(default_factory=list)
    is_monitored: bool = False
    is_firewall: bool = False
