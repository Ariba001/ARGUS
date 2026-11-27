"""Subnet definitions for the ARGUS network simulation."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class SubnetID(str, Enum):
    """Canonical subnet identifiers."""

    DMZ = "dmz"  # Public-facing servers
    USER_LAN = "user_lan"  # Corporate workstations
    APP_TIER = "app_tier"  # Internal application servers
    CROWN = "crown"  # Restricted DB zone


@dataclass
class SubnetSpec:
    """Blueprint for generating hosts in a subnet.

    Attributes:
        subnet_id:        Which subnet this spec describes.
        vlan_tag:          VLAN id (informational).
        host_count:        Number of hosts to create.
        default_os:        Default OS for hosts in this subnet.
        default_ports:     Default open ports for hosts in this subnet.
        base_patch_level:  Starting patch level for hosts (may be jittered).
        criticality_range: ``(min, max)`` inclusive for ``business_criticality``.
        hostname_prefix:   Prefix for auto-generated hostnames.
    """

    subnet_id: SubnetID
    vlan_tag: int
    host_count: int
    default_os: str = "linux"
    default_ports: list[int] = field(default_factory=list)
    base_patch_level: float = 0.8
    criticality_range: tuple[int, int] = (1, 2)
    hostname_prefix: str = ""

    def __post_init__(self) -> None:
        if self.host_count < 1:
            raise ValueError(f"host_count must be >= 1, got {self.host_count}")
        lo, hi = self.criticality_range
        if not (1 <= lo <= hi <= 5):
            raise ValueError(
                f"criticality_range must satisfy 1 <= lo <= hi <= 5, got ({lo}, {hi})"
            )


# -------------------------------------------------------------------- #
# Default subnet specifications                                         #
# -------------------------------------------------------------------- #


def default_subnet_specs() -> list[SubnetSpec]:
    """Return the standard 4-subnet enterprise topology specs.

    Total hosts: 7  (2 + 2 + 2 + 1).
    """
    return [
        SubnetSpec(
            subnet_id=SubnetID.DMZ,
            vlan_tag=10,
            host_count=2,
            default_os="linux",
            default_ports=[80, 443],
            base_patch_level=0.7,
            criticality_range=(1, 2),
            hostname_prefix="dmz",
        ),
        SubnetSpec(
            subnet_id=SubnetID.USER_LAN,
            vlan_tag=20,
            host_count=2,
            default_os="windows",
            default_ports=[445, 3389],
            base_patch_level=0.6,
            criticality_range=(2, 3),
            hostname_prefix="user",
        ),
        SubnetSpec(
            subnet_id=SubnetID.APP_TIER,
            vlan_tag=30,
            host_count=2,
            default_os="linux",
            default_ports=[8080, 5432],
            base_patch_level=0.8,
            criticality_range=(3, 4),
            hostname_prefix="app",
        ),
        SubnetSpec(
            subnet_id=SubnetID.CROWN,
            vlan_tag=40,
            host_count=1,
            default_os="linux",
            default_ports=[5432],
            base_patch_level=0.9,
            criticality_range=(5, 5),
            hostname_prefix="crown",
        ),
    ]
