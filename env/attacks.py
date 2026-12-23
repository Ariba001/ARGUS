"""Attack designs: a route through the network plus up to three tricks.

Every trick defeats one easy defence, so the defender has to work out what it is facing:

- fast: moves every 1-2 turns instead of 2-3
- decoy_wise: never touches honeyfiles, so only monitoring and scans find it
- rooted: killing its process does not work; isolate or restore the host instead
- rerouting: when isolation blocks it, it takes another route
- backdoor: once thrown out, it tries again on the very next turn
- disguised: monitoring and scans rarely notice it, but honeyfiles still do
- breakout: isolation holds for two attempts, then it reconnects the host
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

TRICKS: tuple[str, ...] = (
    "fast",
    "decoy_wise",
    "rooted",
    "rerouting",
    "backdoor",
    "disguised",
    "breakout",
)
MAX_TRICKS = 3
# Pairs that make no sense together, or that no defence could detect
IMPOSSIBLE = (("decoy_wise", "disguised"), ("rooted", "backdoor"), ("rerouting", "breakout"))
DISGUISE = 0.4  # Monitoring and scan chances are multiplied by this
HOLDS = 2  # Blocked attempts before a breakout
# Attacks with these pairs are kept out of training, to test the defender on
# combinations it has never met
NEW_COMBINATIONS = (("fast", "rooted"), ("decoy_wise", "rerouting"))


@dataclass(frozen=True)
class Attack:
    route: tuple[int, ...]
    tricks: tuple[str, ...] = ()

    def has(self, trick: str) -> bool:
        return trick in self.tricks


def contains_any(tricks: tuple[str, ...], pairs: tuple[tuple[str, str], ...]) -> bool:
    return any(a in tricks and b in tricks for a, b in pairs)


def design_attacks(routes: list[list[int]]) -> list[Attack]:
    """Every attack that can be built from these routes."""
    tricks = [c for size in range(MAX_TRICKS + 1) for c in combinations(TRICKS, size)]
    tricks = [t for t in tricks if not contains_any(t, IMPOSSIBLE)]
    return [Attack(tuple(route), combination) for route in routes for combination in tricks]


def training_attacks(routes: list[list[int]]) -> list[Attack]:
    return [a for a in design_attacks(routes) if not contains_any(a.tricks, NEW_COMBINATIONS)]


def new_attacks(routes: list[list[int]]) -> list[Attack]:
    return [a for a in design_attacks(routes) if contains_any(a.tricks, NEW_COMBINATIONS)]
