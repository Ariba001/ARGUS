"""Attack designs: a route through the network plus up to two tricks.

Every trick defeats one easy defence, so the defender has to work out what it is facing:

- fast: moves every 1-2 turns instead of 2-3
- decoy_wise: never touches honeyfiles, so only monitoring and scans find it
- rooted: killing its process does not work; isolate or restore the host instead
- rerouting: when isolation blocks it, it takes another route
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

TRICKS: tuple[str, ...] = ("fast", "decoy_wise", "rooted", "rerouting")
MAX_TRICKS = 2
# Kept out of training, to test the defender on combinations it has never met
NEW_COMBINATIONS = (("fast", "rooted"), ("decoy_wise", "rerouting"))


@dataclass(frozen=True)
class Attack:
    route: tuple[int, ...]
    tricks: tuple[str, ...] = ()

    def has(self, trick: str) -> bool:
        return trick in self.tricks


def design_attacks(routes: list[list[int]]) -> list[Attack]:
    """Every attack that can be built from these routes."""
    tricks = [c for size in range(MAX_TRICKS + 1) for c in combinations(TRICKS, size)]
    return [Attack(tuple(route), combination) for route in routes for combination in tricks]


def training_attacks(routes: list[list[int]]) -> list[Attack]:
    return [a for a in design_attacks(routes) if a.tricks not in NEW_COMBINATIONS]


def new_attacks(routes: list[list[int]]) -> list[Attack]:
    return [a for a in design_attacks(routes) if a.tricks in NEW_COMBINATIONS]
