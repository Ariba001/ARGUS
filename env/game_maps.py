"""Small office networks for the game: the original one, and as many new ones as needed.

Every map has the Internet, some hosts it can reach ("doors"), some hosts next to the
database ("gates") and the database itself. There are always at least two separate ways
through, so no single host can be cut off to stop every attack.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import networkx as nx
import numpy as np

# Kind of host -> how much the business depends on it, from 1 to 5
CRITICALITY = {
    "internet": 1,
    "firewall": 3,
    "workstation": 2,
    "website": 2,
    "mail": 3,
    "server": 4,
    "files": 3,
    "backup": 3,
    "database": 5,
}
DOORS = ("firewall", "workstation", "website", "mail")
GATES = ("server", "files", "backup")
MAX_MOVES = 4  # Attack routes longer than this rarely finish within a shift


@dataclass(frozen=True)
class GameMap:
    """Host 0 is the Internet, where Red starts; the last host is the database."""

    kinds: tuple[str, ...]
    adjacency: tuple[tuple[int, ...], ...]

    @property
    def crown(self) -> int:
        return len(self.kinds) - 1

    def graph(self) -> nx.DiGraph:
        return nx.DiGraph({host: list(others) for host, others in enumerate(self.adjacency)})


CLASSIC = GameMap(
    kinds=("internet", "firewall", "workstation", "server", "database"),
    adjacency=((1, 2), (0, 2, 3), (0, 1, 3), (1, 2, 4), (3,)),
)


def _build(kinds: list[str], links: set[tuple[int, int]]) -> GameMap:
    neighbours: list[set[int]] = [set() for _ in kinds]
    for a, b in links:
        neighbours[a].add(b)
        neighbours[b].add(a)
    return GameMap(tuple(kinds), tuple(tuple(sorted(others)) for others in neighbours))


def generate_map(seed: int) -> GameMap:
    """Build a random map with 6 to 8 hosts."""
    rng = np.random.default_rng(seed)
    while True:
        doors = [str(k) for k in rng.permutation(DOORS)[: rng.integers(2, 4)]]
        gates = [str(k) for k in rng.permutation(GATES)[: rng.integers(2, 4)]]
        kinds = ["internet", *doors, *gates, "database"]
        door_ids = range(1, 1 + len(doors))
        gate_ids = range(1 + len(doors), len(kinds) - 1)
        links = {(0, door) for door in door_ids} | {(gate, len(kinds) - 1) for gate in gate_ids}
        links |= {(d, g) for d in door_ids for g in gate_ids if rng.random() < 0.5}
        # Links within a column join neighbours only, so the drawing stays readable
        for column in (door_ids, gate_ids):
            links |= {(a, a + 1) for a in list(column)[:-1] if rng.random() < 0.4}
        # Together these guarantee two separate ways through: with at least two doors and
        # two gates all in use, the links between them cannot all share one host
        every_door_leads_on = all(any((d, g) in links for g in gate_ids) for d in door_ids)
        every_gate_is_reachable = all(any((d, g) in links for d in door_ids) for g in gate_ids)
        if every_door_leads_on and every_gate_is_reachable:
            return _build(kinds, links)


def _as_seen(game_map: GameMap) -> frozenset:
    """The map without its numbering, to recognise one drawn in another order."""
    kinds = game_map.kinds
    return frozenset(frozenset((kinds[a], kinds[b])) for a, others in enumerate(game_map.adjacency) for b in others)


@lru_cache
def map_collection(training: int = 200, new: int = 60) -> tuple[list[GameMap], list[GameMap]]:
    """Return maps for training and maps kept out of it. No map appears twice."""
    seen: set[frozenset] = set()
    maps: list[GameMap] = []
    seed = 0
    while len(maps) < training + new:
        candidate = generate_map(seed)
        seed += 1
        if _as_seen(candidate) not in seen:
            seen.add(_as_seen(candidate))
            maps.append(candidate)
    return maps[:training], maps[training:]
