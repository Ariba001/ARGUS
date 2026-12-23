"""Scripted Red attacker for the ARGUS network environment.

Red follows a fixed attack path through the network:
    0 (Internet) → 1 (Firewall) → 2 (Workstation) → 3 (Server) → 4 (DB)

Each step, Red attempts to move to the next host on the path.
If the next host is isolated, or the host Red is on is isolated (entry
point excepted), Red is blocked and stays put.
If Blue cleans the host Red is on, Red falls back to the last host it still holds.
Otherwise, Red compromises the host and advances.

Red is fully deterministic — no randomness involved.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import networkx as nx
import numpy as np

from env.attacks import HOLDS, Attack

# Fixed attack path: Red always walks this route toward the DB.
ATTACK_PATH: list[int] = [0, 1, 2, 3, 4]

# Routes VaryingRed chooses from: through the firewall and workstation, through
# the firewall straight to the server, or by phishing the workstation.
ATTACK_ROUTES: list[list[int]] = [[0, 1, 2, 3, 4], [0, 1, 3, 4], [0, 2, 3, 4]]


def find_attack_routes(
    graph: nx.DiGraph, entry: int, target: int, max_moves: int | None = None
) -> list[list[int]]:
    """Return every route from ``entry`` to ``target`` that repeats no host, shortest first."""
    routes = sorted(nx.all_simple_paths(graph, entry, target, cutoff=max_moves), key=lambda r: (len(r), r))
    if not routes:
        raise ValueError(f"No attack route from host {entry} to host {target}")
    return routes


@dataclass
class ScriptedRed:
    """A deterministic, scripted Red attacker.

    Attributes:
        attack_path: Ordered list of host indices Red will traverse.
        position_idx: Index *into* attack_path (not the host id) for
                      the furthest host Red currently occupies.
        advance_every: Number of steps between Red advances (default 2 to slow Red down).
        last_move_blocked: True if Red tried to advance on the latest step and
                           isolation stopped it (False when Red was just waiting).
        evicted: True if Blue cleaned Red's host and Red fell back on the latest step.
        _step_count: Internal step counter.
    """

    attack_path: list[int] = field(default_factory=lambda: list(ATTACK_PATH))
    position_idx: int = 0
    advance_every: int = 2
    last_move_blocked: bool = field(default=False, init=False)
    evicted: bool = field(default=False, init=False)
    _step_count: int = field(default=0, init=False)

    # ------------------------------------------------------------------ #
    # Public API                                                          #
    # ------------------------------------------------------------------ #

    @property
    def current_host(self) -> int:
        """Host id Red currently occupies."""
        return self.attack_path[self.position_idx]

    def act(
        self,
        compromised: np.ndarray,
        isolated: np.ndarray,
    ) -> int:
        """Execute one Red action: try to advance along the attack path.

        Args:
            compromised: 1-D bool/int array, shape ``(num_hosts,)``.
            isolated:    1-D bool/int array, shape ``(num_hosts,)``.

        Returns:
            The host id Red currently occupies after the action.
        """
        # Increment step counter
        self._step_count += 1
        self.last_move_blocked = False

        self.evicted = self.position_idx > 0 and not compromised[self.current_host]
        if self.evicted:
            # Falling back takes Red's whole turn. The entry point is always held.
            while self.position_idx > 0 and not compromised[self.current_host]:
                self.position_idx -= 1
            self._restart_wait()
            return self.current_host

        if not self._ready_to_advance():
            return self.current_host

        # Already at the end of the path — nothing to do.
        if self.position_idx >= len(self.attack_path) - 1:
            return self.current_host

        next_idx = self.position_idx + 1
        next_host = self.attack_path[next_idx]

        # An isolated host has no traffic in or out, so Red is trapped on it. The
        # entry point is exempt: Red comes from the Internet, not from that host.
        trapped = self.position_idx > 0 and isolated[self.current_host]

        if trapped or isolated[next_host]:
            self.last_move_blocked = True
            self._on_blocked(isolated)
            return self.current_host

        # Advance: compromise the next host.
        compromised[next_host] = 1
        self.position_idx = next_idx
        return self.current_host

    def _ready_to_advance(self) -> bool:
        """True on the steps when Red tries to move: every ``advance_every`` steps."""
        return self._step_count % self.advance_every == 0

    def _on_blocked(self, isolated: np.ndarray) -> None:
        """Called when isolation stops Red; the scripted attacker keeps trying."""

    def _restart_wait(self) -> None:
        """Called when Red is evicted; the scripted attacker keeps its fixed rhythm."""

    def reset(self) -> None:
        """Reset Red to the start of the attack path."""
        self.position_idx = 0
        self.last_move_blocked = False
        self.evicted = False
        self._step_count = 0

    @property
    def has_reached_goal(self) -> bool:
        """True when Red occupies the last host on the attack path (DB)."""
        return self.position_idx == len(self.attack_path) - 1


class VaryingRed(ScriptedRed):
    """An attacker that picks a random route and waits 2 or 3 steps per move.

    No fixed opening move is a cheap answer to every route, so a defender has to
    find out where Red is.
    """

    def __init__(
        self, rng: np.random.Generator, routes: list[list[int]] = ATTACK_ROUTES
    ) -> None:
        super().__init__(attack_path=list(routes[rng.integers(len(routes))]))
        self._rng = rng
        self._next_advance = self._draw_wait()

    def _draw_wait(self) -> int:
        return int(self._rng.integers(2, 4))

    def _ready_to_advance(self) -> bool:
        if self._step_count < self._next_advance:
            return False
        self._restart_wait()
        return True

    def _restart_wait(self) -> None:
        self._next_advance = self._step_count + self._draw_wait()


class DesignedRed(VaryingRed):
    """Carries out one :class:`Attack`, tricks included."""

    def __init__(self, rng: np.random.Generator, attack: Attack, routes: list[list[int]]) -> None:
        self.attack = attack
        self.all_routes = routes
        self.reconnected: int | None = None  # Host freed from isolation this step
        self._times_blocked = 0
        super().__init__(rng, [list(attack.route)])

    def _draw_wait(self) -> int:
        return int(self._rng.integers(1, 3) if self.attack.has("fast") else self._rng.integers(2, 4))

    def act(self, compromised: np.ndarray, isolated: np.ndarray) -> int:
        self.reconnected = None
        return super().act(compromised, isolated)

    def _restart_wait(self) -> None:
        if self.evicted and self.attack.has("backdoor"):
            self._next_advance = self._step_count + 1
        else:
            super()._restart_wait()

    def _on_blocked(self, isolated: np.ndarray) -> None:
        if self.attack.has("rerouting"):
            self._reroute(isolated)
        elif self.attack.has("breakout"):
            self._times_blocked += 1
            if self._times_blocked == HOLDS:
                self._times_blocked = 0
                trapped = self.position_idx > 0 and isolated[self.current_host]
                self.reconnected = (
                    self.current_host if trapped else self.attack_path[self.position_idx + 1]
                )

    def _reroute(self, isolated: np.ndarray) -> None:
        """Continue from here along an open route, or start again from the entry point."""
        here = self.current_host
        for start in (here, self.attack_path[0]):
            for route in self.all_routes:
                if start in route and not any(isolated[h] for h in route[route.index(start) :] if h != route[0]):
                    self.attack_path = list(route)
                    self.position_idx = route.index(start)
                    return
