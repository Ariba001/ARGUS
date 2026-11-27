"""Scripted Red attacker for the ARGUS network environment.

Red follows a fixed attack path through the network:
    0 (Internet) → 1 (Firewall) → 2 (Workstation) → 3 (Server) → 4 (DB)

Each step, Red attempts to move to the next host on the path.
If the next host is isolated, Red is blocked and stays put.
Otherwise, Red compromises the host and advances.

Red is fully deterministic — no randomness involved.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# Fixed attack path: Red always walks this route toward the DB.
ATTACK_PATH: list[int] = [0, 1, 2, 3, 4]


@dataclass
class ScriptedRed:
    """A deterministic, scripted Red attacker.

    Attributes:
        attack_path: Ordered list of host indices Red will traverse.
        position_idx: Index *into* attack_path (not the host id) for
                      the furthest host Red currently occupies.
        advance_every: Number of steps between Red advances (default 2 to slow Red down).
        _step_count: Internal step counter.
    """

    attack_path: list[int] = field(default_factory=lambda: list(ATTACK_PATH))
    position_idx: int = 0
    advance_every: int = 2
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

        # Only advance every `advance_every` steps
        if self._step_count % self.advance_every != 0:
            return self.current_host

        # Already at the end of the path — nothing to do.
        if self.position_idx >= len(self.attack_path) - 1:
            return self.current_host

        next_idx = self.position_idx + 1
        next_host = self.attack_path[next_idx]

        if isolated[next_host]:
            # Blocked — stay put at current position.
            return self.current_host

        # Advance: compromise the next host.
        compromised[next_host] = 1
        self.position_idx = next_idx
        return self.current_host

    def reset(self) -> None:
        """Reset Red to the start of the attack path."""
        self.position_idx = 0
        self._step_count = 0

    @property
    def has_reached_goal(self) -> bool:
        """True when Red occupies the last host on the attack path (DB)."""
        return self.position_idx == len(self.attack_path) - 1
