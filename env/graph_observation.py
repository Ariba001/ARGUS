"""Give networks of any size one common observation and action layout.

A policy needs inputs and outputs of a fixed size, but networks have different numbers
of hosts. This wrapper pads both to ``MAX_HOSTS`` and adds what the defender knows about
its own network map, so one agent can train and play on many networks.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from env.attacks import TRICKS, Attack
from env.flexible_network import FlexibleNetworkDefenceEnv
from env.network import NetworkDefenceEnv

MAX_HOSTS = 10
NUM_ACTION_TYPES = 6
# Per host: compromise, availability, alert, honeyfile | monitored, crown jewel,
# entry point, business criticality, hops to the crown jewel, on an attack route
HOST_FEATURES = 10
BASE_SIZE = MAX_HOSTS * HOST_FEATURES + MAX_HOSTS**2 + MAX_HOSTS + 1
# Evidence per host: missed kills, times found, time since found, time since cleaned,
# decoy bypassed, decoys tripped, isolations broken
HISTORY_FEATURES = 7
KILL = 3  # Position among the action kinds
ONLINE, ISOLATED = 0, 1


class Evidence:
    """What the defender remembers about each host, from its own observations only."""

    def __init__(self, num_hosts: int, max_steps: int) -> None:
        self.max_steps = max_steps
        self.turn = 0
        self.misses = np.zeros(num_hosts)
        self.found = np.zeros(num_hosts)
        self.tripped = np.zeros(num_hosts)
        self.bypassed = np.zeros(num_hosts)
        self.broken_out = np.zeros(num_hosts)
        self.last_found = np.full(num_hosts, -np.inf)
        self.last_cleaned = np.full(num_hosts, -np.inf)

    def update(self, before: np.ndarray, action: tuple[int, int] | None, after: np.ndarray) -> None:
        """Compare two (hosts, 4) observations, before and after an action (kind, host)."""
        self.turn += 1
        newly_found = (before[:, 0] == 0) & (after[:, 0] != 0)
        had_decoy, has_decoy = before[:, 3] == 1, after[:, 3] == 1
        self.found += newly_found
        self.last_found[newly_found] = self.turn
        self.bypassed[newly_found & had_decoy & has_decoy] = 1
        self.tripped += had_decoy & ~has_decoy
        # A restore passes through "restoring", so only Red reconnects a host directly
        self.broken_out += (before[:, 1] == ISOLATED) & (after[:, 1] == ONLINE)
        if action is not None and action[0] == KILL and before[action[1], 0] != 0:
            if after[action[1], 0] != 0:
                self.misses[action[1]] += 1
            else:
                self.last_cleaned[action[1]] = self.turn

    def features(self) -> np.ndarray:
        """Return (hosts, HISTORY_FEATURES) values between 0 and 1."""

        def count(values: np.ndarray) -> np.ndarray:
            return np.minimum(values, 4) / 4

        def age(when: np.ndarray) -> np.ndarray:
            return np.minimum((self.turn - when) / self.max_steps, 1)

        return np.stack(
            [
                count(self.misses),
                count(self.found),
                age(self.last_found),
                age(self.last_cleaned),
                self.bypassed,
                count(self.tripped),
                count(self.broken_out),
            ],
            axis=1,
        )


class GraphObservation(gym.Wrapper):
    """Pad one network's observations and actions, and append its map.

    Observation, all flat:
        - ``MAX_HOSTS * 4``: the usual four values per host
        - ``MAX_HOSTS * 6``: the other six host features
        - ``MAX_HOSTS * MAX_HOSTS``: 1 where two hosts are connected
        - ``MAX_HOSTS``: 1 for real hosts, 0 for padding
        - 1: fraction of the episode that has passed
        - with ``history``, ``MAX_HOSTS * HISTORY_FEATURES``: see :class:`Evidence`

    Action ids follow the usual formula with ``MAX_HOSTS`` hosts. Actions on padding
    hosts are masked out as illegal.
    """

    def __init__(
        self, env: NetworkDefenceEnv | FlexibleNetworkDefenceEnv, history: bool = False
    ) -> None:
        super().__init__(env)
        self.history = history
        if not env.observe_progress:
            raise ValueError("GraphObservation needs an environment with observe_progress=True")
        self.crown_jewel_host = env.crown_jewel_host
        self.attack_routes = env.attack_routes
        self.num_hosts = (int(env.action_space.n) - 1) // NUM_ACTION_TYPES
        if self.num_hosts > MAX_HOSTS:
            raise ValueError(f"At most {MAX_HOSTS} hosts are supported, got {self.num_hosts}")

        self.action_space = spaces.Discrete(1 + NUM_ACTION_TYPES * MAX_HOSTS)
        size = BASE_SIZE + (MAX_HOSTS * HISTORY_FEATURES if history else 0)
        self.observation_space = spaces.Box(low=0, high=3, shape=(size,), dtype=np.float32)
        self._map_features, self._adjacency = self._describe_map()
        self._present = (np.arange(MAX_HOSTS) < self.num_hosts).astype(np.float32)

    def _describe_map(self) -> tuple[np.ndarray, np.ndarray]:
        adjacency = np.zeros((MAX_HOSTS, MAX_HOSTS), dtype=np.float32)
        for host, neighbours in self.env.get_adjacency().items():
            adjacency[host, list(neighbours)] = 1

        # Hops from every host to the crown jewel, by breadth-first search
        hops = {self.crown_jewel_host: 0}
        queue = [self.crown_jewel_host]
        for host in queue:
            for neighbour in np.flatnonzero(adjacency[host]):
                if int(neighbour) not in hops:
                    hops[int(neighbour)] = hops[host] + 1
                    queue.append(int(neighbour))

        on_route = {host for route in self.attack_routes for host in route}
        features = np.zeros((MAX_HOSTS, 5), dtype=np.float32)
        for host in range(self.num_hosts):
            features[host] = [
                host == self.crown_jewel_host,
                host == self.attack_routes[0][0],
                self.env.get_host_criticality(host) / 5,
                hops.get(host, MAX_HOSTS) / MAX_HOSTS,
                host in on_route,
            ]
        return features, adjacency

    def _pad(self, obs: np.ndarray) -> np.ndarray:
        n = self.num_hosts
        status = np.zeros((MAX_HOSTS, 4), dtype=np.float32)
        status[:n] = obs[: 4 * n].reshape(n, 4)
        monitored = np.zeros((MAX_HOSTS, 1), dtype=np.float32)
        monitored[:n, 0] = obs[4 * n : 5 * n]
        parts = [
            status.ravel(),
            np.hstack([monitored, self._map_features]).ravel(),
            self._adjacency.ravel(),
            self._present,
            obs[-1:],
        ]
        if self.history:
            remembered = np.zeros((MAX_HOSTS, HISTORY_FEATURES), dtype=np.float32)
            remembered[:n] = self._evidence.features()
            parts.append(remembered.ravel())
        return np.concatenate(parts)

    def reset(self, **kwargs: Any) -> tuple[np.ndarray, dict[str, Any]]:
        obs, info = self.env.reset(**kwargs)
        self._evidence = Evidence(self.num_hosts, self.env.max_steps)
        self._last_seen = obs[: 4 * self.num_hosts].reshape(-1, 4)
        return self._pad(obs), info

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        target = None
        if action > 0:
            kind, host = divmod(int(action) - 1, MAX_HOSTS)
            if host >= self.num_hosts:
                raise ValueError(f"Action {action} targets padding host {host}")
            target = (kind, host)
            action = 1 + kind * self.num_hosts + host
        obs, reward, terminated, truncated, info = self.env.step(int(action))
        seen = obs[: 4 * self.num_hosts].reshape(-1, 4)
        self._evidence.update(self._last_seen, target, seen)
        self._last_seen = seen
        return self._pad(obs), reward, terminated, truncated, info

    def get_action_mask(self) -> np.ndarray:
        mask = np.zeros(int(self.action_space.n), dtype=bool)
        inner = self.env.get_action_mask()
        mask[0] = inner[0]
        by_kind = mask[1:].reshape(NUM_ACTION_TYPES, MAX_HOSTS)
        by_kind[:, : self.num_hosts] = inner[1:].reshape(NUM_ACTION_TYPES, self.num_hosts)
        return mask

    def get_host_name(self, host_id: int) -> str:
        return self.env.get_host_name(host_id)

    def attack_label(self) -> np.ndarray:
        """The answer to "which attack is this?": a flag per trick, then per host on its route."""
        attack = self.env.current_attack
        flags = [attack.has(trick) for trick in TRICKS]
        return np.array([*flags, *(host in attack.route for host in range(MAX_HOSTS))], dtype=np.float32)


class ManyNetworks(gym.Env):
    """Play every episode on a network picked at random from a fixed list."""

    def __init__(self, networks: list[GraphObservation]) -> None:
        self.networks = networks
        self.current = networks[0]
        self.history = self.current.history
        self.observation_space = self.current.observation_space
        self.action_space = self.current.action_space

    @property
    def crown_jewel_host(self) -> int:
        return self.current.crown_jewel_host

    @property
    def current_attack(self) -> Attack | None:
        return self.current.unwrapped.current_attack

    def attack_label(self) -> np.ndarray:
        return self.current.attack_label()

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        self.current = self.networks[self.np_random.integers(len(self.networks))]
        return self.current.reset(seed=seed, options=options)

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        return self.current.step(action)

    def get_action_mask(self) -> np.ndarray:
        return self.current.get_action_mask()
