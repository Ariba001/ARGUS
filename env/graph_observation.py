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

from env.flexible_network import FlexibleNetworkDefenceEnv
from env.network import NetworkDefenceEnv

MAX_HOSTS = 10
NUM_ACTION_TYPES = 6
# Per host: compromise, availability, alert, honeyfile | monitored, crown jewel,
# entry point, business criticality, hops to the crown jewel, on an attack route
HOST_FEATURES = 10


class GraphObservation(gym.Wrapper):
    """Pad one network's observations and actions, and append its map.

    Observation, all flat:
        - ``MAX_HOSTS * 4``: the usual four values per host
        - ``MAX_HOSTS * 6``: the other six host features
        - ``MAX_HOSTS * MAX_HOSTS``: 1 where two hosts are connected
        - ``MAX_HOSTS``: 1 for real hosts, 0 for padding
        - 1: fraction of the episode that has passed

    Action ids follow the usual formula with ``MAX_HOSTS`` hosts. Actions on padding
    hosts are masked out as illegal.
    """

    def __init__(self, env: NetworkDefenceEnv | FlexibleNetworkDefenceEnv) -> None:
        super().__init__(env)
        if not env.observe_progress:
            raise ValueError("GraphObservation needs an environment with observe_progress=True")
        self.crown_jewel_host = env.crown_jewel_host
        self.attack_routes = env.attack_routes
        self.num_hosts = (int(env.action_space.n) - 1) // NUM_ACTION_TYPES
        if self.num_hosts > MAX_HOSTS:
            raise ValueError(f"At most {MAX_HOSTS} hosts are supported, got {self.num_hosts}")

        self.action_space = spaces.Discrete(1 + NUM_ACTION_TYPES * MAX_HOSTS)
        size = MAX_HOSTS * HOST_FEATURES + MAX_HOSTS**2 + MAX_HOSTS + 1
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
        return np.concatenate([
            status.ravel(),
            np.hstack([monitored, self._map_features]).ravel(),
            self._adjacency.ravel(),
            self._present,
            obs[-1:],
        ])

    def reset(self, **kwargs: Any) -> tuple[np.ndarray, dict[str, Any]]:
        obs, info = self.env.reset(**kwargs)
        return self._pad(obs), info

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if action > 0:
            kind, host = divmod(int(action) - 1, MAX_HOSTS)
            if host >= self.num_hosts:
                raise ValueError(f"Action {action} targets padding host {host}")
            action = 1 + kind * self.num_hosts + host
        obs, reward, terminated, truncated, info = self.env.step(int(action))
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


class ManyNetworks(gym.Env):
    """Play every episode on a network picked at random from a fixed list."""

    def __init__(self, networks: list[GraphObservation]) -> None:
        self.networks = networks
        self.current = networks[0]
        self.observation_space = self.current.observation_space
        self.action_space = self.current.action_space

    @property
    def crown_jewel_host(self) -> int:
        return self.current.crown_jewel_host

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        self.current = self.networks[self.np_random.integers(len(self.networks))]
        return self.current.reset(seed=seed)

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        return self.current.step(action)

    def get_action_mask(self) -> np.ndarray:
        return self.current.get_action_mask()
