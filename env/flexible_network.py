"""Flexible Network Defence Environment for ARGUS.

A unified Gymnasium environment that works with any network topology
(original 5-host, enterprise 7-host, or randomized topologies).
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import networkx as nx
import numpy as np
from gymnasium import spaces

from env.blue_actions import CLEANING_ACTIONS, BlueActionResult, BlueActionType, SimulatedBlue
from env.graph import build_network, get_host
from env.models.host import AvailabilityStatus, CompromiseState, Host, OSType
from env.red_actions import SimulatedRed
from env.red_scripted import ScriptedRed, VaryingRed, find_attack_routes
from env.random_topology import GeneratedTopology, generate_random_topology, TopologyConfig
from env.reward import MultiObjectiveReward, RewardConfig, load_reward_config


NUM_BLUE_ACTIONS: int = 6  # MONITOR, DEEP_HOST_SCAN, DEPLOY_HONEYFILE, KILL_MALICIOUS_PROCESS, ISOLATE_HOST, RESTORE_FROM_BACKUP
DEFAULT_MAX_STEPS: int = 20


class FlexibleNetworkDefenceEnv(gym.Env):
    """Gymnasium environment: Blue defends a configurable network from Red attacker.

    Supports:
    - Original 5-host topology (from env.network)
    - Enterprise 7-host topology (from env.enterprise_network)
    - Randomized topologies (from env.random_topology)

    Observation:
        Flat int32 vector of length ``num_hosts * 4``.
        ``[compromise_state_0, availability_0, alert_level_0, honeyfile_0, ...]``
        Compromise state: 0=CLEAN, 1=EXPLOITED, 2=ESCALATED, 3=PIVOTABLE
        Availability: 0=ONLINE, 1=ISOLATED, 2=DEGRADED
        Alert level: 0-3
        Honeyfile: 0/1

    Action space:
        ``Discrete(1 + NUM_BLUE_ACTIONS * num_hosts)``
        0 = NOOP
        1..num_hosts = MONITOR(host 0..num_hosts-1)
        num_hosts+1..2*num_hosts = DEEP_HOST_SCAN(host 0..num_hosts-1)
        2*num_hosts+1..3*num_hosts = DEPLOY_HONEYFILE(host 0..num_hosts-1)
        3*num_hosts+1..4*num_hosts = KILL_MALICIOUS_PROCESS(host 0..num_hosts-1)
        4*num_hosts+1..5*num_hosts = ISOLATE_HOST(host 0..num_hosts-1)
        5*num_hosts+1..6*num_hosts = RESTORE_FROM_BACKUP(host 0..num_hosts-1)

    Determinism:
        All randomness via ``np.random.Generator(seed)``.
        Same seed  ⟹  identical trajectory.
    """

    metadata: dict[str, Any] = {"render_modes": []}

    def __init__(
        self,
        topology: GeneratedTopology | str | None = None,
        topology_config: TopologyConfig | None = None,
        max_steps: int = DEFAULT_MAX_STEPS,
        reward_config: RewardConfig | None = None,
        reward_config_path: str | None = None,
        use_scripted_red: bool = True,
        red_seed: int = 42,
        blue_seed: int = 42,
        graph_seed: int = 0,
        attacker: str = "scripted",
        observe_progress: bool = False,
    ) -> None:
        super().__init__()

        if attacker not in ("scripted", "varying"):
            raise ValueError(f"Unknown attacker: {attacker}")
        self.attacker = attacker
        self.observe_progress = observe_progress

        self.max_steps: int = max_steps
        self.use_scripted_red = use_scripted_red

        # Resolve topology
        if isinstance(topology, str):
            topology = self._get_preset_topology(topology)
        elif topology is None and topology_config is not None:
            topology = generate_random_topology(topology_config)
        elif topology is None:
            # Default to enterprise topology
            topology = self._get_preset_topology("enterprise")

        self._topology: GeneratedTopology = topology
        self._network_graph: nx.DiGraph = topology.graph
        self._adjacency: dict[int, list[int]] = topology.adjacency
        self._subnet_map: dict[int, str] = topology.subnet_map
        self._crown_jewel_host: int = topology.crown_jewel_host
        self._entry_point_host: int = topology.entry_point_host
        self._num_hosts: int = topology.num_hosts
        self.crown_jewel_host: int = topology.crown_jewel_host
        self.attack_routes: list[list[int]] = find_attack_routes(
            topology.graph, topology.entry_point_host, topology.crown_jewel_host
        )

        # Load reward configuration
        if reward_config is not None:
            self._reward_config = reward_config
        elif reward_config_path is not None:
            self._reward_config = load_reward_config(reward_config_path)
        else:
            self._reward_config = load_reward_config()

        # Initialize reward calculator
        self._reward_calculator = MultiObjectiveReward(config=self._reward_config)

        # Spaces - dynamically sized based on number of hosts
        self.observation_space = spaces.Box(
            low=0,
            high=3,
            shape=(self._num_hosts * 5 + 1 if observe_progress else self._num_hosts * 4,),
            dtype=np.float32 if observe_progress else np.int32,
        )
        self.action_space = spaces.Discrete(1 + NUM_BLUE_ACTIONS * self._num_hosts)

        # Create host objects from the graph
        self._hosts: dict[int, Host] = {}
        for host_id in range(self._num_hosts):
            host = get_host(self._network_graph, host_id)
            # Reset state
            host.compromise_state = CompromiseState.CLEAN
            host.decoy_active = False
            host.availability_status = AvailabilityStatus.ONLINE
            self._hosts[host_id] = host

        # Initialize Red Team
        self._red: ScriptedRed = ScriptedRed(attack_path=self.attack_routes[0])
        self._simulated_red: SimulatedRed = SimulatedRed(seed=red_seed)

        # Red starts at entry point
        self._red_current_host: int = self._entry_point_host

        # Initialize Blue Team
        self._blue: SimulatedBlue = SimulatedBlue(num_hosts=self._num_hosts, seed=blue_seed)

        # Initialize Blue Team observations
        self._init_blue_observations()

        # Episode state
        self._step_count: int = 0
        self._rng: np.random.Generator = np.random.default_rng()
        self._crown_compromised_this_episode: bool = False
        self._red_contained_before_crown: bool = False
        self._previous_red_position: int = self._entry_point_host

    def _get_preset_topology(self, name: str) -> GeneratedTopology:
        """Get a preset topology by name."""
        if name == "original" or name == "5-host":
            # Build original 5-host topology
            from env.network import ADJACENCY

            # Create a simple graph for the original topology
            graph = nx.DiGraph()
            for i in range(5):
                host = _make_original_host(i)
                graph.add_node(i, host=host)

            for src, neighbors in ADJACENCY.items():
                for dst in neighbors:
                    graph.add_edge(src, dst, attr=EdgeAttr(
                        latency_ms=1,
                        bandwidth="1gbps",
                        firewall_rules=[],
                        is_monitored=False,
                        is_firewall=False,
                    ))

            # Build adjacency
            adjacency = {}
            for node in graph.nodes():
                neighbors = list(graph.successors(node)) + list(graph.predecessors(node))
                adjacency[node] = list(set(neighbors))

            # Subnet map for original (all single subnet)
            subnet_map = {i: "ENTERPRISE" for i in range(5)}

            return GeneratedTopology(
                graph=graph,
                num_hosts=5,
                num_subnets=1,
                crown_jewel_host=4,  # DB
                entry_point_host=0,  # Internet
                adjacency=adjacency,
                subnet_map=subnet_map,
                specs=[],
            )

        elif name == "enterprise" or name == "7-host":
            # Use the enterprise topology from env.graph
            graph = build_network(seed=0)
            subnet_map = {node: data["host"].subnet for node, data in graph.nodes(data=True)}
            first_host_in = {subnet: node for node, subnet in reversed(subnet_map.items())}
            return GeneratedTopology(
                graph=graph,
                num_hosts=graph.number_of_nodes(),
                num_subnets=len(first_host_in),
                crown_jewel_host=first_host_in[SubnetID.CROWN.value],
                entry_point_host=first_host_in[SubnetID.DMZ.value],
                adjacency={node: list(graph.successors(node)) for node in graph.nodes()},
                subnet_map=subnet_map,
                specs=default_subnet_specs(),
            )

        else:
            raise ValueError(f"Unknown preset topology: {name}")

    def _init_blue_observations(self) -> None:
        """Initialize Blue Team observations for all hosts."""
        from env.blue_actions import HostObservation

        observations = {}
        for host_id, host in self._hosts.items():
            # Entry point host starts as EXPLOITED in ground truth
            if host_id == self._entry_point_host:
                observed_compromise = CompromiseState.EXPLOITED
                alert_level = 1
            else:
                observed_compromise = CompromiseState.CLEAN
                alert_level = 0

            observations[host_id] = HostObservation(
                host_id=host_id,
                hostname=host.hostname,
                subnet=host.subnet,
                os_type=host.os_type,
                open_ports=host.open_ports.copy(),
                observed_compromise_state=observed_compromise,
                observed_availability=AvailabilityStatus.ONLINE,
                alert_level=alert_level,
                honeyfile_deployed=False,
                monitoring_active=False,
                last_scan_tick=-1,
                scan_confidence=0.0,
                staleness_ticks=0,
            )
        self._blue.reset(observations)

    # ---------------------------------------------------------------- #
    #  Gymnasium API                                                     #
    # ---------------------------------------------------------------- #

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Reset the environment to the initial state."""
        super().reset(seed=seed)

        # Seed the RNG
        self._rng = np.random.default_rng(seed)
        if seed is not None:
            self._simulated_red = SimulatedRed(seed=seed)
            self._blue = SimulatedBlue(num_hosts=self._num_hosts, seed=seed)

        # Reset host states
        for host in self._hosts.values():
            host.compromise_state = CompromiseState.CLEAN
            host.availability_status = AvailabilityStatus.ONLINE
            host.decoy_active = False

        # Red starts with entry point compromised
        self._hosts[self._entry_point_host].compromise_state = CompromiseState.EXPLOITED
        if self.attacker == "varying":
            self._red = VaryingRed(self.np_random, self.attack_routes)
        else:
            self._red = ScriptedRed(attack_path=self.attack_routes[0])
        self._simulated_red.reset(initial_host_id=self._entry_point_host)
        self._red_current_host = self._entry_point_host
        self._previous_red_position = self._entry_point_host

        # Reset Blue Team
        self._init_blue_observations()
        # Update observations from ground truth
        self._update_blue_observations()

        # Reset reward calculator
        self._reward_calculator.reset()
        self._crown_compromised_this_episode = False
        self._red_contained_before_crown = False

        self._step_count = 0

        return self._get_obs(), self._get_info()

    def step(
        self,
        action: int,
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Execute one environment step."""
        assert self.action_space.contains(action), f"Invalid action: {action}"

        self._step_count += 1

        # ---- 1. Blue action ---- #
        self._apply_blue_action(action)
        for host_id in self._blue.pop_completed_restorations():
            self._hosts[host_id].compromise_state = CompromiseState.CLEAN
            self._hosts[host_id].availability_status = AvailabilityStatus.ONLINE

        # ---- 2. Red action ---- #
        if self.use_scripted_red:
            # Get arrays for Red to work with
            compromised_arr = self._get_compromised_array()
            isolated_arr = self._get_isolated_array()

            # Track which hosts were compromised before
            compromised_before = {i for i, v in enumerate(compromised_arr) if v == 1}

            self._red_current_host = self._red.act(compromised_arr, isolated_arr)

            # Find newly compromised hosts and update actual host objects
            compromised_after = {i for i, v in enumerate(compromised_arr) if v == 1}
            newly_compromised = compromised_after - compromised_before
            for host_id in newly_compromised:
                if self._hosts[host_id].compromise_state == CompromiseState.CLEAN:
                    self._hosts[host_id].compromise_state = CompromiseState.EXPLOITED
        else:
            self._execute_simulated_red_actions()

        # Red was contained only if it tried to move and isolation stopped it.
        # Standing still is not enough: Red also waits between advances.
        if self.use_scripted_red and self._red.last_move_blocked:
            self._red_contained_before_crown = True

        # ---- 3. Update Blue observations from ground truth ---- #
        self._update_blue_observations()

        # ---- 4. Compute reward ---- #
        reward_breakdown = self._reward_calculator.compute_step_reward(
            hosts=self._hosts,
            compromised_hosts=self._get_compromised_host_ids(),
            isolated_hosts=self._get_isolated_host_ids(),
            step_count=self._step_count,
            max_steps=self.max_steps,
        )
        reward = reward_breakdown.total()

        # ---- 5. Check termination ---- #
        terminated: bool = False
        truncated: bool = False

        if self._hosts[self._crown_jewel_host].compromise_state != CompromiseState.CLEAN:
            self._crown_compromised_this_episode = True
            terminated = True
        elif self._step_count >= self.max_steps:
            truncated = True

        # Add terminal reward if episode ended
        if terminated or truncated:
            terminal_reward = self._reward_calculator.compute_terminal_reward(
                terminated=terminated,
                truncated=truncated,
                db_compromised=self._crown_compromised_this_episode,
                red_contained_before_db=self._red_contained_before_crown,
            )
            reward += terminal_reward

        return self._get_obs(), reward, terminated, truncated, self._get_info()

    # ---------------------------------------------------------------- #
    #  Simulated Red Team actions                                         #
    # ---------------------------------------------------------------- #

    def _execute_simulated_actions(self) -> None:
        self._execute_simulated_red_actions()

    def _execute_simulated_red_actions(self) -> None:
        pass

    def _get_compromised_array(self) -> np.ndarray:
        arr = np.zeros(self._num_hosts, dtype=np.int32)
        for host_id, host in self._hosts.items():
            if host.compromise_state != CompromiseState.CLEAN:
                arr[host_id] = 1
        return arr

    def _get_isolated_array(self) -> np.ndarray:
        arr = np.zeros(self._num_hosts, dtype=np.int32)
        for host_id, host in self._hosts.items():
            if host.availability_status == AvailabilityStatus.ISOLATED:
                arr[host_id] = 1
        return arr

    def _get_compromised_host_ids(self) -> set[int]:
        return {
            host_id
            for host_id, host in self._hosts.items()
            if host.compromise_state != CompromiseState.CLEAN
        }

    def _get_isolated_host_ids(self) -> set[int]:
        return {
            host_id
            for host_id, host in self._hosts.items()
            if host.availability_status == AvailabilityStatus.ISOLATED
        }

    # ---------------------------------------------------------------- #
    #  Blue actions                                                      #
    # ---------------------------------------------------------------- #

    def _apply_blue_action(self, action: int) -> BlueActionResult | None:
        """Apply a Blue agent action to the environment state."""
        if action == 0:
            self._blue.wait()
            self._reward_calculator.set_action("NOOP", None, {"false_positive": False})
            return None

        # Decode action
        action_idx = action - 1
        action_type_idx = action_idx // self._num_hosts
        target_host = action_idx % self._num_hosts

        action_types = [
            BlueActionType.MONITOR,
            BlueActionType.DEEP_HOST_SCAN,
            BlueActionType.DEPLOY_HONEYFILE,
            BlueActionType.KILL_MALICIOUS_PROCESS,
            BlueActionType.ISOLATE_HOST,
            BlueActionType.RESTORE_FROM_BACKUP,
        ]

        if action_type_idx >= len(action_types):
            raise ValueError(f"Invalid action type index: {action_type_idx}")

        action_type = action_types[action_type_idx]

        # Get true compromise states for detection logic
        true_states = {h_id: h.compromise_state for h_id, h in self._hosts.items()}

        try:
            if target_host == self._entry_point_host and action_type in CLEANING_ACTIONS:
                raise ValueError("Red's entry point cannot be cleaned")
            result = self._blue.execute_action(
                action_type=action_type,
                target_host_id=target_host,
                true_host_states=true_states,
            )

            # Apply effects to actual host states
            self._apply_blue_action_effects(action_type, target_host, result)

            # Record action for reward calculation
            self._reward_calculator.set_action(
                action_type.name,
                target_host,
                {
                    "success": result.success,
                    "detection_occurred": result.detection_occurred,
                    "false_positive": result.false_positive,
                    "compromise_state_changes": result.compromise_state_changes,
                    "availability_impact": result.availability_impact,
                    "recovery_ticks_remaining": result.recovery_ticks_remaining,
                },
            )

            # Record detection events for reward
            if result.detection_occurred and not result.false_positive:
                if action_type == BlueActionType.MONITOR:
                    self._reward_calculator.record_detection("monitor", target_host)
                elif action_type == BlueActionType.DEEP_HOST_SCAN:
                    self._reward_calculator.record_detection("scan", target_host)
                elif action_type == BlueActionType.KILL_MALICIOUS_PROCESS:
                    self._reward_calculator.record_detection(
                        "kill_process", target_host
                    )

            if action_type == BlueActionType.DEPLOY_HONEYFILE:
                pass

            if action_type == BlueActionType.ISOLATE_HOST and result.detection_occurred:
                self._reward_calculator.record_containment(
                    target_host, action_type.value, prevented_spread=True
                )

            return result

        except ValueError as e:
            self._blue.wait()
            self._reward_calculator.set_action(
                action_type.name,
                target_host,
                {"false_positive": False, "error": str(e)},
            )
            return BlueActionResult(
                success=False,
                target_host=self._hosts.get(target_host),
                action_type=action_type,
                events=[f"Action failed: {e}"],
                detection_occurred=False,
                false_positive=False,
                compromise_state_changes={},
                availability_impact=0.0,
            )

    def _apply_blue_action_effects(
        self,
        action_type: BlueActionType,
        target_host_id: int,
        result: BlueActionResult,
    ) -> None:
        host = self._hosts.get(target_host_id)
        if not host:
            return

        for h_id, new_state in result.compromise_state_changes.items():
            if h_id in self._hosts:
                self._hosts[h_id].compromise_state = new_state

        if action_type == BlueActionType.ISOLATE_HOST:
            host.availability_status = AvailabilityStatus.ISOLATED
        elif action_type == BlueActionType.RESTORE_FROM_BACKUP:
            host.availability_status = AvailabilityStatus.DEGRADED

        if action_type == BlueActionType.DEPLOY_HONEYFILE:
            host.decoy_active = True

    def _update_blue_observations(self) -> None:
        true_states = {
            h_id: (h.compromise_state, h.availability_status)
            for h_id, h in self._hosts.items()
        }

        for host_id, (true_compromise, true_availability) in true_states.items():
            self._blue.update_observation(host_id, true_compromise, true_availability)

        for host_id, host in self._hosts.items():
            if host.decoy_active and host.compromise_state != CompromiseState.CLEAN:
                self._blue.host_observations[host_id].honeyfile_deployed = False
                host.decoy_active = False
                self._reward_calculator.record_honeyfile_trigger(host_id)
                self._reward_calculator.record_detection("honeyfile", host_id)

        if self._hosts[self._crown_jewel_host].compromise_state == CompromiseState.PIVOTABLE:
            self._reward_calculator.record_exfiltration(
                self._crown_jewel_host, success=True, honeyfile_detected=False
            )

    # ---------------------------------------------------------------- #
    #  Helpers                                                           #
    # ---------------------------------------------------------------- #

    def _get_obs(self) -> np.ndarray:
        obs = np.empty(self._num_hosts * 4, dtype=np.int32)
        for i in range(self._num_hosts):
            blue_obs = self._blue.host_observations.get(i)
            if blue_obs:
                comp_state_map = {
                    CompromiseState.CLEAN: 0,
                    CompromiseState.EXPLOITED: 1,
                    CompromiseState.ESCALATED: 2,
                    CompromiseState.PIVOTABLE: 3,
                }
                comp_val = comp_state_map.get(blue_obs.observed_compromise_state, 0)

                avail_map = {
                    AvailabilityStatus.ONLINE: 0,
                    AvailabilityStatus.ISOLATED: 1,
                    AvailabilityStatus.DEGRADED: 2,
                }
                avail_val = avail_map.get(blue_obs.observed_availability, 0)

                alert_val = blue_obs.alert_level
                honey_val = 1 if blue_obs.honeyfile_deployed else 0
            else:
                comp_val = 0
                avail_val = 0
                alert_val = 0
                honey_val = 0

            obs[4 * i] = comp_val
            obs[4 * i + 1] = avail_val
            obs[4 * i + 2] = alert_val
            obs[4 * i + 3] = honey_val

        if self.observe_progress:
            monitored = [host in self._blue.monitoring_hosts for host in range(self._num_hosts)]
            progress = self._step_count / self.max_steps
            return np.array([*obs, *monitored, progress], dtype=np.float32)
        return obs

    def _get_info(self) -> dict[str, Any]:
        compromised = np.zeros(self._num_hosts, dtype=np.int32)
        isolated = np.zeros(self._num_hosts, dtype=np.int32)
        availability = np.zeros(self._num_hosts, dtype=np.int32)  # 0=ONLINE, 1=ISOLATED, 2=DEGRADED
        for host_id, host in self._hosts.items():
            if host.compromise_state != CompromiseState.CLEAN:
                compromised[host_id] = 1
            if host.availability_status == AvailabilityStatus.ISOLATED:
                isolated[host_id] = 1
                availability[host_id] = 1
            elif host.availability_status == AvailabilityStatus.DEGRADED:
                availability[host_id] = 2

        return {
            "step": self._step_count,
            "red_position": self._red_current_host,
            "compromised": compromised,
            "isolated": isolated,
            "availability": availability,
            "crown_jewel_host": self._crown_jewel_host,
            "entry_point_host": self._entry_point_host,
            "num_hosts": self._num_hosts,
            "host_states": {
                host_id: {
                    "compromise_state": host.compromise_state.value,
                    "availability": host.availability_status.value,
                    "decoy_active": host.decoy_active,
                }
                for host_id, host in self._hosts.items()
            },
            "reward_breakdown": self._reward_calculator.get_episode_summary(),
        }

    def get_host_criticality(self, host_id: int) -> int:
        """Return how important a host is to the business, from 1 to 5."""
        return self._hosts[host_id].business_criticality

    def get_host_name(self, host_id: int) -> str:
        """Return a host's name, such as "firewall"."""
        return self._hosts[host_id].hostname

    def get_reward_calculator(self) -> MultiObjectiveReward:
        return self._reward_calculator

    def get_blue_team(self) -> SimulatedBlue:
        return self._blue

    def get_red_team(self) -> ScriptedRed | SimulatedRed:
        return self._red if self.use_scripted_red else self._simulated_red

    def get_adjacency(self) -> dict[int, list[int]]:
        """Return the network adjacency for GNN edge construction."""
        return self._adjacency

    def get_network_graph(self) -> nx.DiGraph:
        """Return the NetworkX graph."""
        return self._network_graph

    def get_topology(self) -> GeneratedTopology:
        """Return the topology metadata."""
        return self._topology

    def get_edge_index(self) -> list[list[int]]:
        """Return edge index for GNN."""
        edges = []
        for src, neighbors in self._adjacency.items():
            for dst in neighbors:
                edges.append([src, dst])
        return edges

    def get_action_mask(self) -> np.ndarray:
        """Get a boolean mask of legal actions for the current state.

        Returns:
            Boolean array of shape (action_space.n,) where True indicates
            the action is legal (preconditions satisfied) and False indicates illegal.
        """
        num_actions = self.action_space.n
        mask = np.ones(num_actions, dtype=bool)

        # NOOP (action 0) is always legal
        mask[0] = True

        # Check each action type for each target host
        action_types = [
            BlueActionType.MONITOR,
            BlueActionType.DEEP_HOST_SCAN,
            BlueActionType.DEPLOY_HONEYFILE,
            BlueActionType.KILL_MALICIOUS_PROCESS,
            BlueActionType.ISOLATE_HOST,
            BlueActionType.RESTORE_FROM_BACKUP,
        ]

        for action_type_idx, action_type in enumerate(action_types):
            for target_host in range(self._num_hosts):
                action_idx = 1 + action_type_idx * self._num_hosts + target_host
                if action_idx >= num_actions:
                    continue

                can_execute, _ = self._blue.can_execute_action(action_type, target_host)

                # Business rule: the crown jewel cannot be isolated
                # This prevents the defender from accidentally cutting off critical business operations
                if (
                    action_type == BlueActionType.ISOLATE_HOST
                    and target_host == self._crown_jewel_host
                ):
                    can_execute = False

                # Red attacks from its entry point, which Blue does not control
                if target_host == self._entry_point_host and action_type in CLEANING_ACTIONS:
                    can_execute = False

                mask[action_idx] = can_execute

        return mask


# Import needed for preset topology
from env.network import ADJACENCY
from env.models.host import EdgeAttr
from env.models.subnet import SubnetID, default_subnet_specs


def _make_original_host(host_id: int) -> Host:
    """Create host for original 5-host topology."""
    host_configs = {
        0: {"hostname": "internet", "subnet": "EXTERNAL", "os": OSType.LINUX, "ports": [80, 443], "patch": 0.8, "crit": 3},
        1: {"hostname": "firewall", "subnet": "DMZ", "os": OSType.LINUX, "ports": [22, 80, 443], "patch": 0.9, "crit": 5},
        2: {"hostname": "workstation", "subnet": "USER_LAN", "os": OSType.WINDOWS, "ports": [135, 445, 3389], "patch": 0.5, "crit": 4},
        3: {"hostname": "server", "subnet": "APP_TIER", "os": OSType.LINUX, "ports": [22, 80, 443, 8080], "patch": 0.7, "crit": 5},
        4: {"hostname": "db", "subnet": "CROWN", "os": OSType.LINUX, "ports": [5432], "patch": 0.6, "crit": 5},
    }
    cfg = host_configs[host_id]
    return Host(
        host_id=host_id,
        hostname=cfg["hostname"],
        subnet=cfg["subnet"],
        os_type=cfg["os"],
        open_ports=cfg["ports"],
        patch_level=cfg["patch"],
        business_criticality=cfg["crit"],
    )


if __name__ == "__main__":
    # Test flexible environment with different topologies
    print("Testing FlexibleNetworkDefenceEnv...")

    # Test 1: Original topology
    print("\n1. Original 5-host topology:")
    env = FlexibleNetworkDefenceEnv(topology="original", max_steps=10)
    obs, info = env.reset(seed=42)
    print(f"   Observation shape: {obs.shape}")
    print(f"   Action space: {env.action_space}")
    print(f"   Crown jewel: {info['crown_jewel_host']}, Entry: {info['entry_point_host']}")
    env.close()

    # Test 2: Enterprise topology
    print("\n2. Enterprise 7-host topology:")
    env = FlexibleNetworkDefenceEnv(topology="enterprise", max_steps=10)
    obs, info = env.reset(seed=42)
    print(f"   Observation shape: {obs.shape}")
    print(f"   Action space: {env.action_space}")
    print(f"   Crown jewel: {info['crown_jewel_host']}, Entry: {info['entry_point_host']}")
    env.close()

    # Test 3: Random topology
    print("\n3. Random topology:")
    env = FlexibleNetworkDefenceEnv(topology_config=TopologyConfig(seed=123), max_steps=10)
    obs, info = env.reset(seed=42)
    print(f"   Observation shape: {obs.shape}")
    print(f"   Action space: {env.action_space}")
    print(f"   Crown jewel: {info['crown_jewel_host']}, Entry: {info['entry_point_host']}")
    print(f"   Num hosts: {info['num_hosts']}")
    env.close()

    print("\nAll tests passed!")