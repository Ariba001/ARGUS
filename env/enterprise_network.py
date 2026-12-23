"""ARGUS Enterprise Network Defence Gymnasium environment.

A 7-host, 4-subnet enterprise network (DMZ, USER_LAN, APP_TIER, CROWN)
where a Blue defender chooses actions each step and a Red attacker advances
toward the Crown Jewel (DB) host.

See ``docs/env_contract.md`` for the full specification.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import networkx as nx
import numpy as np
from gymnasium import spaces

from env.blue_actions import BlueActionResult, BlueActionType, SimulatedBlue
from env.graph import build_network, get_host
from env.models.host import AvailabilityStatus, CompromiseState, Host, OSType
from env.red_actions import SimulatedRed
from env.red_scripted import ScriptedRed, find_attack_routes
from env.reward import MultiObjectiveReward, RewardConfig, load_reward_config

# -------------------------------------------------------------------- #
# Constants                                                              #
# -------------------------------------------------------------------- #

NUM_HOSTS: int = 7
NUM_SUBNETS: int = 4

# Subnet membership for the enterprise topology
# Built from build_network() - 7 hosts across 4 subnets
# DMZ: 2 hosts (dmz-0, dmz-1) - host_ids 0, 1
# USER_LAN: 2 hosts (user-0, user-1) - host_ids 2, 3
# APP_TIER: 2 hosts (app-0, app-1) - host_ids 4, 5
# CROWN: 1 host (crown-0) - host_id 6 (Crown Jewel / DB)

CROWN_JEWEL_HOST: int = 6  # The DB/crown jewel host

# Action space constants
NUM_BLUE_ACTIONS: int = 6  # MONITOR, DEEP_HOST_SCAN, DEPLOY_HONEYFILE, KILL_MALICIOUS_PROCESS, ISOLATE_HOST, RESTORE_FROM_BACKUP
DEFAULT_MAX_STEPS: int = 20  # Slightly longer for larger network


class EnterpriseNetworkDefenceEnv(gym.Env):
    """Gymnasium environment: Blue defends an enterprise network from Red attacker.

    Observation:
        Flat int32 vector of length ``NUM_HOSTS * 4``.
        ``[compromise_state_0, availability_0, alert_level_0, honeyfile_0, ...]``
        Compromise state: 0=CLEAN, 1=EXPLOITED, 2=ESCALATED, 3=PIVOTABLE
        Availability: 0=ONLINE, 1=ISOLATED, 2=DEGRADED
        Alert level: 0-3
        Honeyfile: 0/1

    Action space:
        ``Discrete(1 + NUM_BLUE_ACTIONS * NUM_HOSTS)`` → ``Discrete(43)``
        0 = NOOP
        1..7 = MONITOR(host 0..6)
        8..14 = DEEP_HOST_SCAN(host 0..6)
        15..21 = DEPLOY_HONEYFILE(host 0..6)
        22..28 = KILL_MALICIOUS_PROCESS(host 0..6)
        29..35 = ISOLATE_HOST(host 0..6)
        36..42 = RESTORE_FROM_BACKUP(host 0..6)

    Determinism:
        All randomness via ``np.random.Generator(seed)``.
        Same seed  ⟹  identical trajectory.
    """

    metadata: dict[str, Any] = {"render_modes": []}

    def __init__(
        self,
        max_steps: int = DEFAULT_MAX_STEPS,
        reward_config: RewardConfig | None = None,
        reward_config_path: str | None = None,
        use_scripted_red: bool = True,
        red_seed: int = 42,
        blue_seed: int = 42,
        graph_seed: int = 0,
        specs: list | None = None,
    ) -> None:
        super().__init__()

        self.max_steps: int = max_steps
        self.use_scripted_red = use_scripted_red
        self.graph_seed = graph_seed
        self.specs = specs

        # Build the network graph
        self._network_graph: nx.DiGraph = build_network(specs=specs, seed=graph_seed)

        # Load reward configuration
        if reward_config is not None:
            self._reward_config = reward_config
        elif reward_config_path is not None:
            self._reward_config = load_reward_config(reward_config_path)
        else:
            self._reward_config = load_reward_config()

        # Initialize reward calculator
        self._reward_calculator = MultiObjectiveReward(config=self._reward_config)

        # Spaces
        self.observation_space = spaces.Box(
            low=0,
            high=3,
            shape=(NUM_HOSTS * 4,),
            dtype=np.int32,
        )
        self.action_space = spaces.Discrete(1 + NUM_BLUE_ACTIONS * NUM_HOSTS)

        # Create host objects from the graph
        self._hosts: dict[int, Host] = {}
        for host_id in range(NUM_HOSTS):
            host = get_host(self._network_graph, host_id)
            # Reset state
            host.compromise_state = CompromiseState.CLEAN
            host.decoy_active = False
            host.availability_status = AvailabilityStatus.ONLINE
            self._hosts[host_id] = host

        # Get adjacency from the network graph for Blue visibility
        self._adjacency: dict[int, list[int]] = {}
        for node in self._network_graph.nodes():
            neighbors = list(self._network_graph.successors(node)) + list(self._network_graph.predecessors(node))
            self._adjacency[node] = list(set(neighbors))

        # Initialize Red Team
        self.crown_jewel_host: int = CROWN_JEWEL_HOST
        self.attack_routes: list[list[int]] = find_attack_routes(
            self._network_graph, 0, CROWN_JEWEL_HOST
        )
        self._red: ScriptedRed = ScriptedRed(attack_path=self.attack_routes[0])
        self._simulated_red: SimulatedRed = SimulatedRed(seed=red_seed)
        self._red_current_host: int = 0  # Start at DMZ entry point (host 0)

        # Initialize Blue Team
        self._blue: SimulatedBlue = SimulatedBlue(num_hosts=NUM_HOSTS, seed=blue_seed)

        # Initialize Blue Team observations
        self._init_blue_observations()

        # Episode state
        self._step_count: int = 0
        self._rng: np.random.Generator = np.random.default_rng()
        self._crown_compromised_this_episode: bool = False
        self._red_contained_before_crown: bool = False
        self._previous_red_position: int = 0

    def _init_blue_observations(self) -> None:
        """Initialize Blue Team observations for all hosts."""
        from env.blue_actions import HostObservation

        observations = {}
        for host_id, host in self._hosts.items():
            # Host 0 (DMZ entry) starts as EXPLOITED in ground truth
            if host_id == 0:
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
            self._blue = SimulatedBlue(num_hosts=NUM_HOSTS, seed=seed)

        # Reset host states
        for host in self._hosts.values():
            host.compromise_state = CompromiseState.CLEAN
            host.availability_status = AvailabilityStatus.ONLINE
            host.decoy_active = False

        # Red starts with host 0 (DMZ entry) compromised
        self._hosts[0].compromise_state = CompromiseState.EXPLOITED
        self._red = ScriptedRed(attack_path=self.attack_routes[0])
        self._simulated_red.reset(initial_host_id=0)
        self._red_current_host = 0
        self._previous_red_position = 0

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

        if self._hosts[CROWN_JEWEL_HOST].compromise_state != CompromiseState.CLEAN:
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
        arr = np.zeros(NUM_HOSTS, dtype=np.int32)
        for host_id, host in self._hosts.items():
            if host.compromise_state != CompromiseState.CLEAN:
                arr[host_id] = 1
        return arr

    def _get_isolated_array(self) -> np.ndarray:
        arr = np.zeros(NUM_HOSTS, dtype=np.int32)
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
        action_type_idx = action_idx // NUM_HOSTS
        target_host = action_idx % NUM_HOSTS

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

        if self._hosts[CROWN_JEWEL_HOST].compromise_state == CompromiseState.PIVOTABLE:
            self._reward_calculator.record_exfiltration(
                CROWN_JEWEL_HOST, success=True, honeyfile_detected=False
            )

    # ---------------------------------------------------------------- #
    #  Helpers                                                           #
    # ---------------------------------------------------------------- #

    def _get_obs(self) -> np.ndarray:
        obs = np.empty(NUM_HOSTS * 4, dtype=np.int32)
        for i in range(NUM_HOSTS):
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
        return obs

    def _get_info(self) -> dict[str, Any]:
        compromised = np.zeros(NUM_HOSTS, dtype=np.int32)
        isolated = np.zeros(NUM_HOSTS, dtype=np.int32)
        availability = np.zeros(NUM_HOSTS, dtype=np.int32)  # 0=ONLINE, 1=ISOLATED, 2=DEGRADED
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