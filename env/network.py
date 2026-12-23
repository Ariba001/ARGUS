"""ARGUS Network Defence Gymnasium environment.

A 5-host, 2-subnet network where a Blue defender chooses actions each
step and a Red attacker advances toward the DB host.

See ``docs/env_contract.md`` for the full specification.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from env.attacks import DISGUISE, Attack, new_attacks, training_attacks
from env.blue_actions import CLEANING_ACTIONS, BlueActionResult, BlueActionType, SimulatedBlue
from env.game_maps import CLASSIC, CRITICALITY, MAX_MOVES, GameMap
from env.models.host import AvailabilityStatus, CompromiseState, Host, OSType
from env.red_actions import SimulatedRed
from env.red_scripted import (
    ATTACK_ROUTES,
    DesignedRed,
    ScriptedRed,
    VaryingRed,
    find_attack_routes,
)
from env.reward import MultiObjectiveReward, RewardConfig, load_reward_config

# -------------------------------------------------------------------- #
# Constants                                                              #
# -------------------------------------------------------------------- #

NUM_HOSTS: int = 5
NUM_SUBNETS: int = 2

# Host names (for readability only)
INTERNET: int = 0
FIREWALL: int = 1
WORKSTATION: int = 2
SERVER: int = 3
DB: int = 4

# Subnet membership
SUBNETS: dict[int, list[int]] = {
    0: [INTERNET, FIREWALL],  # DMZ
    1: [WORKSTATION, SERVER, DB],  # Internal
}

# Adjacency list (undirected — used for Blue visibility / future use)
ADJACENCY: dict[int, list[int]] = {host: list(others) for host, others in enumerate(CLASSIC.adjacency)}

# Host specifications matching the network topology
HOST_SPECS: dict[int, dict[str, Any]] = {
    INTERNET: {
        "hostname": "internet",
        "subnet": "dmz",
        "os_type": OSType.LINUX,
        "open_ports": [],
        "patch_level": 1.0,
        "business_criticality": 1,
    },
    FIREWALL: {
        "hostname": "firewall",
        "subnet": "dmz",
        "os_type": OSType.LINUX,
        "open_ports": [22, 443],
        "patch_level": 0.9,
        "business_criticality": 3,
    },
    WORKSTATION: {
        "hostname": "workstation",
        "subnet": "internal",
        "os_type": OSType.WINDOWS,
        "open_ports": [445, 3389],
        "patch_level": 0.6,
        "business_criticality": 2,
    },
    SERVER: {
        "hostname": "server",
        "subnet": "internal",
        "os_type": OSType.LINUX,
        "open_ports": [8080, 5432],
        "patch_level": 0.8,
        "business_criticality": 4,
    },
    DB: {
        "hostname": "database",
        "subnet": "internal",
        "os_type": OSType.LINUX,
        "open_ports": [5432],
        "patch_level": 0.9,
        "business_criticality": 5,
    },
}

# The same facts for every kind of host found on a map
KIND_SPECS: dict[str, dict[str, Any]] = {spec["hostname"]: spec for spec in HOST_SPECS.values()} | {
    kind: {
        "hostname": kind,
        "subnet": subnet,
        "os_type": OSType.LINUX,
        "open_ports": ports,
        "patch_level": 0.8,
        "business_criticality": CRITICALITY[kind],
    }
    for kind, subnet, ports in (
        ("website", "dmz", [80, 443]),
        ("mail", "dmz", [25, 993]),
        ("files", "internal", [445]),
        ("backup", "internal", [22]),
    )
}

# Action space constants
# 0 = NOOP
# 1-6 = Blue actions: MONITOR, DEEP_HOST_SCAN, DEPLOY_HONEYFILE, KILL_MALICIOUS_PROCESS, ISOLATE_HOST, RESTORE_FROM_BACKUP
# Each action takes a target host (0-4), so we have 6 * 5 + 1 = 31 actions
# But we'll use a simpler Discrete space: action = action_type * NUM_HOSTS + target_host + 1
# where action_type in 0..5 (6 blue actions), target_host in 0..4
# NOOP = 0

DEFAULT_MAX_STEPS: int = 15
NUM_BLUE_ACTIONS: int = 6  # MONITOR, DEEP_HOST_SCAN, DEPLOY_HONEYFILE, KILL_MALICIOUS_PROCESS, ISOLATE_HOST, RESTORE_FROM_BACKUP

# -------------------------------------------------------------------- #
# Environment                                                           #
# -------------------------------------------------------------------- #


class NetworkDefenceEnv(gym.Env):
    """Gymnasium environment: Blue defends a network from Red attacker.

    Observation:
        Flat int32 vector of length ``NUM_HOSTS * 4``.
        ``[compromise_state_0, availability_0, alert_level_0, honeyfile_0, ...]``
        Compromise state: 0=CLEAN, 1=EXPLOITED, 2=ESCALATED, 3=PIVOTABLE
        Availability: 0=ONLINE, 1=ISOLATED, 2=DEGRADED
        Alert level: 0-3
        Honeyfile: 0/1

    Action space:
        ``Discrete(1 + NUM_BLUE_ACTIONS * NUM_HOSTS)`` → ``Discrete(31)``
        0 = NOOP
        1..5 = MONITOR(host 0..4)
        6..10 = DEEP_HOST_SCAN(host 0..4)
        11..15 = DEPLOY_HONEYFILE(host 0..4)
        16..20 = KILL_MALICIOUS_PROCESS(host 0..4)
        21..25 = ISOLATE_HOST(host 0..4)
        26..30 = RESTORE_FROM_BACKUP(host 0..4)

    Determinism:
        All randomness via ``np.random.Generator(seed)``.
        Same seed  ⟹  identical trajectory.
    """

    metadata: dict[str, Any] = {"render_modes": []}  # Render modes for Gymnasium  # noqa: RUF012

    def __init__(
        self,
        max_steps: int = DEFAULT_MAX_STEPS,
        reward_config: RewardConfig | None = None,
        reward_config_path: str | None = None,
        use_scripted_red: bool = True,
        red_seed: int = 42,
        blue_seed: int = 42,
        attacker: str = "scripted",
        observe_progress: bool = False,
        game_map: GameMap | None = None,
    ) -> None:
        super().__init__()

        if attacker not in ("scripted", "varying", "designed", "new"):
            raise ValueError(f"Unknown attacker: {attacker}")
        if game_map is not None and attacker not in ("designed", "new"):
            raise ValueError("Other maps need a designed attacker")
        self.attacker = attacker
        self.observe_progress = observe_progress
        self.game_map = game_map or CLASSIC
        self.num_hosts = len(self.game_map.kinds)
        self.entry_point_host = 0
        self.crown_jewel_host = self.game_map.crown
        self.attack_routes: list[list[int]] = ATTACK_ROUTES
        # Designed attackers use every route the network allows
        self.attacks: list[Attack] = []
        if attacker in ("designed", "new"):
            self.attack_routes = find_attack_routes(
                self.game_map.graph(), self.entry_point_host, self.crown_jewel_host, MAX_MOVES
            )
            choose = training_attacks if attacker == "designed" else new_attacks
            self.attacks = choose(self.attack_routes)

        self.max_steps: int = max_steps
        self.use_scripted_red = use_scripted_red

        # Load reward configuration
        if reward_config is not None:
            self._reward_config = reward_config
        elif reward_config_path is not None:
            self._reward_config = load_reward_config(reward_config_path)
        else:
            self._reward_config = load_reward_config()

        # Initialize reward calculator
        self._reward_calculator = MultiObjectiveReward(config=self._reward_config)

        # Spaces - updated for new action/observation space
        self.observation_space = spaces.Box(
            low=0,
            high=3,
            shape=(self.num_hosts * 5 + 1 if observe_progress else self.num_hosts * 4,),
            dtype=np.float32 if observe_progress else np.int32,
        )
        self.action_space = spaces.Discrete(1 + NUM_BLUE_ACTIONS * self.num_hosts)

        # Create host objects
        self._hosts: dict[int, Host] = {}
        for host_id, kind in enumerate(self.game_map.kinds):
            spec = KIND_SPECS[kind]
            self._hosts[host_id] = Host(
                host_id=host_id,
                hostname=spec["hostname"],
                subnet=spec["subnet"],
                os_type=spec["os_type"],
                open_ports=spec["open_ports"],
                patch_level=spec["patch_level"],
                business_criticality=spec["business_criticality"],
                compromise_state=CompromiseState.CLEAN,
                decoy_active=False,
                availability_status=AvailabilityStatus.ONLINE,
            )

        # Initialize Red Team
        self._red: ScriptedRed = ScriptedRed()
        self._simulated_red: SimulatedRed = SimulatedRed(seed=red_seed)
        self._red_current_host: int = self.entry_point_host

        # Initialize Blue Team
        self._blue: SimulatedBlue = SimulatedBlue(num_hosts=self.num_hosts, seed=blue_seed)

        # Initialize Blue Team observations
        self._init_blue_observations()

        # Episode state
        self._step_count: int = 0
        self._rng: np.random.Generator = np.random.default_rng()
        self._db_compromised_this_episode: bool = False
        self._red_contained_before_db: bool = False
        self._previous_red_position: int = self.entry_point_host

    def _init_blue_observations(self) -> None:
        """Initialize Blue Team observations for all hosts."""
        from env.blue_actions import HostObservation

        observations = {}
        for host_id, host in self._hosts.items():
            # Host 0 (Internet) starts as EXPLOITED in ground truth
            # Blue's initial observation should reflect this (partial observability)
            if host_id == self.entry_point_host:
                observed_compromise = CompromiseState.EXPLOITED
                alert_level = 1  # Low alert for known compromised entry point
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
        """Reset the environment to the initial state.

        Args:
            seed: RNG seed for full determinism.
            options: For a designed attacker, ``{"attack": Attack}`` picks the attack, and
                ``{"trick_odds": {tricks: weight}}`` makes some kinds of attack more likely.

        Returns:
            ``(observation, info)``
        """
        super().reset(seed=seed)

        # Seed the RNG
        self._rng = np.random.default_rng(seed)
        if seed is not None:
            self._simulated_red = SimulatedRed(seed=seed)
            self._blue = SimulatedBlue(num_hosts=self.num_hosts, seed=seed)

        # Reset host states
        for host in self._hosts.values():
            host.compromise_state = CompromiseState.CLEAN
            host.availability_status = AvailabilityStatus.ONLINE
            host.decoy_active = False

        # Red starts with host 0 (Internet) compromised
        self._hosts[self.entry_point_host].compromise_state = CompromiseState.EXPLOITED
        # np_random is Gymnasium's generator: seeded resets repeat, others vary.
        if self.attacker == "varying":
            self._red = VaryingRed(self.np_random)
        elif self.attacks:
            attack = (options or {}).get("attack")
            if attack is None:
                odds = (options or {}).get("trick_odds")
                if odds is not None:
                    weights = np.array([odds[a.tricks] for a in self.attacks])
                    odds = weights / weights.sum()
                attack = self.attacks[self.np_random.choice(len(self.attacks), p=odds)]
            self._red = DesignedRed(self.np_random, attack, self.attack_routes)
        else:
            self._red = ScriptedRed()
        self._simulated_red.reset(initial_host_id=self.entry_point_host)
        self._red_current_host = self.entry_point_host
        self._previous_red_position = self.entry_point_host

        # Reset Blue Team
        attack = self.current_attack
        self._blue.kill_works = attack is None or not attack.has("rooted")
        self._blue.decoys_work = attack is None or not attack.has("decoy_wise")
        self._blue.detection_scale = DISGUISE if attack and attack.has("disguised") else 1.0
        self._init_blue_observations()
        # Update observations from ground truth to fix initial observation bug
        # Host 0 (Internet) is EXPLOITED in ground truth, Blue should observe this
        self._update_blue_observations()

        # Reset reward calculator
        self._reward_calculator.reset()
        self._db_compromised_this_episode = False
        self._red_contained_before_db = False

        self._step_count = 0

        return self._get_obs(), self._get_info()

    def step(
        self,
        action: int,
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Execute one environment step.

        Order of operations:
            1. Blue action is applied.
            2. Red acts (attempts to advance).
            3. Simulated Red actions execute (if not using scripted).
            4. Blue observations updated.
            5. Reward is computed.
            6. Termination / truncation checked.

        Args:
            action: An integer from ``self.action_space``.

        Returns:
            ``(obs, reward, terminated, truncated, info)``
        """
        assert self.action_space.contains(action), f"Invalid action: {action}"

        self._step_count += 1

        # ---- 1. Blue action ---- #
        self._apply_blue_action(action)
        for host_id in self._blue.pop_completed_restorations():
            self._hosts[host_id].compromise_state = CompromiseState.CLEAN
            self._hosts[host_id].availability_status = AvailabilityStatus.ONLINE

        # ---- 2. Red action ---- #
        if self.use_scripted_red:
            # Get arrays for Red to work with (these are copies)
            compromised_arr = self._get_compromised_array()
            isolated_arr = self._get_isolated_array()

            # Track which hosts were compromised before
            compromised_before = {i for i, v in enumerate(compromised_arr) if v == 1}

            self._red_current_host = self._red.act(compromised_arr, isolated_arr)

            # Find newly compromised hosts and update actual host objects
            compromised_after = {i for i, v in enumerate(compromised_arr) if v == 1}
            newly_compromised = compromised_after - compromised_before
            reconnected = getattr(self._red, "reconnected", None)
            if reconnected is not None:
                self._hosts[reconnected].availability_status = AvailabilityStatus.ONLINE
                self._blue.lose_isolation(reconnected)
            for host_id in newly_compromised:
                if self._hosts[host_id].compromise_state == CompromiseState.CLEAN:
                    self._hosts[host_id].compromise_state = CompromiseState.EXPLOITED
        else:
            # Use simulated red actions (more realistic but more complex)
            self._execute_simulated_red_actions()

        # Red was contained only if it tried to move and isolation stopped it.
        # Standing still is not enough: Red also waits between advances.
        if self.use_scripted_red and self._red.last_move_blocked:
            self._red_contained_before_db = True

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

        if self._hosts[self.crown_jewel_host].compromise_state != CompromiseState.CLEAN:
            # DB compromised — Red wins
            self._db_compromised_this_episode = True
            terminated = True
        elif self._step_count >= self.max_steps:
            # Time's up — Blue survived
            truncated = True

        # Add terminal reward if episode ended
        if terminated or truncated:
            terminal_reward = self._reward_calculator.compute_terminal_reward(
                terminated=terminated,
                truncated=truncated,
                db_compromised=self._db_compromised_this_episode,
                red_contained_before_db=self._red_contained_before_db,
            )
            reward += terminal_reward

        return self._get_obs(), reward, terminated, truncated, self._get_info()

    # ---------------------------------------------------------------- #
    #  Simulated Red Team actions                                         #
    # ---------------------------------------------------------------- #

    def _execute_simulated_actions(self) -> None:
        """Execute simulated Red Team actions based on current state.

        Kept for backwards compatibility - calls the new simulated red execution.
        """
        self._execute_simulated_red_actions()

    def _execute_simulated_red_actions(self) -> None:
        """Execute SimulatedRed actions for more realistic attack progression."""
        # This is a placeholder for future implementation where Red uses
        # SimulatedRed with action selection logic.
        # For now, the scripted Red handles the attack progression.

    def _get_compromised_array(self) -> np.ndarray:
        """Get compromised state as numpy array for scripted Red."""
        arr = np.zeros(self.num_hosts, dtype=np.int32)
        for host_id, host in self._hosts.items():
            if host.compromise_state != CompromiseState.CLEAN:
                arr[host_id] = 1
        return arr

    def _get_isolated_array(self) -> np.ndarray:
        """Get isolated state as numpy array for scripted Red."""
        arr = np.zeros(self.num_hosts, dtype=np.int32)
        for host_id, host in self._hosts.items():
            if host.availability_status == AvailabilityStatus.ISOLATED:
                arr[host_id] = 1
        return arr

    def _update_host_states_from_scripted_red(self) -> None:
        """Update host compromise states based on scripted Red's position."""
        # The scripted Red's act() method already updates the compromised array
        # We need to sync the Host objects
        compromised = self._get_compromised_array()
        for host_id in range(self.num_hosts):
            if (
                compromised[host_id] == 1
                and self._hosts[host_id].compromise_state == CompromiseState.CLEAN
            ):
                self._hosts[host_id].compromise_state = CompromiseState.EXPLOITED

    def _get_compromised_host_ids(self) -> set[int]:
        """Get set of compromised host IDs."""
        return {
            host_id
            for host_id, host in self._hosts.items()
            if host.compromise_state != CompromiseState.CLEAN
        }

    def _get_isolated_host_ids(self) -> set[int]:
        """Get set of isolated host IDs."""
        return {
            host_id
            for host_id, host in self._hosts.items()
            if host.availability_status == AvailabilityStatus.ISOLATED
        }

    # ---------------------------------------------------------------- #
    #  Blue actions                                                      #
    # ---------------------------------------------------------------- #

    def _apply_blue_action(self, action: int) -> BlueActionResult | None:
        """Apply a Blue agent action to the environment state.

        Action encoding:
        0 = NOOP
        1-5 = MONITOR(host 0-4)
        6-10 = DEEP_HOST_SCAN(host 0-4)
        11-15 = DEPLOY_HONEYFILE(host 0-4)
        16-20 = KILL_MALICIOUS_PROCESS(host 0-4)
        21-25 = ISOLATE_HOST(host 0-4)
        26-30 = RESTORE_FROM_BACKUP(host 0-4)
        """
        if action == 0:
            # NOOP
            self._blue.wait()
            self._reward_calculator.set_action("NOOP", None, {"false_positive": False})
            return None

        # Decode action
        action_idx = action - 1
        action_type_idx = action_idx // self.num_hosts
        target_host = action_idx % self.num_hosts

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
            if target_host == self.entry_point_host and action_type in CLEANING_ACTIONS:
                raise ValueError("Red's entry point cannot be cleaned")
            # Execute action through SimulatedBlue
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

            # Record honeyfile triggers
            if action_type == BlueActionType.DEPLOY_HONEYFILE:
                # Honeyfile deployed - will trigger on next Red action if host is compromised
                pass

            # Record containment
            if action_type == BlueActionType.ISOLATE_HOST and result.detection_occurred:
                self._reward_calculator.record_containment(
                    target_host, action_type.value, prevented_spread=True
                )

            return result

        except ValueError as e:
            self._blue.wait()
            # Preconditions not met - action fails, still incurs cost
            self._reward_calculator.set_action(
                action_type.name,
                target_host,
                {"false_positive": False, "error": str(e)},
            )
            # Return a failed result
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
        """Apply the effects of a Blue action to the actual host states."""
        host = self._hosts.get(target_host_id)
        if not host:
            return

        # Apply compromise state changes
        for h_id, new_state in result.compromise_state_changes.items():
            if h_id in self._hosts:
                self._hosts[h_id].compromise_state = new_state

        # Apply availability changes
        if action_type == BlueActionType.ISOLATE_HOST:
            host.availability_status = AvailabilityStatus.ISOLATED
        elif action_type == BlueActionType.RESTORE_FROM_BACKUP:
            host.availability_status = AvailabilityStatus.DEGRADED
            # Restoration completion is handled in Blue's _process_ongoing_restorations
            # which updates observations; we sync here at the end of step

        # Update honeyfile status
        if action_type == BlueActionType.DEPLOY_HONEYFILE:
            host.decoy_active = True

    def _update_blue_observations(self) -> None:
        """Update Blue Team observations from ground truth."""
        # First, get the true states for all hosts
        true_states = {
            h_id: (h.compromise_state, h.availability_status)
            for h_id, h in self._hosts.items()
        }

        # Update Blue's observations
        for host_id, (true_compromise, true_availability) in true_states.items():
            self._blue.update_observation(host_id, true_compromise, true_availability)

        # Check for honeyfile triggers (attacker accessed honeyfile)
        for host_id, host in self._hosts.items():
            if (
                host.decoy_active
                and self._blue.decoys_work
                and host.compromise_state != CompromiseState.CLEAN
            ):
                # Honeyfile was triggered
                self._blue.host_observations[host_id].honeyfile_deployed = False
                host.decoy_active = False
                self._reward_calculator.record_honeyfile_trigger(host_id)
                self._reward_calculator.record_detection("honeyfile", host_id)

        # Check for exfiltration events (DB compromised with PIVOTABLE state)
        if self._hosts[self.crown_jewel_host].compromise_state == CompromiseState.PIVOTABLE:
            self._reward_calculator.record_exfiltration(
                self.crown_jewel_host, success=True, honeyfile_detected=False
            )

    # ---------------------------------------------------------------- #
    #  Helpers                                                           #
    # ---------------------------------------------------------------- #

    def _get_obs(self) -> np.ndarray:
        """Build the flat observation vector from Blue's observations.

        Observation per host (4 values):
        [compromise_state, availability, alert_level, honeyfile_deployed]

        With ``observe_progress``, these are followed by one monitoring flag per
        host and the fraction of the episode that has passed.
        """
        obs = np.empty(self.num_hosts * 4, dtype=np.int32)
        for i in range(self.num_hosts):
            blue_obs = self._blue.host_observations.get(i)
            if blue_obs:
                # Compromise state: 0=CLEAN, 1=EXPLOITED, 2=ESCALATED, 3=PIVOTABLE
                comp_state_map = {
                    CompromiseState.CLEAN: 0,
                    CompromiseState.EXPLOITED: 1,
                    CompromiseState.ESCALATED: 2,
                    CompromiseState.PIVOTABLE: 3,
                }
                comp_val = comp_state_map.get(blue_obs.observed_compromise_state, 0)

                # Availability: 0=ONLINE, 1=ISOLATED, 2=DEGRADED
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
            monitored = [host in self._blue.monitoring_hosts for host in range(self.num_hosts)]
            progress = self._step_count / self.max_steps
            return np.array([*obs, *monitored, progress], dtype=np.float32)
        return obs

    def _get_info(self) -> dict[str, Any]:
        """Return auxiliary info dict."""
        # Get true states for info
        compromised = np.zeros(self.num_hosts, dtype=np.int32)
        isolated = np.zeros(self.num_hosts, dtype=np.int32)
        availability = np.zeros(self.num_hosts, dtype=np.int32)  # 0=ONLINE, 1=ISOLATED, 2=DEGRADED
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

    @property
    def current_attack(self) -> Attack | None:
        """The designed attack being played, which the defender is never shown."""
        return self._red.attack if isinstance(self._red, DesignedRed) else None

    def get_adjacency(self) -> dict[int, list[int]]:
        """Return the hosts connected to each host."""
        return {host: list(others) for host, others in enumerate(self.game_map.adjacency)}

    def get_host_criticality(self, host_id: int) -> int:
        """Return how important a host is to the business, from 1 to 5."""
        return self._hosts[host_id].business_criticality

    def get_host_name(self, host_id: int) -> str:
        """Return a host's name, such as "firewall"."""
        return self._hosts[host_id].hostname

    def get_reward_calculator(self) -> MultiObjectiveReward:
        """Get the reward calculator for analysis."""
        return self._reward_calculator

    def get_blue_team(self) -> SimulatedBlue:
        """Get the Blue Team simulator for analysis."""
        return self._blue

    def get_red_team(self) -> ScriptedRed | SimulatedRed:
        """Get the Red Team simulator for analysis."""
        return self._red if self.use_scripted_red else self._simulated_red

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
            for target_host in range(self.num_hosts):
                action_idx = 1 + action_type_idx * self.num_hosts + target_host
                if action_idx >= num_actions:
                    continue

                can_execute, _ = self._blue.can_execute_action(action_type, target_host)

                # Business rule: Crown jewel (business_criticality=5) cannot be isolated
                # This prevents the defender from accidentally cutting off critical business operations
                if action_type == BlueActionType.ISOLATE_HOST:
                    target_host_obj = self._hosts.get(target_host)
                    if target_host_obj and target_host_obj.business_criticality == 5:
                        can_execute = False

                # Red attacks from its entry point, which Blue does not control
                if target_host == self.entry_point_host and action_type in CLEANING_ACTIONS:
                    can_execute = False

                mask[action_idx] = can_execute

        return mask
