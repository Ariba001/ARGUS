"""Multi-objective reward system for ARGUS Network Defence environment.

This module implements a configurable, multi-objective reward function that balances
8 competing objectives:
1. Critical asset compromise prevention
2. Root/admin access on critical hosts prevention
3. Data exfiltration/encryption prevention
4. Detection and containment rewards
5. Network availability preservation
6. Unnecessary isolation avoidance
7. Restoration downtime minimization
8. Defensive action costs

All coefficients are loaded from configs/reward.yaml and can be changed without code modification.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from env.models.host import AvailabilityStatus, CompromiseState, Host


@dataclass
class RewardConfig:
    """Configuration for all reward objectives."""

    # Objective 1: Critical Asset Compromise
    critical_asset_compromise_enabled: bool = True
    critical_asset_compromise_weight: float = -100.0
    critical_asset_criticality_threshold: int = 4
    critical_asset_per_step: bool = True
    critical_asset_escalation_multiplier: float = 1.5
    critical_asset_pivotable_multiplier: float = 2.0

    # Objective 2: Root/Admin Access
    root_admin_access_enabled: bool = True
    root_admin_access_weight: float = -50.0
    root_admin_criticality_threshold: int = 3
    root_admin_escalated_penalty: float = -50.0
    root_admin_pivotable_penalty: float = -75.0

    # Objective 3: Data Exfiltration
    data_exfiltration_enabled: bool = True
    data_exfiltration_weight: float = -200.0
    data_exfiltration_per_host_criticality_weight: bool = True
    data_exfiltration_honeyfile_bonus: float = 25.0

    # Objective 4: Detection and Containment
    detection_containment_enabled: bool = True
    detection_reward: float = 15.0
    containment_reward: float = 30.0
    honeyfile_trigger_reward: float = 20.0
    monitor_detection_reward: float = 10.0
    scan_detection_reward: float = 10.0
    kill_process_success_reward: float = 20.0
    false_positive_penalty: float = -5.0

    # Objective 5: Network Availability
    network_availability_enabled: bool = True
    network_availability_weight: float = 10.0
    network_availability_criticality_weighted: bool = True
    network_availability_degraded_penalty: float = -5.0
    network_availability_isolated_penalty: float = -2.0

    # Objective 6: Unnecessary Isolation
    unnecessary_isolation_enabled: bool = True
    unnecessary_isolation_weight: float = -15.0
    unnecessary_isolation_low_risk_threshold: int = 2
    unnecessary_isolation_low_risk_penalty: float = -10.0
    unnecessary_isolation_clean_host_multiplier: float = 2.0

    # Objective 7: Restoration Downtime
    restoration_downtime_enabled: bool = True
    restoration_downtime_weight: float = -8.0
    restoration_downtime_criticality_weighted: bool = True
    restoration_downtime_completion_bonus: float = 30.0
    restoration_downtime_failed_penalty: float = -50.0

    # Objective 8: Action Costs
    action_costs_enabled: bool = True
    action_cost_monitor: float = -0.5
    action_cost_deep_scan: float = -1.0
    action_cost_deploy_honeyfile: float = -0.5
    action_cost_kill_process: float = -2.0
    action_cost_isolate_host: float = -3.0
    action_cost_restore_backup: float = -5.0
    action_cost_noop: float = -0.1

    # Terminal Rewards
    terminal_db_compromise: float = -10000.0
    terminal_survive_bonus: float = 100.0
    terminal_early_containment_bonus: float = 50.0

    # Global
    global_scale: float = 1.0
    reward_normalization: bool = False


def load_reward_config(config_path: str | Path | None = None) -> RewardConfig:
    """Load reward configuration from YAML file.

    Args:
        config_path: Path to YAML config file. If None, uses default configs/reward.yaml

    Returns:
        RewardConfig object with all settings loaded
    """
    if config_path is None:
        config_path = Path(__file__).parent.parent / "configs" / "reward.yaml"

    with open(config_path, "r") as f:
        yaml_config = yaml.safe_load(f)

    config = RewardConfig()

    # Objective 1: Critical Asset Compromise
    cac = yaml_config.get("critical_asset_compromise", {})
    config.critical_asset_compromise_enabled = cac.get("enabled", True)
    config.critical_asset_compromise_weight = cac.get("weight", -100.0)
    config.critical_asset_criticality_threshold = cac.get("criticality_threshold", 4)
    config.critical_asset_per_step = cac.get("per_step", True)
    config.critical_asset_escalation_multiplier = cac.get("escalation_multiplier", 1.5)
    config.critical_asset_pivotable_multiplier = cac.get("pivotable_multiplier", 2.0)

    # Objective 2: Root/Admin Access
    raa = yaml_config.get("root_admin_access", {})
    config.root_admin_access_enabled = raa.get("enabled", True)
    config.root_admin_access_weight = raa.get("weight", -50.0)
    config.root_admin_criticality_threshold = raa.get("criticality_threshold", 3)
    config.root_admin_escalated_penalty = raa.get("escalated_penalty", -50.0)
    config.root_admin_pivotable_penalty = raa.get("pivotable_penalty", -75.0)

    # Objective 3: Data Exfiltration
    de = yaml_config.get("data_exfiltration", {})
    config.data_exfiltration_enabled = de.get("enabled", True)
    config.data_exfiltration_weight = de.get("weight", -200.0)
    config.data_exfiltration_per_host_criticality_weight = de.get(
        "per_host_criticality_weight", True
    )
    config.data_exfiltration_honeyfile_bonus = de.get("honeyfile_detection_bonus", 25.0)

    # Objective 4: Detection and Containment
    dc = yaml_config.get("detection_containment", {})
    config.detection_containment_enabled = dc.get("enabled", True)
    config.detection_reward = dc.get("detection_reward", 15.0)
    config.containment_reward = dc.get("containment_reward", 30.0)
    config.honeyfile_trigger_reward = dc.get("honeyfile_trigger_reward", 20.0)
    config.monitor_detection_reward = dc.get("monitor_detection_reward", 10.0)
    config.scan_detection_reward = dc.get("scan_detection_reward", 10.0)
    config.kill_process_success_reward = dc.get("kill_process_success_reward", 20.0)
    config.false_positive_penalty = dc.get("false_positive_penalty", -5.0)

    # Objective 5: Network Availability
    na = yaml_config.get("network_availability", {})
    config.network_availability_enabled = na.get("enabled", True)
    config.network_availability_weight = na.get("weight", 10.0)
    config.network_availability_criticality_weighted = na.get(
        "criticality_weighted", True
    )
    config.network_availability_degraded_penalty = na.get("degraded_penalty", -5.0)
    config.network_availability_isolated_penalty = na.get("isolated_penalty", -2.0)

    # Objective 6: Unnecessary Isolation
    ui = yaml_config.get("unnecessary_isolation", {})
    config.unnecessary_isolation_enabled = ui.get("enabled", True)
    config.unnecessary_isolation_weight = ui.get("weight", -15.0)
    config.unnecessary_isolation_low_risk_threshold = ui.get("low_risk_threshold", 2)
    config.unnecessary_isolation_low_risk_penalty = ui.get("low_risk_penalty", -10.0)
    config.unnecessary_isolation_clean_host_multiplier = ui.get(
        "clean_host_multiplier", 2.0
    )

    # Objective 7: Restoration Downtime
    rd = yaml_config.get("restoration_downtime", {})
    config.restoration_downtime_enabled = rd.get("enabled", True)
    config.restoration_downtime_weight = rd.get("weight", -8.0)
    config.restoration_downtime_criticality_weighted = rd.get(
        "criticality_weighted", True
    )
    config.restoration_downtime_completion_bonus = rd.get("completion_bonus", 30.0)
    config.restoration_downtime_failed_penalty = rd.get(
        "failed_restoration_penalty", -50.0
    )

    # Objective 8: Action Costs
    ac = yaml_config.get("action_costs", {})
    config.action_costs_enabled = ac.get("enabled", True)
    config.action_cost_monitor = ac.get("monitor_cost", -0.5)
    config.action_cost_deep_scan = ac.get("deep_scan_cost", -1.0)
    config.action_cost_deploy_honeyfile = ac.get("deploy_honeyfile_cost", -0.5)
    config.action_cost_kill_process = ac.get("kill_process_cost", -2.0)
    config.action_cost_isolate_host = ac.get("isolate_host_cost", -3.0)
    config.action_cost_restore_backup = ac.get("restore_backup_cost", -5.0)
    config.action_cost_noop = ac.get("noop_cost", -0.1)

    # Terminal Rewards
    tr = yaml_config.get("terminal_rewards", {})
    config.terminal_db_compromise = tr.get("db_compromise", -10000.0)
    config.terminal_survive_bonus = tr.get("survive_bonus", 100.0)
    config.terminal_early_containment_bonus = tr.get("early_containment_bonus", 50.0)

    # Global
    config.global_scale = yaml_config.get("global_scale", 1.0)
    config.reward_normalization = yaml_config.get("reward_normalization", False)

    return config


@dataclass
class RewardBreakdown:
    """Detailed breakdown of reward components for analysis/debugging."""

    # Per-objective rewards
    critical_asset_compromise: float = 0.0
    root_admin_access: float = 0.0
    data_exfiltration: float = 0.0
    detection_containment: float = 0.0
    network_availability: float = 0.0
    unnecessary_isolation: float = 0.0
    restoration_downtime: float = 0.0
    action_costs: float = 0.0
    terminal: float = 0.0

    # Event tracking for this step
    events: list[str] = field(default_factory=list)

    def total(self) -> float:
        """Compute total reward."""
        return (
            self.critical_asset_compromise
            + self.root_admin_access
            + self.data_exfiltration
            + self.detection_containment
            + self.network_availability
            + self.unnecessary_isolation
            + self.restoration_downtime
            + self.action_costs
            + self.terminal
        )

    def to_dict(self) -> dict[str, float]:
        """Convert to dictionary for logging."""
        return {
            "critical_asset_compromise": self.critical_asset_compromise,
            "root_admin_access": self.root_admin_access,
            "data_exfiltration": self.data_exfiltration,
            "detection_containment": self.detection_containment,
            "network_availability": self.network_availability,
            "unnecessary_isolation": self.unnecessary_isolation,
            "restoration_downtime": self.restoration_downtime,
            "action_costs": self.action_costs,
            "terminal": self.terminal,
            "total": self.total(),
        }


class MultiObjectiveReward:
    """Multi-objective reward calculator for ARGUS environment.

    Computes rewards across 8 objectives with configurable weights.
    Maintains state for tracking events across steps.
    """

    def __init__(
        self, config: RewardConfig | None = None, config_path: str | Path | None = None
    ):
        """Initialize reward calculator.

        Args:
            config: Pre-loaded RewardConfig object, or None to load from file
            config_path: Path to YAML config file (used if config is None)
        """
        self.config = config if config is not None else load_reward_config(config_path)
        self._step_count = 0
        self._episode_events: list[dict[str, Any]] = []
        self._previous_compromise_states: dict[int, CompromiseState] = {}
        self._previous_availability_states: dict[int, AvailabilityStatus] = {}
        self._restoration_start_tick: dict[int, int] = {}
        self._detected_hosts: set[int] = set()  # Compromises already rewarded
        self._honeyfile_triggered_this_step: set[int] = set()
        self._detections_this_step: list[dict[str, Any]] = []
        self._containments_this_step: list[dict[str, Any]] = []
        self._exfiltration_events_this_step: list[dict[str, Any]] = []
        self._action_taken_this_step: str | None = None
        self._action_target_this_step: int | None = None
        self._action_result_this_step: dict[str, Any] | None = None
        self._early_containment_achieved: bool = False
        self._db_compromised_this_episode: bool = False

    def reset(self) -> None:
        """Reset reward calculator for new episode."""
        self._step_count = 0
        self._episode_events = []
        self._previous_compromise_states = {}
        self._previous_availability_states = {}
        self._restoration_start_tick = {}
        self._detected_hosts = set()
        self._honeyfile_triggered_this_step = set()
        self._detections_this_step = []
        self._containments_this_step = []
        self._exfiltration_events_this_step = []
        self._action_taken_this_step = None
        self._action_target_this_step = None
        self._action_result_this_step = None
        self._early_containment_achieved = False
        self._db_compromised_this_episode = False

    def set_action(
        self,
        action_name: str,
        target_host: int | None,
        result: dict[str, Any] | None = None,
    ) -> None:
        """Record the action taken this step for cost calculation.

        Args:
            action_name: Name of the blue action (e.g., "MONITOR", "ISOLATE_HOST")
            target_host: Target host ID
            result: Action result dictionary from SimulatedBlue
        """
        self._action_taken_this_step = action_name
        self._action_target_this_step = target_host
        self._action_result_this_step = result or {}

    def record_detection(
        self, detection_type: str, host_id: int, details: dict[str, Any] | None = None
    ) -> None:
        """Record a detection event for reward calculation.

        Args:
            detection_type: Type of detection ("monitor", "scan", "honeyfile", "kill_process")
            host_id: Host where detection occurred
            details: Additional details
        """
        self._detections_this_step.append(
            {
                "type": detection_type,
                "host_id": host_id,
                "details": details or {},
            }
        )

    def record_containment(
        self, host_id: int, action: str, prevented_spread: bool = True
    ) -> None:
        """Record a containment event.

        Args:
            host_id: Host that was contained
            action: Action that achieved containment
            prevented_spread: Whether this prevented lateral movement
        """
        self._containments_this_step.append(
            {
                "host_id": host_id,
                "action": action,
                "prevented_spread": prevented_spread,
            }
        )

    def record_exfiltration(
        self, host_id: int, success: bool, honeyfile_detected: bool = False
    ) -> None:
        """Record an exfiltration/encryption event.

        Args:
            host_id: Host where exfiltration occurred
            success: Whether exfiltration succeeded
            honeyfile_detected: Whether honeyfile caught the attempt
        """
        self._exfiltration_events_this_step.append(
            {
                "host_id": host_id,
                "success": success,
                "honeyfile_detected": honeyfile_detected,
            }
        )

    def record_honeyfile_trigger(self, host_id: int) -> None:
        """Record that a honeyfile was triggered on a host."""
        self._honeyfile_triggered_this_step.add(host_id)

    def compute_step_reward(
        self,
        hosts: dict[int, Host],
        compromised_hosts: set[int],
        isolated_hosts: set[int],
        step_count: int,
        max_steps: int,
    ) -> RewardBreakdown:
        """Compute reward for the current step.

        Args:
            hosts: Dictionary of all hosts with current state
            compromised_hosts: Set of host IDs that are compromised
            isolated_hosts: Set of host IDs that are isolated
            step_count: Current step number
            max_steps: Maximum steps per episode

        Returns:
            RewardBreakdown with per-objective rewards and total
        """
        self._step_count = step_count
        breakdown = RewardBreakdown()

        # Store current states for next step comparison
        current_compromise_states = {
            h.host_id: h.compromise_state for h in hosts.values()
        }
        current_availability_states = {
            h.host_id: h.availability_status for h in hosts.values()
        }

        # ================================================================
        # Objective 1: Critical Asset Compromise Prevention
        # ================================================================
        if self.config.critical_asset_compromise_enabled:
            for host_id, host in hosts.items():
                if (
                    host.business_criticality
                    >= self.config.critical_asset_criticality_threshold
                    and host.compromise_state != CompromiseState.CLEAN
                ):
                    penalty = self.config.critical_asset_compromise_weight

                    # Apply escalation multipliers
                    if host.compromise_state == CompromiseState.ESCALATED:
                        penalty *= self.config.critical_asset_escalation_multiplier
                    elif host.compromise_state == CompromiseState.PIVOTABLE:
                        penalty *= self.config.critical_asset_pivotable_multiplier

                    # Per-step or one-time
                    if self.config.critical_asset_per_step:
                        breakdown.critical_asset_compromise += penalty
                    elif (
                        host_id not in self._previous_compromise_states
                        or self._previous_compromise_states[host_id]
                        == CompromiseState.CLEAN
                    ):
                        # First time compromised this episode
                        breakdown.critical_asset_compromise += penalty

                    breakdown.events.append(
                        f"Critical asset {host.hostname} (crit={host.business_criticality}) "
                        f"in {host.compromise_state.value} state: {penalty:.1f}"
                    )

        # ================================================================
        # Objective 2: Root/Admin Access on Critical Hosts
        # ================================================================
        if self.config.root_admin_access_enabled:
            for host_id, host in hosts.items():
                if (
                    host.business_criticality
                    >= self.config.root_admin_criticality_threshold
                ):
                    if host.compromise_state == CompromiseState.ESCALATED:
                        breakdown.root_admin_access += (
                            self.config.root_admin_escalated_penalty
                        )
                        breakdown.events.append(
                            f"Root access on critical host {host.hostname}: "
                            f"{self.config.root_admin_escalated_penalty:.1f}"
                        )
                    elif host.compromise_state == CompromiseState.PIVOTABLE:
                        breakdown.root_admin_access += (
                            self.config.root_admin_pivotable_penalty
                        )
                        breakdown.events.append(
                            f"Pivotable root access on critical host {host.hostname}: "
                            f"{self.config.root_admin_pivotable_penalty:.1f}"
                        )

        # ================================================================
        # Objective 3: Data Exfiltration / Encryption Prevention
        # ================================================================
        if self.config.data_exfiltration_enabled:
            for event in self._exfiltration_events_this_step:
                host_id = event["host_id"]
                host = hosts.get(host_id)
                if host:
                    penalty = self.config.data_exfiltration_weight
                    if self.config.data_exfiltration_per_host_criticality_weight:
                        penalty *= (
                            host.business_criticality / 5.0
                        )  # Normalize to [0.2, 1.0]

                    if event["success"]:
                        breakdown.data_exfiltration += penalty
                        breakdown.events.append(
                            f"Data exfiltration SUCCESS on {host.hostname} (crit={host.business_criticality}): "
                            f"{penalty:.1f}"
                        )
                        if host_id == 4:  # DB host
                            self._db_compromised_this_episode = True
                    else:
                        # Failed exfiltration - smaller penalty
                        breakdown.data_exfiltration += penalty * 0.1
                        breakdown.events.append(
                            f"Data exfiltration ATTEMPT on {host.hostname}: {penalty * 0.1:.1f}"
                        )

                    if event["honeyfile_detected"]:
                        bonus = self.config.data_exfiltration_honeyfile_bonus
                        breakdown.data_exfiltration += bonus
                        breakdown.events.append(
                            f"Honeyfile detected exfiltration on {host.hostname}: +{bonus:.1f}"
                        )

        # ================================================================
        # Objective 4: Detection and Containment
        # ================================================================
        if self.config.detection_containment_enabled:
            # Detection rewards
            for detection in self._detections_this_step:
                det_type = detection["type"]
                host_id = detection["host_id"]
                host = hosts.get(host_id)

                # Finding the same compromise again is not new information
                if det_type != "kill_process":
                    if host_id in self._detected_hosts:
                        continue
                    self._detected_hosts.add(host_id)

                if det_type == "monitor":
                    breakdown.detection_containment += (
                        self.config.monitor_detection_reward
                    )
                    breakdown.events.append(
                        f"MONITOR detection on {host.hostname if host else host_id}: +{self.config.monitor_detection_reward:.1f}"
                    )
                elif det_type == "scan":
                    breakdown.detection_containment += self.config.scan_detection_reward
                    breakdown.events.append(
                        f"DEEP_HOST_SCAN detection on {host.hostname if host else host_id}: +{self.config.scan_detection_reward:.1f}"
                    )
                elif det_type == "honeyfile":
                    breakdown.detection_containment += (
                        self.config.honeyfile_trigger_reward
                    )
                    breakdown.events.append(
                        f"Honeyfile trigger on {host.hostname if host else host_id}: +{self.config.honeyfile_trigger_reward:.1f}"
                    )
                elif det_type == "kill_process":
                    breakdown.detection_containment += (
                        self.config.kill_process_success_reward
                    )
                    breakdown.events.append(
                        f"KILL_MALICIOUS_PROCESS success on {host.hostname if host else host_id}: +{self.config.kill_process_success_reward:.1f}"
                    )

            # A cleaned host can be compromised, and detected, again
            self._detected_hosts -= {
                h_id for h_id, h in hosts.items() if h.compromise_state == CompromiseState.CLEAN
            }

            # Containment rewards
            for containment in self._containments_this_step:
                if containment["prevented_spread"]:
                    breakdown.detection_containment += self.config.containment_reward
                    host = hosts.get(containment["host_id"])
                    breakdown.events.append(
                        f"Containment via {containment['action']} on "
                        f"{host.hostname if host else containment['host_id']}: +{self.config.containment_reward:.1f}"
                    )

            # False positive penalties (from action result)
            if self._action_result_this_step and self._action_result_this_step.get(
                "false_positive"
            ):
                breakdown.detection_containment += self.config.false_positive_penalty
                breakdown.events.append(
                    f"False positive penalty: {self.config.false_positive_penalty:.1f}"
                )

        # ================================================================
        # Objective 5: Network Availability Preservation
        # ================================================================
        if self.config.network_availability_enabled:
            for host_id, host in hosts.items():
                if host.availability_status == AvailabilityStatus.ONLINE:
                    reward = self.config.network_availability_weight
                    if self.config.network_availability_criticality_weighted:
                        reward *= host.business_criticality
                    breakdown.network_availability += reward
                elif host.availability_status == AvailabilityStatus.DEGRADED:
                    breakdown.network_availability += (
                        self.config.network_availability_degraded_penalty
                    )
                elif host.availability_status == AvailabilityStatus.ISOLATED:
                    breakdown.network_availability += (
                        self.config.network_availability_isolated_penalty
                    )

        # ================================================================
        # Objective 6: Unnecessary Isolation Avoidance
        # ================================================================
        if self.config.unnecessary_isolation_enabled:
            for host_id in isolated_hosts:
                host = hosts.get(host_id)
                if host:
                    if host.compromise_state == CompromiseState.CLEAN:
                        # Isolating a clean host is unnecessary - penalize
                        penalty = self.config.unnecessary_isolation_weight
                        if (
                            host.business_criticality
                            <= self.config.unnecessary_isolation_low_risk_threshold
                        ):
                            penalty = self.config.unnecessary_isolation_low_risk_penalty
                        penalty *= self.config.unnecessary_isolation_clean_host_multiplier
                        breakdown.unnecessary_isolation += penalty
                        breakdown.events.append(
                            f"Unnecessary isolation of CLEAN host {host.hostname} "
                            f"(crit={host.business_criticality}): {penalty:.1f}"
                        )
                    # Note: No bonus for isolating compromised hosts - containment_reward handles that

        # ================================================================
        # Objective 7: Restoration Downtime Minimization
        # ================================================================
        if self.config.restoration_downtime_enabled:
            for host_id, host in hosts.items():
                if host_id in self._restoration_start_tick:
                    # Host is undergoing restoration
                    penalty = self.config.restoration_downtime_weight
                    if self.config.restoration_downtime_criticality_weighted:
                        penalty *= host.business_criticality
                    breakdown.restoration_downtime += penalty
                    breakdown.events.append(
                        f"Restoration downtime for {host.hostname} (tick "
                        f"{step_count - self._restoration_start_tick[host_id]}): {penalty:.1f}"
                    )
                    if host.availability_status != AvailabilityStatus.DEGRADED:
                        # Finished or interrupted: this was the last tick to pay for
                        del self._restoration_start_tick[host_id]

                # Check for restoration completion
                if (
                    host_id in self._previous_availability_states
                    and self._previous_availability_states[host_id]
                    == AvailabilityStatus.DEGRADED
                    and host.availability_status == AvailabilityStatus.ONLINE
                    and host.compromise_state == CompromiseState.CLEAN
                ):
                    breakdown.restoration_downtime += (
                        self.config.restoration_downtime_completion_bonus
                    )
                    breakdown.events.append(
                        f"Restoration completed for {host.hostname}: "
                        f"+{self.config.restoration_downtime_completion_bonus:.1f}"
                    )

                # Check for interrupted restoration (went from DEGRADED to ISOLATED)
                if (
                    host_id in self._previous_availability_states
                    and self._previous_availability_states[host_id]
                    == AvailabilityStatus.DEGRADED
                    and host.availability_status == AvailabilityStatus.ISOLATED
                ):
                    breakdown.restoration_downtime += (
                        self.config.restoration_downtime_failed_penalty
                    )
                    breakdown.events.append(
                        f"Restoration failed/interrupted for {host.hostname}: "
                        f"{self.config.restoration_downtime_failed_penalty:.1f}"
                    )

        # ================================================================
        # Objective 8: Defensive Action Costs
        # ================================================================
        if self.config.action_costs_enabled and self._action_taken_this_step:
            action = self._action_taken_this_step
            cost = 0.0

            if action == "MONITOR":
                cost = self.config.action_cost_monitor
            elif action == "DEEP_HOST_SCAN":
                cost = self.config.action_cost_deep_scan
            elif action == "DEPLOY_HONEYFILE":
                cost = self.config.action_cost_deploy_honeyfile
            elif action == "KILL_MALICIOUS_PROCESS":
                cost = self.config.action_cost_kill_process
            elif action == "ISOLATE_HOST":
                cost = self.config.action_cost_isolate_host
            elif action == "RESTORE_FROM_BACKUP":
                cost = self.config.action_cost_restore_backup
                # Track restoration start
                if self._action_target_this_step is not None:
                    self._restoration_start_tick[self._action_target_this_step] = (
                        step_count
                    )
            elif action == "NOOP":
                cost = self.config.action_cost_noop

            breakdown.action_costs += cost
            if cost != 0:
                breakdown.events.append(f"Action cost {action}: {cost:.1f}")

        # ================================================================
        # Terminal Rewards (handled separately in step())
        # ================================================================
        # These are applied in the environment step() when terminated/truncated

        # Update previous states for next step
        self._previous_compromise_states = current_compromise_states
        self._previous_availability_states = current_availability_states

        # Clear step-specific trackers
        self._detections_this_step = []
        self._containments_this_step = []
        self._exfiltration_events_this_step = []
        self._honeyfile_triggered_this_step = set()
        self._action_taken_this_step = None
        self._action_target_this_step = None
        self._action_result_this_step = None

        # Apply global scaling
        total = breakdown.total() * self.config.global_scale

        # Optional normalization
        if self.config.reward_normalization:
            # Normalize to approximately [-1, 1] range
            # Based on typical max absolute reward per step
            max_expected = 500.0  # Rough estimate
            total = np.clip(total / max_expected, -1.0, 1.0)

        # Store the scaled total in breakdown for reference
        breakdown.terminal = total - breakdown.total() * self.config.global_scale

        self._episode_events.append(breakdown.to_dict())

        return breakdown

    def compute_terminal_reward(
        self,
        terminated: bool,
        truncated: bool,
        db_compromised: bool,
        red_contained_before_db: bool,
    ) -> float:
        """Compute terminal reward at episode end.

        Args:
            terminated: Whether episode terminated (DB compromised)
            truncated: Whether episode truncated (max steps reached)
            db_compromised: Whether DB host was compromised
            red_contained_before_db: Whether Red was contained before reaching DB

        Returns:
            Terminal reward value
        """
        terminal_reward = 0.0

        if terminated and db_compromised:
            terminal_reward += self.config.terminal_db_compromise
        elif truncated:
            terminal_reward += self.config.terminal_survive_bonus
            if red_contained_before_db:
                terminal_reward += self.config.terminal_early_containment_bonus
                self._early_containment_achieved = True

        return terminal_reward * self.config.global_scale

    def get_episode_summary(self) -> dict[str, Any]:
        """Get summary of rewards across entire episode."""
        if not self._episode_events:
            return {"total_reward": 0.0, "steps": 0}

        # Sum up all components
        summary = {
            "critical_asset_compromise": 0.0,
            "root_admin_access": 0.0,
            "data_exfiltration": 0.0,
            "detection_containment": 0.0,
            "network_availability": 0.0,
            "unnecessary_isolation": 0.0,
            "restoration_downtime": 0.0,
            "action_costs": 0.0,
            "terminal": 0.0,
        }

        for event in self._episode_events:
            for key in summary:
                if key in event:
                    summary[key] += event[key]

        summary["total_reward"] = sum(summary.values())
        summary["steps"] = len(self._episode_events)
        summary["early_containment"] = self._early_containment_achieved
        summary["db_compromised"] = self._db_compromised_this_episode

        return summary

    def get_reward_config(self) -> RewardConfig:
        """Get current reward configuration."""
        return self.config

    def update_config(self, config: RewardConfig) -> None:
        """Update reward configuration at runtime."""
        self.config = config


# -------------------------------------------------------------------- #
# Convenience function for backwards compatibility
# -------------------------------------------------------------------- #


def compute_reward_legacy(
    compromised: np.ndarray,
    isolated: np.ndarray,
    step_count: int,
    max_steps: int,
    db_index: int = 4,
) -> float:
    """Legacy reward computation for backwards compatibility.

    Matches the original simple reward:
    - -1 per step
    - -50 if DB compromised
    - +20 if survived to max_steps
    """
    reward = -1.0  # REWARD_STEP

    if compromised[db_index] == 1:
        reward += -50.0  # REWARD_DB_COMPROMISED
    elif step_count >= max_steps:
        reward += 20.0  # REWARD_SURVIVE

    return reward
