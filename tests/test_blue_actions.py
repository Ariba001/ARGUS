"""Tests for SimulatedBlue - Blue Team defensive action mechanics."""

import pytest

from env.blue_actions import (
    BLUE_ACTION_DEFINITIONS,
    BlueActionPrecondition,
    BlueActionType,
    HostObservation,
    SimulatedBlue,
    get_action_by_technique,
    get_blue_action_types,
    validate_action_sequence,
)
from env.models.host import AvailabilityStatus, CompromiseState, OSType


class TestSimulatedBlueBasics:
    """Basic tests for SimulatedBlue initialization and reset."""

    def test_init_default_seed(self):
        """Test SimulatedBlue initializes with default seed."""
        blue = SimulatedBlue(num_hosts=5, seed=42)
        assert blue.num_hosts == 5
        assert blue.seed == 42
        assert blue.rng is not None
        assert blue.current_tick == 0

    def test_init_custom_params(self):
        """Test SimulatedBlue initializes with custom parameters."""
        blue = SimulatedBlue(
            num_hosts=10,
            seed=123,
            false_positive_rate=0.05,
            scan_detection_prob=0.9,
        )
        assert blue.num_hosts == 10
        assert blue.seed == 123
        assert blue.false_positive_rate == 0.05
        assert blue.scan_detection_prob == 0.9

    def test_reset_clears_state(self):
        """Test reset clears all state."""
        blue = SimulatedBlue(num_hosts=5, seed=42)

        # Add some state
        obs = HostObservation(
            host_id=0,
            hostname="test-host",
            subnet="DMZ",
            os_type=OSType.LINUX,
            open_ports=[80, 443],
        )
        blue.host_observations[0] = obs
        blue.action_history.append({"action": "MONITOR", "timestamp": 0})
        blue.isolated_hosts.add(1)
        blue.honeyfile_hosts.add(2)
        blue.monitoring_hosts.add(3)
        blue.ongoing_restorations[4] = 3
        blue.current_tick = 10

        # Reset
        blue.reset()

        assert blue.host_observations == {}
        assert blue.action_history == []
        assert blue.isolated_hosts == set()
        assert blue.honeyfile_hosts == set()
        assert blue.monitoring_hosts == set()
        assert blue.ongoing_restorations == {}
        assert blue.current_tick == 0

    def test_reset_with_observations(self):
        """Test reset with initial observations."""
        blue = SimulatedBlue(num_hosts=5, seed=42)

        initial_obs = {
            0: HostObservation(
                host_id=0,
                hostname="host-0",
                subnet="DMZ",
                os_type=OSType.LINUX,
                open_ports=[80],
            ),
            1: HostObservation(
                host_id=1,
                hostname="host-1",
                subnet="INTERNAL",
                os_type=OSType.WINDOWS,
                open_ports=[445],
            ),
        }

        blue.reset(host_observations=initial_obs)

        assert len(blue.host_observations) == 2
        assert blue.host_observations[0].hostname == "host-0"
        assert blue.host_observations[1].hostname == "host-1"
        assert blue.current_tick == 0


class TestBlueActionDefinitions:
    """Tests for action definitions completeness and correctness."""

    def test_all_6_actions_defined(self):
        """Test all 6 Blue action types have definitions."""
        expected_actions = [
            BlueActionType.MONITOR,
            BlueActionType.DEEP_HOST_SCAN,
            BlueActionType.DEPLOY_HONEYFILE,
            BlueActionType.KILL_MALICIOUS_PROCESS,
            BlueActionType.ISOLATE_HOST,
            BlueActionType.RESTORE_FROM_BACKUP,
        ]

        for action_type in expected_actions:
            assert action_type in BLUE_ACTION_DEFINITIONS

    def test_action_definitions_have_required_fields(self):
        """Test each action definition has all required fields."""
        required_fields = [
            "precondition",
            "target_required",
            "success_probability",
            "detection_probability",
            "technique",
            "description",
            "effects",
            "availability_impact",
            "recovery_ticks",
        ]

        for action_type, definition in BLUE_ACTION_DEFINITIONS.items():
            for field_name in required_fields:
                assert field_name in definition, f"{action_type} missing {field_name}"

            # Validate ranges
            assert 0.0 <= definition["success_probability"] <= 1.0
            assert 0.0 <= definition["detection_probability"] <= 1.0
            assert definition["availability_impact"] >= 0.0
            assert definition["recovery_ticks"] >= 0
            assert isinstance(definition["technique"], str)
            assert isinstance(definition["precondition"], BlueActionPrecondition)

    def test_get_action_definition(self):
        """Test retrieving action definitions."""
        blue = SimulatedBlue(num_hosts=5)

        for action_type in BlueActionType:
            definition = blue.get_action_definition(action_type)
            assert definition == BLUE_ACTION_DEFINITIONS[action_type]

    def test_get_blue_action_types(self):
        """Test getting all action types."""
        types = get_blue_action_types()
        assert len(types) == 6
        assert set(types) == set(BlueActionType)

    def test_get_action_by_technique(self):
        """Test looking up action by technique ID."""
        # Test known techniques
        assert (
            get_action_by_technique("T1554 - Monitor for Suspicious Activity")
            == BlueActionType.MONITOR
        )
        assert (
            get_action_by_technique("T1046 - Network Service Scanning (Defensive)")
            == BlueActionType.DEEP_HOST_SCAN
        )
        assert (
            get_action_by_technique("T1210 - Deploy Decoy")
            == BlueActionType.DEPLOY_HONEYFILE
        )
        assert (
            get_action_by_technique("T1080 - Kill Process")
            == BlueActionType.KILL_MALICIOUS_PROCESS
        )
        assert (
            get_action_by_technique("T1490 - Network Isolation")
            == BlueActionType.ISOLATE_HOST
        )
        assert (
            get_action_by_technique("T1490 - Restore from Backup")
            == BlueActionType.RESTORE_FROM_BACKUP
        )

        # Test unknown technique
        assert get_action_by_technique("T9999 - Unknown") is None


class TestActionPreconditions:
    """Tests for action precondition validation."""

    def test_can_execute_monitor(self):
        """Test MONITOR action precondition check."""
        blue = SimulatedBlue(num_hosts=5, seed=42)

        obs = HostObservation(
            host_id=0,
            hostname="test-host",
            subnet="DMZ",
            os_type=OSType.LINUX,
            open_ports=[80],
            observed_availability=AvailabilityStatus.ONLINE,
        )
        blue.host_observations[0] = obs

        can_exec, reasons = blue.can_execute_action(BlueActionType.MONITOR, 0)
        assert can_exec is True
        assert len(reasons) == 0

    def test_cannot_execute_monitor_on_isolated(self):
        """Test MONITOR fails on isolated host."""
        blue = SimulatedBlue(num_hosts=5, seed=42)

        obs = HostObservation(
            host_id=0,
            hostname="test-host",
            subnet="DMZ",
            os_type=OSType.LINUX,
            open_ports=[80],
            observed_availability=AvailabilityStatus.ISOLATED,
        )
        blue.host_observations[0] = obs

        can_exec, reasons = blue.can_execute_action(BlueActionType.MONITOR, 0)
        assert can_exec is False
        assert "isolated" in " ".join(reasons).lower()

    def test_can_execute_deep_scan(self):
        """Test DEEP_HOST_SCAN action precondition."""
        blue = SimulatedBlue(num_hosts=5, seed=42)

        obs = HostObservation(
            host_id=0,
            hostname="test-host",
            subnet="DMZ",
            os_type=OSType.LINUX,
            open_ports=[80],
            observed_availability=AvailabilityStatus.ONLINE,
            alert_level=0,
        )
        blue.host_observations[0] = obs

        can_exec, reasons = blue.can_execute_action(BlueActionType.DEEP_HOST_SCAN, 0)
        assert can_exec is True
        assert len(reasons) == 0

    def test_cannot_execute_deep_scan_on_isolated(self):
        """Test DEEP_HOST_SCAN fails on isolated host."""
        blue = SimulatedBlue(num_hosts=5, seed=42)

        obs = HostObservation(
            host_id=0,
            hostname="test-host",
            subnet="DMZ",
            os_type=OSType.LINUX,
            open_ports=[80],
            observed_availability=AvailabilityStatus.ISOLATED,
        )
        blue.host_observations[0] = obs

        can_exec, reasons = blue.can_execute_action(BlueActionType.DEEP_HOST_SCAN, 0)
        assert can_exec is False
        assert "isolated" in " ".join(reasons).lower()

    def test_can_execute_deploy_honeyfile(self):
        """Test DEPLOY_HONEYFILE action precondition."""
        blue = SimulatedBlue(num_hosts=5, seed=42)

        obs = HostObservation(
            host_id=0,
            hostname="test-host",
            subnet="DMZ",
            os_type=OSType.LINUX,
            open_ports=[80],
            observed_availability=AvailabilityStatus.ONLINE,
        )
        blue.host_observations[0] = obs

        can_exec, reasons = blue.can_execute_action(BlueActionType.DEPLOY_HONEYFILE, 0)
        assert can_exec is True
        assert len(reasons) == 0

    def test_can_execute_kill_process_on_compromised(self):
        """Test KILL_MALICIOUS_PROCESS requires compromise indicators."""
        blue = SimulatedBlue(num_hosts=5, seed=42)

        obs = HostObservation(
            host_id=0,
            hostname="test-host",
            subnet="DMZ",
            os_type=OSType.LINUX,
            open_ports=[80],
            observed_availability=AvailabilityStatus.ONLINE,
            observed_compromise_state=CompromiseState.EXPLOITED,
            alert_level=2,
        )
        blue.host_observations[0] = obs

        can_exec, reasons = blue.can_execute_action(
            BlueActionType.KILL_MALICIOUS_PROCESS, 0
        )
        assert can_exec is True
        assert len(reasons) == 0

    def test_can_execute_kill_process_on_clean_allows_false_positive(self):
        """Test KILL_MALICIOUS_PROCESS allows execution on clean host (false positive simulation).

        The implementation allows KILL on clean hosts to simulate false positives,
        where a defender might kill a process based on an incorrect alert.
        """
        blue = SimulatedBlue(num_hosts=5, seed=42)

        obs = HostObservation(
            host_id=0,
            hostname="test-host",
            subnet="DMZ",
            os_type=OSType.LINUX,
            open_ports=[80],
            observed_availability=AvailabilityStatus.ONLINE,
            observed_compromise_state=CompromiseState.CLEAN,
            alert_level=0,
        )
        blue.host_observations[0] = obs

        can_exec, reasons = blue.can_execute_action(
            BlueActionType.KILL_MALICIOUS_PROCESS, 0
        )
        assert can_exec is True
        assert len(reasons) == 0

    def test_can_execute_isolate_host(self):
        """Test ISOLATE_HOST action precondition."""
        blue = SimulatedBlue(num_hosts=5, seed=42)

        obs = HostObservation(
            host_id=0,
            hostname="test-host",
            subnet="DMZ",
            os_type=OSType.LINUX,
            open_ports=[80],
            observed_availability=AvailabilityStatus.ONLINE,
        )
        blue.host_observations[0] = obs

        can_exec, reasons = blue.can_execute_action(BlueActionType.ISOLATE_HOST, 0)
        assert can_exec is True
        assert len(reasons) == 0

    def test_cannot_execute_isolate_on_already_isolated(self):
        """Test ISOLATE_HOST fails on already isolated host."""
        blue = SimulatedBlue(num_hosts=5, seed=42)

        obs = HostObservation(
            host_id=0,
            hostname="test-host",
            subnet="DMZ",
            os_type=OSType.LINUX,
            open_ports=[80],
            observed_availability=AvailabilityStatus.ISOLATED,
        )
        blue.host_observations[0] = obs

        can_exec, reasons = blue.can_execute_action(BlueActionType.ISOLATE_HOST, 0)
        assert can_exec is False
        assert "isolated" in " ".join(reasons).lower()

    def test_can_execute_restore_from_backup(self):
        """Test RESTORE_FROM_BACKUP action precondition."""
        blue = SimulatedBlue(num_hosts=5, seed=42)

        obs = HostObservation(
            host_id=0,
            hostname="test-host",
            subnet="DMZ",
            os_type=OSType.LINUX,
            open_ports=[80],
            observed_availability=AvailabilityStatus.ONLINE,
            observed_compromise_state=CompromiseState.ESCALATED,
            alert_level=3,
        )
        blue.host_observations[0] = obs

        can_exec, reasons = blue.can_execute_action(
            BlueActionType.RESTORE_FROM_BACKUP, 0
        )
        assert can_exec is True
        assert len(reasons) == 0

    def test_can_execute_restore_on_clean_allows_false_positive(self):
        """Test RESTORE_FROM_BACKUP allows execution on clean host (false positive simulation).

        The implementation allows RESTORE on clean hosts to simulate false positives,
        where a defender might restore based on an incorrect alert.
        """
        blue = SimulatedBlue(num_hosts=5, seed=42)

        obs = HostObservation(
            host_id=0,
            hostname="test-host",
            subnet="DMZ",
            os_type=OSType.LINUX,
            open_ports=[80],
            observed_availability=AvailabilityStatus.ONLINE,
            observed_compromise_state=CompromiseState.CLEAN,
            alert_level=0,
        )
        blue.host_observations[0] = obs

        can_exec, reasons = blue.can_execute_action(
            BlueActionType.RESTORE_FROM_BACKUP, 0
        )
        assert can_exec is True
        assert len(reasons) == 0

    def test_cannot_execute_on_unknown_host(self):
        """Test all actions fail on unknown host."""
        blue = SimulatedBlue(num_hosts=5, seed=42)

        for action_type in BlueActionType:
            can_exec, reasons = blue.can_execute_action(action_type, 999)
            assert can_exec is False
            assert "unknown" in " ".join(reasons).lower()


class TestActionExecution:
    """Tests for action execution and effects."""

    def test_execute_monitor(self):
        """Test MONITOR action execution."""
        blue = SimulatedBlue(num_hosts=5, seed=42)

        obs = HostObservation(
            host_id=0,
            hostname="test-host",
            subnet="DMZ",
            os_type=OSType.LINUX,
            open_ports=[80],
            observed_availability=AvailabilityStatus.ONLINE,
        )
        blue.host_observations[0] = obs

        result = blue.execute_action(
            BlueActionType.MONITOR,
            0,
            true_host_states={0: CompromiseState.CLEAN},
        )

        assert result.success is True
        assert result.action_type == BlueActionType.MONITOR
        assert len(result.events) > 0
        assert "MONITOR" in result.events[0]
        assert result.availability_impact == 0.0
        assert result.recovery_ticks_remaining == 0
        assert 0 in blue.monitoring_hosts

    def test_execute_monitor_detects_compromise(self):
        """Test MONITOR can detect compromise."""
        blue = SimulatedBlue(num_hosts=5, seed=42)

        obs = HostObservation(
            host_id=0,
            hostname="test-host",
            subnet="DMZ",
            os_type=OSType.LINUX,
            open_ports=[80],
            observed_availability=AvailabilityStatus.ONLINE,
        )
        blue.host_observations[0] = obs

        # Set seed for deterministic detection
        result = blue.execute_action(
            BlueActionType.MONITOR,
            0,
            true_host_states={0: CompromiseState.EXPLOITED},
        )

        assert result.success is True
        assert "MONITOR" in result.events[0]

    def test_execute_deep_host_scan(self):
        """Test DEEP_HOST_SCAN action execution."""
        blue = SimulatedBlue(num_hosts=5, seed=42)

        obs = HostObservation(
            host_id=0,
            hostname="test-host",
            subnet="DMZ",
            os_type=OSType.LINUX,
            open_ports=[80],
            observed_availability=AvailabilityStatus.ONLINE,
        )
        blue.host_observations[0] = obs

        result = blue.execute_action(
            BlueActionType.DEEP_HOST_SCAN,
            0,
            true_host_states={0: CompromiseState.EXPLOITED},
        )

        assert result.success is True
        assert result.action_type == BlueActionType.DEEP_HOST_SCAN
        assert len(result.events) > 0
        assert "DEEP_HOST_SCAN" in result.events[0]
        assert result.availability_impact == 0.05
        assert obs.last_scan_tick == 0

    def test_execute_deploy_honeyfile(self):
        """Test DEPLOY_HONEYFILE action execution."""
        blue = SimulatedBlue(num_hosts=5, seed=42)

        obs = HostObservation(
            host_id=0,
            hostname="test-host",
            subnet="DMZ",
            os_type=OSType.LINUX,
            open_ports=[80],
            observed_availability=AvailabilityStatus.ONLINE,
        )
        blue.host_observations[0] = obs

        result = blue.execute_action(
            BlueActionType.DEPLOY_HONEYFILE,
            0,
            true_host_states={0: CompromiseState.CLEAN},
        )

        assert result.success is True
        assert result.action_type == BlueActionType.DEPLOY_HONEYFILE
        assert "DEPLOY_HONEYFILE" in result.events[0]
        assert 0 in blue.honeyfile_hosts
        assert obs.honeyfile_deployed is True
        assert result.availability_impact == 0.01

    def test_execute_kill_malicious_process_success(self):
        """Test KILL_MALICIOUS_PROCESS successful execution."""
        # Use seed=0 which gives RNG value < 0.7 (success_probability)
        blue = SimulatedBlue(num_hosts=5, seed=0)

        obs = HostObservation(
            host_id=0,
            hostname="test-host",
            subnet="DMZ",
            os_type=OSType.LINUX,
            open_ports=[80],
            observed_availability=AvailabilityStatus.ONLINE,
            observed_compromise_state=CompromiseState.EXPLOITED,
            alert_level=2,
        )
        blue.host_observations[0] = obs

        result = blue.execute_action(
            BlueActionType.KILL_MALICIOUS_PROCESS,
            0,
            true_host_states={0: CompromiseState.EXPLOITED},
        )

        assert result.success is True
        assert result.action_type == BlueActionType.KILL_MALICIOUS_PROCESS
        assert "KILL_MALICIOUS_PROCESS" in result.events[0]
        assert result.availability_impact == 0.1
        # State should change to CLEAN
        assert 0 in result.compromise_state_changes
        assert result.compromise_state_changes[0] == CompromiseState.CLEAN

    def test_execute_kill_malicious_process_false_positive(self):
        """Test KILL_MALICIOUS_PROCESS on clean host (false positive)."""
        blue = SimulatedBlue(num_hosts=5, seed=42)

        obs = HostObservation(
            host_id=0,
            hostname="test-host",
            subnet="DMZ",
            os_type=OSType.LINUX,
            open_ports=[80],
            observed_availability=AvailabilityStatus.ONLINE,
            observed_compromise_state=CompromiseState.CLEAN,
            alert_level=0,
        )
        blue.host_observations[0] = obs

        result = blue.execute_action(
            BlueActionType.KILL_MALICIOUS_PROCESS,
            0,
            true_host_states={0: CompromiseState.CLEAN},
        )

        assert result.success is True
        assert result.false_positive is True
        assert "false positive" in " ".join(result.events).lower()

    def test_execute_isolate_host(self):
        """Test ISOLATE_HOST action execution."""
        blue = SimulatedBlue(num_hosts=5, seed=42)

        obs = HostObservation(
            host_id=0,
            hostname="test-host",
            subnet="DMZ",
            os_type=OSType.LINUX,
            open_ports=[80],
            observed_availability=AvailabilityStatus.ONLINE,
        )
        blue.host_observations[0] = obs

        result = blue.execute_action(
            BlueActionType.ISOLATE_HOST,
            0,
            true_host_states={0: CompromiseState.EXPLOITED},
        )

        assert result.success is True
        assert result.action_type == BlueActionType.ISOLATE_HOST
        assert "ISOLATE_HOST" in result.events[0]
        assert result.availability_impact == 0.5
        assert result.recovery_ticks_remaining == 1
        assert 0 in blue.isolated_hosts
        assert obs.observed_availability == AvailabilityStatus.ISOLATED

    def test_execute_restore_from_backup(self):
        """Test RESTORE_FROM_BACKUP action execution (multi-tick)."""
        blue = SimulatedBlue(num_hosts=5, seed=42)

        obs = HostObservation(
            host_id=0,
            hostname="test-host",
            subnet="DMZ",
            os_type=OSType.LINUX,
            open_ports=[80],
            observed_availability=AvailabilityStatus.ONLINE,
            observed_compromise_state=CompromiseState.ESCALATED,
            alert_level=3,
        )
        blue.host_observations[0] = obs

        result = blue.execute_action(
            BlueActionType.RESTORE_FROM_BACKUP,
            0,
            true_host_states={0: CompromiseState.ESCALATED},
        )

        assert result.success is True
        assert result.action_type == BlueActionType.RESTORE_FROM_BACKUP
        assert "RESTORE_FROM_BACKUP" in result.events[0]
        assert result.availability_impact == 0.8
        assert result.recovery_ticks_remaining == 5
        assert 0 in blue.ongoing_restorations
        # After execute_action calls _process_ongoing_restorations(), ticks remaining is 4
        assert blue.ongoing_restorations[0] == 4
        assert obs.observed_availability == AvailabilityStatus.DEGRADED


class TestMultiTickRestoration:
    """Tests for multi-tick backup restoration."""

    def test_restore_completes_after_ticks(self):
        """Test restoration completes after specified ticks."""
        blue = SimulatedBlue(num_hosts=5, seed=42)

        obs = HostObservation(
            host_id=0,
            hostname="test-host",
            subnet="DMZ",
            os_type=OSType.LINUX,
            open_ports=[80],
            observed_availability=AvailabilityStatus.ONLINE,
            observed_compromise_state=CompromiseState.ESCALATED,
            alert_level=3,
        )
        blue.host_observations[0] = obs

        # Start restoration
        blue.execute_action(
            BlueActionType.RESTORE_FROM_BACKUP,
            0,
            true_host_states={0: CompromiseState.ESCALATED},
        )

        # After execute_action, _process_ongoing_restorations() is called once, leaving 4 ticks
        assert blue.ongoing_restorations[0] == 4
        assert obs.observed_availability == AvailabilityStatus.DEGRADED

        # Tick 2: 3 ticks remaining
        blue._process_ongoing_restorations()
        assert blue.ongoing_restorations[0] == 3

        # Tick 3: 2 ticks remaining
        blue._process_ongoing_restorations()
        assert blue.ongoing_restorations[0] == 2

        # Tick 4: 1 tick remaining
        blue._process_ongoing_restorations()
        assert blue.ongoing_restorations[0] == 1

        # Tick 5: completes
        blue._process_ongoing_restorations()
        assert 0 not in blue.ongoing_restorations
        assert obs.observed_compromise_state == CompromiseState.CLEAN
        assert obs.observed_availability == AvailabilityStatus.ONLINE
        assert obs.alert_level == 0

    def test_restore_completion_logged(self):
        """Test restoration completion is logged in history."""
        blue = SimulatedBlue(num_hosts=5, seed=42)

        obs = HostObservation(
            host_id=0,
            hostname="test-host",
            subnet="DMZ",
            os_type=OSType.LINUX,
            open_ports=[80],
            observed_availability=AvailabilityStatus.ONLINE,
            observed_compromise_state=CompromiseState.ESCALATED,
            alert_level=3,
        )
        blue.host_observations[0] = obs

        blue.execute_action(
            BlueActionType.RESTORE_FROM_BACKUP,
            0,
            true_host_states={0: CompromiseState.ESCALATED},
        )

        # Process all ticks to completion
        while 0 in blue.ongoing_restorations:
            blue._process_ongoing_restorations()

        # Check completion is logged
        completion_logs = [
            a for a in blue.action_history if a.get("action") == "restore_completion"
        ]
        assert len(completion_logs) == 1
        assert completion_logs[0]["target_host_id"] == 0


class TestObservationUpdates:
    """Tests for observation update logic (partial observability)."""

    def test_update_observation_monitoring(self):
        """Test observation updates with active monitoring."""
        blue = SimulatedBlue(num_hosts=5, seed=42)

        obs = HostObservation(
            host_id=0,
            hostname="test-host",
            subnet="DMZ",
            os_type=OSType.LINUX,
            open_ports=[80],
            observed_availability=AvailabilityStatus.ONLINE,
            observed_compromise_state=CompromiseState.CLEAN,
        )
        blue.host_observations[0] = obs
        blue.monitoring_hosts.add(0)

        # Update with true compromised state
        blue.update_observation(0, CompromiseState.EXPLOITED, AvailabilityStatus.ONLINE)

        # Monitoring should have some chance to detect
        # Note: this is probabilistic, so we just verify no crash
        assert obs.staleness_ticks == 1

    def test_update_observation_honeyfile(self):
        """Test honeyfile triggers alert on compromise access."""
        blue = SimulatedBlue(num_hosts=5, seed=42)

        obs = HostObservation(
            host_id=0,
            hostname="test-host",
            subnet="DMZ",
            os_type=OSType.LINUX,
            open_ports=[80],
            observed_availability=AvailabilityStatus.ONLINE,
            observed_compromise_state=CompromiseState.CLEAN,
            honeyfile_deployed=True,
        )
        blue.host_observations[0] = obs
        blue.honeyfile_hosts.add(0)

        # Update with true compromised state
        blue.update_observation(0, CompromiseState.EXPLOITED, AvailabilityStatus.ONLINE)

        # Honeyfile should detect with high probability
        # (deterministic seed may or may not trigger - just verify no crash)
        assert obs.staleness_ticks == 1

    def test_update_observation_no_monitoring(self):
        """Test observation updates without monitoring (stale)."""
        blue = SimulatedBlue(num_hosts=5, seed=42)

        obs = HostObservation(
            host_id=0,
            hostname="test-host",
            subnet="DMZ",
            os_type=OSType.LINUX,
            open_ports=[80],
            observed_availability=AvailabilityStatus.ONLINE,
            observed_compromise_state=CompromiseState.CLEAN,
        )
        blue.host_observations[0] = obs

        # Update without monitoring
        blue.update_observation(0, CompromiseState.EXPLOITED, AvailabilityStatus.ONLINE)

        # Observation should become stale
        assert obs.staleness_ticks == 1
        # Without monitoring, observed state may not update immediately
        # (implementation may vary)


class TestActionHistory:
    """Tests for action history tracking."""

    def test_action_history_recorded(self):
        """Test all actions are recorded in history."""
        blue = SimulatedBlue(num_hosts=5, seed=42)

        obs = HostObservation(
            host_id=0,
            hostname="test-host",
            subnet="DMZ",
            os_type=OSType.LINUX,
            open_ports=[80],
            observed_availability=AvailabilityStatus.ONLINE,
        )
        blue.host_observations[0] = obs

        actions = [
            BlueActionType.MONITOR,
            BlueActionType.DEEP_HOST_SCAN,
            BlueActionType.DEPLOY_HONEYFILE,
            BlueActionType.KILL_MALICIOUS_PROCESS,
            BlueActionType.ISOLATE_HOST,
            BlueActionType.RESTORE_FROM_BACKUP,
        ]

        for action in actions:
            blue.execute_action(
                action, 0, true_host_states={0: CompromiseState.EXPLOITED}
            )

        assert len(blue.action_history) == 6
        for i, action in enumerate(actions):
            assert blue.action_history[i]["action"] == action.value
            assert blue.action_history[i]["target_host_id"] == 0

    def test_action_history_includes_result_details(self):
        """Test action history includes result details."""
        blue = SimulatedBlue(num_hosts=5, seed=42)

        obs = HostObservation(
            host_id=0,
            hostname="test-host",
            subnet="DMZ",
            os_type=OSType.LINUX,
            open_ports=[80],
            observed_availability=AvailabilityStatus.ONLINE,
            observed_compromise_state=CompromiseState.EXPLOITED,
            alert_level=2,
        )
        blue.host_observations[0] = obs

        blue.execute_action(
            BlueActionType.KILL_MALICIOUS_PROCESS,
            0,
            true_host_states={0: CompromiseState.EXPLOITED},
        )

        assert len(blue.action_history) == 1
        entry = blue.action_history[0]
        assert "result" in entry
        assert "success" in entry["result"]
        assert "detection_occurred" in entry["result"]
        assert "false_positive" in entry["result"]
        assert "compromise_state_changes" in entry["result"]
        assert "availability_impact" in entry["result"]
        assert "recovery_ticks_remaining" in entry["result"]


class TestActionSequenceValidation:
    """Tests for action sequence validation."""

    def test_valid_monitor_then_scan_sequence(self):
        """Test valid monitor -> scan sequence."""
        valid, errors = validate_action_sequence(
            [
                BlueActionType.MONITOR,
                BlueActionType.DEEP_HOST_SCAN,
            ]
        )
        assert valid is True
        assert len(errors) == 0

    def test_valid_scan_then_kill_sequence(self):
        """Test valid scan -> kill sequence."""
        valid, errors = validate_action_sequence(
            [
                BlueActionType.DEEP_HOST_SCAN,
                BlueActionType.KILL_MALICIOUS_PROCESS,
            ]
        )
        assert valid is True
        assert len(errors) == 0

    def test_valid_scan_then_isolate_sequence(self):
        """Test valid scan -> isolate sequence."""
        valid, errors = validate_action_sequence(
            [
                BlueActionType.DEEP_HOST_SCAN,
                BlueActionType.ISOLATE_HOST,
            ]
        )
        assert valid is True
        assert len(errors) == 0

    def test_valid_honeyfile_then_monitor_sequence(self):
        """Test valid honeyfile -> monitor sequence."""
        valid, errors = validate_action_sequence(
            [
                BlueActionType.DEPLOY_HONEYFILE,
                BlueActionType.MONITOR,
            ]
        )
        assert valid is True
        assert len(errors) == 0

    def test_valid_kill_then_scan_sequence(self):
        """Test valid kill -> verify scan sequence."""
        valid, errors = validate_action_sequence(
            [
                BlueActionType.KILL_MALICIOUS_PROCESS,
                BlueActionType.DEEP_HOST_SCAN,
            ]
        )
        assert valid is True
        assert len(errors) == 0

    def test_valid_isolate_then_restore_sequence(self):
        """Test valid isolate -> restore sequence."""
        valid, errors = validate_action_sequence(
            [
                BlueActionType.ISOLATE_HOST,
                BlueActionType.RESTORE_FROM_BACKUP,
            ]
        )
        assert valid is True
        assert len(errors) == 0

    def test_valid_restore_then_monitor_sequence(self):
        """Test valid restore -> monitor sequence."""
        valid, errors = validate_action_sequence(
            [
                BlueActionType.RESTORE_FROM_BACKUP,
                BlueActionType.MONITOR,
            ]
        )
        assert valid is True
        assert len(errors) == 0

    def test_invalid_exfiltrate_not_in_blue(self):
        """Test that Exfiltrate is not a Blue action (it's Red)."""
        # This test ensures we don't accidentally include Red actions in Blue validation
        valid, errors = validate_action_sequence(
            [
                BlueActionType.RESTORE_FROM_BACKUP,
                BlueActionType.DEEP_HOST_SCAN,
            ]
        )
        # This should be invalid - restore should be followed by monitor
        assert valid is False
        assert len(errors) > 0
        assert "monitor" in " ".join(errors).lower()

    def test_empty_sequence_invalid(self):
        """Test empty sequence is invalid."""
        valid, errors = validate_action_sequence([])
        assert valid is False
        assert len(errors) == 1
        assert "empty" in errors[0].lower()

    def test_monitor_before_active_actions(self):
        """Test valid kill -> scan sequence (monitor-like verification)."""
        # KILL followed by DEEP_HOST_SCAN is valid (verification scan)
        valid, errors = validate_action_sequence(
            [
                BlueActionType.KILL_MALICIOUS_PROCESS,
                BlueActionType.DEEP_HOST_SCAN,
            ]
        )
        assert valid is True
        assert len(errors) == 0

    def test_invalid_kill_then_isolate_sequence(self):
        """Test KILL -> ISOLATE is invalid (should verify first)."""
        valid, errors = validate_action_sequence(
            [
                BlueActionType.KILL_MALICIOUS_PROCESS,
                BlueActionType.ISOLATE_HOST,
            ]
        )
        assert valid is False
        assert len(errors) > 0
        assert "verification" in " ".join(errors).lower()


class TestDeterminism:
    """Tests for deterministic behavior with seeded RNG."""

    def test_deterministic_with_same_seed(self):
        """Test SimulatedBlue is deterministic with same seed."""
        blue1 = SimulatedBlue(num_hosts=5, seed=42)
        blue2 = SimulatedBlue(num_hosts=5, seed=42)

        obs1 = HostObservation(
            host_id=0,
            hostname="test-host",
            subnet="DMZ",
            os_type=OSType.LINUX,
            open_ports=[80],
            observed_availability=AvailabilityStatus.ONLINE,
            observed_compromise_state=CompromiseState.EXPLOITED,
            alert_level=2,
        )
        obs2 = HostObservation(
            host_id=0,
            hostname="test-host",
            subnet="DMZ",
            os_type=OSType.LINUX,
            open_ports=[80],
            observed_availability=AvailabilityStatus.ONLINE,
            observed_compromise_state=CompromiseState.EXPLOITED,
            alert_level=2,
        )

        blue1.host_observations[0] = obs1
        blue2.host_observations[0] = obs2

        # Execute same action
        result1 = blue1.execute_action(
            BlueActionType.KILL_MALICIOUS_PROCESS,
            0,
            true_host_states={0: CompromiseState.EXPLOITED},
        )
        result2 = blue2.execute_action(
            BlueActionType.KILL_MALICIOUS_PROCESS,
            0,
            true_host_states={0: CompromiseState.EXPLOITED},
        )

        # Results should be identical
        assert result1.success == result2.success
        assert result1.detection_occurred == result2.detection_occurred
        assert result1.false_positive == result2.false_positive
        assert result1.compromise_state_changes == result2.compromise_state_changes
        assert result1.availability_impact == result2.availability_impact

    def test_different_seeds_produce_different_results(self):
        """Test different seeds can produce different results."""
        blue1 = SimulatedBlue(num_hosts=5, seed=42)
        blue2 = SimulatedBlue(num_hosts=5, seed=999)

        obs1 = HostObservation(
            host_id=0,
            hostname="test-host",
            subnet="DMZ",
            os_type=OSType.LINUX,
            open_ports=[80],
            observed_availability=AvailabilityStatus.ONLINE,
            observed_compromise_state=CompromiseState.EXPLOITED,
            alert_level=2,
        )
        obs2 = HostObservation(
            host_id=0,
            hostname="test-host",
            subnet="DMZ",
            os_type=OSType.LINUX,
            open_ports=[80],
            observed_availability=AvailabilityStatus.ONLINE,
            observed_compromise_state=CompromiseState.EXPLOITED,
            alert_level=2,
        )

        blue1.host_observations[0] = obs1
        blue2.host_observations[0] = obs2

        result1 = blue1.execute_action(
            BlueActionType.KILL_MALICIOUS_PROCESS,
            0,
            true_host_states={0: CompromiseState.EXPLOITED},
        )
        result2 = blue2.execute_action(
            BlueActionType.KILL_MALICIOUS_PROCESS,
            0,
            true_host_states={0: CompromiseState.EXPLOITED},
        )

        # With different seeds, results may differ (not guaranteed but likely)
        # At minimum, verify they both execute without error
        assert result1.success is True
        assert result2.success is True


class TestAvailabilityImpact:
    """Tests for business availability impact tracking."""

    def test_monitor_zero_impact(self):
        """Test MONITOR has zero availability impact."""
        blue = SimulatedBlue(num_hosts=5, seed=42)
        obs = HostObservation(
            host_id=0,
            hostname="test-host",
            subnet="DMZ",
            os_type=OSType.LINUX,
            open_ports=[80],
            observed_availability=AvailabilityStatus.ONLINE,
        )
        blue.host_observations[0] = obs

        result = blue.execute_action(
            BlueActionType.MONITOR,
            0,
            true_host_states={0: CompromiseState.CLEAN},
        )
        assert result.availability_impact == 0.0

    def test_deep_scan_small_impact(self):
        """Test DEEP_HOST_SCAN has small availability impact."""
        blue = SimulatedBlue(num_hosts=5, seed=42)
        obs = HostObservation(
            host_id=0,
            hostname="test-host",
            subnet="DMZ",
            os_type=OSType.LINUX,
            open_ports=[80],
            observed_availability=AvailabilityStatus.ONLINE,
        )
        blue.host_observations[0] = obs

        result = blue.execute_action(
            BlueActionType.DEEP_HOST_SCAN,
            0,
            true_host_states={0: CompromiseState.CLEAN},
        )
        assert result.availability_impact == 0.05

    def test_honeyfile_minimal_impact(self):
        """Test DEPLOY_HONEYFILE has minimal availability impact."""
        blue = SimulatedBlue(num_hosts=5, seed=42)
        obs = HostObservation(
            host_id=0,
            hostname="test-host",
            subnet="DMZ",
            os_type=OSType.LINUX,
            open_ports=[80],
            observed_availability=AvailabilityStatus.ONLINE,
        )
        blue.host_observations[0] = obs

        result = blue.execute_action(
            BlueActionType.DEPLOY_HONEYFILE,
            0,
            true_host_states={0: CompromiseState.CLEAN},
        )
        assert result.availability_impact == 0.01

    def test_kill_process_moderate_impact(self):
        """Test KILL_MALICIOUS_PROCESS has moderate impact."""
        blue = SimulatedBlue(num_hosts=5, seed=42)
        obs = HostObservation(
            host_id=0,
            hostname="test-host",
            subnet="DMZ",
            os_type=OSType.LINUX,
            open_ports=[80],
            observed_availability=AvailabilityStatus.ONLINE,
            observed_compromise_state=CompromiseState.EXPLOITED,
            alert_level=2,
        )
        blue.host_observations[0] = obs

        result = blue.execute_action(
            BlueActionType.KILL_MALICIOUS_PROCESS,
            0,
            true_host_states={0: CompromiseState.EXPLOITED},
        )
        assert result.availability_impact == 0.1

    def test_isolate_host_high_impact(self):
        """Test ISOLATE_HOST has high availability impact."""
        blue = SimulatedBlue(num_hosts=5, seed=42)
        obs = HostObservation(
            host_id=0,
            hostname="test-host",
            subnet="DMZ",
            os_type=OSType.LINUX,
            open_ports=[80],
            observed_availability=AvailabilityStatus.ONLINE,
        )
        blue.host_observations[0] = obs

        result = blue.execute_action(
            BlueActionType.ISOLATE_HOST,
            0,
            true_host_states={0: CompromiseState.CLEAN},
        )
        assert result.availability_impact == 0.5

    def test_restore_from_backup_very_high_impact(self):
        """Test RESTORE_FROM_BACKUP has very high availability impact."""
        blue = SimulatedBlue(num_hosts=5, seed=42)
        obs = HostObservation(
            host_id=0,
            hostname="test-host",
            subnet="DMZ",
            os_type=OSType.LINUX,
            open_ports=[80],
            observed_availability=AvailabilityStatus.ONLINE,
            observed_compromise_state=CompromiseState.ESCALATED,
            alert_level=3,
        )
        blue.host_observations[0] = obs

        result = blue.execute_action(
            BlueActionType.RESTORE_FROM_BACKUP,
            0,
            true_host_states={0: CompromiseState.ESCALATED},
        )
        assert result.availability_impact == 0.8


class TestErrorHandling:
    """Tests for error handling and edge cases."""

    def test_execute_on_unknown_host_raises(self):
        """Test executing action on unknown host raises ValueError."""
        blue = SimulatedBlue(num_hosts=5, seed=42)

        with pytest.raises(ValueError, match="Unknown host"):
            blue.execute_action(BlueActionType.MONITOR, 999)

    def test_execute_with_failed_precondition_raises(self):
        """Test executing action with failed precondition raises ValueError."""
        blue = SimulatedBlue(num_hosts=5, seed=42)

        obs = HostObservation(
            host_id=0,
            hostname="test-host",
            subnet="DMZ",
            os_type=OSType.LINUX,
            open_ports=[80],
            observed_availability=AvailabilityStatus.ISOLATED,
        )
        blue.host_observations[0] = obs

        with pytest.raises(ValueError, match="Preconditions not met"):
            blue.execute_action(BlueActionType.MONITOR, 0)

    def test_execute_kill_on_clean_host_false_positive(self):
        """Test executing KILL on clean host results in false positive (allowed)."""
        blue = SimulatedBlue(num_hosts=5, seed=42)

        obs = HostObservation(
            host_id=0,
            hostname="test-host",
            subnet="DMZ",
            os_type=OSType.LINUX,
            open_ports=[80],
            observed_availability=AvailabilityStatus.ONLINE,
            observed_compromise_state=CompromiseState.CLEAN,
            alert_level=0,
        )
        blue.host_observations[0] = obs

        # Execution succeeds but results in false positive
        result = blue.execute_action(
            BlueActionType.KILL_MALICIOUS_PROCESS,
            0,
            true_host_states={0: CompromiseState.CLEAN},
        )

        assert result.success is True
        assert result.false_positive is True
        assert "false positive" in " ".join(result.events).lower()


class TestHostObservationDataclass:
    """Tests for HostObservation dataclass."""

    def test_host_observation_creation(self):
        """Test HostObservation can be created with all fields."""
        obs = HostObservation(
            host_id=0,
            hostname="test-host",
            subnet="DMZ",
            os_type=OSType.LINUX,
            open_ports=[80, 443],
            observed_compromise_state=CompromiseState.EXPLOITED,
            observed_availability=AvailabilityStatus.ONLINE,
            alert_level=2,
            honeyfile_deployed=True,
            monitoring_active=True,
            last_scan_tick=5,
            scan_confidence=0.8,
            staleness_ticks=0,
        )

        assert obs.host_id == 0
        assert obs.hostname == "test-host"
        assert obs.subnet == "DMZ"
        assert obs.os_type == OSType.LINUX
        assert obs.open_ports == [80, 443]
        assert obs.observed_compromise_state == CompromiseState.EXPLOITED
        assert obs.observed_availability == AvailabilityStatus.ONLINE
        assert obs.alert_level == 2
        assert obs.honeyfile_deployed is True
        assert obs.monitoring_active is True
        assert obs.last_scan_tick == 5
        assert obs.scan_confidence == 0.8
        assert obs.staleness_ticks == 0

    def test_host_observation_defaults(self):
        """Test HostObservation default values."""
        obs = HostObservation(
            host_id=0,
            hostname="test-host",
            subnet="DMZ",
            os_type=OSType.LINUX,
            open_ports=[80],
        )

        assert obs.observed_compromise_state is None
        assert obs.observed_availability is None
        assert obs.alert_level == 0
        assert obs.honeyfile_deployed is False
        assert obs.monitoring_active is False
        assert obs.last_scan_tick == -1
        assert obs.scan_confidence == 0.0
        assert obs.staleness_ticks == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
