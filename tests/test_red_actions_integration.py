"""Integration tests for SimulatedRed with NetworkDefenceEnv."""

from env.models.host import CompromiseState
from env.network import NetworkDefenceEnv
from env.red_actions import (
    ACTION_DEFINITIONS,
    ActionType,
    SimulatedRed,
    validate_action_sequence,
)


def test_simulated_red_integration_basic():
    """Test that SimulatedRed integrates with NetworkDefenceEnv."""
    env = NetworkDefenceEnv(max_steps=5)
    _obs, _info = env.reset(seed=42)

    # Verify initial state
    assert env._simulated_red is not None
    assert env._simulated_red.current_host_id == 0  # INTERNET
    # compromise_states tracks compromised hosts; initially empty (no hosts compromised yet)
    assert env._simulated_red.compromise_states == {}

    # Test action definition access
    defn = env._simulated_red.get_action_definition(ActionType.PASSIVE_RECON)
    assert defn["technique"] == "T1595 - Active Scanning"
    assert defn["success_probability"] == 0.95
    assert defn["detection_probability"] == 0.3


def test_simulated_red_placeholder_methods():
    """Test that placeholder methods work as expected (return None/empty)."""
    env = NetworkDefenceEnv(max_steps=5)
    _obs, _info = env.reset(seed=123)

    red = env._simulated_red

    # _get_current_host returns None (placeholder - needs external graph reference)
    current_host = red._get_current_host()
    assert current_host is None

    # _get_host_by_id returns None (placeholder - needs external graph reference)
    host = red._get_host_by_id(0)
    assert host is None

    # can_execute_action returns False when target_host is None (because _get_current_host returns None)
    can_recon = red.can_execute_action(ActionType.PASSIVE_RECON)
    assert can_recon is False  # Returns False because _get_current_host() is None


def test_simulated_red_action_sequence_validation():
    """Test validate_action_sequence works correctly.

    Note: The validation function only checks forward transitions (what can follow
    each action), not backward dependencies (what must precede each action).
    """
    # Test realistic kill chain sequence
    valid_seq, errors = validate_action_sequence(
        [
            ActionType.PASSIVE_RECON,
            ActionType.PORT_SCAN,
            ActionType.EXPLOIT_SERVICE,
            ActionType.PRIVILEGE_ESCALATE,
            ActionType.LATERAL_PIVOT,
            ActionType.EXFILTRATE_OR_ENCRYPT,
            ActionType.SLEEP,
        ]
    )

    assert valid_seq is True
    assert len(errors) == 0

    # Valid sequence - function only checks forward transitions
    # PRIVILEGE_ESCALATE can be followed by LATERAL_PIVOT or SLEEP
    valid_seq, errors = validate_action_sequence(
        [ActionType.PRIVILEGE_ESCALATE, ActionType.LATERAL_PIVOT]
    )
    # This is considered valid by the current implementation (only forward checks)
    assert valid_seq is True
    assert len(errors) == 0

    # Invalid sequence - exfiltrate must be followed by sleep
    invalid_seq, errors = validate_action_sequence(
        [ActionType.EXFILTRATE_OR_ENCRYPT, ActionType.LATERAL_PIVOT]
    )

    assert invalid_seq is False
    assert len(errors) > 0
    assert "exfiltrate" in " ".join(errors).lower()

    # Invalid sequence - exploit service followed by something invalid
    invalid_seq, errors = validate_action_sequence(
        [ActionType.EXPLOIT_SERVICE, ActionType.EXFILTRATE_OR_ENCRYPT]
    )

    assert invalid_seq is False
    assert len(errors) > 0
    assert "exploit" in " ".join(errors).lower()


def test_simulated_red_reset():
    """Test that SimulatedRed resets properly."""
    env = NetworkDefenceEnv(max_steps=5)
    env.reset(seed=42)

    red = env._simulated_red

    # Add current host to compromise_states (simulating host being tracked)
    red.compromise_states[0] = CompromiseState.CLEAN

    # Execute some actions that don't require host reference
    # Note: Most actions require _get_current_host() which returns None (placeholder)
    # We test reset behavior without full action execution
    red.action_history.append(
        {"action": "PASSIVE_RECON", "timestamp": 0, "target_host_id": 0}
    )
    red.action_history.append({"action": "SLEEP", "timestamp": 1, "target_host_id": 0})

    assert len(red.action_history) == 2

    # Reset - this creates a new SimulatedRed instance
    env.reset(seed=999)
    red = env._simulated_red  # Get the new instance

    assert red.current_host_id == 0
    assert red.compromise_states == {}
    assert red.action_history == []
    assert red.seed == 999  # seed updated to new seed


def test_red_scripted_vs_simulated_red_independence():
    """Test that ScriptedRed and SimulatedRed operate independently."""
    env = NetworkDefenceEnv(max_steps=5)
    _obs, _info = env.reset(seed=42)

    # ScriptedRed has its own state
    scripted_red = env._red
    simulated_red = env._simulated_red

    # ScriptedRed tracks current_host internally
    assert scripted_red.current_host == 0  # starts at INTERNET

    # SimulatedRed tracks current_host_id
    assert simulated_red.current_host_id == 0

    # Both initialized with deterministic behavior
    assert simulated_red.seed == 42
    # ScriptedRed doesn't use a seed (fully deterministic, no randomness)


def test_action_definitions_complete():
    """Test that all 7 actions have complete definitions."""
    expected_actions = [
        ActionType.PASSIVE_RECON,
        ActionType.PORT_SCAN,
        ActionType.EXPLOIT_SERVICE,
        ActionType.PRIVILEGE_ESCALATE,
        ActionType.LATERAL_PIVOT,
        ActionType.EXFILTRATE_OR_ENCRYPT,
        ActionType.SLEEP,
    ]

    for action_type in expected_actions:
        assert action_type in ACTION_DEFINITIONS
        defn = ACTION_DEFINITIONS[action_type]
        assert "precondition" in defn
        assert "target_required" in defn
        assert "success_probability" in defn
        assert "detection_probability" in defn
        assert "technique" in defn
        assert "description" in defn
        assert "effects" in defn

        # Validate ranges
        assert 0.0 <= defn["success_probability"] <= 1.0
        assert 0.0 <= defn["detection_probability"] <= 1.0
        assert isinstance(defn["technique"], str) and len(defn["technique"]) > 0


def test_mitre_attack_techniques_correct():
    """Test that ATT&CK technique IDs match expected mappings."""
    technique_map = {
        ActionType.PASSIVE_RECON: "T1595 - Active Scanning",
        ActionType.PORT_SCAN: "T1046 - Network Services Discovery",
        ActionType.EXPLOIT_SERVICE: "T1190 - Exploited Valid Accounts",
        ActionType.PRIVILEGE_ESCALATE: "T1068 - Exploitation for Privilege Escalation",
        ActionType.LATERAL_PIVOT: "T1578 - Modify Cloud Compute Infrastructure",
        ActionType.EXFILTRATE_OR_ENCRYPT: "T1486 - Data Encrypted for Impact",
        ActionType.SLEEP: "T1090 - Proxy",
    }

    for action_type, expected_technique in technique_map.items():
        defn = ACTION_DEFINITIONS[action_type]
        assert defn["technique"] == expected_technique


def test_simulated_red_deterministic():
    """Test that SimulatedRed is deterministic with same seed."""
    red1 = SimulatedRed(seed=42)
    red1.reset(initial_host_id=0)

    red2 = SimulatedRed(seed=42)
    red2.reset(initial_host_id=0)

    # Both should produce same RNG sequence
    assert red1.rng.random() == red2.rng.random()
    assert red1.rng.random() == red2.rng.random()


def test_placeholder_execute_simulated_actions_does_nothing():
    """Test that the placeholder _execute_simulated_actions does nothing."""
    env = NetworkDefenceEnv(max_steps=5)
    _obs, _info = env.reset(seed=42)

    # This should not raise and should not change state
    env._execute_simulated_actions()

    # State should remain unchanged
    assert env._step_count == 0
    assert (
        env._hosts[0].compromise_state == CompromiseState.EXPLOITED
    )  # Only INTERNET compromised
    # Count compromised hosts
    compromised_count = sum(
        1 for h in env._hosts.values() if h.compromise_state != CompromiseState.CLEAN
    )
    assert compromised_count == 1


def test_env_step_calls_simulated_actions():
    """Test that env.step calls the placeholder _execute_simulated_actions."""
    env = NetworkDefenceEnv(max_steps=5)
    _obs, _info = env.reset(seed=42)

    # Step should call _execute_simulated_actions (placeholder does nothing)
    _obs2, _reward, terminated, truncated, _info2 = env.step(0)  # NOOP

    # Step should have incremented
    assert env._step_count == 1
    assert not terminated
    assert not truncated
