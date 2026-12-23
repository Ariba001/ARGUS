"""Designed attacks: each trick must beat the defence it is meant to beat."""

import numpy as np
import pytest

from env.attacks import NEW_COMBINATIONS, TRICKS, Attack, design_attacks, new_attacks, training_attacks
from env.graph_observation import KILL, Evidence, GraphObservation
from env.network import NetworkDefenceEnv

MONITOR, SCAN, DECOY, _, ISOLATE, RESTORE = range(6)
FIREWALL, WORKSTATION, SERVER = 1, 2, 3
FRONT = (0, 1, 3, 4)


def _start(attack: Attack, seed: int = 0) -> NetworkDefenceEnv:
    env = NetworkDefenceEnv(attacker="designed", max_steps=40)
    env.reset(seed=seed, options={"attack": attack})
    return env


def _act(env: NetworkDefenceEnv, kind: int, host: int) -> dict:
    return env.step(1 + kind * 5 + host)[4]


def _wait_for(env: NetworkDefenceEnv, host: int) -> None:
    for _ in range(8):
        if env.step(0)[4]["red_position"] == host:
            return
    raise AssertionError(f"Red never reached host {host}")


def test_training_and_new_designs_do_not_overlap() -> None:
    env = NetworkDefenceEnv(attacker="designed")
    everything = design_attacks(env.attack_routes)
    training, new = training_attacks(env.attack_routes), new_attacks(env.attack_routes)
    assert len(env.attack_routes) == 4
    assert len(set(everything)) == len(everything) == len(training) + len(new)
    assert not set(training) & set(new)
    # Every single trick is still met in training, only the combinations are new
    assert {t for a in training for t in a.tricks} == set(TRICKS)
    assert {a.tricks for a in new} == set(NEW_COMBINATIONS)


def test_fast_attacks_arrive_sooner() -> None:
    def turns(attack: Attack) -> float:
        lengths = []
        for seed in range(30):
            env, done, count = _start(attack, seed), False, 0
            while not done:
                _, _, done, _, _ = env.step(0)
                count += 1
            lengths.append(count)
        return float(np.mean(lengths))

    assert turns(Attack(FRONT, ("fast",))) < turns(Attack(FRONT)) - 2


@pytest.mark.parametrize("tricks,trips", [((), True), (("decoy_wise",), False)])
def test_decoy_wise_attacks_never_trip_a_decoy(tricks: tuple, trips: bool) -> None:
    tripped = 0
    for seed in range(20):
        env = _start(Attack(FRONT, tricks), seed)
        _act(env, DECOY, FIREWALL)
        _wait_for(env, FIREWALL)
        tripped += env.step(0)[0][4 * FIREWALL]
    assert (tripped > 15) if trips else (tripped == 0)


@pytest.mark.parametrize("tricks,removed", [((), True), (("rooted",), False)])
def test_rooted_attacks_survive_kill_but_not_restore(tricks: tuple, removed: bool) -> None:
    evictions = 0
    for seed in range(20):
        env = _start(Attack(FRONT, tricks), seed)
        _wait_for(env, FIREWALL)
        evictions += _act(env, KILL, FIREWALL)["red_position"] == 0
    assert (evictions > 8) if removed else (evictions == 0)

    env = _start(Attack(FRONT, tricks))
    _wait_for(env, FIREWALL)
    _act(env, ISOLATE, FIREWALL)
    _act(env, RESTORE, FIREWALL)
    for _ in range(4):
        info = env.step(0)[4]
    assert info["compromised"][FIREWALL] == 0


def test_rerouting_attacks_go_around_isolation() -> None:
    env = _start(Attack(FRONT, ("rerouting",)))
    _act(env, ISOLATE, FIREWALL)
    _wait_for(env, WORKSTATION)

    # Every route needs the server, so isolating that still stops it
    env = _start(Attack(FRONT, ("rerouting",)))
    _act(env, ISOLATE, SERVER)
    for _ in range(38):
        _, _, lost, _, _ = env.step(0)
        assert not lost


def test_other_attacks_stay_blocked() -> None:
    env = _start(Attack(FRONT))
    _act(env, ISOLATE, FIREWALL)
    for _ in range(20):
        assert env.step(0)[4]["red_position"] == 0


def test_evidence_counts_what_the_defender_saw() -> None:
    evidence = Evidence(2, max_steps=10)
    clean, found, decoy = [0, 0, 0, 0], [1, 0, 2, 0], [0, 0, 0, 1]
    evidence.update(np.array([clean, clean]), (KILL, 0), np.array([found, clean]))
    evidence.update(np.array([found, decoy]), (KILL, 0), np.array([found, [1, 0, 2, 1]]))
    evidence.update(np.array([found, clean]), (KILL, 0), np.array([clean, clean]))
    # A kill on a host that looked clean proves nothing, so only one miss counts
    np.testing.assert_allclose(evidence.features()[0], [0.25, 0.25, 0.2, 0, 0, 0])
    np.testing.assert_allclose(evidence.features()[1], [0, 0.25, 0.1, 1, 1, 0])


def test_the_defender_is_never_shown_the_attack() -> None:
    """Two different attacks must look the same until Red does something visible."""
    views = []
    for attack in (Attack(FRONT), Attack((0, 2, 3, 4), ("rooted", "rerouting"))):
        env = GraphObservation(NetworkDefenceEnv(attacker="designed", observe_progress=True), history=True)
        views.append(env.reset(seed=1, options={"attack": attack})[0])
    np.testing.assert_array_equal(*views)
