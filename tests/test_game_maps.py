"""Tests for the game's maps and for playing designed attacks on them."""

import networkx as nx
import numpy as np
import pytest

from agents.ppo_agent import PPOConfig, TeacherForEveryMap, make_baselines, make_env
from env.attacks import TRICKS, Attack
from env.game_maps import CLASSIC, DOORS, GATES, MAX_MOVES, generate_map, map_collection
from env.network import NetworkDefenceEnv
from env.red_scripted import find_attack_routes

TRAINING, NEW = map_collection()
CONFIG = PPOConfig(device="cpu", attacker="designed", use_gnn=True, decode_attacks=True, max_episode_steps=15)


def test_maps_are_repeatable_and_never_shared_with_training() -> None:
    assert generate_map(3) == generate_map(3)
    assert not set(TRAINING) & set(NEW)
    assert len(set(TRAINING + NEW)) == 260


def test_no_single_host_can_stop_every_attack() -> None:
    for game_map in TRAINING + NEW:
        graph = game_map.graph()
        routes = find_attack_routes(graph, 0, game_map.crown, MAX_MOVES)
        for host in range(1, game_map.crown):
            assert any(host not in route for route in routes)


def test_maps_have_doors_gates_and_a_database() -> None:
    for game_map in TRAINING + NEW:
        kinds = game_map.kinds
        assert 6 <= len(kinds) <= 8
        assert (kinds[0], kinds[-1]) == ("internet", "database")
        assert all(kinds[door] in DOORS for door in game_map.adjacency[0])
        assert all(kinds[gate] in GATES for gate in game_map.adjacency[-1])
        shortest = nx.shortest_path_length(game_map.graph(), 0, game_map.crown)
        assert shortest == 3


def test_the_original_map_plays_as_before() -> None:
    plain = NetworkDefenceEnv(attacker="designed")
    mapped = NetworkDefenceEnv(attacker="designed", game_map=CLASSIC)
    for seed in range(10):
        first, second = plain.reset(seed=seed), mapped.reset(seed=seed)
        np.testing.assert_array_equal(first[0], second[0])
        for action in (6, 11, 0, 21, 0, 0, 3):
            first, second = plain.step(action), mapped.step(action)
            np.testing.assert_array_equal(first[0], second[0])
            assert first[1:4] == second[1:4]


@pytest.mark.parametrize("game_map", NEW[:12], ids=lambda m: "-".join(m.kinds[1:-1]))
def test_red_follows_its_route_to_the_database(game_map) -> None:
    env = NetworkDefenceEnv(attacker="designed", game_map=game_map)
    for route in env.attack_routes:
        env.reset(seed=0, options={"attack": Attack(tuple(route), ("fast",))})
        visited, done = [0], False
        while not done:
            _, _, done, _, info = env.step(0)
            if info["red_position"] != visited[-1]:
                visited.append(info["red_position"])
        assert visited == route


def test_many_maps_share_one_layout_and_teacher() -> None:
    env = make_env(CONFIG, topology="game")
    teacher = TeacherForEveryMap(env, "Evidence")
    only_fast = {a.tricks: float(a.tricks == ("fast",)) for a in env.networks[0].unwrapped.attacks}
    sizes = set()
    for seed in range(25):
        obs, _ = env.reset(seed=seed, options={"trick_odds": only_fast})
        assert env.current_attack.tricks == ("fast",)
        sizes.add(env.current.num_hosts)
        fitted = make_baselines(env.current)["Evidence"]
        done = False
        while not done:
            mask = env.get_action_mask()
            action = teacher.select_action(obs, mask)
            assert action == fitted.select_action(obs, mask)
            assert mask[action]
            obs, _, lost, survived, _ = env.step(action)
            done = lost or survived
        label = env.attack_label()
        assert set(np.flatnonzero(label[len(TRICKS) :])) == set(env.current_attack.route)
    assert len(sizes) >= 3
