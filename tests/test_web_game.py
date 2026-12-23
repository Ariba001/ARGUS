"""The browser game must play exactly like the Python environment.

Python plays episodes and records every random number. The browser rules then replay
them, and every turn must match: what the defender sees, the truth, reward and AI.
"""

import json
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
torch.set_num_threads(1)  # Many tiny batches: threads only get in the way

from agents.gnn_encoder import GNNActorCritic
from agents.ppo_agent import make_baselines, make_env
from env.attacks import TRICKS, design_attacks
from env.game_maps import CLASSIC, map_collection
from env.graph_observation import BASE_SIZE, HISTORY_FEATURES, MAX_HOSTS
from scripts.export_web_data import GNN_CONFIG, PREFIX, build_data

ROOT = Path(__file__).parent.parent
MAPS = [CLASSIC, *map_collection()[1]]  # In the order of web/data.js

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")


class Recorder:
    """Wraps a random generator and remembers what it returned."""

    def __init__(self, rng: np.random.Generator) -> None:
        self.rng = rng
        self.values: list[float] = []

    def random(self) -> float:
        self.values.append(float(self.rng.random()))
        return self.values[-1]

    def integers(self, *args: int) -> int:
        self.values.append(int(self.rng.integers(*args)))
        return self.values[-1]


def exported_data() -> dict:
    line = next(x for x in (ROOT / "web/data.js").read_text().splitlines() if x.startswith(PREFIX))
    return json.loads(line.removeprefix(PREFIX).removesuffix(";"))


def exported_network() -> GNNActorCritic:
    brain = exported_data()["brain"]
    import base64

    numbers = np.frombuffer(base64.b64decode(brain["weights"]), dtype="<f4")
    state, start = {}, 0
    for name, shape in brain["shapes"]:
        size = int(np.prod(shape))
        state[name] = torch.tensor(numbers[start : start + size].reshape(shape))
        start += size
    network = GNNActorCritic(state["embed.weight"].shape[0], brain["layers"], decode=True)
    network.load_state_dict(state)
    return network


def snapshot(env, obs: np.ndarray, info: dict) -> dict:
    n = env.num_hosts
    return {
        "seen": obs[: 4 * n].astype(int).tolist(),
        "monitored": obs[4 * MAX_HOSTS : 10 * MAX_HOSTS : 6][:n].astype(int).tolist(),
        "compromised": info["compromised"].tolist(),
        "red": int(info["red_position"]),
        "legal": env.get_action_mask()[1:].reshape(6, MAX_HOSTS)[:, :n].tolist(),
        "evidence": obs[BASE_SIZE:].reshape(MAX_HOSTS, HISTORY_FEATURES)[:n].tolist(),
    }


def add_ai_outputs(turns: list[dict], observations: list[np.ndarray], network: GNNActorCritic) -> None:
    obs = torch.tensor(np.array(observations))
    with torch.no_grad():
        logits = network(obs)[0].numpy()
        decoded = torch.cat(network.decode_logits(*network.encode(obs)), dim=1)
    for turn, scores, guess in zip(turns, logits, decoded):
        n = len(turn["compromised"])
        turn["logits"] = [scores[0], *scores[1:].reshape(6, MAX_HOSTS)[:, :n].ravel()]
        turn["decoded"] = guess[: len(TRICKS) + n].tolist()  # The rest is padding


def play(
    seed: int, defender: str, network: GNNActorCritic, attacker: str, map_index: int
) -> tuple[dict, list[dict]]:
    """Play one Python episode; return the recording and what happened each turn."""
    env = make_env(replace(GNN_CONFIG, attacker=attacker), topology=MAPS[map_index])
    policy = make_baselines(env, seed)[defender]
    obs, info = env.reset(seed=seed)
    red, blue = env.env._red, env.env._blue
    attack = env.env.current_attack
    first_wait = red._next_advance
    red._rng, blue.rng = Recorder(red._rng), Recorder(blue.rng)

    actions, turns, observations, done = [], [snapshot(env, obs, info)], [obs], False
    while not done:
        action = policy.select_action(obs, env.get_action_mask())
        obs, reward, won_not, survived, info = env.step(action)
        done = won_not or survived
        kind, host = divmod(action - 1, MAX_HOSTS)
        actions.append(None if action == 0 else {"kind": kind, "host": host})
        observations.append(obs)
        turns.append(snapshot(env, obs, info) | {"reward": reward, "over": done, "won": survived})
    add_ai_outputs(turns, observations, network)
    recording = {
        "map": map_index,
        "attack": {"route": attack.route, "tricks": attack.tricks},
        "waits": [first_wait, *red._rng.values],
        "rolls": blue.rng.values,
        "actions": actions,
    }
    return recording, turns


def test_browser_game_matches_python_turn_by_turn() -> None:
    network = exported_network()
    games = [
        play(seed, defender, network, attacker, map_index)
        for defender, count in (("Random", 60), ("HoneyfileReact", 20), ("RuleBasedSOAR", 20), ("Evidence", 30))
        for seed in range(count)
        for attacker, map_index in (("designed", 0), ("new", 0), ("designed", 1 + seed % 60), ("new", 60 - seed % 60))
    ]
    result = subprocess.run(
        ["node", str(ROOT / "tests/web_replay.js")],
        input=json.dumps([recording for recording, _ in games]),
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    output = json.loads(result.stdout)
    assert output["trickSets"] == [list(a.tricks) for a in design_attacks([[0, 1]])]
    replays = output["results"]
    assert len(replays) == len(games)
    for (_, expected), replay in zip(games, replays):
        assert replay["unused"] == 0, "Python rolled dice the browser rules did not"
        for turn, (python, browser) in enumerate(zip(expected, replay["turns"], strict=True)):
            for key, value in python.items():
                if key in ("logits", "decoded", "reward", "evidence"):
                    tolerance = {"reward": 1e-9, "evidence": 1e-6}.get(key, 1e-3)
                    np.testing.assert_allclose(browser[key], value, atol=tolerance, err_msg=f"{key}, turn {turn}")
                else:
                    assert browser[key] == value, f"{key} differs on turn {turn}"


def test_the_game_explains_itself_without_giving_wraith_away() -> None:
    script = Path(__file__).with_name("web_words.js")
    result = subprocess.run(["node", str(script)], capture_output=True, text=True, check=True)
    words = json.loads(result.stdout)
    assert words["leaks"] == []
    assert not [line for line in words["said"] if "undefined" in line or "NaN" in line]
    assert set(words["clueCounts"]) == set(words["tricks"])  # Every trick can give itself away
    for trick, count in words["clueCounts"].items():
        assert count["right"] > count["wrong"], f"The clue for {trick} misleads"


def test_exported_numbers_are_up_to_date() -> None:
    """Changing a rule in Python without re-exporting must not go unnoticed."""
    exported, current = exported_data(), build_data(exported_network())
    assert exported == json.loads(json.dumps(current))
