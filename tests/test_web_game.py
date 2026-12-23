"""The browser game must play exactly like the Python environment.

Python plays episodes and records every random number. The browser rules then replay
them, and every turn must match: what the defender sees, the truth, reward and AI.
"""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from agents.gnn_encoder import GNNActorCritic
from agents.ppo_agent import make_baselines, make_env
from env.graph_observation import MAX_HOSTS
from scripts.export_web_data import GNN_CONFIG, PREFIX, build_data

ROOT = Path(__file__).parent.parent
N = 5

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
    network = GNNActorCritic(state["embed.weight"].shape[0], brain["layers"])
    network.load_state_dict(state)
    return network


def snapshot(env, obs: np.ndarray, info: dict, network: GNNActorCritic) -> dict:
    with torch.no_grad():
        logits = network(torch.tensor(obs)[None])[0][0].numpy()
    return {
        "seen": obs[: 4 * N].astype(int).tolist(),
        "monitored": obs[4 * MAX_HOSTS :: 6][:N].astype(int).tolist(),
        "compromised": info["compromised"].tolist(),
        "red": int(info["red_position"]),
        "legal": env.get_action_mask()[1:].reshape(6, MAX_HOSTS)[:, :N].tolist(),
        "logits": [logits[0], *logits[1:].reshape(6, MAX_HOSTS)[:, :N].ravel()],
    }


def play(seed: int, defender: str, network: GNNActorCritic) -> tuple[dict, list[dict]]:
    """Play one Python episode; return the recording and what happened each turn."""
    env = make_env(GNN_CONFIG)
    policy = make_baselines(env, seed)[defender]
    obs, info = env.reset(seed=seed)
    red, blue = env.env._red, env.env._blue
    first_wait = red._next_advance
    red._rng, blue.rng = Recorder(red._rng), Recorder(blue.rng)

    actions, turns, done = [], [snapshot(env, obs, info, network)], False
    while not done:
        action = policy.select_action(obs, env.get_action_mask())
        obs, reward, won_not, survived, info = env.step(action)
        done = won_not or survived
        kind, host = divmod(action - 1, MAX_HOSTS)
        actions.append(None if action == 0 else {"kind": kind, "host": host})
        turns.append(snapshot(env, obs, info, network) | {"reward": reward, "over": done, "won": survived})
    recording = {
        "route": red.attack_path,
        "waits": [first_wait, *red._rng.values],
        "rolls": blue.rng.values,
        "actions": actions,
    }
    return recording, turns


def test_browser_game_matches_python_turn_by_turn() -> None:
    network = exported_network()
    games = [
        play(seed, defender, network)
        for defender, count in (("Random", 100), ("HoneyfileKill", 20), ("RuleBasedSOAR", 20))
        for seed in range(count)
    ]
    result = subprocess.run(
        ["node", str(ROOT / "tests/web_replay.js")],
        input=json.dumps([recording for recording, _ in games]),
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    replays = json.loads(result.stdout)
    assert len(replays) == len(games)
    for (_, expected), replay in zip(games, replays):
        assert replay["unused"] == 0, "Python rolled dice the browser rules did not"
        for turn, (python, browser) in enumerate(zip(expected, replay["turns"], strict=True)):
            for key, value in python.items():
                if key in ("logits", "reward"):
                    tolerance = 1e-3 if key == "logits" else 1e-9
                    np.testing.assert_allclose(browser[key], value, atol=tolerance, err_msg=f"{key}, turn {turn}")
                else:
                    assert browser[key] == value, f"{key} differs on turn {turn}"


def test_exported_numbers_are_up_to_date() -> None:
    """Changing a rule in Python without re-exporting must not go unnoticed."""
    exported, current = exported_data(), build_data(exported_network())
    assert exported == json.loads(json.dumps(current))
