"""Train one defender on many game maps, then test it on maps and attacks it has never seen.

Compares it with an agent that only ever trained on the original map, and with
hand-written defenders fitted to each test map.

Example:
    python run_map_study.py --steps 300000
"""

import argparse
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from agents.ppo_agent import PPOAgent, PPOConfig, evaluate_agent, make_env, run_baseline_evaluation
from agents.train_ppo import train
from env.game_maps import CLASSIC, map_collection
from run_attack_study import EVAL_SEED, decoder_accuracy, make_config

TRAINED_ON = {"many maps": "game", "one map": "original"}
TRAINING_MAPS, NEW_MAPS = map_collection()
# Name -> (maps, attacker)
TEST_SETS = {
    "original map": ([CLASSIC], "designed"),
    "training maps": (TRAINING_MAPS[:60], "designed"),
    "new maps": (NEW_MAPS, "designed"),
    "new maps, new attacks": (NEW_MAPS, "new"),
}


def average(results: list[dict[str, float]]) -> dict[str, float]:
    return {
        "mean_reward": float(np.mean([r["mean_reward"] for r in results])),
        "crown_jewel_survival": float(np.mean([r["crown_jewel_survival"] for r in results])),
        "network_availability": float(np.mean([r["network_availability"] for r in results])),
    }


def study_config(seed: int, loss_reward: float | None) -> PPOConfig:
    config = make_config("focused", seed)
    if loss_reward is None:
        return config
    # Keep returns, and so the value loss, the same size whatever the penalty: a shift
    # earns about 3000 at best, and losses reach down to the penalty
    return replace(config, loss_reward=loss_reward, reward_scale=35 / (3000 - loss_reward))


def train_and_test(job: tuple[str, int, argparse.Namespace]) -> dict[str, dict]:
    variant, seed, args = job
    torch.set_num_threads(1)
    np.random.seed(seed)
    torch.manual_seed(seed)
    config = study_config(seed, args.loss_reward)
    log_dir = Path(args.output_dir) / f"{variant.replace(' ', '_')}_seed_{seed}"
    agent: PPOAgent = train(
        config,
        argparse.Namespace(
            total_steps=args.steps,
            eval_episodes=10,
            log_dir=str(log_dir),
            seed=seed,
            topology=TRAINED_ON[variant],
            random_seed=0,
        ),
    )
    scores = {}
    for name, (maps, attacker) in TEST_SETS.items():
        envs = [make_env(replace(config, attacker=attacker), 0, game_map) for game_map in maps]
        episodes = args.eval_episodes // len(maps)
        scores[name] = average([evaluate_agent(agent, env, episodes, seed=EVAL_SEED) for env in envs])
        guesses = [decoder_accuracy(agent, env, episodes) for env in envs]
        scores[name]["decoder"] = {key: float(np.mean([g[key] for g in guesses])) for key in guesses[0]}
    return scores


def test_baselines(name: str, episodes: int, loss_reward: float | None) -> dict[str, dict[str, float]]:
    """Score the hand-written defenders on one test set."""
    torch.set_num_threads(1)
    maps, attacker = TEST_SETS[name]
    per_map = [
        run_baseline_evaluation(
            make_env(replace(study_config(0, loss_reward), attacker=attacker), 0, game_map),
            episodes // len(maps),
            EVAL_SEED,
        )
        for game_map in maps
    ]
    everywhere = set.intersection(*(set(results) for results in per_map))
    return {d: average([results[d] for results in per_map]) for d in per_map[0] if d in everywhere}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--steps", type=int, default=300_000, help="Training steps per agent")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--variants", nargs="+", choices=list(TRAINED_ON), default=list(TRAINED_ON))
    parser.add_argument("--eval-episodes", type=int, default=480, help="Episodes per test set")
    parser.add_argument("--loss-reward", type=float, help="Points for losing the database, such as -3500")
    parser.add_argument("--output_dir", default="logs/map_study")
    args = parser.parse_args()

    jobs = [(variant, seed, args) for variant in args.variants for seed in args.seeds]
    workers = min(len(jobs) + len(TEST_SETS), max(1, (os.cpu_count() or 2) * 5 // 8))
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        baselines = {name: pool.submit(test_baselines, name, args.eval_episodes, args.loss_reward) for name in TEST_SETS}
        rows: dict[str, list] = {}
        for (variant, _, _), scores in zip(jobs, pool.map(train_and_test, jobs)):
            rows.setdefault(f"PPO, {variant}", []).append(scores)
        results = {name: future.result() for name, future in baselines.items()}
    for defender in results["new maps"]:
        rows[defender] = [{name: results[name][defender] for name in TEST_SETS}]

    print("\nSUMMARY: reward (± across training seeds), survival, share of hosts online")
    print(f"{'':<16}" + "".join(f"{name:>24}" for name in TEST_SETS))
    for defender, runs in rows.items():
        cells = []
        for name in TEST_SETS:
            rewards = [run[name]["mean_reward"] for run in runs]
            survival = np.mean([run[name]["crown_jewel_survival"] for run in runs])
            online = np.mean([run[name]["network_availability"] for run in runs])
            cells.append(f"{np.mean(rewards):.0f} ± {np.std(rewards):.0f}, {survival:.2f}, {online:.2f}")
        print(f"{defender:<16}" + "".join(f"{cell:>24}" for cell in cells))
    for name in TEST_SETS:
        found = [run[name]["decoder"] for run in rows.get("PPO, many maps", [])]
        if found:
            print(f"Guesses on {name}: " + ", ".join(f"{k} {np.mean([f[k] for f in found]):.2f}" for k in found[0]))
    path = Path(args.output_dir) / "summary.json"
    path.write_text(json.dumps({"steps": args.steps, "seeds": args.seeds, "rows": rows}, indent=2))
    print(f"Summary saved: {path}")


if __name__ == "__main__":
    main()
