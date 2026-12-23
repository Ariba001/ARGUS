"""Train on many networks, then test on networks the agent has never seen.

Compares the graph network with an MLP that gets the same observations, training maps
and number of steps, and with hand-written baselines on the same test episodes.

Example:
    python run_generalization.py --steps 80000 --seeds 1 2 3 4 5
"""

import argparse
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from agents.ppo_agent import (
    TRAINING_NETWORKS,
    PPOAgent,
    PPOConfig,
    evaluate_agent,
    make_env,
    run_baseline_evaluation,
)
from agents.train_ppo import train

EVAL_SEED = 10_000
NEW_NETWORKS = range(1000, 1030)
# Name -> (topology, topology seed) pairs to average over
TEST_SETS = {
    "training maps": [("random", seed) for seed in TRAINING_NETWORKS[:30]],
    "new random maps": [("random", seed) for seed in NEW_NETWORKS],
    "7-host enterprise": [("enterprise", 0)],
    "5-host original": [("original", 0)],
}


def episodes_per_map(maps: list, episodes: int) -> int:
    return max(1, episodes // len(maps))


def make_config(network: str, seed: int) -> PPOConfig:
    return PPOConfig(
        device="cpu",
        attacker="varying",
        graph_obs=True,
        use_gnn=network == "gnn",
        minibatch_size=256,
        seed=seed,
        log_interval=10_000,
        checkpoint_interval=10**9,
        eval_interval=10**9,
    )


def train_and_test(job: tuple[str, int, argparse.Namespace]) -> dict[str, dict[str, float]]:
    """Train one agent on the many-networks environment and score it on every test set."""
    network, seed, args = job
    torch.set_num_threads(1)
    np.random.seed(seed)
    torch.manual_seed(seed)
    config = make_config(network, seed)
    agent: PPOAgent = train(
        config,
        argparse.Namespace(
            total_steps=args.steps,
            eval_episodes=20,
            log_dir=str(Path(args.output_dir) / f"{network}_seed_{seed}"),
            seed=seed,
            topology="many",
            random_seed=0,
        ),
    )
    scores = {}
    for name, maps in TEST_SETS.items():
        episodes = episodes_per_map(maps, args.eval_episodes)
        results = [
            evaluate_agent(agent, make_env(config, 0, *net), episodes, seed=EVAL_SEED) for net in maps
        ]
        scores[name] = average(results)
    return scores


def average(results: list[dict[str, float]]) -> dict[str, float]:
    return {
        key: float(np.mean([r[key] for r in results]))
        for key in ("mean_reward", "crown_jewel_survival")
    }


def test_baselines(episodes: int) -> dict[str, dict[str, dict[str, float]]]:
    """Score baselines that exist on every map, plus the best fixed isolation per map."""
    scores: dict[str, dict[str, dict[str, float]]] = {}
    for test_set, maps in TEST_SETS.items():
        per_map = [
            run_baseline_evaluation(
                make_env(make_config("mlp", 0), 0, *net),
                episodes_per_map(maps, episodes),
                seed=EVAL_SEED,
            )
            for net in maps
        ]
        for name in ("Random", "DoNothing", "RuleBasedSOAR", "HoneyfileReact", "HoneyfileKill"):
            scores.setdefault(name, {})[test_set] = average([m[name] for m in per_map])
        scores.setdefault("Best fixed isolation", {})[test_set] = average([
            max((r for n, r in m.items() if n.startswith("Isolate")), key=lambda r: r["mean_reward"])
            for m in per_map
        ])
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--steps", type=int, default=80_000, help="Training steps per agent")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--networks", nargs="+", choices=["gnn", "mlp"], default=["gnn", "mlp"])
    parser.add_argument("--eval-episodes", type=int, default=300, help="Episodes per test set")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    parser.add_argument("--output_dir", default="logs/generalization")
    args = parser.parse_args()

    jobs = [(network, seed, args) for network in args.networks for seed in args.seeds]
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(args.workers, mp_context=context) as pool:
        baselines = pool.submit(test_baselines, args.eval_episodes)
        trained = list(pool.map(train_and_test, jobs))
        rows = {name: [scores] for name, scores in baselines.result().items()}
    for (network, _, _), scores in zip(jobs, trained):
        rows.setdefault(f"PPO {network.upper()}", []).append(scores)

    print("\nSUMMARY: reward (± across training seeds), survival")
    print(f"{'':<22}" + "".join(f"{name:>26}" for name in TEST_SETS))
    for name, runs in rows.items():
        cells = []
        for test_set in TEST_SETS:
            rewards = [run[test_set]["mean_reward"] for run in runs]
            survival = np.mean([run[test_set]["crown_jewel_survival"] for run in runs])
            cells.append(f"{np.mean(rewards):.0f} ± {np.std(rewards):.0f}, {survival:.2f}")
        print(f"{name:<22}" + "".join(f"{cell:>26}" for cell in cells))

    path = Path(args.output_dir) / "summary.json"
    path.write_text(json.dumps({"steps": args.steps, "seeds": args.seeds, "rows": rows}, indent=2))
    print(f"Summary saved: {path}")


if __name__ == "__main__":
    main()
