"""Train PPO with one or more seeds and summarise the results.

Example:
    python run_retrain_ppo.py --steps 50000 --seeds 1 2 3 4 5 --attacker varying

Seeds train in parallel, one CPU core each.
"""

import argparse
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from agents.ppo_agent import PPOConfig, evaluate_agent, make_env, run_baseline_evaluation
from agents.train_ppo import train

# Every trained agent and every baseline is scored on these same episodes.
FINAL_EVAL_SEED = 10_000


def train_one(seed: int, args: argparse.Namespace) -> dict[str, float]:
    """Train one agent and return its metrics on the shared evaluation episodes."""
    torch.set_num_threads(1)
    np.random.seed(seed)
    torch.manual_seed(seed)

    config = PPOConfig(
        learning_rate=3e-4,
        clip_epsilon=0.2,
        entropy_coef=0.01,
        minibatch_size=256,
        demo_episodes=args.demo_episodes,
        teacher=args.teacher,
        observe_progress=args.observe_progress,
        use_gnn=args.use_gnn,
        gamma=0.99,
        gae_lambda=0.95,
        device=args.device,
        max_episode_steps=15,
        attacker=args.attacker,
        seed=seed,
        log_interval=1000,
        checkpoint_interval=10000,
        eval_interval=5000,
    )
    log_dir = Path(args.output_dir) / f"seed_{seed}"
    agent = train(
        config=config,
        args=argparse.Namespace(
            total_steps=args.steps,
            eval_episodes=20,
            log_dir=str(log_dir),
            seed=seed,
            topology=args.topology,
            random_seed=args.topology_seed,
        ),
    )
    return evaluate_agent(
        agent,
        make_env(config, topology=args.topology, topology_seed=args.topology_seed),
        num_episodes=args.eval_episodes,
        seed=FINAL_EVAL_SEED,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--steps", type=int, default=50000, help="Training steps per seed")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42], help="Training seeds")
    parser.add_argument("--eval-episodes", type=int, default=100, help="Final evaluation episodes")
    parser.add_argument("--attacker", choices=["scripted", "varying"], default="scripted")
    parser.add_argument("--topology", choices=["original", "enterprise", "random"], default="original")
    parser.add_argument("--topology-seed", type=int, default=42, help="Which random network to use")
    parser.add_argument("--demo-episodes", type=int, default=0,
                        help="Copy the teacher for this many episodes before PPO")
    parser.add_argument("--teacher", choices=["HoneyfileReact", "HoneyfileKill"],
                        default="HoneyfileReact", help="Defender to copy")
    parser.add_argument("--use-gnn", action="store_true", help="Train the graph network")
    parser.add_argument("--observe-progress", action="store_true",
                        help="Also observe elapsed time and monitored hosts")
    parser.add_argument("--device", default="cpu", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--output_dir", type=str, default="logs/retrain", help="Output directory")
    args = parser.parse_args()

    workers = min(len(args.seeds), os.cpu_count() or 1)
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(workers, mp_context=context) as pool:
        ppo = dict(zip(args.seeds, pool.map(train_one, args.seeds, [args] * len(args.seeds))))
    baselines = run_baseline_evaluation(
        make_env(
            PPOConfig(max_episode_steps=15, attacker=args.attacker),
            topology=args.topology,
            topology_seed=args.topology_seed,
        ),
        num_episodes=args.eval_episodes,
        seed=FINAL_EVAL_SEED,
    )

    print("\nSUMMARY (same evaluation episodes for every row)")
    rows = {f"PPO seed {seed}": metrics for seed, metrics in ppo.items()} | baselines
    for name, m in rows.items():
        print(
            f"  {name:<18} reward={m['mean_reward']:9.2f} ± {m['std_reward']:7.2f}  "
            f"survival={m['crown_jewel_survival']:.2f}  availability={m['network_availability']:.2f}"
        )
    rewards = [m["mean_reward"] for m in ppo.values()]
    print(f"  PPO across seeds: {np.mean(rewards):.2f} ± {np.std(rewards):.2f}")

    summary_path = Path(args.output_dir) / "summary.json"
    summary = {
        "steps": args.steps,
        "attacker": args.attacker,
        "topology": args.topology,
        "topology_seed": args.topology_seed,
        "demo_episodes": args.demo_episodes,
        "teacher": args.teacher,
        "use_gnn": args.use_gnn,
        "observe_progress": args.observe_progress,
        "eval_episodes": args.eval_episodes,
        "eval_seed": FINAL_EVAL_SEED,
        "ppo": ppo,
        "baselines": baselines,
    }
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"Summary saved: {summary_path}")


if __name__ == "__main__":
    main()
