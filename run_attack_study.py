"""Train defenders against designed attacks, then test on designs kept out of training.

Compares an agent that practises most on the attacks that beat it ("focused") with one
that practises all equally ("even"), and with one that has no memory ("plain").

Example:
    python run_attack_study.py --steps 150000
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

from agents.gnn_encoder import likely_route
from agents.ppo_agent import (
    PPOAgent,
    PPOConfig,
    evaluate_agent,
    legal_action_mask,
    make_env,
    run_baseline_evaluation,
)
from agents.train_ppo import train
from env.attacks import TRICKS

EVAL_SEED = 10_000
VARIANTS = {
    "focused": {"decode_attacks": True, "teacher": "Evidence", "focus_on_losses": True},
    "even": {"decode_attacks": True, "teacher": "Evidence"},
    "plain": {"teacher": "HoneyfileKill"},
}
TEST_ATTACKERS = {"trained designs": "designed", "new designs": "new"}


def make_config(variant: str, seed: int) -> PPOConfig:
    return PPOConfig(
        device="cpu",
        use_gnn=True,
        attacker="designed",
        demo_episodes=1000,
        minibatch_size=256,
        seed=seed,
        log_interval=20_000,
        checkpoint_interval=10**9,
        eval_interval=10**9,
        **VARIANTS[variant],
    )


def decoder_accuracy(agent: PPOAgent, env, episodes: int) -> dict[str, float]:
    """How often the agent's best guess about the attack is right when an episode ends."""
    right = []
    for episode in range(episodes):
        obs, _ = env.reset(seed=EVAL_SEED + episode)
        done = False
        while not done:
            action = agent.select_action(obs, legal_action_mask(env), deterministic=True)[0]
            obs, _, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
        network, label = agent.actor_critic.backbone, env.attack_label()
        with torch.no_grad():
            tricks, on_route = network.decode_logits(*network.encode(torch.tensor(obs)[None]))
        routes = env.unwrapped.attack_routes
        actual = routes.index(list(env.unwrapped.current_attack.route))
        right.append([*((tricks[0].numpy() > 0) == label[: len(TRICKS)]), likely_route(on_route[0], routes) == actual])
    return dict(zip([*TRICKS, "route"], np.mean(right, axis=0).tolist()))


def train_and_test(job: tuple[str, int, argparse.Namespace]) -> dict[str, dict[str, float]]:
    variant, seed, args = job
    torch.set_num_threads(1)
    np.random.seed(seed)
    torch.manual_seed(seed)
    config = make_config(variant, seed)
    agent = train(
        config,
        argparse.Namespace(
            total_steps=args.steps,
            eval_episodes=10,
            log_dir=str(Path(args.output_dir) / f"{variant}_seed_{seed}"),
            seed=seed,
            topology="original",
            random_seed=0,
        ),
    )
    scores = {}
    for name, attacker in TEST_ATTACKERS.items():
        env = make_env(replace(config, attacker=attacker))
        scores[name] = evaluate_agent(agent, env, args.eval_episodes, seed=EVAL_SEED)
        if config.decode_attacks:
            scores[name]["decoder"] = decoder_accuracy(agent, env, args.eval_episodes)
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--steps", type=int, default=100_000, help="Training steps per agent")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--variants", nargs="+", choices=list(VARIANTS), default=list(VARIANTS))
    parser.add_argument("--eval-episodes", type=int, default=400)
    parser.add_argument("--output_dir", default="logs/attack_study")
    args = parser.parse_args()

    jobs = [(variant, seed, args) for variant in args.variants for seed in args.seeds]
    workers = min(len(jobs), max(1, (os.cpu_count() or 2) * 5 // 8))
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        rows: dict[str, list] = {}
        for (variant, _, _), scores in zip(jobs, pool.map(train_and_test, jobs)):
            rows.setdefault(f"PPO {variant}", []).append(scores)
    baselines = {
        name: run_baseline_evaluation(
            make_env(replace(make_config("focused", 0), attacker=attacker)), args.eval_episodes, EVAL_SEED
        )
        for name, attacker in TEST_ATTACKERS.items()
    }
    for defender in baselines["new designs"]:
        rows[defender] = [{name: results[defender] for name, results in baselines.items()}]

    print("\nSUMMARY: reward (± across training seeds), survival")
    for name, runs in rows.items():
        cells = []
        for test in TEST_ATTACKERS:
            rewards = [run[test]["mean_reward"] for run in runs]
            survival = np.mean([run[test]["crown_jewel_survival"] for run in runs])
            cells.append(f"{test}: {np.mean(rewards):5.0f} ± {np.std(rewards):3.0f}, {survival:.2f}")
        print(f"  {name:<20}" + "   ".join(cells))
    for test in TEST_ATTACKERS:
        found = [run[test]["decoder"] for run in rows.get("PPO focused", [])]
        if found:
            print(f"  Decoder on {test}: " + ", ".join(f"{k} {np.mean([f[k] for f in found]):.2f}" for k in found[0]))
    path = Path(args.output_dir) / "summary.json"
    path.write_text(json.dumps({"steps": args.steps, "seeds": args.seeds, "rows": rows}, indent=2))
    print(f"Summary saved: {path}")


if __name__ == "__main__":
    main()
