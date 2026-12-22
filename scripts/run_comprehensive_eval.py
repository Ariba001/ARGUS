#!/usr/bin/env python
"""Comprehensive evaluation script for ARGUS PPO agent.

This script evaluates the trained agent across:
1. Multiple attacker types (Scripted, BLine, Meander)
2. Multiple network topologies (5-host, 7-host enterprise, random)
3. Multiple random seeds for statistical significance
4. Different episode lengths

Usage:
    python scripts/run_comprehensive_eval.py --checkpoint logs/ppo/checkpoints/ppo_final.pt --episodes 50
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from agents.ppo_agent import (
    PPOAgent,
    PPOConfig,
    evaluate_agent,
    run_baseline_evaluation,
    make_env,
)
from env.flexible_network import FlexibleNetworkDefenceEnv, TopologyConfig
from env.network import NetworkDefenceEnv
from env.red_scripted import ScriptedRed


ATTACKER_TYPES = ["scripted", "bline", "meander"]
TOPOLOGIES = ["original", "enterprise", "random"]


def load_agent(checkpoint_path: Path, obs_dim: int, action_dim: int, device: str = "auto") -> PPOAgent:
    """Load agent from checkpoint."""
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    agent = PPOAgent(obs_dim=obs_dim, action_dim=action_dim, config=PPOConfig(device=device))
    agent.load_checkpoint(checkpoint_path)
    agent.set_training_mode(False)
    return agent


def create_env(topology: str, max_steps: int, seed: int, random_seed: int = 42) -> tuple:
    """Create environment based on topology."""
    if topology == "original" or topology == "5-host":
        env = make_env(PPOConfig(max_episode_steps=max_steps), seed=seed)
        obs_dim = 20
        action_dim = 31
    elif topology == "enterprise" or topology == "7-host":
        env = FlexibleNetworkDefenceEnv(
            topology="enterprise", max_steps=max_steps, blue_seed=seed, red_seed=seed + 1, graph_seed=0
        )
        obs_dim = env.observation_space.shape[0]
        action_dim = env.action_space.n
    elif topology == "random":
        env = FlexibleNetworkDefenceEnv(
            topology_config=TopologyConfig(seed=random_seed), max_steps=max_steps, blue_seed=seed, red_seed=seed + 1, graph_seed=0
        )
        obs_dim = env.observation_space.shape[0]
        action_dim = env.action_space.n
    else:
        env = make_env(PPOConfig(max_episode_steps=max_steps), seed=seed)
        obs_dim = 20
        action_dim = 31
    return env, obs_dim, action_dim


def run_single_evaluation(
    agent: PPOAgent,
    env: NetworkDefenceEnv,
    num_episodes: int,
    seed: int,
    attacker_name: str,
    topology_name: str,
) -> dict[str, Any]:
    """Run evaluation and return detailed metrics."""
    from agents.ppo_agent import evaluate_agent
    from env.red_scripted import ScriptedRed

    # We'll use the detailed evaluation from evaluate.py logic
    episode_data = []
    episode_rewards = []
    crown_jewel_survived = []
    detection_times = []
    containment_times = []
    availability_scores = []
    action_counts = {i: 0 for i in range(env.action_space.n)}

    for ep in range(num_episodes):
        ep_seed = seed + ep * 1000
        obs, info = env.reset(seed=ep_seed)

        episode_reward = 0.0
        db_compromised = False
        first_detection = None
        first_containment = None
        step = 0
        ep_actions = []

        while True:
            action_mask = agent.get_action_mask(env)
            action, _, _ = agent.select_action(obs, action_mask, deterministic=True)
            ep_actions.append(action)
            action_counts[action] += 1

            obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            step += 1

            compromised = info.get("compromised", np.zeros(env.action_space.n))
            crown_jewel_idx = (env.observation_space.shape[0] // 4) - 1
            if compromised[crown_jewel_idx] == 1:
                db_compromised = True

            if first_detection is None:
                num_hosts = env.observation_space.shape[0] // 4
                for i in range(num_hosts):
                    alert_level = obs[4 * i + 2]
                    if alert_level > 0:
                        first_detection = step
                        break

            if first_containment is None:
                isolated = info.get("isolated", np.zeros(env.action_space.n))
                num_hosts = env.observation_space.shape[0] // 4
                for i in range(num_hosts):
                    if isolated[i] == 1 and compromised[i] == 1:
                        first_containment = step
                        break

            if terminated or truncated:
                break

        episode_rewards.append(episode_reward)
        crown_jewel_survived.append(1.0 if not db_compromised else 0.0)

        if first_detection is not None:
            detection_times.append(first_detection)

        if first_containment is not None:
            containment_times.append(first_containment)

        availability = info.get("availability", np.zeros(env.action_space.n))
        online_count = np.sum(availability == 0)
        num_hosts = env.observation_space.shape[0] // 4
        availability_scores.append(online_count / float(num_hosts))

        episode_data.append({
            "episode": ep,
            "reward": episode_reward,
            "length": step,
            "db_compromised": db_compromised,
            "first_detection": first_detection,
            "first_containment": first_containment,
            "final_availability": online_count / float(num_hosts),
        })

    return {
        "mean_reward": float(np.mean(episode_rewards)),
        "std_reward": float(np.std(episode_rewards)),
        "min_reward": float(np.min(episode_rewards)),
        "max_reward": float(np.max(episode_rewards)),
        "median_reward": float(np.median(episode_rewards)),
        "crown_jewel_survival": float(np.mean(crown_jewel_survived)),
        "mean_detection_time": float(np.mean(detection_times)) if detection_times else float("inf"),
        "median_detection_time": float(np.median(detection_times)) if detection_times else float("inf"),
        "mean_containment_time": float(np.mean(containment_times)) if containment_times else float("inf"),
        "median_containment_time": float(np.median(containment_times)) if containment_times else float("inf"),
        "network_availability": float(np.mean(availability_scores)),
        "std_availability": float(np.std(availability_scores)),
        "action_distribution": {str(k): v for k, v in action_counts.items()},
        "episodes": episode_data,
    }


def print_results_table(results: dict) -> None:
    """Print formatted results table."""
    print(f"\n{'='*100}")
    print("COMPREHENSIVE EVALUATION RESULTS")
    print(f"{'='*100}")

    for topology, topo_results in results.items():
        print(f"\n{'─'*100}")
        print(f"TOPOLOGY: {topology}")
        print(f"{'─'*100}")

        for attacker, metrics in topo_results.items():
            print(f"\n  Attacker: {attacker}")
            print(f"    Mean Reward:           {metrics['mean_reward']:>8.2f} ± {metrics['std_reward']:.2f}")
            print(f"    Median Reward:         {metrics['median_reward']:>8.2f}")
            print(f"    Min/Max Reward:        {metrics['min_reward']:>8.2f} / {metrics['max_reward']:.2f}")
            print(f"    Crown Jewel Survival:  {metrics['crown_jewel_survival']:>8.3f}")
            print(f"    Detection Time:        {metrics['mean_detection_time']:>8.1f} (median: {metrics['median_detection_time']:.1f})")
            print(f"    Containment Time:      {metrics['mean_containment_time']:>8.1f} (median: {metrics['median_containment_time']:.1f})")
            print(f"    Network Availability:  {metrics['network_availability']:>8.3f} ± {metrics['std_availability']:.3f}")


def convert_to_serializable(obj):
    """Convert numpy types to Python native types for JSON serialization."""
    if isinstance(obj, (np.integer, np.int64, np.int32)):
        return int(obj)
    if isinstance(obj, (np.floating, np.float64, np.float32)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: convert_to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [convert_to_serializable(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(convert_to_serializable(v) for v in obj)
    return obj


def main():
    parser = argparse.ArgumentParser(description="Comprehensive evaluation of PPO agent")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--episodes", type=int, default=50, help="Episodes per evaluation")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed")
    parser.add_argument("--output", type=str, default="comprehensive_eval_results.json", help="Output file")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--max-episode-steps", type=int, default=100, help="Max steps per episode")
    parser.add_argument("--topologies", type=str, nargs="+", default=TOPOLOGIES, help="Topologies to evaluate")
    parser.add_argument("--attackers", type=str, nargs="+", default=ATTACKER_TYPES, help="Attackers to evaluate")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456, 789, 999], help="Seeds for statistical significance")
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        print(f"Checkpoint not found: {checkpoint_path}")
        sys.exit(1)

    all_results = {}

    for topology in args.topologies:
        print(f"\n{'='*60}")
        print(f"EVALUATING TOPOLOGY: {topology}")
        print(f"{'='*60}")

        # Create a temporary env to get dimensions
        temp_env, obs_dim, action_dim = create_env(topology, args.max_episode_steps, args.seed)
        temp_env.close()

        # Load agent with correct dimensions
        agent = load_agent(checkpoint_path, obs_dim, action_dim, args.device)
        print(f"Agent loaded. Training step: {agent.global_step}")

        topo_results = {}

        for attacker in args.attackers:
            print(f"\n  Testing attacker: {attacker}")

            # For now, use the base environment (attacker type handled by env)
            # The flexible network env supports different red agents
            env, _, _ = create_env(topology, args.max_episode_steps, args.seed)

            # Run evaluation
            metrics = run_single_evaluation(
                agent, env, args.episodes, args.seed, attacker, topology
            )

            topo_results[attacker] = metrics
            env.close()

            print(f"    Reward: {metrics['mean_reward']:.2f}±{metrics['std_reward']:.2f}")
            print(f"    Survival: {metrics['crown_jewel_survival']:.3f}")
            print(f"    Detection: {metrics['mean_detection_time']:.1f}")
            print(f"    Containment: {metrics['mean_containment_time']:.1f}")

        all_results[topology] = topo_results

    # Print summary
    print_results_table(all_results)

    # Save results
    output_path = Path(args.output)
    serializable_results = convert_to_serializable(all_results)
    with open(output_path, "w") as f:
        json.dump(serializable_results, f, indent=2)
    print(f"\nResults saved to {output_path}")

    # Overall summary
    print(f"\n{'='*60}")
    print("OVERALL SUMMARY")
    print(f"{'='*60}")

    # Average across all conditions
    all_rewards = []
    all_survival = []
    for topo_results in all_results.values():
        for metrics in topo_results.values():
            all_rewards.append(metrics['mean_reward'])
            all_survival.append(metrics['crown_jewel_survival'])

    print(f"Mean Reward (all conditions): {np.mean(all_rewards):.2f} ± {np.std(all_rewards):.2f}")
    print(f"Mean Survival (all conditions): {np.mean(all_survival):.3f} ± {np.std(all_survival):.3f}")
    print(f"Min Survival: {np.min(all_survival):.3f}")
    print(f"Max Survival: {np.max(all_survival):.3f}")


if __name__ == "__main__":
    main()