"""Evaluation script for trained PPO agent against baselines."""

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
from env.network import NetworkDefenceEnv
from env.flexible_network import FlexibleNetworkDefenceEnv, TopologyConfig


def load_agent(checkpoint_path: Path, device: str = "auto", obs_dim: int = 20, action_dim: int = 31) -> PPOAgent:
    """Load agent from checkpoint."""
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    agent = PPOAgent(obs_dim=obs_dim, action_dim=action_dim, config=PPOConfig(device=device))
    agent.load_checkpoint(checkpoint_path)
    agent.set_training_mode(False)
    return agent


def detailed_evaluation(
    agent: PPOAgent,
    env: NetworkDefenceEnv,
    num_episodes: int = 50,
    seed: int = 42,
) -> dict[str, Any]:
    """Run detailed evaluation with per-episode breakdown."""
    episode_data = []
    episode_rewards = []
    crown_jewel_survived = []
    detection_times = []
    containment_times = []
    availability_scores = []
    # Dynamic action counts based on environment action space
    action_counts = {i: 0 for i in range(env.action_space.n)}

    for ep in range(num_episodes):
        ep_seed = seed + ep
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
            # Crown jewel is the last host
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
            "action_distribution": {str(k): v for k, v in dict(zip(*np.unique(ep_actions, return_counts=True))).items()},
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


def print_comparison_table(results: dict[str, dict[str, float]]) -> None:
    """Print a formatted comparison table."""
    metrics = [
        ("mean_reward", "Mean Reward"),
        ("std_reward", "Std Reward"),
        ("crown_jewel_survival", "Crown Jewel Survival"),
        ("mean_detection_time", "Mean Detection Time"),
        ("mean_containment_time", "Mean Containment Time"),
        ("network_availability", "Network Availability"),
    ]

    # Header
    print(f"{'Metric':<30} {'PPO Agent':<15} {'Rule-Based SOAR':<18} {'Random':<12} {'Do-Nothing':<12} {'Isolate Server':<15} {'Isolate Workstn':<16}")
    print("-" * 123)

    for key, label in metrics:
        ppo_val = results.get("PPO Agent", {}).get(key, "N/A")
        soar_val = results.get("RuleBasedSOAR", {}).get(key, "N/A")
        rand_val = results.get("Random", {}).get(key, "N/A")
        none_val = results.get("DoNothing", {}).get(key, "N/A")
        iso_val = results.get("IsolateServer", {}).get(key, "N/A")
        ws_val = results.get("IsolateWorkstation", {}).get(key, "N/A")

        def fmt(v):
            if isinstance(v, float):
                if v == float("inf"):
                    return "inf"
                if key in ["crown_jewel_survival", "network_availability"]:
                    return f"{v:.3f}"
                return f"{v:.2f}"
            return str(v)

        print(f"{label:<30} {fmt(ppo_val):<15} {fmt(soar_val):<18} {fmt(rand_val):<12} {fmt(none_val):<12} {fmt(iso_val):<15} {fmt(ws_val):<16}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained PPO agent")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--episodes", type=int, default=50, help="Number of evaluation episodes")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--output", type=str, default="eval_results.json", help="Output file for results")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--max-episode-steps", type=int, default=100, help="Max steps per episode")
    parser.add_argument("--topology", type=str, default="original",
                       choices=["original", "5-host", "enterprise", "7-host", "random"],
                       help="Network topology to evaluate on")
    parser.add_argument("--random-seed", type=int, default=42, help="Seed for random topology generation")
    args = parser.parse_args()

    # Load agent
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        print(f"Checkpoint not found: {checkpoint_path}")
        sys.exit(1)

    # Create environment - support different topologies
    if args.topology == "original" or args.topology == "5-host":
        env = make_env(PPOConfig(max_episode_steps=args.max_episode_steps), seed=args.seed)
        obs_dim = 20
        action_dim = 31
    elif args.topology == "enterprise" or args.topology == "7-host":
        env = FlexibleNetworkDefenceEnv(topology="enterprise", max_steps=args.max_episode_steps, blue_seed=args.seed, red_seed=args.seed + 1, graph_seed=0)
        obs_dim = env.observation_space.shape[0]
        action_dim = env.action_space.n
    elif args.topology == "random":
        env = FlexibleNetworkDefenceEnv(topology_config=TopologyConfig(seed=args.random_seed), max_steps=args.max_episode_steps, blue_seed=args.seed, red_seed=args.seed + 1, graph_seed=0)
        obs_dim = env.observation_space.shape[0]
        action_dim = env.action_space.n
    else:
        # Default to original
        env = make_env(PPOConfig(max_episode_steps=args.max_episode_steps), seed=args.seed)
        obs_dim = 20
        action_dim = 31

    # Load agent with correct dimensions
    print(f"Loading agent from {checkpoint_path}...")
    agent = load_agent(checkpoint_path, args.device, obs_dim, action_dim)
    print(f"Agent loaded. Training step: {agent.global_step}, Episodes: {agent.episode_count}")

    # Evaluate PPO agent
    print(f"\nEvaluating PPO agent on {args.episodes} episodes...")
    ppo_results = detailed_evaluation(agent, env, num_episodes=args.episodes, seed=args.seed)

    # Evaluate baselines
    print(f"Evaluating baselines on {args.episodes} episodes...")
    baseline_results = run_baseline_evaluation(env, num_episodes=args.episodes, seed=args.seed)

    # Combine results
    all_results = {
        "PPO Agent": ppo_results,
        "RuleBasedSOAR": baseline_results["RuleBasedSOAR"],
        "Random": baseline_results["Random"],
        "DoNothing": baseline_results["DoNothing"],
        "IsolateServer": baseline_results["IsolateServer"],
        "IsolateWorkstation": baseline_results["IsolateWorkstation"],
    }

    # Print comparison
    print("\n" + "=" * 90)
    print("EVALUATION RESULTS")
    print("=" * 90)
    print_comparison_table(all_results)

    # Detailed PPO results
    print("\n--- PPO Agent Details ---")
    print(f"Mean Reward:      {ppo_results['mean_reward']:.2f} ± {ppo_results['std_reward']:.2f}")
    print(f"Median Reward:    {ppo_results['median_reward']:.2f}")
    print(f"Min/Max Reward:   {ppo_results['min_reward']:.2f} / {ppo_results['max_reward']:.2f}")
    print(f"Crown Jewel Survival: {ppo_results['crown_jewel_survival']:.3f}")
    print(f"Detection Time:   {ppo_results['mean_detection_time']:.1f} (median: {ppo_results['median_detection_time']:.1f})")
    print(f"Containment Time: {ppo_results['mean_containment_time']:.1f} (median: {ppo_results['median_containment_time']:.1f})")
    print(f"Network Availability: {ppo_results['network_availability']:.3f} ± {ppo_results['std_availability']:.3f}")

    # Action distribution
    print("\n--- Action Distribution (PPO) ---")
    num_hosts = env.observation_space.shape[0] // 4
    action_type_names = ["MONITOR", "DEEP_SCAN", "HONEYFILE", "KILL_PROC", "ISOLATE", "RESTORE"]
    total_actions = sum(ppo_results["action_distribution"].values())
    for action_idx_str, count in sorted(ppo_results["action_distribution"].items()):
        if count > 0:
            pct = 100 * count / total_actions
            action_idx = int(action_idx_str)
            if action_idx == 0:
                name = "NOOP"
            else:
                action_idx -= 1
                action_type = action_idx // num_hosts
                host_idx = action_idx % num_hosts
                if action_type < len(action_type_names):
                    name = f"{action_type_names[action_type]}({host_idx})"
                else:
                    name = f"UNKNOWN({action_idx})"
            print(f"  {name:<15} {count:>5} ({pct:.1f}%)")

    # Episode outcomes
    survived = sum(1 for ep in ppo_results["episodes"] if not ep["db_compromised"])
    print(f"\nEpisodes survived: {survived}/{args.episodes} ({100*survived/args.episodes:.1f}%)")

    # Save results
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

    output_path = Path(args.output)
    serializable_results = convert_to_serializable(all_results)
    with open(output_path, "w") as f:
        json.dump(serializable_results, f, indent=2)
    print(f"\nResults saved to {output_path}")

    # Analysis
    print("\n" + "=" * 90)
    print("ANALYSIS")
    print("=" * 90)

    ppo_reward = ppo_results["mean_reward"]
    soar_reward = baseline_results["RuleBasedSOAR"]["mean_reward"]
    random_reward = baseline_results["Random"]["mean_reward"]
    nothing_reward = baseline_results["DoNothing"]["mean_reward"]

    print(f"PPO vs Rule-Based SOAR: {ppo_reward - soar_reward:+.2f}")
    print(f"PPO vs Random:          {ppo_reward - random_reward:+.2f}")
    print(f"PPO vs Do-Nothing:      {ppo_reward - nothing_reward:+.2f}")

    if ppo_reward > soar_reward:
        print("[PASS] PPO outperforms Rule-Based SOAR baseline")
    else:
        print("[FAIL] PPO does NOT outperform Rule-Based SOAR baseline")

    if ppo_reward > random_reward:
        print("[PASS] PPO outperforms Random baseline")
    else:
        print("[FAIL] PPO does NOT outperform Random baseline")

    if ppo_reward > nothing_reward:
        print("[PASS] PPO outperforms Do-Nothing baseline")
    else:
        print("[FAIL] PPO does NOT outperform Do-Nothing baseline")

    # Crown jewel survival analysis
    ppo_survival = ppo_results["crown_jewel_survival"]
    soar_survival = baseline_results["RuleBasedSOAR"]["crown_jewel_survival"]
    print(f"\nCrown Jewel Survival: PPO={ppo_survival:.3f}, SOAR={soar_survival:.3f}")

    if ppo_survival >= soar_survival:
        print("[PASS] PPO meets or exceeds SOAR on crown jewel survival")
    else:
        print("[FAIL] PPO underperforms SOAR on crown jewel survival")

    env.close()


if __name__ == "__main__":
    main()