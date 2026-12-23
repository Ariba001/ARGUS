"""Training script for PPO agent on ARGUS Network Defence Environment."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from agents.imitation import imitate
from agents.ppo_agent import (
    HoneyfileDefender,
    PPOAgent,
    PPOConfig,
    evaluate_agent,
    make_env,
    run_baseline_evaluation,
    RuleBasedSOARDefender,
    RandomDefender,
    DoNothingDefender,
)
from env.network import NetworkDefenceEnv
from env.flexible_network import FlexibleNetworkDefenceEnv, TopologyConfig


# Training episodes use seeds from here up; evaluation uses small seeds.
TRAIN_SEED_OFFSET = 1_000_000
# Demonstrations use their own range, apart from training and evaluation.
DEMO_SEED_OFFSET = 1_000_000_000


def setup_logging(log_dir: Path) -> dict[str, Any]:
    """Setup logging directories and files."""
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "checkpoints").mkdir(exist_ok=True)
    (log_dir / "eval").mkdir(exist_ok=True)

    log_file = log_dir / "training_log.jsonl"
    return {
        "log_dir": log_dir,
        "log_file": log_file,
    }


def log_metrics(log_file: Path, step: int, metrics: dict[str, float], prefix: str = "") -> None:
    """Log metrics to JSONL file."""
    entry = {
        "step": step,
        "timestamp": time.time(),
        **{f"{prefix}{k}": v for k, v in metrics.items()},
    }
    with open(log_file, "a") as f:
        f.write(json.dumps(entry) + "\n")


def save_config(log_dir: Path, config: PPOConfig, args: argparse.Namespace) -> None:
    """Save training configuration."""
    config_dict = {
        "ppo_config": {
            "hidden_dim": config.hidden_dim,
            "num_layers": config.num_layers,
            "learning_rate": config.learning_rate,
            "gamma": config.gamma,
            "gae_lambda": config.gae_lambda,
            "clip_epsilon": config.clip_epsilon,
            "value_loss_coef": config.value_loss_coef,
            "entropy_coef": config.entropy_coef,
            "attacker": config.attacker,
            "observe_progress": config.observe_progress,
            "demo_episodes": config.demo_episodes,
            "max_grad_norm": config.max_grad_norm,
            "reward_scale": config.reward_scale,
            "num_steps": config.num_steps,
            "num_epochs": config.num_epochs,
            "minibatch_size": config.minibatch_size,
            "max_episode_steps": config.max_episode_steps,
            "seed": config.seed,
            # GNN configuration
            "use_gnn": config.use_gnn,
            "gnn_hidden_dim": config.gnn_hidden_dim,
            "gnn_num_layers": config.gnn_num_layers,
            "gnn_heads": config.gnn_heads,
            "gnn_dropout": config.gnn_dropout,
        },
        "training_args": vars(args),
    }
    with open(log_dir / "config.json", "w") as f:
        json.dump(config_dict, f, indent=2)


def train(config: PPOConfig, args: argparse.Namespace) -> PPOAgent:
    """Main training loop."""
    # Setup logging
    log_info = setup_logging(Path(args.log_dir))
    log_dir = log_info["log_dir"]
    log_file = log_info["log_file"]
    save_config(log_dir, config, args)

    # Create environment - support different topologies
    if args.topology == "original" or args.topology == "5-host":
        env = make_env(config, seed=config.seed)
        obs_dim = env.observation_space.shape[0]
        action_dim = 31  # NOOP + 6 actions * 5 hosts
    elif args.topology == "enterprise" or args.topology == "7-host":
        env = FlexibleNetworkDefenceEnv(topology="enterprise", max_steps=config.max_episode_steps, blue_seed=config.seed, red_seed=config.seed + 1, graph_seed=0)
        obs_dim = env.observation_space.shape[0]
        action_dim = env.action_space.n
    elif args.topology == "random":
        env = FlexibleNetworkDefenceEnv(topology_config=TopologyConfig(seed=args.random_seed), max_steps=config.max_episode_steps, blue_seed=config.seed, red_seed=config.seed + 1, graph_seed=0)
        obs_dim = env.observation_space.shape[0]
        action_dim = env.action_space.n
    else:
        # Default to original
        env = make_env(config, seed=config.seed)
        obs_dim = env.observation_space.shape[0]
        action_dim = 31

    # Create agent
    agent = PPOAgent(
        obs_dim=obs_dim,
        action_dim=action_dim,
        config=config,
    )

    if config.demo_episodes > 0:
        agreement = imitate(
            agent,
            env,
            HoneyfileDefender(),
            config.demo_episodes,
            seed=DEMO_SEED_OFFSET + TRAIN_SEED_OFFSET * config.seed,
        )
        print(f"Imitated teacher: picks its action on {agreement:.1%} of demonstration steps")

    # Print info
    print(f"Device: {agent.device}")
    print(f"Topology: {args.topology}")
    print(f"Observation dim: {obs_dim}, Action dim: {action_dim}")
    print(f"Training for {args.total_steps} steps")
    print(f"Rollout length: {config.num_steps}")
    print(f"Log dir: {log_dir}")
    print("-" * 50)

    # Initial baseline evaluation
    print("Running initial baseline evaluation...")
    baseline_results = run_baseline_evaluation(env, num_episodes=args.eval_episodes, seed=config.seed)
    for name, metrics in baseline_results.items():
        print(f"  {name}: reward={metrics['mean_reward']:.2f}±{metrics['std_reward']:.2f}, "
              f"survival={metrics['crown_jewel_survival']:.2f}, "
              f"availability={metrics['network_availability']:.2f}")
    log_metrics(log_file, 0, {f"baseline_{k}": v for k, v in baseline_results.items()}, "init_")

    # Training loop
    obs, info = env.reset(seed=config.seed)
    episode_reward = 0.0
    episode_step = 0
    episode_count = 0

    start_time = time.time()
    last_log_time = start_time

    for step in range(1, args.total_steps + 1):
        # Get action mask
        action_mask = agent.get_action_mask(env)

        # Select action
        action, log_prob, value = agent.select_action(obs, action_mask)

        # Step environment
        next_obs, reward, terminated, truncated, info = env.step(action)
        episode_reward += reward
        episode_step += 1

        # Store transition
        agent.store_transition(obs, action, log_prob, reward, value, terminated or truncated, action_mask)

        # Update observation
        obs = next_obs

        # Check if episode done
        if terminated or truncated:
            episode_count += 1
            agent.episode_rewards.append(episode_reward)
            agent.episode_lengths.append(episode_step)

            # Log episode metrics
            log_metrics(log_file, step, {
                "episode_reward": episode_reward,
                "episode_length": episode_step,
                "episode_count": episode_count,
            }, "ep_")

            # Reset with a new seed: an unseeded reset replays the same noise.
            # The offset keeps training seeds apart from evaluation seeds.
            obs, info = env.reset(seed=TRAIN_SEED_OFFSET * (config.seed + 1) + episode_count)
            episode_reward = 0.0
            episode_step = 0

        # PPO update when buffer is full
        if step % config.num_steps == 0:
            # Get value of next state for GAE
            next_action_mask = agent.get_action_mask(env)
            _, _, next_value = agent.select_action(obs, next_action_mask, deterministic=True)

            # Perform PPO update
            metrics = agent.update(next_value=next_value)

            # Log training metrics
            log_metrics(log_file, step, metrics, "train_")

        # Periodic logging
        if step % config.log_interval == 0:
            elapsed = time.time() - start_time
            steps_per_sec = step / elapsed
            recent_rewards = agent.episode_rewards[-10:] if agent.episode_rewards else [0]

            log_metrics(log_file, step, {
                "steps_per_sec": steps_per_sec,
                "recent_mean_reward": np.mean(recent_rewards),
                "recent_std_reward": np.std(recent_rewards),
                "episode_count": episode_count,
            }, "perf_")

            print(f"Step {step}/{args.total_steps} | "
                  f"Episodes: {episode_count} | "
                  f"Recent reward: {np.mean(recent_rewards):.2f}±{np.std(recent_rewards):.2f} | "
                  f"SPS: {steps_per_sec:.1f}")

        # Evaluation
        if step % config.eval_interval == 0:
            print(f"\nEvaluating at step {step}...")
            eval_metrics = evaluate_agent(
                agent, env, num_episodes=args.eval_episodes, deterministic=True, seed=config.seed
            )
            print(f"  PPO Agent: reward={eval_metrics['mean_reward']:.2f}±{eval_metrics['std_reward']:.2f}, "
                  f"survival={eval_metrics['crown_jewel_survival']:.2f}, "
                  f"detection={eval_metrics['mean_detection_time']:.1f}, "
                  f"containment={eval_metrics['mean_containment_time']:.1f}, "
                  f"availability={eval_metrics['network_availability']:.2f}")

            log_metrics(log_file, step, eval_metrics, "eval_")

        # Checkpoint
        if step % config.checkpoint_interval == 0:
            checkpoint_path = log_dir / "checkpoints" / f"ppo_step_{step}.pt"
            agent.save_checkpoint(checkpoint_path)
            print(f"  Checkpoint saved: {checkpoint_path}")

    # Final evaluation
    print("\n" + "=" * 50)
    print("FINAL EVALUATION")
    print("=" * 50)

    final_metrics = evaluate_agent(
        agent, env, num_episodes=args.eval_episodes * 2, deterministic=True, seed=config.seed
    )
    print(f"PPO Agent: reward={final_metrics['mean_reward']:.2f}±{final_metrics['std_reward']:.2f}, "
          f"survival={final_metrics['crown_jewel_survival']:.2f}, "
          f"detection={final_metrics['mean_detection_time']:.1f}, "
          f"containment={final_metrics['mean_containment_time']:.1f}, "
          f"availability={final_metrics['network_availability']:.2f}")

    # Final baseline comparison
    print("\nBaseline Comparison:")
    baseline_results = run_baseline_evaluation(env, num_episodes=args.eval_episodes * 2, seed=config.seed)
    for name, metrics in baseline_results.items():
        print(f"  {name}: reward={metrics['mean_reward']:.2f}±{metrics['std_reward']:.2f}, "
              f"survival={metrics['crown_jewel_survival']:.2f}, "
              f"availability={metrics['network_availability']:.2f}")

    # Save final model
    final_path = log_dir / "checkpoints" / "ppo_final.pt"
    agent.save_checkpoint(final_path)
    print(f"\nFinal model saved: {final_path}")

    # Save final metrics
    final_results = {
        "ppo_agent": final_metrics,
        "baselines": baseline_results,
        "training_config": {
            "total_steps": args.total_steps,
            "seed": config.seed,
        }
    }
    with open(log_dir / "eval" / "final_results.json", "w") as f:
        json.dump(final_results, f, indent=2)

    env.close()
    return agent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train PPO agent for ARGUS")
    parser.add_argument("--total-steps", type=int, default=50000, help="Total training steps")
    parser.add_argument("--eval-episodes", type=int, default=20, help="Episodes per evaluation")
    parser.add_argument("--log-dir", type=str, default="logs/ppo", help="Logging directory")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate")
    parser.add_argument("--hidden-dim", type=int, default=256, help="Hidden dimension (MLP)")
    parser.add_argument("--num-steps", type=int, default=2048, help="Rollout length")
    parser.add_argument("--num-epochs", type=int, default=10, help="PPO epochs per update")
    parser.add_argument("--minibatch-size", type=int, default=64, help="Minibatch size")
    parser.add_argument("--clip-epsilon", type=float, default=0.2, help="PPO clip epsilon")
    parser.add_argument("--gamma", type=float, default=0.99, help="Discount factor")
    parser.add_argument("--gae-lambda", type=float, default=0.95, help="GAE lambda")
    parser.add_argument("--entropy-coef", type=float, default=0.01, help="Entropy coefficient")
    parser.add_argument("--value-loss-coef", type=float, default=0.5, help="Value loss coefficient")
    parser.add_argument("--max-grad-norm", type=float, default=0.5, help="Max gradient norm")
    parser.add_argument("--max-episode-steps", type=int, default=100, help="Max steps per episode")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"], help="Device")

    # Topology arguments
    parser.add_argument("--topology", type=str, default="original",
                       choices=["original", "5-host", "enterprise", "7-host", "random"],
                       help="Network topology to train on")
    parser.add_argument("--attacker", choices=["scripted", "varying"], default="scripted",
                       help="Attacker on the 5-host network: fixed path, or random route and timing")
    parser.add_argument("--random-seed", type=int, default=42, help="Seed for random topology generation")

    # GNN arguments
    parser.add_argument("--use-gnn", action="store_true", help="Use GNN encoder instead of MLP")
    parser.add_argument("--gnn-hidden-dim", type=int, default=128, help="GNN hidden dimension")
    parser.add_argument("--gnn-num-layers", type=int, default=3, help="Number of GATv2 layers")
    parser.add_argument("--gnn-heads", type=int, default=4, help="Number of attention heads")
    parser.add_argument("--gnn-dropout", type=float, default=0.1, help="GNN dropout rate")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Create config from args
    config = PPOConfig(
        hidden_dim=args.hidden_dim,
        num_layers=2,
        learning_rate=args.lr,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        clip_epsilon=args.clip_epsilon,
        value_loss_coef=args.value_loss_coef,
        entropy_coef=args.entropy_coef,
        max_grad_norm=args.max_grad_norm,
        num_steps=args.num_steps,
        num_epochs=args.num_epochs,
        minibatch_size=args.minibatch_size,
        max_episode_steps=args.max_episode_steps,
        attacker=args.attacker,
        seed=args.seed,
        device=args.device,
        log_interval=100,
        checkpoint_interval=5000,
        eval_interval=5000,
        # GNN configuration
        use_gnn=args.use_gnn,
        gnn_hidden_dim=args.gnn_hidden_dim,
        gnn_num_layers=args.gnn_num_layers,
        gnn_heads=args.gnn_heads,
        gnn_dropout=args.gnn_dropout,
    )

    # Set random seeds
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)

    train(config, args)


if __name__ == "__main__":
    main()