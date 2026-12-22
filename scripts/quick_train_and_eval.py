#!/usr/bin/env python
"""Quick training and evaluation script for ARGUS.

This trains a PPO agent from scratch and evaluates it in one go.
Useful for testing the full pipeline without needing a pre-trained checkpoint.

Usage:
    python scripts/quick_train_and_eval.py --steps 20000 --eval-episodes 30
"""

from __future__ import annotations

import argparse
import json
import sys
import time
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
from agents.train_ppo import train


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
    parser = argparse.ArgumentParser(description="Quick train and evaluate PPO agent")
    parser.add_argument("--steps", type=int, default=20000, help="Total training steps")
    parser.add_argument("--eval-episodes", type=int, default=30, help="Episodes per evaluation")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--log-dir", type=str, default="logs/quick_train", help="Logging directory")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate")
    parser.add_argument("--hidden-dim", type=int, default=256, help="Hidden dimension")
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
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--eval-only", action="store_true", help="Only evaluate, don't train")
    parser.add_argument("--checkpoint", type=str, help="Checkpoint to load for eval-only mode")
    args = parser.parse_args()

    # Set seeds
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # Create config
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
        seed=args.seed,
        device=args.device,
        log_interval=200,
        checkpoint_interval=5000,
        eval_interval=5000,
    )

    # Create environment
    env = make_env(config, seed=args.seed)
    obs_dim = 20
    action_dim = 31

    if args.eval_only:
        if not args.checkpoint:
            print("Error: --checkpoint required for --eval-only mode")
            sys.exit(1)

        print(f"Loading checkpoint: {args.checkpoint}")
        checkpoint_path = Path(args.checkpoint)
        if not checkpoint_path.exists():
            print(f"Checkpoint not found: {checkpoint_path}")
            sys.exit(1)

        agent = PPOAgent(obs_dim=obs_dim, action_dim=action_dim, config=config)
        agent.load_checkpoint(checkpoint_path)
        agent.set_training_mode(False)
        print(f"Agent loaded. Step: {agent.global_step}")
    else:
        print(f"Training for {args.steps} steps...")
        print(f"Config: lr={args.lr}, hidden={args.hidden_dim}, rollout={args.num_steps}")

        # Train the agent
        log_dir = Path(args.log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)

        agent = PPOAgent(obs_dim=obs_dim, action_dim=action_dim, config=config)

        obs, info = env.reset(seed=args.seed)
        episode_reward = 0.0
        episode_step = 0
        episode_count = 0

        start_time = time.time()

        for step in range(1, args.steps + 1):
            action_mask = agent.get_action_mask(env)
            action, log_prob, value = agent.select_action(obs, action_mask)

            next_obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            episode_step += 1

            agent.store_transition(obs, action, log_prob, reward, value, terminated or truncated, action_mask)
            obs = next_obs

            if terminated or truncated:
                episode_count += 1
                agent.episode_rewards.append(episode_reward)
                agent.episode_lengths.append(episode_step)

                obs, info = env.reset()
                episode_reward = 0.0
                episode_step = 0

            if step % config.num_steps == 0:
                next_action_mask = agent.get_action_mask(env)
                _, _, next_value = agent.select_action(obs, next_action_mask, deterministic=True)
                metrics = agent.update(next_value=next_value)

                if step % 1000 == 0:
                    recent = agent.episode_rewards[-10:] if agent.episode_rewards else [0]
                    elapsed = time.time() - start_time
                    print(f"  Step {step}/{args.steps} | Episodes: {episode_count} | "
                          f"Recent reward: {np.mean(recent):.2f}±{np.std(recent):.2f} | "
                          f"SPS: {step/elapsed:.1f}")

            # Evaluation during training
            if step % config.eval_interval == 0:
                print(f"\nEvaluating at step {step}...")
                eval_metrics = evaluate_agent(
                    agent, env, num_episodes=args.eval_episodes, deterministic=True, seed=args.seed
                )
                print(f"  PPO: reward={eval_metrics['mean_reward']:.2f}±{eval_metrics['std_reward']:.2f}, "
                      f"survival={eval_metrics['crown_jewel_survival']:.3f}, "
                      f"detect={eval_metrics['mean_detection_time']:.1f}, "
                      f"contain={eval_metrics['mean_containment_time']:.1f}, "
                      f"avail={eval_metrics['network_availability']:.3f}")

                # Also run baselines
                baseline_results = run_baseline_evaluation(env, num_episodes=args.eval_episodes, seed=args.seed)
                for name, metrics in baseline_results.items():
                    print(f"  {name}: reward={metrics['mean_reward']:.2f}, survival={metrics['crown_jewel_survival']:.3f}")

        # Save final model
        final_path = log_dir / "ppo_final.pt"
        agent.save_checkpoint(final_path)
        print(f"\nFinal model saved: {final_path}")

    # Final comprehensive evaluation
    print(f"\n{'='*60}")
    print("FINAL EVALUATION")
    print(f"{'='*60}")

    final_metrics = evaluate_agent(
        agent, env, num_episodes=args.eval_episodes * 2, deterministic=True, seed=args.seed
    )
    print(f"PPO Agent: reward={final_metrics['mean_reward']:.2f}±{final_metrics['std_reward']:.2f}, "
          f"survival={final_metrics['crown_jewel_survival']:.3f}, "
          f"detection={final_metrics['mean_detection_time']:.1f}, "
          f"containment={final_metrics['mean_containment_time']:.1f}, "
          f"availability={final_metrics['network_availability']:.3f}")

    # Baseline comparison
    print("\nBaseline Comparison:")
    baseline_results = run_baseline_evaluation(env, num_episodes=args.eval_episodes * 2, seed=args.seed)
    for name, metrics in baseline_results.items():
        print(f"  {name}: reward={metrics['mean_reward']:.2f}±{metrics['std_reward']:.2f}, "
              f"survival={metrics['crown_jewel_survival']:.3f}, "
              f"availability={metrics['network_availability']:.3f}")

    # Save results
    results = {
        "ppo_agent": final_metrics,
        "baselines": baseline_results,
        "config": {
            "total_steps": args.steps if not args.eval_only else 0,
            "seed": args.seed,
            "lr": args.lr,
            "hidden_dim": args.hidden_dim,
        }
    }

    output_path = Path(args.log_dir) / "final_results.json"
    with open(output_path, "w") as f:
        json.dump(convert_to_serializable(results), f, indent=2)
    print(f"\nResults saved to {output_path}")

    # Pass/fail criteria
    print(f"\n{'='*60}")
    print("CRITERIA CHECK")
    print(f"{'='*60}")

    ppo_reward = final_metrics['mean_reward']
    ppo_survival = final_metrics['crown_jewel_survival']
    soar_reward = baseline_results['RuleBasedSOAR']['mean_reward']
    soar_survival = baseline_results['RuleBasedSOAR']['crown_jewel_survival']

    checks = [
        ("PPO > SOAR on reward", ppo_reward > soar_reward),
        ("PPO > SOAR on survival", ppo_survival >= soar_survival),
        ("PPO survival >= 0.8", ppo_survival >= 0.8),
        ("PPO reward > 0", ppo_reward > 0),
    ]

    all_pass = True
    for name, passed in checks:
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"  {name:<30} {status}")
        if not passed:
            all_pass = False

    if all_pass:
        print(f"\n✓ ALL CHECKS PASSED - Agent learned successfully!")
    else:
        print(f"\n✗ SOME CHECKS FAILED - May need more training or hyperparameter tuning")

    env.close()


if __name__ == "__main__":
    main()