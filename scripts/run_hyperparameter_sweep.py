#!/usr/bin/env python
"""Hyperparameter sweep for ARGUS PPO agent using Optuna.

This script runs automated hyperparameter optimization to find the best
PPO configuration for the ARGUS environment.

Usage:
    python scripts/run_hyperparameter_sweep.py --trials 50 --steps 10000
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

try:
    import optuna
    OPTUNA_AVAILABLE = True
except ImportError:
    OPTUNA_AVAILABLE = False
    print("Optuna not installed. Install with: pip install optuna")

from agents.ppo_agent import PPOAgent, PPOConfig
from agents.ppo_agent import evaluate_agent
from env.network import NetworkDefenceEnv


def objective(trial: "optuna.Trial") -> float:
    """Optuna objective function for PPO hyperparameter optimization."""

    # Define search space
    config = PPOConfig(
        hidden_dim=trial.suggest_categorical("hidden_dim", [128, 256, 512]),
        num_layers=trial.suggest_categorical("num_layers", [2, 3]),
        learning_rate=trial.suggest_float("learning_rate", 1e-5, 1e-3, log=True),
        gamma=trial.suggest_categorical("gamma", [0.95, 0.99, 0.995]),
        gae_lambda=trial.suggest_categorical("gae_lambda", [0.9, 0.95, 0.99]),
        clip_epsilon=trial.suggest_categorical("clip_epsilon", [0.1, 0.2, 0.3]),
        value_loss_coef=trial.suggest_categorical("value_loss_coef", [0.25, 0.5, 1.0]),
        entropy_coef=trial.suggest_float("entropy_coef", 0.001, 0.1, log=True),
        max_grad_norm=trial.suggest_categorical("max_grad_norm", [0.5, 1.0, 2.0]),
        num_steps=trial.suggest_categorical("num_steps", [1024, 2048, 4096]),
        num_epochs=trial.suggest_categorical("num_epochs", [5, 10, 15]),
        minibatch_size=trial.suggest_categorical("minibatch_size", [32, 64, 128]),
        max_episode_steps=100,
        seed=42,
        device="cpu" if not torch.cuda.is_available() else "cuda",
        log_interval=500,
        checkpoint_interval=5000,
        eval_interval=5000,
    )

    # Create environment
    from agents.ppo_agent import make_env
    env = make_env(config, seed=42)

    # Create agent
    agent = PPOAgent(obs_dim=20, action_dim=31, config=config)

    # Training loop (shortened for sweep)
    total_steps = 10000  # Short training for sweep
    obs, info = env.reset(seed=42)
    episode_reward = 0.0

    for step in range(1, total_steps + 1):
        action_mask = agent.get_action_mask(env)
        action, log_prob, value = agent.select_action(obs, action_mask)

        next_obs, reward, terminated, truncated, info = env.step(action)
        episode_reward += reward

        agent.store_transition(obs, action, log_prob, reward, value, terminated or truncated, action_mask)
        obs = next_obs

        if terminated or truncated:
            agent.episode_rewards.append(episode_reward)
            obs, info = env.reset()
            episode_reward = 0.0

        if step % config.num_steps == 0:
            next_action_mask = agent.get_action_mask(env)
            _, _, next_value = agent.select_action(obs, next_action_mask, deterministic=True)
            agent.update(next_value=next_value)

    # Evaluation
    eval_metrics = evaluate_agent(agent, env, num_episodes=20, deterministic=True, seed=42)
    env.close()

    # Return mean reward as objective
    return eval_metrics['mean_reward']


def run_grid_search() -> dict[str, Any]:
    """Run a simple grid search without Optuna."""

    # Grid of hyperparameters to test
    param_grid = {
        "learning_rate": [1e-4, 3e-4, 1e-3],
        "clip_epsilon": [0.1, 0.2, 0.3],
        "entropy_coef": [0.005, 0.01, 0.02],
        "gae_lambda": [0.9, 0.95, 0.99],
        "max_grad_norm": [0.5, 1.0],
    }

    # Generate all combinations
    import itertools
    keys = list(param_grid.keys())
    values = list(param_grid.values())
    combinations = list(itertools.product(*values))

    print(f"Grid search: {len(combinations)} combinations")

    results = []

    for i, combo in enumerate(combinations):
        params = dict(zip(keys, combo))
        print(f"\n[{i+1}/{len(combinations)}] Testing: {params}")

        config = PPOConfig(
            hidden_dim=256,
            num_layers=2,
            learning_rate=params["learning_rate"],
            gamma=0.99,
            gae_lambda=params["gae_lambda"],
            clip_epsilon=params["clip_epsilon"],
            value_loss_coef=0.5,
            entropy_coef=params["entropy_coef"],
            max_grad_norm=params["max_grad_norm"],
            num_steps=2048,
            num_epochs=10,
            minibatch_size=64,
            max_episode_steps=100,
            seed=42,
            device="cpu" if not torch.cuda.is_available() else "cuda",
        )

        from agents.ppo_agent import make_env
        env = make_env(config, seed=42)
        agent = PPOAgent(obs_dim=20, action_dim=31, config=config)

        # Short training
        total_steps = 5000
        obs, info = env.reset(seed=42)
        episode_reward = 0.0

        for step in range(1, total_steps + 1):
            action_mask = agent.get_action_mask(env)
            action, log_prob, value = agent.select_action(obs, action_mask)
            next_obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            agent.store_transition(obs, action, log_prob, reward, value, terminated or truncated, action_mask)
            obs = next_obs

            if terminated or truncated:
                agent.episode_rewards.append(episode_reward)
                obs, info = env.reset()
                episode_reward = 0.0

            if step % config.num_steps == 0:
                next_action_mask = agent.get_action_mask(env)
                _, _, next_value = agent.select_action(obs, next_action_mask, deterministic=True)
                agent.update(next_value=next_value)

        eval_metrics = evaluate_agent(agent, env, num_episodes=20, deterministic=True, seed=42)
        env.close()

        result = {
            "params": params,
            "mean_reward": eval_metrics['mean_reward'],
            "std_reward": eval_metrics['std_reward'],
            "crown_jewel_survival": eval_metrics['crown_jewel_survival'],
            "network_availability": eval_metrics['network_availability'],
        }
        results.append(result)

        print(f"  Reward: {result['mean_reward']:.2f}±{result['std_reward']:.2f}, Survival: {result['crown_jewel_survival']:.3f}")

    # Sort by reward
    results.sort(key=lambda x: x["mean_reward"], reverse=True)

    return {
        "best": results[0],
        "all_results": results,
    }


def main():
    parser = argparse.ArgumentParser(description="Hyperparameter sweep for PPO")
    parser.add_argument("--trials", type=int, default=30, help="Number of Optuna trials")
    parser.add_argument("--steps", type=int, default=10000, help="Training steps per trial")
    parser.add_argument("--output", type=str, default="hparam_sweep_results.json", help="Output file")
    parser.add_argument("--method", type=str, default="optuna", choices=["optuna", "grid"], help="Search method")
    args = parser.parse_args()

    if args.method == "optuna":
        if not OPTUNA_AVAILABLE:
            print("Optuna not available, falling back to grid search")
            args.method = "grid"

    if args.method == "optuna":
        print(f"Running Optuna study with {args.trials} trials...")
        study = optuna.create_study(direction="maximize", study_name="argus_ppo_sweep")
        study.optimize(objective, n_trials=args.trials)

        print(f"\nBest trial: {study.best_trial.number}")
        print(f"Best value: {study.best_value:.2f}")
        print(f"Best params: {study.best_params}")

        results = {
            "best_value": study.best_value,
            "best_params": study.best_params,
            "all_trials": [
                {"number": t.number, "value": t.value, "params": t.params}
                for t in study.trials
            ],
        }
    else:
        print("Running grid search...")
        results = run_grid_search()
        print(f"\nBest: {results['best']}")

    # Save results
    output_path = Path(args.output)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()