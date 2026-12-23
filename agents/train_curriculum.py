"""Curriculum learning training script for ARGUS PPO agent.

Progressive training across increasing difficulty to improve sample efficiency
and final performance. See docs/training/curriculum.md for details.

Usage:
    python agents/train_curriculum.py --stages original:50000 enterprise:100000 enterprise_bline:100000 enterprise_meander:150000 random_10:200000

A new agent is started whenever the observation or action size changes between stages.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from agents.ppo_agent import PPOAgent, PPOConfig, evaluate_agent, run_baseline_evaluation
from env.graph_observation import GraphObservation
from env.network import NetworkDefenceEnv
from env.flexible_network import FlexibleNetworkDefenceEnv, TopologyConfig

# Curriculum names for attackers -> the environment's names
ATTACKERS = {"scripted": "scripted", "bline": "scripted", "meander": "varying"}


@dataclass
class StageConfig:
    """Configuration for a single curriculum stage."""
    name: str
    topology: str
    attacker: str
    steps: int
    num_hosts: int | None = None
    ppo_config: PPOConfig | None = None


# Default curriculum stages
DEFAULT_CURRICULUM = [
    StageConfig(
        name="original",
        topology="original",
        attacker="scripted",
        steps=50000,
        ppo_config=PPOConfig(
            learning_rate=3e-4,
            entropy_coef=0.01,
            use_gnn=False,
            hidden_dim=256,
        )
    ),
    StageConfig(
        name="enterprise",
        topology="enterprise",
        attacker="scripted",
        steps=100000,
        ppo_config=PPOConfig(
            learning_rate=2e-4,
            entropy_coef=0.01,
            use_gnn=False,
            hidden_dim=256,
        )
    ),
    StageConfig(
        name="enterprise_bline",
        topology="enterprise",
        attacker="bline",
        steps=100000,
        ppo_config=PPOConfig(
            learning_rate=1e-4,
            entropy_coef=0.02,
            use_gnn=False,
            hidden_dim=256,
        )
    ),
    StageConfig(
        name="enterprise_meander",
        topology="enterprise",
        attacker="meander",
        steps=150000,
        ppo_config=PPOConfig(
            learning_rate=1e-4,
            entropy_coef=0.02,
            use_gnn=False,
            hidden_dim=256,
        )
    ),
    StageConfig(
        name="random_10",
        topology="random",
        attacker="meander",
        steps=200000,
        num_hosts=10,
        ppo_config=PPOConfig(
            learning_rate=5e-5,
            entropy_coef=0.03,
            use_gnn=True,
            hidden_dim=256,
            gnn_hidden_dim=128,
            gnn_num_layers=3,
        )
    ),
]


def parse_stage(stage_str: str) -> StageConfig:
    """Parse ``topology[_attacker][_num_hosts]:steps``, such as ``random_10_meander:200000``."""
    parts = stage_str.split(":")
    if len(parts) != 2:
        raise ValueError(f"Invalid stage format: {stage_str}. Use 'name:steps', such as 'random_10:200000'")

    name, rest = parts
    step_str = ""
    topology = "original"
    attacker = "scripted"
    num_hosts = None

    # Parse rest to extract steps and optional parameters
    i = 0
    while i < len(rest) and rest[i].isdigit():
        step_str += rest[i]
        i += 1

    steps = int(step_str) if step_str else 50000

    # Check for topology/attacker suffixes
    remaining = rest[i:]
    if remaining.startswith("_"):
        remaining = remaining[1:]

    # The name says which topology, attacker and size to use; suffixes after the steps also work
    for suffix in [*name.split("_"), *remaining.split("_")]:
        if suffix in ["original", "enterprise", "random"]:
            topology = suffix
        elif suffix in ["scripted", "bline", "meander"]:
            attacker = suffix
        elif suffix.isdigit():
            num_hosts = int(suffix)

    # Use default PPO config if not specified
    default_config = PPOConfig(
        hidden_dim=256,
        num_layers=2,
        learning_rate=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_epsilon=0.2,
        value_loss_coef=0.5,
        entropy_coef=0.01,
        max_grad_norm=0.5,
        num_steps=2048,
        num_epochs=10,
        minibatch_size=64,
        max_episode_steps=100,
        seed=42,
        log_interval=100,
        checkpoint_interval=5000,
        eval_interval=5000,
    )

    return StageConfig(
        name=name,
        topology=topology,
        attacker=attacker,
        steps=steps,
        num_hosts=num_hosts,
        ppo_config=default_config,
    )


def create_env_for_stage(stage: StageConfig, seed: int, max_episode_steps: int) -> NetworkDefenceEnv:
    """Create environment for a curriculum stage."""
    use_gnn = stage.ppo_config is not None and stage.ppo_config.use_gnn
    settings = {"attacker": ATTACKERS[stage.attacker], "observe_progress": use_gnn}
    if stage.topology == "original":
        env = NetworkDefenceEnv(
            max_steps=max_episode_steps,
            blue_seed=seed,
            red_seed=seed + 1,
            **settings,
        )
    elif stage.topology == "enterprise":
        env = FlexibleNetworkDefenceEnv(
            topology="enterprise",
            max_steps=max_episode_steps,
            blue_seed=seed,
            red_seed=seed + 1,
            **settings,
            graph_seed=0,
        )
    elif stage.topology == "random":
        num_hosts = stage.num_hosts or 10
        env = FlexibleNetworkDefenceEnv(
            topology_config=TopologyConfig(min_hosts=num_hosts, max_hosts=num_hosts, seed=seed),
            max_steps=max_episode_steps,
            blue_seed=seed,
            red_seed=seed + 1,
            **settings,
            graph_seed=seed,
        )
    else:
        raise ValueError(f"Unknown topology: {stage.topology}")

    return GraphObservation(env) if use_gnn else env


def get_obs_action_dims(env: NetworkDefenceEnv) -> tuple[int, int]:
    """Get observation and action dimensions from environment."""
    obs_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    return obs_dim, action_dim


def log_metrics(log_file: Path, step: int, metrics: dict[str, float], prefix: str = "") -> None:
    """Log metrics to JSONL file."""
    entry = {
        "step": step,
        "timestamp": time.time(),
        **{f"{prefix}{k}": v for k, v in metrics.items()},
    }
    with open(log_file, "a") as f:
        f.write(json.dumps(entry) + "\n")


def save_config(log_dir: Path, curriculum: list[StageConfig], current_stage_idx: int,
                config: PPOConfig, args: argparse.Namespace) -> None:
    """Save training configuration."""
    config_dict = {
        "curriculum": [
            {
                "name": s.name,
                "topology": s.topology,
                "attacker": s.attacker,
                "steps": s.steps,
                "num_hosts": s.num_hosts,
            }
            for s in curriculum
        ],
        "current_stage": current_stage_idx,
        "ppo_config": {
            "hidden_dim": config.hidden_dim,
            "num_layers": config.num_layers,
            "learning_rate": config.learning_rate,
            "gamma": config.gamma,
            "gae_lambda": config.gae_lambda,
            "clip_epsilon": config.clip_epsilon,
            "value_loss_coef": config.value_loss_coef,
            "entropy_coef": config.entropy_coef,
            "max_grad_norm": config.max_grad_norm,
            "num_steps": config.num_steps,
            "num_epochs": config.num_epochs,
            "minibatch_size": config.minibatch_size,
            "max_episode_steps": config.max_episode_steps,
            "seed": config.seed,
            "use_gnn": config.use_gnn,
            "gnn_hidden_dim": config.gnn_hidden_dim,
            "gnn_num_layers": config.gnn_num_layers,
        },
        "training_args": vars(args),
    }
    with open(log_dir / "curriculum_config.json", "w") as f:
        json.dump(config_dict, f, indent=2)


def apply_stage_settings(config: PPOConfig, stage: StageConfig) -> None:
    """Switch to a stage's learning settings, keeping the device and seed."""
    for name in ("learning_rate", "entropy_coef", "use_gnn", "gnn_hidden_dim", "gnn_num_layers", "hidden_dim"):
        if stage.ppo_config is not None:
            setattr(config, name, getattr(stage.ppo_config, name))


def train_stage(
    agent: PPOAgent,
    env: NetworkDefenceEnv,
    stage: StageConfig,
    log_file: Path,
    global_step_offset: int,
    args: argparse.Namespace,
    seed: int,
) -> tuple[PPOAgent, int]:
    """Train agent on a single curriculum stage."""
    print(f"\n{'='*60}")
    print(f"STAGE: {stage.name} ({stage.topology}, {stage.attacker})")
    print(f"Steps: {stage.steps}")
    print(f"{'='*60}")

    apply_stage_settings(agent.config, stage)

    obs, info = env.reset(seed=seed)
    episode_reward = 0.0
    episode_step = 0
    episode_count = 0

    start_time = time.time()

    for step in range(1, stage.steps + 1):
        global_step = global_step_offset + step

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
            log_metrics(log_file, global_step, {
                "episode_reward": episode_reward,
                "episode_length": episode_step,
                "episode_count": episode_count,
                "stage": stage.name,
            }, "ep_")

            # Reset environment
            obs, info = env.reset()
            episode_reward = 0.0
            episode_step = 0

        # PPO update when buffer is full
        if step % agent.config.num_steps == 0:
            next_action_mask = agent.get_action_mask(env)
            _, _, next_value = agent.select_action(obs, next_action_mask, deterministic=True)

            metrics = agent.update(next_value=next_value)

            # Add stage info to metrics
            metrics["stage"] = stage.name
            log_metrics(log_file, global_step, metrics, "train_")

        # Periodic logging
        if step % agent.config.log_interval == 0:
            elapsed = time.time() - start_time
            steps_per_sec = step / elapsed
            recent_rewards = agent.episode_rewards[-10:] if agent.episode_rewards else [0]

            log_metrics(log_file, global_step, {
                "steps_per_sec": steps_per_sec,
                "recent_mean_reward": np.mean(recent_rewards),
                "recent_std_reward": np.std(recent_rewards),
                "episode_count": episode_count,
                "stage": stage.name,
            }, "perf_")

            print(f"  Step {step}/{stage.steps} | Episodes: {episode_count} | "
                  f"Recent reward: {np.mean(recent_rewards):.2f}±{np.std(recent_rewards):.2f} | "
                  f"SPS: {steps_per_sec:.1f}")

        # Evaluation during training
        if step % agent.config.eval_interval == 0:
            print(f"\n  Evaluating at step {step}...")
            eval_metrics = evaluate_agent(
                agent, env, num_episodes=args.eval_episodes, deterministic=True, seed=seed
            )
            print(f"    Reward: {eval_metrics['mean_reward']:.2f}±{eval_metrics['std_reward']:.2f} | "
                  f"Survival: {eval_metrics['crown_jewel_survival']:.3f} | "
                  f"Detection: {eval_metrics['mean_detection_time']:.1f} | "
                  f"Containment: {eval_metrics['mean_containment_time']:.1f} | "
                  f"Availability: {eval_metrics['network_availability']:.3f}")

            log_metrics(log_file, global_step, eval_metrics, "eval_")

            # Also run baselines for comparison
            baseline_results = run_baseline_evaluation(env, num_episodes=args.eval_episodes, seed=seed)
            for name, metrics in baseline_results.items():
                log_metrics(log_file, global_step, metrics, f"baseline_{name}_")

        # Checkpoint
        if step % agent.config.checkpoint_interval == 0:
            checkpoint_path = log_file.parent.parent / "checkpoints" / f"ppo_{stage.name}_step_{global_step}.pt"
            agent.save_checkpoint(checkpoint_path)
            print(f"  Checkpoint saved: {checkpoint_path}")

    return agent, global_step_offset + stage.steps


def evaluate_on_previous_stages(
    agent: PPOAgent,
    curriculum: list[StageConfig],
    current_stage_idx: int,
    seed: int,
    eval_episodes: int,
) -> dict[str, dict[str, float]]:
    """Evaluate agent on all previous stages to check for catastrophic forgetting."""
    results = {}

    for i in range(current_stage_idx + 1):
        prev_stage = curriculum[i]
        print(f"  Retention test on {prev_stage.name}...")

        env = create_env_for_stage(prev_stage, seed=seed + i * 1000, max_episode_steps=100)
        obs_dim, action_dim = get_obs_action_dims(env)

        # If agent dims don't match, skip (happens with different topologies)
        if obs_dim != agent.obs_dim or action_dim != agent.action_dim:
            print(f"    Skipped (dimension mismatch: agent={agent.obs_dim}/{agent.action_dim}, env={obs_dim}/{action_dim})")
            env.close()
            continue

        eval_metrics = evaluate_agent(
            agent, env, num_episodes=eval_episodes, deterministic=True, seed=seed + i * 1000
        )
        results[prev_stage.name] = eval_metrics

        print(f"    Reward: {eval_metrics['mean_reward']:.2f} | "
              f"Survival: {eval_metrics['crown_jewel_survival']:.3f} | "
              f"Availability: {eval_metrics['network_availability']:.3f}")

        env.close()

    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Curriculum training for ARGUS PPO agent")
    parser.add_argument("--stages", type=str, nargs="+", default=[],
                       help="Stages, separated by spaces or commas (e.g., original:50000 random_10:200000)")
    parser.add_argument("--use-default", action="store_true", help="Use default 5-stage curriculum")
    parser.add_argument("--eval-episodes", type=int, default=20, help="Episodes per evaluation")
    parser.add_argument("--log-dir", type=str, default="logs/curriculum", help="Logging directory")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--eval-previous", action="store_true", default=True,
                       help="Evaluate on previous stages after each stage (default: True)")
    parser.add_argument("--no-eval-previous", action="store_false", dest="eval_previous",
                       help="Disable evaluation on previous stages")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Parse curriculum stages
    if args.use_default:
        curriculum = DEFAULT_CURRICULUM
    elif args.stages:
        curriculum = [parse_stage(s) for s in ",".join(args.stages).split(",") if s]
    else:
        # Default to quick curriculum for testing
        curriculum = [
            StageConfig(name="original", topology="original", attacker="scripted", steps=20000,
                       ppo_config=PPOConfig(learning_rate=3e-4, entropy_coef=0.01)),
            StageConfig(name="enterprise", topology="enterprise", attacker="scripted", steps=30000,
                       ppo_config=PPOConfig(learning_rate=2e-4, entropy_coef=0.01)),
        ]

    # Setup logging
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "checkpoints").mkdir(exist_ok=True)
    (log_dir / "eval").mkdir(exist_ok=True)

    log_file = log_dir / "training_log.jsonl"

    # Set random seeds
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # Determine device
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    print(f"Device: {device}")
    print(f"Curriculum: {[s.name for s in curriculum]}")
    print(f"Total steps: {sum(s.steps for s in curriculum)}")
    print(f"Log dir: {log_dir}")
    print("-" * 60)

    # Create initial environment to get dimensions
    first_stage = curriculum[0]
    env = create_env_for_stage(first_stage, seed=args.seed, max_episode_steps=100)
    obs_dim, action_dim = get_obs_action_dims(env)
    print(f"Initial environment: {first_stage.name}")
    print(f"Observation dim: {obs_dim}, Action dim: {action_dim}")

    # Create agent with base config
    base_config = PPOConfig(
        hidden_dim=256,
        num_layers=2,
        learning_rate=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_epsilon=0.2,
        value_loss_coef=0.5,
        entropy_coef=0.01,
        max_grad_norm=0.5,
        num_steps=2048,
        num_epochs=10,
        minibatch_size=64,
        max_episode_steps=100,
        seed=args.seed,
        device=device,
        log_interval=100,
        checkpoint_interval=5000,
        eval_interval=5000,
    )

    agent = PPOAgent(obs_dim=obs_dim, action_dim=action_dim, config=base_config)
    print(f"Agent created. Device: {agent.device}")

    # Initial baseline evaluation on first stage
    print("\nInitial baseline evaluation on first stage...")
    baseline_results = run_baseline_evaluation(env, num_episodes=args.eval_episodes, seed=args.seed)
    for name, metrics in baseline_results.items():
        print(f"  {name}: reward={metrics['mean_reward']:.2f}±{metrics['std_reward']:.2f}, "
              f"survival={metrics['crown_jewel_survival']:.3f}, "
              f"availability={metrics['network_availability']:.3f}")
    log_metrics(log_file, 0, {f"baseline_{k}": v for k, v in baseline_results.items()}, "init_")

    env.close()

    # Save curriculum config
    save_config(log_dir, curriculum, 0, base_config, args)

    # Training loop through curriculum stages
    global_step = 0
    all_retention_results = {}

    for stage_idx, stage in enumerate(curriculum):
        # Create environment for this stage
        env = create_env_for_stage(stage, seed=args.seed + stage_idx * 1000, max_episode_steps=100)
        env_obs_dim, env_action_dim = get_obs_action_dims(env)

        # Check if we need to recreate agent (dimension change)
        if env_obs_dim != agent.obs_dim or env_action_dim != agent.action_dim:
            print("\n  Dimension change detected! Recreating agent...")
            print(f"    Old: obs={agent.obs_dim}, act={agent.action_dim}")
            print(f"    New: obs={env_obs_dim}, act={env_action_dim}")

            # Weights are not carried over: they only fit the old dimensions
            apply_stage_settings(agent.config, stage)
            agent = PPOAgent(obs_dim=env_obs_dim, action_dim=env_action_dim, config=agent.config)

        # Train on this stage
        agent, global_step = train_stage(
            agent, env, stage, log_file, global_step, args, args.seed + stage_idx * 1000
        )

        # Evaluate on previous stages (retention test)
        if args.eval_previous and stage_idx < len(curriculum) - 1:
            print(f"\n  Retention evaluation on previous stages...")
            retention = evaluate_on_previous_stages(
                agent, curriculum, stage_idx, args.seed, args.eval_episodes
            )
            all_retention_results[stage.name] = retention

            # Log retention results
            for prev_name, metrics in retention.items():
                log_metrics(log_file, global_step, {
                    f"retention_{prev_name}_{k}": v for k, v in metrics.items()
                }, "ret_")

        # Save stage checkpoint
        checkpoint_path = log_dir / "checkpoints" / f"ppo_{stage.name}_final.pt"
        agent.save_checkpoint(checkpoint_path)
        print(f"\n  Stage checkpoint saved: {checkpoint_path}")

        env.close()

    # Final comprehensive evaluation on last stage
    print(f"\n{'='*60}")
    print("FINAL EVALUATION")
    print(f"{'='*60}")

    final_stage = curriculum[-1]
    final_env = create_env_for_stage(final_stage, seed=args.seed, max_episode_steps=100)

    final_metrics = evaluate_agent(
        agent, final_env, num_episodes=args.eval_episodes * 2, deterministic=True, seed=args.seed
    )
    print(f"PPO Agent: reward={final_metrics['mean_reward']:.2f}±{final_metrics['std_reward']:.2f}, "
          f"survival={final_metrics['crown_jewel_survival']:.3f}, "
          f"detection={final_metrics['mean_detection_time']:.1f}, "
          f"containment={final_metrics['mean_containment_time']:.1f}, "
          f"availability={final_metrics['network_availability']:.3f}")

    # Final baseline comparison
    print("\nBaseline Comparison:")
    baseline_results = run_baseline_evaluation(final_env, num_episodes=args.eval_episodes * 2, seed=args.seed)
    for name, metrics in baseline_results.items():
        print(f"  {name}: reward={metrics['mean_reward']:.2f}±{metrics['std_reward']:.2f}, "
              f"survival={metrics['crown_jewel_survival']:.3f}, "
              f"availability={metrics['network_availability']:.3f}")

    # Save final model
    final_path = log_dir / "checkpoints" / "ppo_curriculum_final.pt"
    agent.save_checkpoint(final_path)
    print(f"\nFinal model saved: {final_path}")

    # Save final results
    final_results = {
        "ppo_agent": final_metrics,
        "baselines": baseline_results,
        "curriculum": [s.name for s in curriculum],
        "total_steps": global_step,
        "seed": args.seed,
        "retention_results": all_retention_results,
    }

    def convert_to_serializable(obj):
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

    with open(log_dir / "eval" / "final_results.json", "w") as f:
        json.dump(convert_to_serializable(final_results), f, indent=2)

    final_env.close()

    print("\n" + "=" * 60)
    print("CURRICULUM TRAINING COMPLETE")
    print("=" * 60)
    print(f"Total steps: {global_step}")
    print(f"Final reward: {final_metrics['mean_reward']:.2f}")
    print(f"Final survival: {final_metrics['crown_jewel_survival']:.3f}")
    print(f"Results saved to: {log_dir / 'eval' / 'final_results.json'}")


if __name__ == "__main__":
    main()