import argparse
from pathlib import Path

import torch

from agents.ppo_agent import PPOAgent, PPOConfig
from agents.train_ppo import train
from env.network import NetworkDefenceEnv

def main():
    parser = argparse.ArgumentParser(description='Train PPO agent with updated reward structure')
    parser.add_argument('--steps', type=int, default=50000, help='Training steps')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--output_dir', type=str, default='logs/retrain', help='Output directory for logs/checkpoints')
    args = parser.parse_args()

    # Create environment with updated reward config
    env = NetworkDefenceEnv(
        max_steps=15,
        use_scripted_red=True,
        red_seed=args.seed,
        blue_seed=args.seed,
    )

    # PPO configuration
    config = PPOConfig(
        learning_rate=3e-4,
        clip_epsilon=0.2,
        entropy_coef=0.01,
        gamma=0.99,
        gae_lambda=0.95,
        device='cuda' if torch.cuda.is_available() else 'cpu',
        max_episode_steps=15,
    )

    # Initialize agent
    agent = PPOAgent(
        obs_dim=20,
        action_dim=31,
        config=config,
    )

    # Train agent
    train(
        config=PPOConfig(
            learning_rate=3e-4,
            clip_epsilon=0.2,
            entropy_coef=0.01,
            gamma=0.99,
            gae_lambda=0.95,
            device='cuda' if torch.cuda.is_available() else 'cpu',
            max_episode_steps=15,
            seed=args.seed,
            log_interval=100,
            checkpoint_interval=10000,
            eval_interval=10000,
        ),
        args=argparse.Namespace(
            total_steps=args.steps,
            eval_episodes=20,
            log_dir=str(Path(args.output_dir)),
            seed=args.seed,
        )
    )

    # Save final checkpoint
    agent.save_checkpoint(Path(args.output_dir) / 'checkpoint_final.pt')

    env.close()

if __name__ == '__main__':
    main()