#!/usr/bin/env python
"""Master script to run all ARGUS experiments in sequence.

This script orchestrates the complete experimental pipeline:
1. Comprehensive evaluation (generalization testing)
2. Ablation studies (component importance)
3. Hyperparameter sweep (optimization)

Usage:
    python scripts/run_all_experiments.py --checkpoint logs/ppo/checkpoints/ppo_final.pt
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def run_command(cmd: list[str], description: str) -> bool:
    """Run a command and return success status."""
    print(f"\n{'='*60}")
    print(f"RUNNING: {description}")
    print(f"COMMAND: {' '.join(cmd)}")
    print(f"{'='*60}")

    try:
        result = subprocess.run(cmd, check=True, capture_output=False)
        print(f"\n[SUCCESS] {description}")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n[FAILED] {description} (exit code: {e.returncode})")
        return False
    except FileNotFoundError:
        print(f"\n[ERROR] Command not found: {cmd[0]}")
        return False


def main():
    parser = argparse.ArgumentParser(description="Run all ARGUS experiments")
    parser.add_argument("--checkpoint", type=str, default="logs/ppo/checkpoints/ppo_final.pt", help="Path to model checkpoint")
    parser.add_argument("--eval-episodes", type=int, default=50, help="Episodes per evaluation")
    parser.add_argument("--ablation-steps", type=int, default=5000, help="Training steps per ablation")
    parser.add_argument("--sweep-trials", type=int, default=20, help="Hyperparameter sweep trials")
    parser.add_argument("--skip-eval", action="store_true", help="Skip comprehensive evaluation")
    parser.add_argument("--skip-ablation", action="store_true", help="Skip ablation study")
    parser.add_argument("--skip-sweep", action="store_true", help="Skip hyperparameter sweep")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()

    script_dir = Path(__file__).parent
    project_root = script_dir.parent

    results = {}

    # 1. Comprehensive Evaluation
    if not args.skip_eval:
        cmd = [
            sys.executable, str(script_dir / "run_comprehensive_eval.py"),
            "--checkpoint", args.checkpoint,
            "--episodes", str(args.eval_episodes),
            "--device", args.device,
            "--output", "comprehensive_eval_results.json",
        ]
        results["comprehensive_eval"] = run_command(cmd, "Comprehensive Evaluation")
    else:
        print("\n[SKIPPED] Comprehensive Evaluation")
        results["comprehensive_eval"] = "skipped"

    # 2. Ablation Study
    if not args.skip_ablation:
        cmd = [
            sys.executable, str(script_dir / "run_ablation_study.py"),
            "--steps", str(args.ablation_steps),
            "--eval-episodes", str(args.eval_episodes),
            "--output", "ablation_results.json",
        ]
        results["ablation_study"] = run_command(cmd, "Ablation Study")
    else:
        print("\n[SKIPPED] Ablation Study")
        results["ablation_study"] = "skipped"

    # 3. Hyperparameter Sweep
    if not args.skip_sweep:
        cmd = [
            sys.executable, str(script_dir / "run_hyperparameter_sweep.py"),
            "--trials", str(args.sweep_trials),
            "--method", "grid",  # Use grid search by default (no optuna needed)
            "--output", "hparam_sweep_results.json",
        ]
        results["hyperparameter_sweep"] = run_command(cmd, "Hyperparameter Sweep")
    else:
        print("\n[SKIPPED] Hyperparameter Sweep")
        results["hyperparameter_sweep"] = "skipped"

    # Summary
    print(f"\n{'='*60}")
    print("EXPERIMENT PIPELINE SUMMARY")
    print(f"{'='*60}")
    for exp, status in results.items():
        status_str = "✓ PASS" if status is True else ("✗ FAIL" if status is False else status.upper())
        print(f"  {exp:<30} {status_str}")

    # Check for generated results
    print(f"\nGenerated files:")
    for fname in ["comprehensive_eval_results.json", "ablation_results.json", "hparam_sweep_results.json"]:
        fpath = project_root / fname
        if fpath.exists():
            print(f"  ✓ {fname}")
        else:
            print(f"  ✗ {fname} (not generated)")


if __name__ == "__main__":
    main()