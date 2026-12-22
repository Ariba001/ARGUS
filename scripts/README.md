# ARGUS Experiment Scripts

This directory contains scripts for comprehensive evaluation, ablation studies, and hyperparameter optimization of the ARGUS PPO agent.

## Scripts Overview

### 1. `quick_train_and_eval.py` - Quick Start
Train a PPO agent from scratch and evaluate it in one command.

```bash
# Train for 20k steps and evaluate
python scripts/quick_train_and_eval.py --steps 20000 --eval-episodes 30

# Evaluate existing checkpoint only
python scripts/quick_train_and_eval.py --eval-only --checkpoint logs/ppo/checkpoints/ppo_final.pt
```

**Outputs:** Trained model checkpoint, final evaluation results JSON, baseline comparison.

---

### 2. `run_comprehensive_eval.py` - Generalization Testing
Evaluate a trained agent across multiple conditions to test generalization.

```bash
python scripts/run_comprehensive_eval.py \
    --checkpoint logs/ppo/checkpoints/ppo_final.pt \
    --episodes 50 \
    --topologies original enterprise random \
    --attackers scripted bline meander \
    --seeds 42 123 456 789 999
```

**What it tests:**
- **Topologies:** 5-host original, 7-host enterprise, random graphs
- **Attackers:** Scripted, BLine, Meander (if implemented in env)
- **Seeds:** 5 different random seeds for statistical significance
- **Metrics:** Reward, survival, detection time, containment time, availability

**Outputs:** `comprehensive_eval_results.json` with per-condition breakdown.

---

### 3. `run_ablation_study.py` - Component Importance
Quantify the impact of each critical fix by removing them one at a time.

```bash
python scripts/run_ablation_study.py --steps 5000 --eval-episodes 20
```

**Ablations tested:**
| Ablation | What's Removed | Expected Impact |
|----------|----------------|-----------------|
| `no_gradient_fix` | Gradient accumulation fix | Catastrophic (reward ~ -90) |
| `no_availability_fix` | ISOLATED penalty (only DEGRADED penalized) | DB isolation fails |
| `no_red_fix` | Red team current-host containment check | Porous isolation |
| `full_fixed` | None (control) | Best performance |

**Outputs:** `ablation_results.json` with impact analysis table.

---

### 4. `run_hyperparameter_sweep.py` - Optimization
Find optimal PPO hyperparameters using grid search or Optuna.

```bash
# Grid search (no extra deps)
python scripts/run_hyperparameter_sweep.py --method grid --output hparam_results.json

# Optuna (requires: pip install optuna)
python scripts/run_hyperparameter_sweep.py --method optuna --trials 50
```

**Search space:**
- `learning_rate`: [1e-4, 3e-4, 1e-3]
- `clip_epsilon`: [0.1, 0.2, 0.3]
- `entropy_coef`: [0.005, 0.01, 0.02, 0.05]
- `gae_lambda`: [0.9, 0.95, 0.99]
- `max_grad_norm`: [0.5, 1.0, 2.0]
- `hidden_dim`: [128, 256, 512]
- `num_layers`: [2, 3]
- `num_steps`: [1024, 2048, 4096]
- `num_epochs`: [5, 10, 15]
- `minibatch_size`: [32, 64, 128]

**Outputs:** `hparam_sweep_results.json` with best config and all trial results.

---

### 5. `run_all_experiments.py` - Master Pipeline
Run all experiments in sequence with one command.

```bash
# Full pipeline
python scripts/run_all_experiments.py --checkpoint logs/ppo/checkpoints/ppo_final.pt

# Skip certain experiments
python scripts/run_all_experiments.py --skip-sweep --skip-ablation
```

**Outputs:** All three result files + summary table.

---

## Typical Workflow

```bash
# 1. Quick training run (if no checkpoint exists)
python scripts/quick_train_and_eval.py --steps 20000

# 2. Comprehensive evaluation of trained agent
python scripts/run_comprehensive_eval.py --checkpoint logs/quick_train/ppo_final.pt

# 3. Ablation study to understand what matters
python scripts/run_ablation_study.py

# 4. Hyperparameter sweep to optimize further
python scripts/run_hyperparameter_sweep.py --method grid
```

---

## Expected Results (from fixed system)

| Metric | Target |
|--------|--------|
| Mean Reward | > +80 |
| Crown Jewel Survival | ≥ 0.95 (95%) |
| Detection Time | < 5 steps |
| Containment Time | < 10 steps |
| Network Availability | > 0.7 |

---

## Dependencies

```bash
pip install torch numpy pyyaml optuna  # optuna optional for grid search
```

---

## Notes

- All scripts auto-detect CUDA if available (`--device auto`)
- Results saved as JSON for further analysis/plotting
- Training uses the fixed gradient accumulation, reward shaping, and red team containment
- Ablation study trains short runs (5k steps) for quick feedback
- For publication-quality results, increase `--steps` and `--eval-episodes`