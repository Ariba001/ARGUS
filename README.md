# **ARGUS**

### **Reinforcement Learning for Autonomous Network Defence**

A Gymnasium environment where a **Blue Team** defender learns to protect a network from a scripted **Red Team** attacker, trained with **PPO** (PyTorch).

---

## **Table of Contents**

1. [Overview](#overview)
2. [Project Status](#project-status)
3. [Project Structure](#project-structure)
4. [Installation](#installation)
5. [Quick Start](#quick-start)
6. [How the Game Works](#how-the-game-works)
7. [Environment Details](#environment-details)
8. [Reward Design](#reward-design)
9. [Agents and Baselines](#agents-and-baselines)
10. [Testing](#testing)
11. [Browser Game](#browser-game)
12. [Results](#results)
13. [Roadmap](#roadmap)
14. [License](#license)

---

## **Overview**

ARGUS simulates a cyber-attack on a small enterprise network. Each turn:

1. The **defender** (Blue) chooses one action.
2. The **attacker** (Red) tries to move along its route toward the **crown jewel** (the database).
3. The environment returns an **observation**, a **reward**, and whether the game is over.

The defender wins by surviving until the time limit. It loses if the crown jewel is compromised.

| Component | Technology |
|-----------|------------|
| Environment | Gymnasium |
| Algorithm | PPO with GAE |
| Networks | MLP, or a message-passing graph network (plain PyTorch) that plays any map of up to 10 hosts |
| Topologies | 5-host original, enterprise, random |
| Graphs | NetworkX |
| Attackers | Scripted (fixed path) and Varying (random route and timing), on every topology |

---

## **Project Status**

> **This is a research and learning project in active development.**

| Area | Status |
|------|--------|
| Environment rules (5-host) | Fixed and covered by tests (restore, containment, attack path, reset, rewards) |
| Enterprise (7-host) and random topologies | Red finds its routes from the network map; tested on the enterprise network and 20 random ones |
| Attacker routing | Fixed path, or one of three routes with random timing (`--attacker varying`) |
| Reward scaling | Rewards are multiplied by 0.01 for learning only; reported scores are unscaled |
| MLP agent | Retrained; see [Results](#results) |
| GNN agent | Works on networks it was not trained on; see [Generalization](#generalization-to-unseen-networks) |
| Browser game | In progress |

> **Note:** results produced before the environment fixes are **not valid** and should be discarded.

---

## **Project Structure**

```text
ARGUS/
├── agents/
│   ├── ppo_agent.py          # PPO agent, rollout buffer, baselines
│   ├── imitation.py          # Warm start by copying a hand-written defender
│   ├── gnn_encoder.py        # Graph network policy for networks of any size
│   ├── train_ppo.py          # Training loop
│   ├── train_curriculum.py   # Phased curriculum training
│   └── evaluate.py           # Evaluation against baselines
│
├── env/
│   ├── network.py            # NetworkDefenceEnv (Gymnasium environment)
│   ├── blue_actions.py       # Defender actions and observations
│   ├── red_actions.py        # Simulated attacker actions
│   ├── red_scripted.py       # Scripted attackers
│   ├── reward.py             # Multi-objective reward calculator
│   ├── graph.py              # NetworkX topology builder
│   ├── random_topology.py    # Random topology generator
│   └── models/               # Host and subnet data models
│
├── configs/
│   └── reward.yaml           # Reward coefficients
│
├── tests/
│   └── test_fixes.py         # Environment correctness tests
│
├── web/                      # Browser version of the game
├── requirements.txt
└── README.md
```

---

## **Installation**

```bash
git clone https://github.com/Ariba001/ARGUS.git
cd ARGUS

python -m venv .venv
# Windows:   .venv\Scripts\activate
# Linux/Mac: source .venv/bin/activate

pip install -r requirements.txt
```

**Requirements:** Python 3.10+, PyTorch, PyTorch Geometric, Gymnasium, NetworkX, PyYAML.

---

## **Quick Start**

### **Train an agent**

```bash
python agents/train_ppo.py --total-steps 200000 --topology original
```

### **Evaluate a checkpoint**

```bash
python agents/evaluate.py --checkpoint logs/ppo/checkpoints/ppo_final.pt --episodes 50 --topology original
```

### **Run the tests**

```bash
python -m pytest tests/ -v
```

> Command-line options can change as the code evolves. Run any script with `--help` to see the current options.

---

## **How the Game Works**

### **The network (original 5-host topology)**

```text
Internet (0) ── Firewall (1) ──┬── Workstation (2)
                               └── Server (3) ── Database (4)
```

The **database** is the crown jewel.

### **Compromise states**

```text
CLEAN  →  EXPLOITED  →  ESCALATED  →  PIVOTABLE
```

An unprotected foothold becomes more dangerous the longer it stays.

### **Availability states**

| State | Meaning |
|-------|---------|
| `ONLINE` | Working normally |
| `ISOLATED` | Cut off by the defender; the attacker cannot pass through |
| `DEGRADED` | Being restored from backup |

### **Containment**

If the defender **isolates** the next host on the attacker's route, the attacker is blocked. Where the network has another route, the attacker re-routes through it.

---

## **Environment Details**

### **Observation**

A flat integer vector with **4 values per host**:

```text
[compromise_state, availability, alert_level, honeyfile] x num_hosts
```

| Value | Range |
|-------|-------|
| Compromise state | 0 CLEAN, 1 EXPLOITED, 2 ESCALATED, 3 PIVOTABLE |
| Availability | 0 ONLINE, 1 ISOLATED, 2 DEGRADED |
| Alert level | 0 to 3 |
| Honeyfile deployed | 0 or 1 |

The defender has **partial observability**: it sees alerts and scan results, not the attacker's true position.

### **Actions**

`Discrete(1 + 6 x num_hosts)`, which is **31 actions** for the 5-host network.

| Action IDs (5 hosts) | Action | Purpose |
|----------------------|--------|---------|
| 0 | `NOOP` | Do nothing |
| 1 – 5 | `MONITOR` | Watch a host; may detect compromise |
| 6 – 10 | `DEEP_HOST_SCAN` | Active scan; higher detection chance |
| 11 – 15 | `DEPLOY_HONEYFILE` | Plant a decoy that alerts on access |
| 16 – 20 | `KILL_MALICIOUS_PROCESS` | Remove a foothold (can fail) |
| 21 – 25 | `ISOLATE_HOST` | Cut a host off from the network |
| 26 – 30 | `RESTORE_FROM_BACKUP` | Multi-step full recovery |

**Action ID formula:** `1 + action_type_index * num_hosts + host_index`

### **Episode end**

| Condition | Result |
|-----------|--------|
| Crown jewel compromised | `terminated`: defender loses |
| Time limit reached | `truncated`: defender survives |

---

## **Reward Design**

All reward coefficients live in `configs/reward.yaml` and can be tuned without changing code.

| Objective | Purpose |
|-----------|---------|
| Critical asset compromise | Penalise compromised high-value hosts |
| Root or admin access | Penalise escalated compromise |
| Data exfiltration | Penalise successful data theft |
| Detection and containment | Reward catching and stopping the attacker |
| Network availability | Reward keeping hosts online |
| Unnecessary isolation | Penalise isolating clean hosts |
| Restoration downtime | Penalise long recoveries |
| Action costs | Small cost per action |
| Terminal | Large penalty for losing, bonus for surviving |

> **Design lesson:** the agent maximises what the reward says, not what you meant. Always test reward functions with simple hand-written strategies (do nothing, lose fast, spam one action, sensible defence) before training.

---

## **Agents and Baselines**

| Agent | Description |
|-------|-------------|
| **PPO (MLP)** | Feed-forward policy and value networks |
| **PPO (GNN)** | Applies the same weights to every host, exchanges messages along connections, and scores six actions per host |
| **Random** | Picks a legal action at random |
| **Do-Nothing** | Always `NOOP` |
| **Rule-Based SOAR** | Hand-written defender rules |
| **Isolate one host** | Isolates a fixed host on step 1, then waits |
| **Honeyfile + isolate** | Plants two honeyfiles, then isolates the first host that looks compromised |

**Action masking** prevents the agent from choosing illegal actions.

> Always compare a trained agent against **Do-Nothing** and a simple **"isolate the key host"** rule. If it cannot clearly beat both, it has not learned a useful defence.

---

## **Testing**

```bash
python -m pytest
```

The tests cover:

| Test | What it checks |
|------|----------------|
| Restore recovery | A restored host becomes CLEAN and ONLINE |
| Attack path | Every step of the attacker's route is a real graph edge |
| Reset determinism | Same seed gives identical state; unseeded resets differ |
| Strategy returns | Do-nothing loses; isolating the key host scores higher |
| Reward table | A sensible defence beats degenerate strategies |
| Alternative routing | Isolating one host does not always stop the attacker |

---

## **Browser Game**

A playable browser version lives in `web/`. It is plain HTML, CSS and JavaScript, so it can be hosted free on **GitHub Pages**.

> **Status:** in progress. Rules in `web/` should be checked against the Python environment with recorded test traces.

---

## **Results**

5-host network, 15-step episodes. PPO was trained for 100,000 steps on each of seeds 1-5, separately for each attacker. Every row uses the same 300 evaluation episodes (seeds 10000-10299).

| Agent | Fixed attacker: reward | Survival | Varying attacker: reward | Survival |
|-------|------------------------|----------|--------------------------|----------|
| **PPO + demonstrations + progress observations** | 2017 ± 12 | 0.98 | **2103 ± 7** | 0.99 |
| PPO + demonstrations | - | - | 2074 ± 0 | 0.99 |
| PPO + progress observations | - | - | 1555 ± 21 | 1.00 |
| PPO from scratch (minibatch 64) | **2095 ± 96** | 0.95 | 1374 ± 160 | 0.93 |
| Honeyfile + isolate (the teacher) | 2002 | 0.98 | 2074 | 0.99 |
| Isolate workstation on step 1 | 1766 | 1.00 | 1101 | 0.65 |
| Isolate firewall on step 1 | 1466 | 1.00 | 894 | 0.68 |
| Isolate server on step 1 | 1316 | 1.00 | 1316 | 1.00 |
| Rule-Based SOAR | 1133 | 0.99 | 1074 | 0.99 |
| Random | 410 | 0.40 | 286 | 0.34 |
| Do-Nothing | 299 | 0.00 | 282 | 0.00 |

> **What this shows.** From scratch, PPO settles on isolating the still-clean server early. After copying 500 episodes of the honeyfile defender, it isolates the host Red is actually on. It did not discover that strategy by itself. Its small lead over the teacher comes with the same survival rate, so it reflects extra reward (mainly detections after Red is contained), not a safer defence.

Reproduce the best row with:

```bash
python run_retrain_ppo.py --steps 100000 --seeds 1 2 3 4 5 --eval-episodes 300 \
    --attacker varying --observe-progress --demo-episodes 500
```

### Generalization to unseen networks

Each agent trains for 80,000 steps on 100 random networks (varying attacker, 5 seeds) and is then tested without further training. The MLP gets exactly the same observations, map included. Cells show mean reward and survival; ± is across training seeds.

| Agent | 30 new random networks | 7-host enterprise | 5-host original |
|-------|------------------------|-------------------|-----------------|
| **PPO (GNN)** | **3100 ± 31**, 1.00 | 2279 ± 41, 1.00 | 1452 ± 46, 1.00 |
| PPO (MLP) | 1505 ± 173, 0.48 | 2181 ± 65, 1.00 | 255 ± 4, 0.00 |
| Rule-Based SOAR | 2991, 1.00 | 1615, 0.94 | 1074, 0.99 |
| Best fixed isolation for each map | 2296, 1.00 | 2216, 1.00 | 1316, 1.00 |
| Honeyfile + isolate | 2292, 1.00 | 2294, 1.00 | 2074, 0.99 |
| PPO trained on that map only | - | 2331, 1.00 | 2103, 0.99 |

> **How new are the new networks?** None is identical to a training network, but 19 of the 30 share their wiring with one and differ only in host importance. On 30 networks whose wiring never appeared in training (3 seeds), the GNN scored 3193 with survival 1.00, the MLP 1091 with 0.31, and Rule-Based SOAR 3122.
>
> **Limits.** The GNN mostly isolates the gateway to the crown jewel early; it does not wait and react, which is why it trails the 5-host specialist. Part of its reward comes from cleaning the entry host, which stops the penalty for a compromised important host but does not stop Red.

Reproduce with `python run_generalization.py`.

### 7-host enterprise network

Varying attacker, same setup: 100,000 steps, seeds 1-5, 300 shared evaluation episodes. The ± for PPO is across seeds; for the other rows it is across episodes.

| Agent | Mean reward | Survival |
|-------|-------------|----------|
| **PPO + progress observations** | **2331 ± 7** | 1.00 |
| PPO + demonstrations + progress observations | 2310 ± 15 | 1.00 |
| Honeyfile + isolate (the teacher) | 2294 ± 808 | 1.00 |
| Isolate app-0 on step 1 | 2216 ± 0 | 1.00 |
| Rule-Based SOAR | 1615 ± 397 | 0.94 |
| Isolate user-0 on step 1 | 1328 ± 1393 | 0.52 |
| Do-Nothing | 353 ± 290 | 0.00 |
| Random | 245 ± 573 | 0.13 |

> Reacting is not always better. Both routes pass through `app-0`, and on the short route Red's first move lands on it. Waiting to react scores about 3060 on the long route but only 1460 on the short one, so isolating `app-0` early is about as good on average and far steadier.

Reproduce with `python run_retrain_ppo.py --topology enterprise --attacker varying --observe-progress --steps 100000 --seeds 1 2 3 4 5 --eval-episodes 300` (add `--demo-episodes 500` for the second row).

Report the **seed**, **number of training steps** and **evaluation episodes** with every result.

---

## **Roadmap**

- [x] Retrain MLP agent on the fixed environment
- [x] Compare against do-nothing and rule-based baselines over several seeds
- [ ] Per-host action scoring in the GNN
- [ ] Harder attackers (multiple routes, adaptive behaviour)
- [ ] Browser game with replay and playable mode
- [ ] Curriculum learning across topologies
- [ ] Multi-agent training (learning Red and Blue together)
- [ ] MITRE ATT&CK mapping for actions

---

## **License**

MIT License. See `LICENSE` for details.

---

**Author:** Ariba | Built for learning and experimentation in autonomous cyber defence.
