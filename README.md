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
| Attackers | Scripted (fixed path) and Varying (random route and timing) on every topology; Designed (built from routes and tricks) on the 5-host network and the game maps |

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
| Cleaning a host | Kill and Restore now throw Red out of the host it is on; Red's entry point cannot be cleaned |
| GNN agent | Works on networks it was not trained on; see [Generalization](#generalization-to-unseen-networks) |
| Browser game | Playable on the 5-host network; its rules and AI are tested against Python turn by turn |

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
│   ├── attacks.py            # Attack designs: a route plus up to three tricks
│   ├── game_maps.py          # Random office networks for the browser game
│   ├── graph_observation.py  # Common observation for any network, and evidence memory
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

**Requirements:** Python 3.10+, PyTorch, Gymnasium, NetworkX, PyYAML.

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

### The price of losing

Losing the database used to cost 500 points, while a shift on a larger map can earn about 3,500 for keeping hosts online. A lost shift could still end in profit, so agents gambled. The same training (`run_map_study.py`, 300,000 steps, 3 seeds) with larger penalties, as survival / share of hosts online at the end:

| Penalty | Original map | New maps | New maps, new attacks |
|---------|--------------|----------|-----------------------|
| 500 | 0.94 / 0.77 | 0.87 / 0.85 | 0.73 / 0.82 |
| 3,500 | 0.96 / 0.73 | 0.90 / 0.82 | 0.76 / 0.79 |
| **10,000 (used now)** | **0.98** / 0.72 | **0.95** / 0.75 | **0.87** / 0.71 |
| *Isolate every host next to the database* | 1.00 / 0.82 | 1.00 / 0.68 | 1.00 / 0.66 |

The larger penalty trades some uptime for safety. If uptime matters more to you, use a smaller one: `--loss-reward` tries a value without editing the file. When you change it in `configs/reward.yaml`, adjust `reward_scale` in `PPOConfig` too.

**Rewards in the Results section below were measured with the old penalty of 500.** Survival can be compared across both; rewards cannot.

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
| **Honeyfile + kill** | Keeps honeyfiles armed and kills Red where it appears; isolates only next to the crown jewel |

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
| Eviction | Cleaning Red's host pushes it back; its entry point cannot be cleaned |
| Designed attacks | Each trick beats the defence it is meant to beat; the defender is never shown the attack |
| Browser game | 320 recorded Python episodes give the same state, reward and AI scores in JavaScript (needs Node.js) |

---

## **Browser Game**

A playable browser version lives in `web/`. It is plain HTML, CSS and JavaScript, so it can be hosted free on **GitHub Pages**.

Open `web/index.html` in a browser; nothing needs installing.

- **Defend it yourself:** the attacker, Wraith, stays hidden until your decoys, scans or monitors find it. Afterwards you see which attack it was, the AI's score on the same shift, and a replay with Wraith revealed.
- **Watch the AI:** the left side shows Wraith's plan step by step and which attack Argus suspects; the right side shows Argus's last move, what it knew at the time and what it is considering. It is never told the attack.
- **Design an attack:** pick a network, a path and up to three tricks, and send it at Argus.

Every shift can take place on a different network: 60 random ones with 6 to 8 machines, none used in training, or the original office. No single machine on a random network blocks every path. The same shift number always gives the same network.

Every event gets a one-sentence explanation. Clues and tips use only what the defender could see; `tests/web_words.js` checks that they never reveal Wraith and that each clue is right more often than wrong.

Wraith also invents attacks. It changes one trick of whatever has worked before, rehearses up to six ideas against Argus, and uses the strongest. New attacks join the list, which the browser remembers.

| File | Job |
|------|-----|
| `rules.js` | The game rules, mirroring `env/network.py` |
| `designer.js` | Builds attacks and invents new ones |
| `ai.js` | Runs the trained GNN: moves, and suspicions about the attack |
| `words.js` | Everything the game says: steps, clues, tips and explanations |
| `draw.js` | Characters and animation; decides nothing |
| `main.js` | Buttons, turns, log and sound |
| `data.js` | Generated: networks, reward numbers and AI weights |

After changing a rule, a reward or the AI, regenerate the data and run the tests:

```bash
python scripts/export_web_data.py --checkpoint logs/reward_study_10000/many_maps_seed_3/checkpoints/ppo_final.pt
python -m pytest tests/test_web_game.py
```

---

## **Results**

All results use 15-step episodes, the varying attacker, and the same 300 evaluation episodes (seeds 10000-10299) for every row. For PPO, ± is across training seeds. They were measured after the eviction rule was added and Rule-Based SOAR stopped reading hidden information, so they are not comparable with earlier versions of this file.

### 5-host network

| Agent | Mean reward | Survival | Hosts online at the end |
|-------|-------------|----------|-------------------------|
| **PPO (GNN) taught by honeyfile + kill** (60k steps, 5 seeds) | **2418 ± 10** | 0.97 | 1.00 |
| PPO (MLP) taught by honeyfile + kill (100k steps, 3 seeds) | 2206 ± 3 | 0.85 | 1.00 |
| Honeyfile + kill | 2182 | 0.84 | 1.00 |
| PPO (GNN) taught by honeyfile + isolate (60k steps, 3 seeds) | 2084 ± 8 | 0.99 | 0.80 |
| Honeyfile + isolate | 2074 | 0.99 | 0.80 |
| Rule-Based SOAR | 1793 | 1.00 | 0.90 |
| Isolate server on step 1 | 1316 | 1.00 | 0.80 |
| Isolate workstation on step 1 | 1101 | 0.65 | 0.80 |
| Isolate firewall on step 1 | 894 | 0.68 | 0.80 |
| Random | 415 | 0.44 | 0.63 |
| Do-Nothing | 282 | 0.00 | 1.00 |

> **What this shows.** Killing keeps every host online but can miss. The GNN improved on its teacher: it loses 3% of episodes instead of 16%. It still loses slightly more often than defenders that isolate. The teacher matters: an agent taught to isolate never switched to killing by itself.

Reproduce the best row with:

```bash
python run_retrain_ppo.py --steps 60000 --seeds 1 2 3 4 5 --eval-episodes 300 \
    --attacker varying --use-gnn --demo-episodes 500 --teacher HoneyfileKill
```

### Designed attacks (5-host network)

An attack is one of the network's four routes plus up to three tricks:

| Trick | What it does | What works against it |
|-------|--------------|-----------------------|
| fast | moves every 1-2 turns | early defences |
| decoy-wise | ignores honeyfiles | Monitor, Scan |
| rooted | survives Kill | Isolate, Restore |
| rerouting | goes around isolation | isolating the server |
| backdoor | returns the turn after it is thrown out | Isolate |
| disguised | monitoring and scans notice it 60% less often | honeyfiles |
| breakout | reconnects an isolated host after two blocked attempts | isolating again, Restore |

Three pairs are not allowed because they make no sense or could not be detected (`IMPOSSIBLE` in `env/attacks.py`), which leaves 184 designs. Agents train on 148; the 36 containing fast + rooted or decoy-wise + rerouting are kept out of training. 150,000 steps, 3 seeds, 400 evaluation episodes per column.

| Defender | Trained designs: reward | Survival | New designs: reward | Survival |
|----------|-------------------------|----------|---------------------|----------|
| PPO, equal practice | 1881 ± 54 | 0.90 | 1329 ± 48 | 0.70 |
| **PPO, practising most on attacks that beat it** | 1848 ± 10 | **0.93** | **1451 ± 55** | 0.82 |
| Hand-written evidence rules (their teacher) | 1613 | 0.81 | 603 | 0.52 |
| PPO without memory | 1420 ± 123 | 0.69 | 671 ± 366 | 0.40 |
| Honeyfile + isolate | 1249 | 0.49 | 713 | 0.28 |
| Honeyfile + kill | 1191 | 0.38 | 98 | 0.00 |
| Rule-Based SOAR | 1144 | 0.72 | 419 | 0.38 |
| Isolate server on step 1 | 1010 | 0.68 | 1217 | **0.92** |

> **What this shows.** Practising more on lost attacks (`focus_on_losses`) makes the agent safer on unfamiliar ones, for about the same reward on familiar ones. Memory still matters most.
>
> **Limits.** On new designs, isolating the server at once is still safer (0.92 against 0.82 on average), though it scores less. The agent's guesses about the attack are uneven: on new designs it is right about fast, rooted and rerouting only about half the time, no better than a coin flip. An earlier version with four tricks and 44 designs gave higher scores; the numbers are not comparable because the attacks are harder now.

Reproduce with `python run_attack_study.py --steps 150000 --output_dir logs/attack_study2`.

### New maps and designed attacks together

`env/game_maps.py` builds small office networks. One GNN trained on 200 of them plus the original network; 60 more were kept out of training. 300,000 steps, 3 seeds, 480 evaluation episodes per column. Each cell shows reward, then survival.

| Defender | Original map | Training maps | New maps | New maps, new attacks |
|----------|--------------|---------------|----------|-----------------------|
| **PPO trained on many maps** | 1783 ± 46, 0.94 | **2640 ± 25**, 0.86 | **2552 ± 53**, 0.87 | **2066 ± 65**, 0.73 |
| PPO trained on the original map only | **1913 ± 35**, 0.96 | 2353 ± 162, 0.81 | 2219 ± 139, 0.79 | 1506 ± 224, 0.52 |
| Hand-written evidence rules (their teacher) | 1610, 0.81 | 2250, 0.66 | 2067, 0.63 | 1084, 0.36 |
| Honeyfile + isolate | 1226, 0.48 | 2121, 0.54 | 1987, 0.53 | 1111, 0.23 |
| Rule-Based SOAR | 1141, 0.72 | 1849, 0.47 | 1793, 0.47 | 888, 0.16 |
| Isolate every host next to the database | 1374, **1.00** | 986, **1.00** | 1053, **1.00** | 990, **1.00** |

> **What this shows.** Training on many maps costs a little on the original one and gains on maps it has never seen, most of all when the attack is new as well. The many-maps agent does as well on new maps as on its training maps, so it learned to read a network instead of memorising some.
>
> **The agent in the game** was trained the same way with the penalty of 10,000 (see "The price of losing"). It is seed 3, chosen on separate episodes of training maps and trained attacks. It saves the database in 0.97 of episodes on new maps, and 0.92 when the attacks are new too, with 0.74 and 0.69 of hosts online at the end. On the 60 game maps it stops 100% of level 1 attacks (no tricks), 99% of level 2, 97% of level 3 and 95% of level 4.
>
> **Limits.** Cutting off every host next to the database always survives, for less than half the reward. On new maps with new attacks, the agent's guesses about fast and rerouting are close to a coin flip, and it is wrong about rooted more often than right.

Reproduce with `python run_map_study.py --steps 300000 --loss-reward -500`; leave out `--loss-reward` for the current penalty.

### 7-host enterprise network

| Agent | Mean reward | Survival |
|-------|-------------|----------|
| **PPO (GNN) taught by honeyfile + kill** (60k steps, 3 seeds) | **2869 ± 0** | 0.88 |
| Honeyfile + kill | 2330 | 1.00 |
| Rule-Based SOAR | 2303 | 1.00 |
| Honeyfile + isolate | 2294 | 1.00 |
| Isolate app-0 on step 1 | 2216 | 1.00 |
| Isolate user-0 on step 1 | 1328 | 0.52 |
| Random | 358 | 0.19 |
| Do-Nothing | 353 | 0.00 |

> **More reward is not the same as safer.** The GNN scores highest but loses the crown jewel in 12% of episodes, which the scripted defenders never do. The reward pays enough for uptime to make that gamble worthwhile.

### Generalization to unseen networks

Each agent trains for 80,000 steps on 100 random networks (5 seeds, no teacher) and is then tested without further training. The MLP gets exactly the same observations, map included. Cells show mean reward and survival.

| Agent | 30 new random networks | 7-host enterprise | 5-host original |
|-------|------------------------|-------------------|-----------------|
| Honeyfile + kill | **2407**, 1.00 | 2330, 1.00 | 2182, 0.84 |
| Rule-Based SOAR | 2402, 1.00 | 2303, 1.00 | 1793, 1.00 |
| **PPO (GNN)** | 2346 ± 29, 1.00 | 2192 ± 87, 1.00 | 1444 ± 85, 1.00 |
| Best fixed isolation for each map | 2296, 1.00 | 2216, 1.00 | 1316, 1.00 |
| Honeyfile + isolate | 2292, 1.00 | 2294, 1.00 | 2074, 0.99 |
| PPO (MLP) | 1426 ± 210, 0.53 | 2142 ± 336, 0.92 | 1013 ± 652, 0.47 |

> **What this shows.** The GNN transfers to new networks far better than the MLP, but it does not beat the best scripted defenders there. An earlier version did, partly by repeatedly cleaning Red's entry point, which is no longer possible. None of the 30 networks is identical to a training network, but 19 share their wiring with one and differ only in host importance.

Reproduce with `python run_generalization.py`.

Report the **seed**, **number of training steps** and **evaluation episodes** with every result.

---

## **Roadmap**

- [x] Retrain MLP agent on the fixed environment
- [x] Compare against do-nothing and rule-based baselines over several seeds
- [x] Per-host action scoring in the GNN
- [x] Attackers with several routes and tricks, and new designs
- [ ] Train Argus against the attacks Wraith invents
- [x] Browser game with replay and playable mode
- [x] Browser game on new random networks
- [x] Teach the many-networks GNN to react, using demonstrations
- [ ] Curriculum learning that keeps its weights across topologies
- [ ] Multi-agent training (learning Red and Blue together)
- [ ] MITRE ATT&CK mapping for actions

---

## **License**

MIT License. See `LICENSE` for details.

---

**Author:** Ariba | Built for learning and experimentation in autonomous cyber defence.
