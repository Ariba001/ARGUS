# Environment Contract — ARGUS Network Defence Env v0.1

## Network Topology

5 hosts arranged in 2 subnets:

```
Subnet 0 (DMZ):
  [0] Internet    — entry point, always exposed
  [1] Firewall    — gateway between subnets

Subnet 1 (Internal):
  [2] Workstation
  [3] Server
  [4] DB           — Red's target (high-value asset)
```

### Adjacency (undirected for Blue visibility; Red traverses directed edges)
```
Internet(0) ─── Firewall(1)
Firewall(1) ─── Workstation(2)
Firewall(1) ─── Server(3)
Server(3)   ─── DB(4)
```

Red can only move along directed edges following the attack path defined
in `env/red_scripted.py`.

## Host State (per host)

| Field       | Type   | Values                                           |
|-------------|--------|--------------------------------------------------|
| compromised | int    | 0 = clean, 1 = compromised                       |
| isolated    | int    | 0 = active, 1 = isolated (cannot be traversed)   |

## Observation Space

Flat vector of length `num_hosts * 2 = 10`:
```
[compromised_0, isolated_0, compromised_1, isolated_1, ..., compromised_4, isolated_4]
```
All values in {0, 1}. dtype = np.int32.

Blue has **full observability** of compromise and isolation status
(POMDP partial-observability deferred to later milestones).

## Action Space

`Discrete(1 + num_hosts + num_hosts)` = `Discrete(11)`

| Index | Action          | Effect                                          |
|-------|-----------------|--------------------------------------------------|
| 0     | NoOp            | Do nothing                                       |
| 1-5   | Scan(node i-1)  | No effect on state; placeholder for future use   |
| 6-10  | Isolate(node i-6)| Set host `i-6` isolated=1; blocks Red traversal |

## Red Attacker (scripted, deterministic)

Red follows a **fixed attack path**: `0 → 1 → 2 → 3 → 4`

Each step, Red attempts to compromise the next host on the path.
- If the next host is **isolated**, Red is **blocked** and stays put.
- If the next host is **not isolated**, Red compromises it.
- Red starts with host 0 already compromised at reset.

Red takes exactly one action per environment step, **after** Blue acts.

## Reward

| Event                          | Reward |
|--------------------------------|--------|
| Each step (time penalty)       | -1     |
| DB (host 4) compromised       | -50    |
| Episode ends without DB hit   | +20    |

## Episode Termination

- **Max steps**: 10 (configurable via `max_steps` kwarg)
- **Terminal on DB compromise**: episode ends immediately when host 4
  is compromised.

## Determinism

All randomness flows through `np.random.Generator(seed)`.
Same seed ⟹ identical episode trajectory.

## Reset

- All hosts set to `compromised=0, isolated=0`.
- Host 0 is then set to `compromised=1` (Red's foothold).
- Red's position resets to host 0.
