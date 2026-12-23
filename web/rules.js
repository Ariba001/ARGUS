// The game's rules. This mirrors env/network.py; tests/test_web_game.py replays Python
// episodes through this file and checks every turn. It never touches the page.
"use strict";

const ACTIONS = ["MONITOR", "SCAN", "DECOY", "KILL", "ISOLATE", "RESTORE"];
const ONLINE = 0;
const ISOLATED = 1;
const RESTORING = 2;

/** The game data for one map: `data.hosts`, `data.adjacency` and so on are that map's. */
const onMap = (data, map) => ({ ...data, ...map });

/** A small seeded random generator (mulberry32), so a shift number replays the same attack. */
function seededRandom(seed) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** The dice for one shift: Red's come from their own stream, so Blue cannot disturb them. */
function diceForShift(shift, attack) {
  const red = seededRandom(shift * 2 + 1);
  const blue = seededRandom(shift * 2 + 2);
  const shortest = attack.tricks.includes("fast") ? 1 : 2;
  return { wait: () => shortest + Math.floor(red() * 2), roll: blue };
}

/** What the defender remembers about each machine, from its own observations only. */
class Evidence {
  constructor(hosts, maxSteps) {
    this.maxSteps = maxSteps;
    this.turn = 0;
    this.hosts = Array.from({ length: hosts }, () => ({
      misses: 0, found: 0, tripped: 0, bypassed: 0, brokenOut: 0,
      lastFound: -Infinity, lastCleaned: -Infinity,
    }));
  }

  /** Compare what was seen before and after an action; each entry comes from Game.seen(). */
  update(before, action, after) {
    this.turn += 1;
    this.hosts.forEach((memory, host) => {
      const [wasInfected, wasReachable, , hadDecoy] = before[host];
      const [infected, reachable, , hasDecoy] = after[host];
      if (!wasInfected && infected) {
        memory.found += 1;
        memory.lastFound = this.turn;
        if (hadDecoy && hasDecoy) memory.bypassed = 1;
      }
      if (hadDecoy && !hasDecoy) memory.tripped += 1;
      // A restore passes through "restoring", so only Wraith reconnects a machine directly
      if (wasReachable === ISOLATED && reachable === ONLINE) memory.brokenOut += 1;
      if (action && ACTIONS[action.kind] === "KILL" && action.host === host && wasInfected) {
        if (infected) memory.misses += 1;
        else memory.lastCleaned = this.turn;
      }
    });
  }

  features(host) {
    const count = (value) => Math.min(value, 4) / 4;
    const age = (turn) => Math.min((this.turn - turn) / this.maxSteps, 1);
    const m = this.hosts[host];
    return [
      count(m.misses), count(m.found), age(m.lastFound), age(m.lastCleaned), m.bypassed, count(m.tripped),
      count(m.brokenOut),
    ];
  }
}

class Game {
  /**
   * @param data    onMap(...): hosts, adjacency, routes, reward, chances
   * @param attack  {route, tricks}, see designer.js
   * @param dice    {wait(), roll()}
   */
  constructor(data, attack, dice) {
    this.data = data;
    this.attack = attack;
    this.dice = dice;
    this.route = attack.route; // Changes if a rerouting attacker is blocked
    this.n = data.hosts.length;
    this.entry = attack.route[0];
    this.crown = attack.route[attack.route.length - 1];
    this.turn = 0;
    this.score = 0;
    this.over = false;
    this.won = false;

    // The truth
    this.compromised = this.perHost(false);
    this.compromised[this.entry] = true;
    this.availability = this.perHost(ONLINE);
    this.decoyArmed = this.perHost(false);
    this.restoreTicks = this.perHost(0);
    this.position = 0; // Index into Red's route
    this.nextMove = dice.wait();
    this.contained = false;
    this.timesBlocked = 0;
    this.cutOffAt = Array(this.n).fill(Infinity); // Turn each machine was last isolated
    // A disguise makes monitoring and scans less likely to notice anything
    this.sharpness = this.has("disguised") ? data.chances.disguised : 1;

    // What Blue sees
    this.seenCompromised = this.compromised.slice();
    this.alert = this.perHost(0);
    this.alert[this.entry] = 1;
    this.decoyShown = this.perHost(false);
    this.decoyListening = this.perHost(false);
    this.monitored = this.perHost(false);

    this.detected = new Set(); // Compromises already rewarded
    this.restoreBilled = new Set();
    this.evidence = new Evidence(this.n, data.maxSteps);
  }

  has(trick) {
    return this.attack.tricks.includes(trick);
  }

  perHost(value) {
    return new Array(this.n).fill(value);
  }

  get redHost() {
    return this.route[this.position];
  }

  /** Is this action allowed? Kind is an index into ACTIONS. */
  isLegal(kind, host) {
    const name = ACTIONS[kind];
    if (name === "ISOLATE" && host === this.crown) return false;
    if ((name === "KILL" || name === "RESTORE") && host === this.entry) return false;
    return name === "RESTORE" || this.availability[host] !== ISOLATED;
  }

  /** Play one turn. Pass null to wait. Returns what happened, in order. */
  step(action) {
    if (this.over) throw new Error("The shift is over");
    if (action && !this.isLegal(action.kind, action.host)) throw new Error("Illegal action");
    this.turn += 1;
    const events = [];
    const before = this.availability.slice();
    const seenBefore = this.view();
    const turnScore = { value: 0 };

    this.actBlue(action, events, turnScore);
    this.tickRestores(events);
    this.actRed(events);
    this.updateSight(events);
    this.scoreTurn(action, before, turnScore);
    this.evidence.update(seenBefore, action, this.view());

    if (this.compromised[this.crown]) this.over = true;
    else if (this.turn >= this.data.maxSteps) this.over = this.won = true;
    if (this.over) {
      const r = this.data.reward;
      if (this.won) turnScore.value += r.surviveBonus + (this.contained ? r.containedBonus : 0);
      else turnScore.value += r.crownLost;
      events.push({ type: "end", won: this.won });
    }
    this.score += turnScore.value;
    this.lastReward = turnScore.value;
    return events;
  }

  actBlue(action, events, turnScore) {
    const { reward, chances } = this.data;
    this.pendingDetections = [];
    if (!action) {
      events.push({ type: "wait" });
      return;
    }
    const { kind, host } = action;
    const name = ACTIONS[kind];
    const infected = this.compromised[host];
    const event = { type: "action", name, host, hit: false };
    events.push(event);
    let falseAlarm = false;

    if (name === "MONITOR") {
      const roll = this.dice.roll();
      if (infected && roll < chances.monitor * this.sharpness) this.pendingDetections.push(["monitor", host]);
      falseAlarm = !infected && roll < chances.falseAlarm;
      this.monitored[host] = true;
    } else if (name === "SCAN") {
      const roll = this.dice.roll();
      if (infected && roll < chances.scan * this.sharpness) {
        this.dice.roll(); // Python also rolls a confidence value here
        this.pendingDetections.push(["scan", host]);
        this.seenCompromised[host] = true;
        this.alert[host] = 2;
        event.hit = true;
      } else if (!infected && roll < chances.falseAlarm) {
        falseAlarm = true;
        this.seenCompromised[host] = true;
        this.alert[host] = 1;
        event.hit = true; // Looks just like a real find
      }
    } else if (name === "DECOY") {
      this.decoyShown[host] = this.decoyListening[host] = this.decoyArmed[host] = true;
    } else if (name === "KILL") {
      if (!infected) falseAlarm = true;
      else if (this.dice.roll() < (this.has("rooted") ? 0 : chances.kill)) {
        event.hit = true;
        this.compromised[host] = this.seenCompromised[host] = false;
        this.alert[host] = 0;
        turnScore.value += reward.kill;
      } else {
        this.dice.roll(); // Python also rolls for an escalation that has no effect
      }
    } else if (name === "ISOLATE") {
      this.restoreTicks[host] = 0;
      this.availability[host] = ISOLATED;
      this.cutOffAt[host] = this.turn;
      if (infected) turnScore.value += reward.containment;
    } else if (name === "RESTORE") {
      this.restoreTicks[host] = chances.restoreTurns;
      this.availability[host] = RESTORING;
    }
    if (falseAlarm) turnScore.value += reward.falseAlarm;
  }

  tickRestores(events) {
    for (let host = 0; host < this.n; host++) {
      if (this.restoreTicks[host] === 0) continue;
      this.restoreTicks[host] -= 1;
      if (this.restoreTicks[host] > 0) continue;
      this.compromised[host] = this.seenCompromised[host] = false;
      this.alert[host] = 0;
      this.availability[host] = ONLINE;
      events.push({ type: "restored", host });
    }
  }

  actRed(events) {
    const from = this.redHost;
    if (this.position > 0 && !this.compromised[from]) {
      while (this.position > 0 && !this.compromised[this.redHost]) this.position -= 1;
      this.nextMove = this.turn + (this.has("backdoor") ? 1 : this.dice.wait());
      events.push({ type: "evicted", from, to: this.redHost });
      return;
    }
    if (this.turn < this.nextMove) return;
    this.nextMove = this.turn + this.dice.wait();

    const to = this.route[this.position + 1];
    const trapped = this.position > 0 && this.availability[from] === ISOLATED;
    if (trapped || this.availability[to] === ISOLATED) {
      this.contained = true;
      events.push({ type: "blocked", from, to });
      if (this.has("rerouting")) this.reroute(events);
      else if (this.has("breakout")) this.breakOut(trapped ? from : to, events);
      return;
    }
    this.compromised[to] = true;
    this.position += 1;
    events.push({ type: "moved", from, to });
    if (this.has("decoy_wise") && this.decoyArmed[to]) events.push({ type: "sidestepped", host: to });
  }

  /** Isolation holds for a few attempts, then Wraith reconnects the machine. */
  breakOut(host, events) {
    this.timesBlocked += 1;
    if (this.timesBlocked < this.data.chances.holds) return;
    this.timesBlocked = 0;
    this.availability[host] = ONLINE;
    events.push({ type: "reconnected", host });
  }

  /** Continue from here along an open route, or start again from the entry point. */
  reroute(events) {
    const from = this.redHost;
    const isOpen = (host) => host === this.entry || this.availability[host] !== ISOLATED;
    for (const start of [from, this.entry]) {
      for (const route of this.data.routes) {
        const at = route.indexOf(start);
        if (at < 0 || !route.slice(at).every(isOpen)) continue;
        this.route = route;
        this.position = at;
        events.push({ type: "rerouted", from, to: start });
        return;
      }
    }
  }

  updateSight(events) {
    const { chances } = this.data;
    for (let host = 0; host < this.n; host++) {
      const infected = this.compromised[host];
      const known = this.seenCompromised[host];
      if (this.monitored[host]) {
        if (infected) {
          if (this.dice.roll() < chances.monitor * this.sharpness) {
            this.seenCompromised[host] = true;
            this.alert[host] = Math.min(3, this.alert[host] + 1);
            if (!known) events.push({ type: "spotted", host, by: "monitor" });
          }
        } else if (known) {
          this.seenCompromised[host] = false;
          this.alert[host] = 0;
        }
      }
      if (this.decoyListening[host] && !this.has("decoy_wise") && infected && this.dice.roll() < chances.decoy) {
        this.seenCompromised[host] = true;
        this.alert[host] = 3;
        this.decoyListening[host] = false;
        events.push({ type: "spotted", host, by: "decoy" });
      }
    }
    for (let host = 0; host < this.n; host++) {
      if (!this.decoyArmed[host] || !this.compromised[host] || this.has("decoy_wise")) continue;
      this.decoyArmed[host] = this.decoyShown[host] = false;
      this.pendingDetections.push(["decoy", host]);
    }
  }

  scoreTurn(action, before, turnScore) {
    const r = this.data.reward;
    for (const [how, host] of this.pendingDetections) {
      if (this.detected.has(host)) continue;
      this.detected.add(host);
      turnScore.value += r.detection[how];
    }
    for (let host = 0; host < this.n; host++) {
      const value = this.data.hosts[host].criticality;
      const infected = this.compromised[host];
      const state = this.availability[host];
      if (infected && value >= r.criticalFrom) turnScore.value += r.criticalLost;
      if (!infected) this.detected.delete(host);

      if (state === ONLINE) turnScore.value += r.online * value;
      else turnScore.value += state === ISOLATED ? r.isolated : r.restoring;
      if (state === ISOLATED && !infected) {
        turnScore.value += value <= r.lowRiskUpTo ? r.needlessIsolationLowRisk : r.needlessIsolation;
      }

      if (this.restoreBilled.has(host)) {
        turnScore.value += r.restoreDowntime * value;
        if (state !== RESTORING) this.restoreBilled.delete(host);
      }
      if (before[host] === RESTORING && state === ONLINE && !infected) turnScore.value += r.restoreDone;
      if (before[host] === RESTORING && state === ISOLATED) turnScore.value += r.restoreBroken;
    }
    turnScore.value += action ? r.cost[ACTIONS[action.kind]] : r.cost.WAIT;
    if (action && ACTIONS[action.kind] === "RESTORE") this.restoreBilled.add(action.host);
  }

  /** The defender's view of one host, as the four numbers Python uses. */
  seen(host) {
    return [
      this.seenCompromised[host] ? 1 : 0,
      this.availability[host],
      this.alert[host],
      this.decoyShown[host] ? 1 : 0,
    ];
  }

  view() {
    return this.availability.map((_, host) => this.seen(host));
  }
}

if (typeof module !== "undefined") {
  module.exports = { ACTIONS, Evidence, ISOLATED, ONLINE, RESTORING, Game, diceForShift, onMap, seededRandom };
}
