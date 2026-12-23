// The game's rules. This mirrors env/network.py; tests/test_web_game.py replays Python
// episodes through this file and checks every turn. It never touches the page.
"use strict";

const ACTIONS = ["MONITOR", "SCAN", "DECOY", "KILL", "ISOLATE", "RESTORE"];
const ONLINE = 0;
const ISOLATED = 1;
const RESTORING = 2;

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
function diceForShift(shift, routes) {
  const red = seededRandom(shift * 2 + 1);
  const blue = seededRandom(shift * 2 + 2);
  const wait = () => 2 + Math.floor(red() * 2);
  return { route: routes[Math.floor(red() * routes.length)], wait, roll: blue };
}

class Game {
  /**
   * @param data  exported by scripts/export_web_data.py: hosts, routes, reward, chances
   * @param dice  {route, wait(), roll()}
   */
  constructor(data, dice) {
    this.data = data;
    this.dice = dice;
    this.n = data.hosts.length;
    this.entry = dice.route[0];
    this.crown = dice.route[dice.route.length - 1];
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

    // What Blue sees
    this.seenCompromised = this.compromised.slice();
    this.alert = this.perHost(0);
    this.alert[this.entry] = 1;
    this.decoyShown = this.perHost(false);
    this.decoyListening = this.perHost(false);
    this.monitored = this.perHost(false);

    this.detected = new Set(); // Compromises already rewarded
    this.restoreBilled = new Set();
  }

  perHost(value) {
    return new Array(this.n).fill(value);
  }

  get redHost() {
    return this.dice.route[this.position];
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
    const turnScore = { value: 0 };

    this.actBlue(action, events, turnScore);
    this.tickRestores(events);
    this.actRed(events);
    this.updateSight(events);
    this.scoreTurn(action, before, turnScore);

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
      if (infected && roll < chances.monitor) this.pendingDetections.push(["monitor", host]);
      falseAlarm = !infected && roll < chances.falseAlarm;
      this.monitored[host] = true;
    } else if (name === "SCAN") {
      const roll = this.dice.roll();
      if (infected && roll < chances.scan) {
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
      else if (this.dice.roll() < chances.kill) {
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
      this.nextMove = this.turn + this.dice.wait();
      events.push({ type: "evicted", from, to: this.redHost });
      return;
    }
    if (this.turn < this.nextMove) return;
    this.nextMove = this.turn + this.dice.wait();

    const to = this.dice.route[this.position + 1];
    const trapped = this.position > 0 && this.availability[from] === ISOLATED;
    if (trapped || this.availability[to] === ISOLATED) {
      this.contained = true;
      events.push({ type: "blocked", from, to });
      return;
    }
    this.compromised[to] = true;
    this.position += 1;
    events.push({ type: "moved", from, to });
  }

  updateSight(events) {
    const { chances } = this.data;
    for (let host = 0; host < this.n; host++) {
      const infected = this.compromised[host];
      const known = this.seenCompromised[host];
      if (this.monitored[host]) {
        if (infected) {
          if (this.dice.roll() < chances.monitor) {
            this.seenCompromised[host] = true;
            this.alert[host] = Math.min(3, this.alert[host] + 1);
            if (!known) events.push({ type: "spotted", host, by: "monitor" });
          }
        } else if (known) {
          this.seenCompromised[host] = false;
          this.alert[host] = 0;
        }
      }
      if (this.decoyListening[host] && infected && this.dice.roll() < chances.decoy) {
        this.seenCompromised[host] = true;
        this.alert[host] = 3;
        this.decoyListening[host] = false;
        events.push({ type: "spotted", host, by: "decoy" });
      }
    }
    for (let host = 0; host < this.n; host++) {
      if (!this.decoyArmed[host] || !this.compromised[host]) continue;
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
}

if (typeof module !== "undefined") {
  module.exports = { ACTIONS, ISOLATED, ONLINE, RESTORING, Game, diceForShift, seededRandom };
}
