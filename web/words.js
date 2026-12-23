// Everything the game says: Wraith's steps, clues, tips and what each event means.
// Text about the defender's side uses only what the defender could see.
"use strict";

const HOST_NAMES = ["Internet", "Firewall", "Workstation", "Server", "Database"];
const ROUTE_NAMES = { "0-1-3-4": "Front Door", "0-2-3-4": "Phish", "0-1-2-3-4": "Long March", "0-2-1-3-4": "Double Back" };
const [, FIREWALL, WORKSTATION, SERVER, DATABASE] = HOST_NAMES.keys();

// How Wraith gets from one machine to the next, with its MITRE ATT&CK technique
const STEPS = {
  "0-1": ["breaks in through an unpatched login page", "T1190"],
  "0-2": ["tricks someone into opening a fake email", "T1566"],
  "1-2": ["slips from the firewall to a staff computer", "T1021"],
  "2-1": ["uses staff access to take over the firewall", "T1021"],
  "1-3": ["logs in to the server with a stolen password", "T1078"],
  "2-3": ["finds the server password saved on the computer", "T1552"],
  "3-4": ["copies out the customer records", "T1005"],
};

const the = (host) => (host === 0 ? "the internet" : `the ${HOST_NAMES[host].toLowerCase()}`);
const capital = (text) => text[0].toUpperCase() + text.slice(1);
const times = (count) => (count === 1 ? "once" : count === 2 ? "twice" : `${count} times`);
const plural = (count, word) => `${count} ${word}${count === 1 ? "" : "s"}`;
const listed = (items) =>
  (items.length < 2 ? items.join("") : `${items.slice(0, -1).join(", ")} and ${items[items.length - 1]}`);

const attackName = ({ route, tricks }) =>
  [...tricks.map((trick) => TRICK_TEXT[trick].word), ROUTE_NAMES[route.join("-")]].join(" ");
const attackLevel = ({ tricks }) => 1 + tricks.length;
const routeText = (route) => route.map((host) => HOST_NAMES[host]).join(" \u2192 ");

/** Steps left on the shortest way to the database. */
const stepsLeft = (host) => [3, 2, 2, 1, 0][host];
const distance = (host) => `${plural(stepsLeft(host), "step")} from the database`;

/**
 * What one event means, as [who, sentence], or null if the defender could not know it.
 * @param you  true when the player defends, so it says "You wait" and not "Argus waits"
 */
function eventText(event, game, reveal, you) {
  const who = you ? "You" : "Argus";
  const s = you ? "" : "s"; // Verb ending
  const on = event.host === undefined ? "" : the(event.host);
  switch (event.type) {
    case "wait": return ["argus", `${who} wait${s} and listen${s}.`];
    case "restored": return ["argus", `${capital(on)} is clean and back online.`];
    case "spotted": return ["alarm", event.by === "decoy"
      ? `A decoy rang! Wraith opened the fake file on ${on}.`
      : `Monitoring caught Wraith on ${on}.`];
    case "reconnected": return ["alarm", `${capital(on)} is back online, but not thanks to ${you ? "you" : who}. Wraith broke the isolation.`];
    case "action": return ["argus", {
      MONITOR: `${who} start${s} watching ${on}. It's checked every turn from now on.`,
      SCAN: event.hit ? `${who} scan${s} ${on} and find${s} an intruder.` : `${who} scan${s} ${on} and find${s} nothing.`,
      DECOY: `${who} plant${s} a fake file on ${on}. If Wraith opens it, it rings.`,
      KILL: event.hit ? `${who} strike${s} and throw${s} Wraith off ${on}.` : `${who} strike${s} on ${on}, but hit${s} nothing.`,
      ISOLATE: `${who} cut${s} ${on} off. Nothing gets in or out.`,
      RESTORE: `${who} start${s} restoring ${on} from a backup.`,
    }[event.name]];
    case "moved": {
      const [how] = STEPS[`${event.from}-${event.to}`];
      if (event.to === game.crown) return ["wraith", `Wraith ${how}. The database is lost.`];
      return reveal ? ["wraith", `Wraith ${how}. It's now ${distance(event.to)}.`] : null;
    }
    case "blocked": return reveal ? ["wraith", "Wraith tries to move, but the isolation holds."] : null;
    case "sidestepped": return reveal ? ["wraith", `Wraith spots the decoy on ${on} and leaves it alone.`] : null;
    case "rerouted": return reveal ? ["wraith", `Wraith changes its plan: ${routeText(game.route)}.`] : null;
    case "evicted": return reveal ? ["wraith", `Wraith is pushed back to ${the(event.to)}.`] : null;
    default: return null;
  }
}

/** Add clues from the turn just played. `clues` maps a trick to the sentence that hints at it. */
function gatherClues(clues, game, events) {
  const spotted = events.filter((event) => event.type === "spotted");
  const byMonitor = new Set(spotted.filter((event) => event.by === "monitor").map((event) => event.host));
  game.evidence.hosts.forEach((memory, host) => {
    if (host === game.entry) return;
    const justFound = memory.lastFound === game.turn;
    if (memory.bypassed) clues.set("decoy_wise", `It was on ${the(host)}, but the decoy there never rang.`);
    if (memory.misses >= 2) clues.set("rooted", `Kill has missed ${times(memory.misses)} on ${the(host)}.`);
    if (memory.brokenOut) clues.set("breakout", `${capital(the(host))} came back online by itself.`);
    if (justFound && memory.lastFound - memory.lastCleaned <= 1) {
      clues.set("backdoor", `It was thrown off ${the(host)} and came straight back.`);
    }
    // Others need at least two turns for every step
    if (justFound && game.turn < 2 * (3 - stepsLeft(host))) {
      clues.set("fast", `It was already on ${the(host)} by turn ${game.turn}.`);
    }
    // Wraith can't leave a machine that was cut off, unless it plans a new way in.
    // A fresh cut proves nothing: it may have slipped away just before
    const escaped = game.evidence.hosts.findIndex((other, from) =>
      from !== host && from !== game.entry && other.found > 0
      && game.turn - game.cutOffAt[from] >= 3 && game.availability[from] === ISOLATED
      && stepsLeft(host) >= stepsLeft(from));
    if (justFound && memory.found === 1 && escaped > 0) {
      clues.set("rerouting", `${capital(the(escaped))} was cut off, but it turned up on ${the(host)}.`);
    }
  });
  for (const { host, by } of spotted) {
    if (by === "decoy" && game.monitored[host] && !byMonitor.has(host)) {
      clues.set("disguised", `A decoy rang on ${the(host)}, but monitoring there saw nothing.`);
    }
  }
}

/** What the defender knows about one machine. */
function knownFacts(game, host) {
  const memory = game.evidence.hosts[host];
  const facts = [];
  if (host !== game.entry && game.seenCompromised[host]) facts.push("Wraith was spotted here");
  if (memory.misses) facts.push(`Kill has missed ${times(memory.misses)} here`);
  if (memory.found > 1) facts.push(`Wraith has been found here ${times(memory.found)}`);
  if (memory.brokenOut) facts.push("Wraith has broken isolation here");
  if (game.availability[host] === ISOLATED) facts.push("it's cut off");
  if (game.decoyShown[host]) facts.push("a decoy is ready here");
  if (game.monitored[host]) facts.push("it's being monitored");
  if (facts.length === 0) facts.push(host === SERVER ? "every path to the database goes through here" : "nothing is guarding it yet");
  return `${capital(listed(facts))}.`;
}

/** One line on where Wraith is, or was last seen. */
function wraithStatus(game, reveal, suspected) {
  if (reveal) {
    if (game.redHost === game.crown) return "It has the database.";
    if (game.redHost === game.entry) return "Outside, looking for a way in.";
    const held = game.availability[game.redHost] === ISOLATED ? "Held on" : "On";
    return `${held} ${the(game.redHost)}, ${distance(game.redHost)}.`;
  }
  return suspected === null ? "Out of sight. It could be anywhere." : `Spotted on ${the(suspected)}, ${distance(suspected)}.`;
}

function defenceStatus(game) {
  const count = (test) => game.availability.filter((_, host) => test(host)).length;
  const watched = count((h) => game.monitored[h] && game.availability[h] !== ISOLATED);
  const decoys = count((h) => game.decoyShown[h]);
  const offline = count((h) => game.availability[h] !== ONLINE);
  return `${plural(watched, "machine")} monitored, ${plural(decoys, "decoy")} ready, `
    + `${offline === 0 ? "everything online" : `${offline} offline`}.`;
}

/** Advice for the player, from what they can see. */
function tip(game, suspected) {
  if (suspected !== null) {
    const memory = game.evidence.hosts[suspected];
    const place = the(suspected);
    if (game.availability[suspected] === ISOLATED) return `Wraith is held on ${place}. Restore cleans it in 5 turns, or just keep watch.`;
    if (game.availability[suspected] === RESTORING) return `${capital(place)} is being cleaned, but Wraith can still move on. Guard the next machine.`;
    if (suspected === SERVER) return "Wraith is next to the database! Isolate the Server now.";
    if (memory.misses >= 2) return `Kill isn't working on ${place}. Isolate it instead.`;
    if (memory.found >= 3) return `Wraith keeps coming back to ${place}. Isolate it instead of killing again.`;
    return `Wraith is on ${place}. Kill throws it back 7 times in 10. Isolate holds it, but costs points.`;
  }
  const guarded = (host) => game.decoyShown[host] || game.monitored[host] || game.availability[host] !== ONLINE;
  const open = [FIREWALL, WORKSTATION].filter((host) => !guarded(host));
  if (open.length === 2) return "Wraith gets in through the Firewall or the Workstation. Start by putting a Decoy on one.";
  if (open.length === 1) return `Nothing is guarding ${the(open[0])}. Put a Decoy or Monitor on it.`;
  if (!guarded(SERVER)) return "Some attacks ignore decoys. Monitor the Server as a last line of defence.";
  return "You're well covered. Wait, or Scan a machine you're unsure about.";
}

/** Why an action can't be used on this machine, or "" if it can. */
function whyNot(game, kind, host) {
  if (game.isLegal(kind, host)) return "";
  if (game.availability[host] === ISOLATED) return "It's cut off. Only Restore works now.";
  return host === game.crown ? "The business needs the database online." : "The internet isn't yours to clean.";
}
