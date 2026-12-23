// Runs the page: takes the player's or the AI's moves, plays them, shows the result.
"use strict";

const $ = (id) => document.getElementById(id);
const brain = new Brain(GAME_DATA);
const stage = new Stage($("canvas"), GAME_DATA.adjacency);
const percent = (chance) => `${Math.round(chance * 100)}%`;
const { chances } = GAME_DATA;
const ACTION_TEXT = {
  MONITOR: ["Monitor", `Watch it every turn. ${percent(chances.monitor)} to spot Wraith.`],
  SCAN: ["Scan", `Check once. ${percent(chances.scan)} to find Wraith, ${percent(chances.falseAlarm)} false alarm.`],
  DECOY: ["Decoy", `A fake file. ${percent(chances.decoy)} to raise the alarm when Wraith arrives.`],
  KILL: ["Kill", `${percent(chances.kill)} to throw Wraith back, if it's there.`],
  ISOLATE: ["Isolate", "Cut it off. Nothing gets in or out."],
  RESTORE: ["Restore", `Clean and reconnected after ${chances.restoreTurns} turns.`],
};
const KEYS = ["q", "w", "e", "r", "t", "y"];

const ROUTES = findRoutes(GAME_DATA.adjacency, 0, GAME_DATA.hosts.length - 1);
const DESIGNS = designAttacks(ROUTES);
const ROUTE_NAMES = { "0-1-3-4": "Front Door", "0-2-3-4": "Phish", "0-1-2-3-4": "Long March", "0-2-1-3-4": "Double Back" };
const STARTING_ATTACKS = [
  [[0, 1, 3, 4], []], [[0, 2, 3, 4], []], [[0, 1, 2, 3, 4], []], [[0, 1, 3, 4], ["fast"]],
  [[0, 2, 3, 4], ["decoy_wise"]], [[0, 1, 2, 3, 4], ["rooted"]], [[0, 1, 3, 4], ["rerouting"]],
];
const STORAGE = "argus-attacks";

// mode: "play" (you), "watch" (the AI) or "replay" (your finished shift, shown again)
let run = { id: 0 };
let selected = null;
let soundOn = true;
let audio = null;

const label = (host) => PLACES[host].label;
const describe = (action) =>
  action ? `${ACTION_TEXT[ACTIONS[action.kind]][0]} ${label(action.host).toLowerCase()}` : "Wait";

// ---- Attacks -------------------------------------------------------------- //

const attackName = ({ route, tricks }) =>
  [...tricks.map((trick) => TRICK_TEXT[trick].word), ROUTE_NAMES[route.join("-")]].join(" ");
const routeText = (route) => route.map(label).join(" \u2192 ");

/** Attacks seen so far: {attack, origin, stolen, tries}. Kept between visits. */
function loadLibrary() {
  try {
    const saved = JSON.parse(localStorage.getItem(STORAGE));
    const known = new Set(DESIGNS.map(attackKey));
    if (Array.isArray(saved) && saved.length > 0 && saved.every((e) => known.has(attackKey(e.attack)))) return saved;
  } catch { /* Storage blocked or damaged: start fresh */ }
  return STARTING_ATTACKS.map(([route, tricks]) => ({ attack: { route, tricks }, origin: "known", stolen: 0, tries: 0 }));
}

let library = loadLibrary();
const findEntry = (attack) => library.find((entry) => attackKey(entry.attack) === attackKey(attack));

function recordResult(attack, origin, stolen) {
  if (!findEntry(attack)) library.push({ attack, origin, stolen: 0, tries: 0 });
  const entry = findEntry(attack);
  entry.tries += 1;
  entry.stolen += stolen ? 1 : 0;
  try { localStorage.setItem(STORAGE, JSON.stringify(library)); } catch { /* Not kept */ }
}

/** Wraith's choice for the next shift: half the time something new, once it has a result to build on. */
function chooseAttack() {
  if (library.some((entry) => entry.tries > 0) && Math.random() < 0.5) {
    const idea = inventAttack(library, ROUTES, (attack, i) => aiResult(90000 + i, attack));
    if (idea) return { attack: idea.attack, origin: "wraith", parent: idea.parent };
  }
  const { attack, origin } = library[Math.floor(Math.random() * library.length)];
  return { attack, origin };
}

function showAttacks(guess) {
  const { game, plan } = run;
  const told = run.reveal || game.over;
  const watching = run.mode === "watch";
  const chances = guess && brain.attackChances(game, DESIGNS);
  const chanceOf = (attack) => (chances ? chances[DESIGNS.findIndex((d) => attackKey(d) === attackKey(attack))] : 0);
  const actual = attackKey(plan.attack);
  const rows = library.map((entry) => ({
    key: attackKey(entry.attack),
    name: attackName(entry.attack),
    detail: [routeText(entry.attack.route.slice(1, -1)), ...entry.attack.tricks.map((t) => TRICK_TEXT[t].does)].join("; "),
    record: entry.tries ? `Stopped ${entry.tries - entry.stolen} of ${entry.tries}` : "",
    origin: { known: "", wraith: "Invented by Wraith", you: "Designed by you" }[entry.origin],
    chance: chanceOf(entry.attack),
  }));
  const listed = rows.reduce((sum, row) => sum + row.chance, 0);
  rows.push({
    key: rows.some((row) => row.key === actual) ? "" : actual,
    name: "Something new", detail: "An attack not seen before", record: "", origin: "", chance: chances ? 1 - listed : 0,
  });
  $("attacks-hint").textContent = watching ? "Bars show which one Argus suspects."
    : run.mode === "play" && !game.over ? "One of these is under way. Which?" : "The one used is marked.";
  $("attacks").replaceChildren(...rows.map((row) => {
    const item = document.createElement("li");
    const isActual = told && row.key === actual;
    item.className = isActual ? "actual" : "";
    const add = (tag, text, className = "") => {
      const element = document.createElement(tag);
      element.textContent = text;
      element.className = className;
      item.append(element);
      return element;
    };
    add("b", row.name);
    add("span", watching ? percent(row.chance) : "", "odds");
    add("small", row.detail);
    const notes = [isActual && "This is the one", row.origin, row.record].filter(Boolean).join(". ");
    if (notes) add("small", notes);
    if (watching) {
      const fill = document.createElement("i");
      fill.style.width = `${row.chance * 100}%`;
      add("div", "", "meter").append(fill);
    }
    return item;
  }));
}

function showSuspects() {
  const { tricks } = brain.suspicions(run.game);
  const likely = GAME_DATA.tricks.filter((_, i) => tricks[i] > 0.5).map((trick) => TRICK_TEXT[trick].does);
  $("suspects").textContent = likely.length ? `Suspects an attack that ${likely.join(" and ")}.` : "No tricks suspected.";
}

// ---- Sound ---------------------------------------------------------------- //

function tone(from, to, ms, type = "sine", volume = 0.09) {
  if (!soundOn) return;
  audio ??= new AudioContext();
  const oscillator = audio.createOscillator();
  const gain = audio.createGain();
  const end = audio.currentTime + ms / 1000;
  oscillator.type = type;
  oscillator.frequency.setValueAtTime(from, audio.currentTime);
  oscillator.frequency.exponentialRampToValueAtTime(to, end);
  gain.gain.setValueAtTime(volume, audio.currentTime);
  gain.gain.exponentialRampToValueAtTime(0.0001, end);
  oscillator.connect(gain).connect(audio.destination);
  oscillator.start();
  oscillator.stop(end);
}

function playSound(event) {
  if (event.type === "spotted") tone(880, 1320, 300, "square", 0.05);
  else if (event.type === "restored") tone(440, 880, 350);
  else if (event.type === "end") event.won ? tone(330, 990, 900, "triangle") : tone(220, 40, 1200, "sawtooth");
  else if (event.type === "action") {
    if (event.name === "KILL") tone(900, event.hit ? 120 : 600, 260, "sawtooth", 0.06);
    else if (event.name === "ISOLATE") tone(160, 60, 500, "triangle", 0.14);
    else tone(520, 700, 140);
  } else if (run.reveal && event.type === "moved") tone(140, 70, 320, "sawtooth", 0.07);
}

// ---- Text ----------------------------------------------------------------- //

function logLine(turn, text, side) {
  const item = document.createElement("li");
  item.className = side;
  const when = document.createElement("span");
  when.textContent = turn;
  item.append(when, text);
  $("log").append(item);
  $("log").scrollTop = $("log").scrollHeight;
}

/** One log line per event, leaving out what the defender could not know. */
function eventText(event) {
  const on = event.host === undefined ? "" : label(event.host).toLowerCase();
  switch (event.type) {
    case "wait": return ["Argus waits", "blue"];
    case "restored": return [`The ${on} is clean and back online`, "blue"];
    case "spotted":
      return [event.by === "decoy" ? `Decoy tripped on the ${on}!` : `Monitoring spotted Wraith on the ${on}`, "red"];
    case "action": return [{
      MONITOR: `Now watching the ${on}`,
      SCAN: event.hit ? `Scan: intruder on the ${on}` : `Scan: nothing found on the ${on}`,
      DECOY: `Decoy planted on the ${on}`,
      KILL: event.hit ? `Kill: Wraith thrown off the ${on}` : `Kill on the ${on}: no hit`,
      ISOLATE: `The ${on} is cut off`,
      RESTORE: `Restoring the ${on} from backup`,
    }[event.name], "blue"];
    case "moved": {
      if (event.to === run.game.crown) return ["Wraith steals the database (T1005 Data from Local System)", "red"];
      if (!run.reveal) return null;
      const how = event.from !== run.game.entry ? "T1021 Remote Services"
        : event.to === 2 ? "T1566 Phishing" : "T1190 Exploit Public-Facing Application";
      return [`Wraith takes the ${label(event.to).toLowerCase()} (${how})`, "red"];
    }
    case "blocked": return run.reveal ? ["Wraith tries to move and is blocked", "red"] : null;
    case "sidestepped": return run.reveal ? [`Wraith ignores the decoy on the ${on}`, "red"] : null;
    case "rerouted": return run.reveal ? [`Wraith picks a new path: ${routeText(run.game.route)}`, "red"] : null;
    case "evicted": return run.reveal ? [`Wraith falls back to the ${label(event.to).toLowerCase()}`, "red"] : null;
    default: return null;
  }
}

// ---- Screen --------------------------------------------------------------- //

function refresh() {
  const { game, mode, busy } = run;
  const { maxSteps } = GAME_DATA;
  $("shift-name").textContent = `Shift ${run.shift}`;
  $("turns").setAttribute("aria-label", `Turn ${game.turn} of ${maxSteps}`);
  [...$("turns").children].forEach((pip, i) => {
    pip.className = i < game.turn ? "done" : i === game.turn && !game.over ? "now" : "";
  });
  // The score moves when Wraith does, so showing it live would give Wraith away
  $("score").textContent = run.reveal ? `Score ${Math.round(game.score)}` : `Turn ${game.over ? game.turn : game.turn + 1} of ${maxSteps}`;

  const playing = mode === "play";
  $("play-dock").hidden = !playing;
  $("watch-dock").hidden = playing;
  $("pause").textContent = run.paused ? "Resume" : "Pause";
  $("next").disabled = !run.paused || busy || game.over;

  [...$("hosts").children].forEach((button, host) => {
    button.disabled = !playing;
    button.setAttribute("aria-pressed", String(playing && selected === host));
    const facts = [
      game.seenCompromised[host] && "breached",
      ["", "isolated", "restoring"][game.availability[host]],
      game.decoyShown[host] && "has a decoy",
      game.monitored[host] && "monitored",
    ].filter(Boolean);
    button.setAttribute("aria-label", [label(host), ...facts].join(", "));
  });
  [...$("actions").children].forEach((button, kind) => {
    const isWait = kind === ACTIONS.length;
    button.disabled = busy || game.over || (!isWait && (selected === null || !game.isLegal(kind, selected)));
  });
  $("target").innerHTML = selected === null
    ? "Pick a machine on the map, then choose what to do there."
    : `Acting on: <b>${label(selected)}</b>`;

  $("thoughts").hidden = mode !== "watch";
  if (busy) return; // The panels below change once the turn has played out
  showAttacks(mode === "watch");
  if (mode === "watch") showSuspects();
  if (mode === "watch" && !game.over) showThoughts(brain.choices(game).slice(0, 3));
}

function showThoughts(moves) {
  $("choices").replaceChildren(...moves.map(({ action, chance }) => {
    const item = document.createElement("li");
    const value = document.createElement("b");
    value.textContent = chance < 0.01 ? "<1%" : percent(chance);
    const track = document.createElement("div");
    const fill = document.createElement("i");
    fill.style.width = `${chance * 100}%`;
    track.append(fill);
    item.append(describe(action), value, track);
    return item;
  }));
}

// ---- Playing -------------------------------------------------------------- //

const newGame = (shift, attack) => new Game(GAME_DATA, attack, diceForShift(shift, attack));

/** @param plan {attack, origin, parent}: what Wraith does this shift */
function startRun(mode, shift, plan, recorded = null) {
  $("start").close();
  $("end").close();
  $("design").close();
  clearTimeout(run.timer);
  run = {
    id: run.id + 1, mode, shift, plan, recorded, game: newGame(shift, plan.attack), actions: [],
    reveal: mode === "replay" || (mode === "watch" && $("reveal").checked), paused: false, busy: false,
  };
  if (mode === "replay") $("reveal").checked = true;
  selected = null;
  stage.speed = mode === "play" ? 1.3 : Number($("speed").dataset.speed || 1);
  Object.assign(stage.argus, beside(4, 1), { swing: 0, lift: 0 });
  $("log").replaceChildren();
  logLine("", mode === "watch" ? "Argus takes the shift" : "Something is out there", "blue");
  stage.sync(run.game, run.reveal);
  refresh();
  scheduleTurn();
}

function scheduleTurn() {
  clearTimeout(run.timer);
  if (run.mode === "play" || run.paused || run.busy || run.game.over) return;
  run.timer = setTimeout(automaticTurn, 900 / stage.speed);
}

function automaticTurn() {
  const { mode, game, recorded } = run;
  takeTurn(mode === "replay" ? recorded[game.turn] : brain.choices(game)[0].action);
}

async function takeTurn(action) {
  const current = run;
  if (current.busy || current.game.over) return;
  current.busy = true;
  current.actions.push(action);
  const events = current.game.step(action);
  refresh();
  for (const event of events) {
    const line = eventText(event);
    if (line) logLine(current.game.turn, ...line);
    playSound(event);
    if (event.type === "moved" && event.to === current.game.crown) stage.reveal = true;
    await stage.play(event);
    if (run !== current) return; // Another shift was started meanwhile
  }
  current.busy = false;
  if (current.game.over && current.mode !== "replay") {
    recordResult(current.plan.attack, current.plan.origin, !current.game.won);
  }
  stage.sync(current.game, current.reveal || current.game.over);
  refresh();
  if (current.game.over) finish();
  else scheduleTurn();
}

/** What the AI scores on the same shift, facing the same attacker. */
function aiResult(shift, attack) {
  const game = newGame(shift, attack);
  while (!game.over) game.step(brain.choices(game)[0].action);
  return game;
}

function finish() {
  const { game, mode, shift, plan } = run;
  $("end").classList.toggle("lost", !game.won);
  $("end-title").textContent = game.won ? "The database is safe" : "Wraith got the database";
  const source = {
    known: "", you: ", your own design", wraith: plan.parent ? `, invented from ${attackName(plan.parent)}` : ", one of Wraith's inventions",
  }[plan.origin];
  $("end-story").textContent = `${game.won ? "You held out for" : "It fell on turn"} ${game.turn}${game.won ? " turns" : ""}. `
    .replace("You", mode === "watch" ? "Argus" : "You")
    + `The attack was ${attackName(plan.attack)}${source}: ${routeText(plan.attack.route)}.`;
  $("end-lessons").replaceChildren(...plan.attack.tricks.map((trick) => {
    const item = document.createElement("li");
    item.textContent = `It ${TRICK_TEXT[trick].does}. ${TRICK_TEXT[trick].beat}`;
    return item;
  }));

  const ai = mode === "watch" ? null : aiResult(shift, plan.attack);
  const rows = [[ai ? "Your score" : "Argus's score", game]];
  if (ai) rows.push(["The AI on this shift", ai]);
  $("end-scores").replaceChildren(...rows.flatMap(([name, result]) => {
    const term = document.createElement("dt");
    const value = document.createElement("dd");
    term.textContent = name;
    value.textContent = `${Math.round(result.score)}${result.won ? "" : " (lost)"}`;
    return [term, value];
  }));
  $("end-replay").hidden = mode === "watch";
  $("end-again").textContent = mode === "watch" ? "Defend this shift yourself" : "Try this shift again";
  $("end").showModal();
}

const randomShift = () => 1 + Math.floor(Math.random() * 9999);

function pickAction(kind) {
  if (run.mode !== "play" || run.busy || run.game.over) return;
  if (kind === ACTIONS.length) takeTurn(null);
  else if (selected !== null && run.game.isLegal(kind, selected)) takeTurn({ kind, host: selected });
}

// ---- Set up the page ------------------------------------------------------ //

for (let i = 0; i < GAME_DATA.maxSteps; i++) $("turns").append(document.createElement("i"));

PLACES.forEach((place, host) => {
  const button = document.createElement("button");
  button.type = "button";
  button.style.left = `${(place.x / WIDTH) * 100}%`;
  button.style.top = `${(place.y / HEIGHT) * 100}%`;
  button.onclick = () => { selected = host; refresh(); };
  $("hosts").append(button);
});

[...ACTIONS.map((name) => ACTION_TEXT[name]), ["Wait", "Save your move and listen."]].forEach(([name, text], kind) => {
  const button = document.createElement("button");
  const title = document.createElement("b");
  const detail = document.createElement("small");
  title.textContent = name;
  detail.textContent = text;
  button.type = "button";
  button.title = `Key: ${KEYS[kind]?.toUpperCase() ?? "Z"}`;
  button.append(title, detail);
  button.onclick = () => pickAction(kind);
  $("actions").append(button);
});

document.addEventListener("keydown", (event) => {
  if (document.querySelector("dialog[open]") || event.ctrlKey || event.metaKey || event.altKey) return;
  const key = event.key.toLowerCase();
  if (run.mode === "play" && key >= "1" && key <= String(PLACES.length)) {
    selected = Number(key) - 1;
    refresh();
  } else if (KEYS.includes(key)) pickAction(KEYS.indexOf(key));
  else if (key === "z") pickAction(ACTIONS.length);
});

const linkedShift = Number(new URLSearchParams(location.search).get("shift"));
const firstShift = () => (Number.isInteger(linkedShift) && linkedShift > 0 ? linkedShift : randomShift());
$("start-play").onclick = () => startRun("play", firstShift(), chooseAttack());
$("start-watch").onclick = () => startRun("watch", firstShift(), chooseAttack());
$("end-new").onclick = () => startRun(run.mode === "watch" ? "watch" : "play", randomShift(), chooseAttack());
$("end-again").onclick = () => startRun("play", run.shift, run.plan);
$("end-replay").onclick = () => startRun("replay", run.shift, run.plan, run.recorded ?? run.actions);
$("menu").onclick = () => {
  if (run.game && run.mode !== "play") run.paused = true;
  clearTimeout(run.timer);
  $("start").showModal();
};
$("start").onclose = () => { if (run.game) refresh(); };
$("sound").onclick = () => {
  soundOn = !soundOn;
  $("sound").textContent = soundOn ? "Sound on" : "Sound off";
  $("sound").setAttribute("aria-pressed", String(soundOn));
};
$("pause").onclick = () => { run.paused = !run.paused; refresh(); scheduleTurn(); };
$("next").onclick = automaticTurn;
$("speed").onclick = () => {
  stage.speed = { 1: 2, 2: 4, 4: 1 }[stage.speed];
  $("speed").dataset.speed = stage.speed;
  $("speed").textContent = `Speed ${stage.speed}x`;
};
$("reveal").onchange = () => {
  run.reveal = $("reveal").checked;
  if (!run.busy) stage.sync(run.game, run.reveal);
  else stage.reveal = run.reveal;
  refresh();
};

// ---- Designing an attack --------------------------------------------------- //

function addOption(parent, type, value, text) {
  const row = document.createElement("label");
  const input = document.createElement("input");
  Object.assign(input, { type, value, name: `design-${type}` });
  row.append(input, text);
  parent.append(row);
}
ROUTES.forEach((route, i) => addOption($("design-routes"), "radio", i, routeText(route)));
TRICKS.forEach((trick) => {
  const { word, does } = TRICK_TEXT[trick];
  addOption($("design-tricks"), "checkbox", trick, `${word}: ${does}`);
});
$("design-routes").querySelector("input").checked = true;

function designedAttack() {
  const chosen = [...$("design-tricks").querySelectorAll("input:checked")].map((input) => input.value);
  return { route: ROUTES[$("design-routes").querySelector("input:checked").value], tricks: chosen };
}
$("design").onchange = () => {
  const attack = designedAttack();
  for (const input of $("design-tricks").querySelectorAll("input")) {
    input.disabled = !input.checked && attack.tricks.length >= MAX_TRICKS;
  }
  $("design-name").textContent = attackName(attack);
};
$("design").onchange();
$("start-design").onclick = () => { $("start").close(); $("design").showModal(); };
$("design-back").onclick = () => { $("design").close(); $("start").showModal(); };
$("design-launch").onclick = () => {
  const attack = designedAttack();
  startRun("watch", randomShift(), { attack, origin: findEntry(attack)?.origin ?? "you" });
};
$("start").showModal();
