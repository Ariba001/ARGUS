// Runs the page: takes the player's or the AI's moves, plays them, explains what happened.
"use strict";

const $ = (id) => document.getElementById(id);
const brain = new Brain(GAME_DATA);
const stage = new Stage($("canvas"), GAME_DATA.adjacency);
const percent = (chance) => (chance > 0 && chance < 0.01 ? "<1%" : `${Math.round(chance * 100)}%`);
const { chances } = GAME_DATA;
const ACTION_TEXT = {
  MONITOR: ["Monitor", `Checks it every turn. ${percent(chances.monitor)} to spot Wraith.`],
  SCAN: ["Scan", `Checks once, now. ${percent(chances.scan)} to spot Wraith.`],
  DECOY: ["Decoy", `A fake file that rings if Wraith opens it.`],
  KILL: ["Kill", `${percent(chances.kill)} to throw Wraith back, if it's there.`],
  ISOLATE: ["Isolate", "Cuts it off. Nothing in or out."],
  RESTORE: ["Restore", `Clean again after ${chances.restoreTurns} turns.`],
};
const WAIT_TEXT = ["Wait", "Do nothing this turn."];
const KEYS = ["q", "w", "e", "r", "t", "y"];
const READING_TIME = { play: 350, watch: 1000, replay: 1000 }; // Pause after each event, in ms

const ROUTES = findRoutes(GAME_DATA.adjacency, 0, DATABASE);
const DESIGNS = designAttacks(ROUTES);
const STARTING_ATTACKS = [
  [[0, 1, 3, 4], []], [[0, 2, 3, 4], []], [[0, 1, 2, 3, 4], []],
  [[0, 1, 3, 4], ["fast"]], [[0, 2, 3, 4], ["decoy_wise"]], [[0, 1, 2, 3, 4], ["rooted"]],
  [[0, 1, 3, 4], ["rerouting"]], [[0, 2, 3, 4], ["backdoor"]], [[0, 1, 3, 4], ["disguised"]],
  [[0, 2, 1, 3, 4], ["breakout"]],
];
const STORAGE = "argus-attacks-2";

// mode: "play" (you), "watch" (the AI) or "replay" (your finished shift, shown again)
let run = { id: 0 };
let selected = null;
let soundOn = true;
let audio = null;

function describe(action) {
  if (!action) return "Wait";
  const name = ACTIONS[action.kind];
  return `${ACTION_TEXT[name][0]} ${name === "KILL" || name === "DECOY" ? "on " : ""}${the(action.host)}`;
}

function element(tag, text = "", className = "") {
  const made = document.createElement(tag);
  made.textContent = text;
  if (className) made.className = className;
  return made;
}

/** A list item reading "bold part rest". */
function boldItem(bold, rest) {
  const item = element("li");
  item.append(element("b", bold), ` ${rest}`);
  return item;
}

function meter(chance) {
  const track = element("div", "", "meter");
  const fill = element("i");
  fill.style.width = `${chance * 100}%`;
  track.append(fill);
  return track;
}

// ---- Attacks -------------------------------------------------------------- //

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
  else if (event.type === "reconnected") tone(300, 900, 450, "sawtooth", 0.06);
  else if (event.type === "restored") tone(440, 880, 350);
  else if (event.type === "end") event.won ? tone(330, 990, 900, "triangle") : tone(220, 40, 1200, "sawtooth");
  else if (event.type === "action") {
    if (event.name === "KILL") tone(900, event.hit ? 120 : 600, 260, "sawtooth", 0.06);
    else if (event.name === "ISOLATE") tone(160, 60, 500, "triangle", 0.14);
    else tone(520, 700, 140);
  } else if (run.reveal && event.type === "moved") tone(140, 70, 320, "sawtooth", 0.07);
}

// ---- Wraith's side -------------------------------------------------------- //

function showWraith() {
  const { game, mode, clues } = run;
  const told = run.reveal || game.over;
  $("wraith-status").textContent = wraithStatus(game, told, stage.suspectedHost(game));
  $("plan").hidden = !told;
  if (told) showPlan();

  $("clues").replaceChildren(...[...clues].map(([trick, sentence]) =>
    boldItem(sentence, `Maybe it ${TRICK_TEXT[trick].does}. ${TRICK_TEXT[trick].beat}`)));
  if (clues.size === 0) $("clues").append(element("li", "None yet. Clues appear as you catch it.", "none"));
  $("attacks-title").textContent = mode === "watch" ? "What Argus suspects" : "Attacks it may use";
  showAttacks(told);
}

/** The attack as a story: one step per machine, ticked off as Wraith takes them. */
function showPlan() {
  const { game, plan } = run;
  $("plan-title").textContent = `Its plan: ${attackName(plan.attack)} (level ${attackLevel(plan.attack)})`;
  $("plan-steps").replaceChildren(...game.route.slice(1).map((host, i) => {
    const [how, technique] = STEPS[`${game.route[i]}-${host}`];
    const state = i < game.position ? "done" : i === game.position ? "now" : "";
    const item = element("li", `${HOST_NAMES[host]}: ${how} `, state);
    item.dataset.mark = state === "done" ? "\u2713" : i + 1;
    item.append(element("small", technique));
    return item;
  }));
  $("plan-tricks").replaceChildren(...plan.attack.tricks.map((trick) =>
    boldItem(`${TRICK_TEXT[trick].word}:`, TRICK_TEXT[trick].how)));
}

function showAttacks(told) {
  const { game, plan, mode } = run;
  const watching = mode === "watch";
  const guesses = watching ? brain.attackChances(game, DESIGNS) : null;
  const chanceOf = (attack) => (guesses ? guesses[DESIGNS.findIndex((d) => attackKey(d) === attackKey(attack))] : 0);
  const open = new Set([...$("attacks").querySelectorAll("details[open]")].map((row) => row.dataset.key));
  const actual = attackKey(plan.attack);
  const rows = library.map(({ attack, origin, tries, stolen }) => ({
    key: attackKey(attack), name: attackName(attack), level: attackLevel(attack), chance: chanceOf(attack),
    facts: [
      ["Path:", `${routeText(attack.route)}.`],
      ...attack.tricks.map((trick) => [`${TRICK_TEXT[trick].word}:`, `${TRICK_TEXT[trick].how} ${TRICK_TEXT[trick].beat}`]),
      ...(origin === "known" ? [] : [["Origin:", origin === "you" ? "your design." : "invented by Wraith."]]),
      ...(tries ? [["Record:", `stopped ${tries - stolen} of ${tries}.`]] : []),
    ],
  }));
  const isListed = rows.some((row) => row.key === actual);
  rows.push({
    key: isListed ? "new" : actual, name: "Something new", level: 0,
    chance: guesses ? 1 - rows.reduce((sum, row) => sum + row.chance, 0) : 0,
    facts: [["", "Wraith invents attacks by changing what worked before."]],
  });
  if (watching) rows.sort((a, b) => b.chance - a.chance);

  $("attacks").replaceChildren(...rows.map((row) => {
    const box = element("details");
    const isActual = told && row.key === actual;
    box.dataset.key = row.key;
    box.open = open.has(row.key);
    box.className = isActual ? "actual" : "";
    const summary = element("summary");
    summary.append(
      element("b", isActual ? `${row.name} (this one)` : row.name),
      element("span", watching ? percent(row.chance) : row.level ? `Level ${row.level}` : ""),
    );
    if (watching) summary.append(meter(row.chance));
    box.append(summary, ...row.facts.map(([bold, text]) => {
      const line = element("p");
      line.append(element("b", bold), ` ${text}`);
      return line;
    }));
    return box;
  }));
}

// ---- Argus's side --------------------------------------------------------- //

function showArgus() {
  const { game, mode } = run;
  $("argus-title").textContent = mode === "watch" ? "Argus, the defender" : "Your defence";
  $("argus-status").textContent = defenceStatus(game);
  $("last-move").textContent = run.lastMove?.text ?? "None yet.";
  $("last-known").textContent = run.lastMove?.known ?? "";
  $("thoughts").hidden = mode !== "watch" || game.over;
  if (mode === "watch" && !game.over) {
    $("choices").replaceChildren(...brain.choices(game).slice(0, 3).map(({ action, chance }) => {
      const item = element("li", describe(action));
      item.append(element("b", percent(chance)), meter(chance));
      return item;
    }));
  }
}

function logLine(turn, side, text) {
  const item = element("li", "", side);
  item.append(element("span", turn), text);
  $("log").prepend(item); // Newest first, so nothing needs scrolling
}

function say(side, text) {
  $("caption").className = side;
  $("caption").textContent = text;
}

// ---- The middle ----------------------------------------------------------- //

function refresh() {
  const { game, mode, busy } = run;
  const { maxSteps } = GAME_DATA;
  $("shift-name").textContent = `Shift ${run.shift}`;
  $("turns").setAttribute("aria-label", `Turn ${game.turn} of ${maxSteps}`);
  [...$("turns").children].forEach((pip, i) => {
    pip.className = i < game.turn ? "done" : i === game.turn && !game.over ? "now" : "";
  });
  // The score moves when Wraith does, so showing it live would give Wraith away
  const turn = `Turn ${busy || game.over ? game.turn : game.turn + 1} of ${maxSteps}`;
  $("score").textContent = run.reveal ? `${turn}, score ${Math.round(game.score)}` : turn;

  const playing = mode === "play";
  $("play-dock").hidden = !playing;
  $("watch-dock").hidden = playing;
  $("pause").textContent = run.paused ? "Resume" : "Pause";
  $("pause").disabled = game.over;
  $("next").disabled = !run.paused || busy || game.over;

  [...$("hosts").children].forEach((button, host) => {
    button.disabled = !playing;
    button.setAttribute("aria-pressed", String(playing && selected === host));
    button.setAttribute("aria-label", `${HOST_NAMES[host]}. ${knownFacts(game, host)}`);
  });
  if (playing) showActions();
  if (busy) return; // The panels change once the turn has played out
  showWraith();
  showArgus();
}

function showActions() {
  const { game, busy, advice } = run;
  [...$("actions").children].forEach((button, kind) => {
    const isWait = kind === ACTIONS.length;
    const reason = isWait || selected === null ? "" : whyNot(game, kind, selected);
    button.disabled = busy || game.over || (!isWait && (selected === null || reason !== ""));
    button.lastChild.textContent = reason || (isWait ? WAIT_TEXT : ACTION_TEXT[ACTIONS[kind]])[1];
    button.classList.toggle("suggested", Boolean(advice) && (advice.action ? advice.action.kind === kind && advice.action.host === selected : isWait));
  });
  $("target").replaceChildren(...(selected === null
    ? ["Click a machine on the map, then choose what to do there."]
    : ["Acting on ", element("b", the(selected)), `. ${knownFacts(game, selected)}`]));
  $("ask").disabled = busy || game.over;
  if (busy) return;
  $("tip").textContent = advice
    ? `Argus suggests: ${describe(advice.action)} (${percent(advice.chance)} sure).`
    : `Tip: ${tip(game, stage.suspectedHost(game))}`;
}

// ---- Playing -------------------------------------------------------------- //

const newGame = (shift, attack) => new Game(GAME_DATA, attack, diceForShift(shift, attack));
const pause = (ms) => new Promise((done) => { setTimeout(done, ms); });

/** @param plan {attack, origin, parent}: what Wraith does this shift */
function startRun(mode, shift, plan, recorded = null) {
  for (const id of ["start", "end", "design"]) $(id).close();
  clearTimeout(run.timer);
  run = {
    id: run.id + 1, mode, shift, plan, recorded, game: newGame(shift, plan.attack), actions: [], clues: new Map(),
    reveal: mode === "replay" || (mode === "watch" && $("reveal").checked), paused: false, busy: false,
  };
  if (mode === "replay") $("reveal").checked = true;
  selected = null;
  stage.speed = mode === "play" ? 1.3 : Number($("speed").dataset.speed || 1);
  Object.assign(stage.argus, beside(DATABASE, 1), { swing: 0, lift: 0 });
  $("log").replaceChildren();
  say("wraith", "Wraith is outside, choosing its moment. The shift begins.");
  stage.sync(run.game, run.reveal);
  refresh();
  scheduleTurn();
}

function scheduleTurn() {
  clearTimeout(run.timer);
  if (run.mode === "play" || run.paused || run.busy || run.game.over) return;
  run.timer = setTimeout(automaticTurn, 1200 / stage.speed);
}

function automaticTurn() {
  const { mode, game, recorded } = run;
  takeTurn(mode === "replay" ? recorded[game.turn] : brain.choices(game)[0].action);
}

async function takeTurn(action) {
  const current = run;
  const { game, mode } = current;
  if (current.busy || game.over) return;
  current.busy = true;
  current.advice = null;
  current.actions.push(action);
  current.lastMove = {
    text: `${describe(action)}.`,
    known: action ? `Known at the time: ${knownFacts(game, action.host)}` : "",
  };
  const events = game.step(action);
  gatherClues(current.clues, game, events);
  refresh();
  for (const event of events) {
    const line = eventText(event, game, current.reveal, mode !== "watch");
    if (line) {
      const [side, text] = line;
      say(side, text);
      logLine(game.turn, side, text);
    }
    playSound(event);
    if (event.type === "moved" && event.to === game.crown) stage.reveal = true;
    await stage.play(event);
    if (line) await pause(READING_TIME[mode] / stage.speed);
    if (run !== current) return; // Another shift was started meanwhile
  }
  current.busy = false;
  if (game.over && mode !== "replay") recordResult(current.plan.attack, current.plan.origin, !game.won);
  stage.sync(game, current.reveal || game.over);
  refresh();
  if (game.over) finish();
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
  const who = mode === "watch" ? "Argus" : "You";
  $("end").classList.toggle("lost", !game.won);
  $("end-title").textContent = game.won ? "The database is safe" : "Wraith got the database";
  const source = {
    known: "", you: " It was your own design.",
    wraith: plan.parent ? ` Wraith invented it from ${attackName(plan.parent)}.` : " It was one of Wraith's inventions.",
  }[plan.origin];
  $("end-story").textContent = `${game.won ? `${who} held out for all ${game.turn} turns.` : `It fell on turn ${game.turn}.`} `
    + `The attack was ${attackName(plan.attack)}, level ${attackLevel(plan.attack)}.${source}`;
  $("end-lessons").replaceChildren(...plan.attack.tricks.map((trick) => {
    const { word, clue, beat } = TRICK_TEXT[trick];
    return boldItem(`${word}.`, `${clue} ${beat}`);
  }));

  const ai = mode === "watch" ? null : aiResult(shift, plan.attack);
  const rows = [[ai ? "Your score" : "Argus's score", game]];
  if (ai) rows.push(["Argus on the same shift", ai]);
  $("end-scores").replaceChildren(...rows.flatMap(([name, result]) => [
    element("dt", name), element("dd", `${Math.round(result.score)}${result.won ? "" : " (lost)"}`),
  ]));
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

function askArgus() {
  run.advice = brain.choices(run.game)[0];
  if (run.advice.action) selected = run.advice.action.host;
  refresh();
}

// ---- Set up the page ------------------------------------------------------ //

for (let i = 0; i < GAME_DATA.maxSteps; i++) $("turns").append(element("i"));

PLACES.forEach((place, host) => {
  const button = element("button");
  button.type = "button";
  button.style.left = `${(place.x / WIDTH) * 100}%`;
  button.style.top = `${(place.y / HEIGHT) * 100}%`;
  button.onclick = () => { selected = host; refresh(); };
  $("hosts").append(button);
});

[...ACTIONS.map((name) => ACTION_TEXT[name]), WAIT_TEXT].forEach(([name, text], kind) => {
  const button = element("button");
  button.type = "button";
  button.title = `Key: ${KEYS[kind]?.toUpperCase() ?? "Z"}`;
  button.append(element("b", name), element("small", text));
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
$("ask").onclick = askArgus;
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
  stage.speed = { 1: 2, 2: 4, 4: 1 }[stage.speed] ?? 1;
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
  const row = element("label");
  const input = document.createElement("input");
  Object.assign(input, { type, value, name: `design-${type}` });
  row.append(input, text);
  parent.append(row);
}
ROUTES.forEach((route, i) => addOption($("design-routes"), "radio", i, `${ROUTE_NAMES[route.join("-")]}: ${routeText(route)}`));
TRICKS.forEach((trick) => {
  const { word, does, how } = TRICK_TEXT[trick];
  addOption($("design-tricks"), "checkbox", trick, `${word} (${does}). ${how}`);
});
$("design-routes").querySelector("input").checked = true;

function designedAttack() {
  const chosen = [...$("design-tricks").querySelectorAll("input:checked")].map((input) => input.value);
  return { route: ROUTES[$("design-routes").querySelector("input:checked").value], tricks: chosen };
}
$("design").onchange = () => {
  const attack = designedAttack();
  for (const input of $("design-tricks").querySelectorAll("input")) {
    const clashes = !isPossible([...attack.tricks, input.value]);
    input.disabled = !input.checked && (attack.tricks.length >= MAX_TRICKS || clashes);
    input.parentElement.title = clashes && !input.checked ? "Doesn't work together with a trick you picked" : "";
  }
  $("design-name").textContent = attackName(attack);
  $("design-level").textContent = `level ${attackLevel(attack)}`;
};
$("design").onchange();
$("start-design").onclick = () => { $("start").close(); $("design").showModal(); };
$("design-back").onclick = () => { $("design").close(); $("start").showModal(); };
$("design-launch").onclick = () => {
  const attack = designedAttack();
  startRun("watch", randomShift(), { attack, origin: findEntry(attack)?.origin ?? "you" });
};
$("start").showModal();
