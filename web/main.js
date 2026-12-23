// Runs the page: takes the player's or the AI's moves, plays them, explains what happened.
"use strict";

const $ = (id) => document.getElementById(id);
const brain = new Brain(GAME_DATA);
const stage = new Stage($("canvas"));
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

const MAPS = GAME_DATA.maps.map((map) => onMap(GAME_DATA, map)); // The first is the original office
const TRICK_SETS = trickSets();
const STARTING_ATTACKS = [[], ...TRICKS.map((trick) => [trick]), ["fast", "decoy_wise"]];
const STORAGE = "argus-attacks-3";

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

/** Attacks seen so far, on any map: {tricks, origin, stolen, tries}. Kept between visits. */
function loadLibrary() {
  try {
    const saved = JSON.parse(localStorage.getItem(STORAGE));
    const known = new Set(TRICK_SETS.map(tricksKey));
    if (Array.isArray(saved) && saved.length > 0 && saved.every((e) => known.has(tricksKey(e.tricks)))) return saved;
  } catch { /* Storage blocked or damaged: start fresh */ }
  return STARTING_ATTACKS.map((tricks) => ({ tricks, origin: "known", stolen: 0, tries: 0 }));
}

const pickFrom = (list) => list[Math.floor(Math.random() * list.length)];
/** The same shift number always plays on the same map. */
const mapForShift = (shift) => ($("map-choice").value === "original" ? MAPS[0] : MAPS[1 + (shift % (MAPS.length - 1))]);

let library = loadLibrary();
const findEntry = (tricks) => library.find((entry) => tricksKey(entry.tricks) === tricksKey(tricks));

function recordResult(tricks, origin, stolen) {
  if (!findEntry(tricks)) library.push({ tricks, origin, stolen: 0, tries: 0 });
  const entry = findEntry(tricks);
  entry.tries += 1;
  entry.stolen += stolen ? 1 : 0;
  try { localStorage.setItem(STORAGE, JSON.stringify(library)); } catch { /* Not kept */ }
}

/** Wraith's choice for the next shift: half the time something new, once it has a result to build on. */
function planShift(shift, map = mapForShift(shift)) {
  if (library.some((entry) => entry.tries > 0) && Math.random() < 0.5) {
    const idea = inventAttack(library, map.routes, (attack, i) => aiResult(90000 + i, { map, attack }));
    if (idea) return { map, attack: idea.attack, origin: "wraith", parent: idea.parent };
  }
  const { tricks, origin } = pickFrom(library);
  return { map, attack: { route: pickFrom(map.routes), tricks }, origin };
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
  $("plan-title").textContent = `Its plan: ${attackName(plan.attack.tricks)} (level ${attackLevel(plan.attack.tricks)})`;
  $("plan-steps").replaceChildren(...game.route.slice(1).map((host, i) => {
    const [how, technique] = stepText(game.route[i], host);
    const state = i < game.position ? "done" : i === game.position ? "now" : "";
    const item = element("li", `${nameOf(host)}: ${how} `, state);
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
  const guess = watching ? brain.suspicions(game, TRICK_SETS) : null;
  const chanceOf = (tricks) => (guess ? guess.sets[TRICK_SETS.findIndex((set) => tricksKey(set) === tricksKey(tricks))] : 0);
  $("path-guess").hidden = !watching;
  if (watching) {
    const best = Math.max(...guess.routes);
    $("path-guess").textContent = `Likeliest path (${percent(best)}): ${routeText(game.data.routes[guess.routes.indexOf(best)])}`;
  }
  const open = new Set([...$("attacks").querySelectorAll("details[open]")].map((row) => row.dataset.key));
  const actual = tricksKey(plan.attack.tricks);
  const rows = library.map(({ tricks, origin, tries, stolen }) => ({
    key: tricksKey(tricks), name: attackName(tricks), level: attackLevel(tricks), chance: chanceOf(tricks),
    facts: [
      ...(tricks.length ? [] : [["", "No tricks. Any defence works if it's quick enough."]]),
      ...tricks.map((trick) => [`${TRICK_TEXT[trick].word}:`, `${TRICK_TEXT[trick].how} ${TRICK_TEXT[trick].beat}`]),
      ...(origin === "known" ? [] : [["Origin:", origin === "you" ? "your design." : "invented by Wraith."]]),
      ...(tries ? [["Record:", `stopped ${tries - stolen} of ${tries}.`]] : []),
    ],
  }));
  const isListed = rows.some((row) => row.key === actual);
  rows.push({
    key: isListed ? "new" : actual, name: "Something new", level: 0,
    chance: guess ? 1 - rows.reduce((sum, row) => sum + row.chance, 0) : 0,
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
    button.setAttribute("aria-label", `${nameOf(host)}. ${knownFacts(game, host)}`);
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

const newGame = (shift, { map, attack }) => new Game(map, attack, diceForShift(shift, attack));
const pause = (ms) => new Promise((done) => { setTimeout(done, ms); });

/** @param plan {map, attack, origin, parent}: where Wraith attacks this shift, and how */
function startRun(mode, shift, plan, recorded = null) {
  for (const id of ["start", "end", "design"]) $(id).close();
  clearTimeout(run.timer);
  useMap(plan.map);
  run = {
    id: run.id + 1, mode, shift, plan, recorded, game: newGame(shift, plan), actions: [], clues: new Map(),
    reveal: mode === "replay" || (mode === "watch" && $("reveal").checked), paused: false, busy: false,
  };
  if (mode === "replay") $("reveal").checked = true;
  selected = null;
  stage.speed = mode === "play" ? 1.3 : Number($("speed").dataset.speed || 1);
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
  if (game.over && mode !== "replay") recordResult(current.plan.attack.tricks, current.plan.origin, !game.won);
  stage.sync(game, current.reveal || game.over);
  refresh();
  if (game.over) finish();
  else scheduleTurn();
}

/** What the AI scores on the same shift, facing the same attacker. */
function aiResult(shift, plan) {
  const game = newGame(shift, plan);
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
    + `It was a level ${attackLevel(plan.attack.tricks)} ${attackName(plan.attack.tricks)}: ${routeText(plan.attack.route)}.${source}`;
  $("end-lessons").replaceChildren(...plan.attack.tricks.map((trick) => {
    const { word, clue, beat } = TRICK_TEXT[trick];
    return boldItem(`${word}.`, `${clue} ${beat}`);
  }));

  const ai = mode === "watch" ? null : aiResult(shift, plan);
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

/** Put a map on the screen, with a button over each machine. */
function useMap(map) {
  showMap(map);
  stage.setMap(map);
  $("hosts").replaceChildren(...PLACES.map((place, host) => {
    const button = element("button");
    button.type = "button";
    button.style.left = `${(place.x / WIDTH) * 100}%`;
    button.style.top = `${(place.y / HEIGHT) * 100}%`;
    button.onclick = () => { selected = host; refresh(); };
    return button;
  }));
}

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

useMap(MAPS[0]);

const linkedShift = Number(new URLSearchParams(location.search).get("shift"));
const firstShift = () => (Number.isInteger(linkedShift) && linkedShift > 0 ? linkedShift : randomShift());
function startShift(mode, shift) {
  startRun(mode, shift, planShift(shift));
}
$("start-play").onclick = () => startShift("play", firstShift());
$("start-watch").onclick = () => startShift("watch", firstShift());
$("end-new").onclick = () => startShift(run.mode === "watch" ? "watch" : "play", randomShift());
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
let designMap = null;

/** Show a map behind the dialog and list its paths. */
function designOn(map) {
  designMap = map;
  run = { id: run.id + 1 }; // Ends the shift on screen, if any
  useMap(map);
  $("design-route").replaceChildren(...map.routes.map((route, i) => {
    const option = element("option", routeText(route));
    option.value = i;
    return option;
  }));
}
TRICKS.forEach((trick) => {
  const { word, does, how } = TRICK_TEXT[trick];
  addOption($("design-tricks"), "checkbox", trick, `${word} (${does}). ${how}`);
});

function designedAttack() {
  const chosen = [...$("design-tricks").querySelectorAll("input:checked")].map((input) => input.value);
  return { route: designMap.routes[$("design-route").value], tricks: chosen };
}
$("design").onchange = () => {
  const { tricks } = designedAttack();
  for (const input of $("design-tricks").querySelectorAll("input")) {
    const clashes = !isPossible([...tricks, input.value]);
    input.disabled = !input.checked && (tricks.length >= MAX_TRICKS || clashes);
    input.parentElement.title = clashes && !input.checked ? "Doesn't work together with a trick you picked" : "";
  }
  $("design-name").textContent = attackName(tricks);
  $("design-level").textContent = `level ${attackLevel(tricks)}`;
};
$("start-design").onclick = () => {
  clearTimeout(run.timer);
  designOn(mapForShift(randomShift()));
  $("design").onchange();
  $("start").close();
  $("design").showModal();
};
$("design-map").onclick = () => designOn(pickFrom(MAPS));
$("design-back").onclick = () => { $("design").close(); $("start").showModal(); };
$("design-launch").onclick = () => {
  const attack = designedAttack();
  startRun("watch", randomShift(), { map: designMap, attack, origin: findEntry(attack.tricks)?.origin ?? "you" });
};
$("start").showModal();
