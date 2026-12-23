// Replays recorded Python episodes through the browser rules and AI (run by test_web_game.py).
// Reads episodes as JSON on stdin and writes what the browser version did.
"use strict";
const path = require("path");
const web = path.join(__dirname, "..", "web");
const { Game } = require(path.join(web, "rules.js"));
const { designAttacks, findRoutes } = require(path.join(web, "designer.js"));
const { Brain } = require(path.join(web, "ai.js"));
const data = require(path.join(web, "data.js"));

const brain = new Brain(data);
const next = (list, what) => () => {
  if (list.length === 0) throw new Error(`The browser rules asked for an extra ${what}`);
  return list.shift();
};

function snapshot(game) {
  const hosts = [...Array(game.n).keys()];
  const { wait, hosts: scores } = brain.scores(game);
  return {
    seen: hosts.flatMap((h) => game.seen(h)),
    monitored: game.monitored.map(Number),
    compromised: game.compromised.map(Number),
    red: game.redHost,
    legal: scores[0].map((_, kind) => hosts.map((h) => game.isLegal(kind, h))),
    evidence: hosts.map((h) => game.evidence.features(h)),
    decoded: brain.decodeLogits(game),
    logits: [wait, ...scores[0].flatMap((_, kind) => scores.map((s) => s[kind]))],
  };
}

const episodes = JSON.parse(require("fs").readFileSync(0, "utf8"));
const results = episodes.map(({ attack, waits, rolls, actions }) => {
  const game = new Game(data, attack, { wait: next(waits, "wait"), roll: next(rolls, "roll") });
  const turns = [snapshot(game)];
  for (const action of actions) {
    game.step(action);
    turns.push({ ...snapshot(game), reward: game.lastReward, over: game.over, won: game.won });
  }
  return { turns, unused: waits.length + rolls.length };
});
const routes = findRoutes(data.adjacency, 0, data.hosts.length - 1);
process.stdout.write(JSON.stringify({ results, routes, designs: designAttacks(routes) }));
