// Plays many shifts and collects everything the game says (run by test_web_game.py).
"use strict";
const fs = require("fs");
const path = require("path");
const vm = require("vm");
const web = path.join(__dirname, "..", "web");
const read = (name) => fs.readFileSync(path.join(web, name), "utf8");

// The browser shares names between classic scripts, so run them as one
const source = ["data.js", "rules.js", "designer.js", "words.js"].map(read).join("\n");
const play = `
const hidden = new Set(["moved", "blocked", "sidestepped", "rerouted", "evicted"]);
const said = [], leaks = [], clueCounts = {};
let seed = 1;
const random = () => { seed = (seed * 48271) % 2147483647; return seed / 2147483647; };
GAME_DATA.maps.map((map) => onMap(GAME_DATA, map)).forEach((map, shift) => {
  showMap(map);
  for (const tricks of trickSets()) {
    const attack = { route: map.routes[Math.floor(random() * map.routes.length)], tricks };
    const game = new Game(map, attack, diceForShift(shift, attack));
    const clues = new Map();
    while (!game.over) {
      // React to what was seen, as a player would
      const seen = game.seenCompromised.findIndex((is, h) => is && h !== game.entry && game.availability[h] === ONLINE);
      let kind = Math.floor(random() * 3), host = 1 + Math.floor(random() * (game.crown - 1));
      if (seen > 0 && random() < 0.8) { host = seen; kind = random() < 0.7 ? 3 : 4; }
      const events = game.step(game.isLegal(kind, host) ? { kind, host } : null);
      gatherClues(clues, game, events);
      for (const event of events) {
        const secret = eventText(event, game, false, true);
        if (secret && hidden.has(event.type) && event.to !== game.crown) leaks.push(secret[1]);
        for (const line of [secret, eventText(event, game, true, false)]) if (line) said.push(line[1]);
      }
      const spotted = seen > 0 ? seen : null;
      said.push(tip(game, spotted), defenceStatus(game), wraithStatus(game, true, null), wraithStatus(game, false, spotted));
      for (let h = 0; h < game.n; h++) said.push(knownFacts(game, h));
    }
    for (const trick of clues.keys()) {
      clueCounts[trick] ??= { right: 0, wrong: 0 };
      clueCounts[trick][attack.tricks.includes(trick) ? "right" : "wrong"] += 1;
    }
  }
});
JSON.stringify({ said: [...new Set(said)], leaks, clueCounts, tricks: TRICKS });
`;
process.stdout.write(vm.runInNewContext(`${source}\n${play}`, { module: undefined }));
