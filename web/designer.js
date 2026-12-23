// How Wraith builds attacks: a path through the network plus up to two tricks.
// Mirrors env/attacks.py. Wraith invents new ones by changing what already works.
"use strict";

const TRICKS = ["fast", "decoy_wise", "rooted", "rerouting"];
const MAX_TRICKS = 2;
const TRICK_TEXT = {
  fast: { word: "Quick", does: "moves every 1-2 turns", beat: "Defend early: there is little time to react." },
  decoy_wise: { word: "Quiet", does: "ignores decoys", beat: "Decoys never ring. Monitor or scan to find it." },
  rooted: { word: "Rooted", does: "survives Kill", beat: "Kill never works on it. Isolate or restore the machine." },
  rerouting: { word: "Shifting", does: "finds a way around isolation", beat: "Isolate a machine that every path needs." },
};
const REHEARSALS = 4; // Practice shifts against Argus per idea
const IDEAS = 6; // Ideas Wraith tries out before choosing

/** Every path from `from` to `to` that repeats no machine, shortest first. */
function findRoutes(adjacency, from, to) {
  const routes = [];
  const walk = (path) => {
    const here = path[path.length - 1];
    if (here === to) routes.push(path);
    else for (const next of adjacency[here]) if (!path.includes(next)) walk([...path, next]);
  };
  walk([from]);
  return routes.sort((a, b) => a.length - b.length || a.join().localeCompare(b.join()));
}

/** Every attack these routes allow. */
function designAttacks(routes) {
  const sets = [[], ...TRICKS.map((t) => [t])];
  TRICKS.forEach((a, i) => TRICKS.slice(i + 1).forEach((b) => sets.push([a, b])));
  return routes.flatMap((route) => sets.map((tricks) => ({ route, tricks })));
}

const attackKey = ({ route, tricks }) => `${route.join("-")}:${tricks.join("+")}`;

/** Is `b` one change away from `a`: another route, or one trick added, dropped or swapped? */
function isVariation(a, b) {
  const sameRoute = a.route.join() === b.route.join();
  const added = b.tricks.filter((t) => !a.tricks.includes(t)).length;
  const dropped = a.tricks.filter((t) => !b.tricks.includes(t)).length;
  return sameRoute ? added + dropped > 0 && added <= 1 && dropped <= 1 : added + dropped === 0;
}

/**
 * Invent an attack that is not in the library yet.
 * @param library   attacks seen so far, each {attack, stolen, tries}
 * @param rehearse  (attack, practice number) => finished Game, defended by Argus
 * @returns {attack, parent}, or null when every design has been used
 */
function inventAttack(library, routes, rehearse, random = Math.random) {
  const used = new Set(library.map(({ attack }) => attackKey(attack)));
  const unused = designAttacks(routes).filter((attack) => !used.has(attackKey(attack)));
  const bySuccess = library
    .map((entry) => ({ ...entry, success: (entry.stolen + 0.5) / (entry.tries + 1), luck: random() }))
    .sort((a, b) => b.success - a.success || b.luck - a.luck);
  for (const { attack: parent } of bySuccess) {
    const ideas = unused
      .filter((attack) => isVariation(parent, attack))
      .map((attack) => ({ attack, luck: random() }))
      .sort((a, b) => a.luck - b.luck)
      .slice(0, IDEAS)
      .map(({ attack }) => {
        const games = Array.from({ length: REHEARSALS }, (_, i) => rehearse(attack, i));
        return { attack, parent, defended: games.reduce((sum, game) => sum + game.score, 0) };
      });
    if (ideas.length > 0) return ideas.reduce((best, idea) => (idea.defended < best.defended ? idea : best));
  }
  return null;
}

if (typeof module !== "undefined") module.exports = { TRICKS, attackKey, designAttacks, findRoutes, inventAttack, isVariation };
