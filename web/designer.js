// How Wraith builds attacks: a path through the network plus up to three tricks.
// Mirrors env/attacks.py. Wraith invents new ones by changing what already works.
"use strict";

const TRICKS = ["fast", "decoy_wise", "rooted", "rerouting", "backdoor", "disguised", "breakout"];
const MAX_TRICKS = 3;
// Pairs that make no sense together, or that no defence could detect
const IMPOSSIBLE = [["decoy_wise", "disguised"], ["rooted", "backdoor"], ["rerouting", "breakout"]];
// how: what Wraith does. clue: what gives it away. beat: what works against it.
const TRICK_TEXT = {
  fast: {
    word: "Quick", does: "moves every 1-2 turns", how: "An automated script breaks in without stopping.",
    clue: "It arrives sooner than most.", beat: "Set your defences early.",
  },
  decoy_wise: {
    word: "Quiet", does: "ignores decoys", how: "It checks files before opening them, so decoys never ring.",
    clue: "It's found next to a decoy that never rang.", beat: "Use Monitor or Scan.",
  },
  rooted: {
    word: "Rooted", does: "survives Kill", how: "It hides deep in the system and restarts itself.",
    clue: "Kill keeps missing.", beat: "Isolate the machine, or Restore it.",
  },
  rerouting: {
    word: "Shifting", does: "finds a way around isolation", how: "When a machine is cut off, it plans another path.",
    clue: "You isolate one machine and it turns up on another.", beat: "Kill it instead: it only changes path when it's blocked.",
  },
  backdoor: {
    word: "Backdoor", does: "comes straight back after Kill", how: "It leaves a hidden way in for when it's thrown out.",
    clue: "You throw it out and it's back at once.", beat: "Stop killing. Isolate the machine it returns to.",
  },
  disguised: {
    word: "Masked", does: "is hard to monitor or scan", how: "It looks like normal staff activity.",
    clue: "Decoys ring where monitoring saw nothing.", beat: "Use Decoys: it still opens them.",
  },
  breakout: {
    word: "Breakout", does: "breaks isolation after a while", how: "It stole an admin password and reconnects the machine.",
    clue: "An isolated machine comes back online by itself.", beat: "Isolate it again, or Restore it while it's held.",
  },
};
const REHEARSALS = 4; // Practice shifts against Argus per idea
const IDEAS = 6; // Ideas Wraith tries out before choosing

const isPossible = (tricks) => !IMPOSSIBLE.some(([a, b]) => tricks.includes(a) && tricks.includes(b));

/** Every set of tricks that works together. */
function trickSets() {
  let sets = [[]];
  let latest = sets;
  for (let size = 1; size <= MAX_TRICKS; size++) {
    latest = latest.flatMap((set) => TRICKS.slice(TRICKS.indexOf(set[set.length - 1]) + 1).map((t) => [...set, t]));
    sets = [...sets, ...latest];
  }
  return sets.filter(isPossible);
}

const tricksKey = (tricks) => tricks.join("+");

/** Is `b` one change away from `a`: one trick added, dropped or swapped? */
function isVariation(a, b) {
  const added = b.filter((t) => !a.includes(t)).length;
  const dropped = a.filter((t) => !b.includes(t)).length;
  return added + dropped > 0 && added <= 1 && dropped <= 1;
}

/**
 * Invent a set of tricks that is not in the library yet, and a path to use it on.
 * @param library   attacks seen so far, each {tricks, stolen, tries}
 * @param routes    paths on the map Wraith is about to attack
 * @param rehearse  (attack, practice number) => finished Game, defended by Argus
 * @returns {attack, parent}, or null when every design has been used
 */
function inventAttack(library, routes, rehearse, random = Math.random) {
  const used = new Set(library.map(({ tricks }) => tricksKey(tricks)));
  const unused = trickSets().filter((tricks) => !used.has(tricksKey(tricks)));
  const bySuccess = library
    .map((entry) => ({ ...entry, success: (entry.stolen + 0.5) / (entry.tries + 1), luck: random() }))
    .sort((a, b) => b.success - a.success || b.luck - a.luck);
  for (const { tricks: parent } of bySuccess) {
    const ideas = unused
      .filter((tricks) => isVariation(parent, tricks))
      .map((tricks) => ({ tricks, luck: random() }))
      .sort((a, b) => a.luck - b.luck)
      .slice(0, IDEAS)
      .map(({ tricks }) => {
        const attack = { route: routes[Math.floor(random() * routes.length)], tricks };
        const games = Array.from({ length: REHEARSALS }, (_, i) => rehearse(attack, i));
        return { attack, parent, defended: games.reduce((sum, game) => sum + game.score, 0) };
      });
    if (ideas.length > 0) return ideas.reduce((best, idea) => (idea.defended < best.defended ? idea : best));
  }
  return null;
}

if (typeof module !== "undefined") module.exports = { TRICKS, inventAttack, isVariation, trickSets };
