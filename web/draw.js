// Draws the network, Argus and Wraith, and animates events from rules.js.
// It only shows what it is told: nothing here decides what happens.
"use strict";

const WIDTH = 1000;
const HEIGHT = 560;
let PLACES = []; // Where each machine of the current map is drawn
const SHAPES = {
  internet: "globe", firewall: "wall", workstation: "computer", website: "browser", mail: "envelope",
  server: "rack", files: "folder", backup: "discs", database: "vault",
};
const ROWS = { 1: [290], 2: [165, 420], 3: [108, 283, 458] };

/** Internet on the left, then the machines it reaches, those next to the database, and the database. */
function layOut({ adjacency }) {
  const last = adjacency.length - 1;
  const places = [];
  places[0] = { x: 128, y: 300 };
  places[last] = { x: 845, y: 290 }; // Leaves room for Argus on its right
  for (const [column, x] of [[adjacency[0], 365], [adjacency[last], 625]]) {
    // Every second machine sits further right, so links within a column stay visible
    column.forEach((host, i) => { places[host] = { x: x + (i % 2) * 62, y: ROWS[column.length][i] }; });
  }
  return places;
}
const TEAL = "#35d6c4";
const GOLD = "#f2c14e";
const RED = "#ff4565";
const STEEL = "#8fa6d4";
const calmMotion = matchMedia("(prefers-reduced-motion: reduce)");

const mix = (a, b, p) => a + (b - a) * p;
const ease = (p) => (p < 0.5 ? 2 * p * p : 1 - (-2 * p + 2) ** 2 / 2);
const beside = (host, side) => ({ x: PLACES[host].x + side * (side > 0 ? 82 : 74), y: PLACES[host].y + 34 });

class Stage {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.effects = new Set();
    this.speed = 1;
    this.shake = 0;
    this.textScale = 1;
    this.cables = [];
    this.hosts = [];
    this.argus = { x: 0, y: 0, swing: 0, lift: 0 };
    this.wraith = { x: 0, y: 0, alpha: 0, lean: 0 };
    new ResizeObserver(() => this.resize()).observe(canvas);
    requestAnimationFrame((t) => this.frame(t));
  }

  setMap(map) {
    PLACES = layOut(map);
    this.kinds = map.hosts.map((host) => host.kind);
    this.cables = map.adjacency.flatMap((others, a) => others.filter((b) => b > a).map((b) => [a, b]));
    this.hosts = PLACES.map(() => ({ infected: false, unseen: false, state: 0, decoy: false, watched: false, ticks: 0 }));
    this.path = null;
    Object.assign(this.argus, beside(PLACES.length - 1, 1), { swing: 0, lift: 0 });
    Object.assign(this.wraith, beside(0, -1), { alpha: 1, lean: 0 });
  }

  resize() {
    const ratio = Math.min(2, devicePixelRatio || 1);
    this.canvas.width = Math.round(this.canvas.clientWidth * ratio);
    this.canvas.height = Math.round(this.canvas.clientHeight * ratio);
    // The whole scene shrinks on phones, so text there is drawn larger
    this.textScale = Math.min(1.7, Math.max(1, 640 / this.canvas.clientWidth));
  }

  /** Show the current state. With `reveal` off, only what the defender has detected. */
  sync(game, reveal) {
    this.reveal = reveal;
    this.path = reveal ? game.route : null;
    game.compromised.forEach((infected, host) => {
      const seen = game.seenCompromised[host];
      Object.assign(this.hosts[host], {
        infected: seen || (reveal && infected),
        unseen: reveal && infected && !seen,
        state: game.availability[host],
        ticks: game.restoreTicks[host],
        decoy: game.decoyShown[host],
        watched: game.monitored[host],
      });
    });
    const at = reveal ? game.redHost : this.suspectedHost(game);
    if (at !== null) Object.assign(this.wraith, beside(at, -1));
    this.wraith.alpha = reveal || at !== null ? 1 : 0;
  }

  /** Where the defender would guess Wraith is: the flagged machine nearest the database, then the latest. */
  suspectedHost(game) {
    const hops = (host) => game.data.mapFeatures[host][3];
    const foundAt = (host) => game.evidence.hosts[host].lastFound;
    const flagged = [...game.seenCompromised.keys()].filter((host) => game.seenCompromised[host] && host !== game.entry);
    flagged.sort((a, b) => hops(a) - hops(b) || foundAt(b) - foundAt(a));
    return flagged[0] ?? null;
  }

  /** Run `draw(progress)` every frame for a while, on top of the scene. */
  effect(ms, draw) {
    const duration = (ms * (calmMotion.matches ? 0.5 : 1)) / this.speed;
    return new Promise((done) => {
      const effect = { start: performance.now(), duration, draw, done };
      this.effects.add(effect);
    });
  }

  move(who, to, ms, arc = 0) {
    const from = { x: who.x, y: who.y };
    return this.effect(ms, (p) => {
      who.x = mix(from.x, to.x, ease(p));
      who.y = mix(from.y, to.y, ease(p)) - Math.sin(p * Math.PI) * arc;
    });
  }

  say(host, text, colour) {
    const { x, y } = PLACES[host];
    return this.effect(1100, (p) => {
      this.text(text, x, Math.max(42, y - 92) - p * 14, colour, 21, 1 - Math.max(0, p - 0.7) / 0.3);
    });
  }

  burst(x, y, colour, size = 60, count = 16) {
    return this.effect(520, (p) => {
      const c = this.ctx;
      c.strokeStyle = colour;
      c.globalAlpha = 1 - p;
      c.lineWidth = 3;
      for (let i = 0; i < count; i++) {
        const a = (i / count) * Math.PI * 2 + (i % 3);
        const far = size * ease(p) * (0.6 + ((i * 37) % 10) / 20);
        this.line(x + Math.cos(a) * far * 0.6, y + Math.sin(a) * far * 0.6, x + Math.cos(a) * far, y + Math.sin(a) * far);
      }
    });
  }

  /** Animate one event from Game.step(). */
  async play(event) {
    const host = this.hosts[event.host];
    const place = PLACES[event.host];
    if (event.type === "action") {
      await this.move(this.argus, beside(event.host, 1), 320, 26);
      await this.playAction(event, host, place);
    } else if (event.type === "spotted") {
      Object.assign(host, { infected: true, unseen: false });
      if (event.by === "decoy") host.decoy = false;
      // When Wraith is shown anyway, it may have moved on since
      if (!this.reveal) Object.assign(this.wraith, beside(event.host, -1), { alpha: 1 });
      this.burst(place.x, place.y - 20, GOLD, 90, 22);
      await this.say(event.host, event.by === "decoy" ? "Decoy tripped!" : "Spotted!", GOLD);
    } else if (event.type === "restored") {
      Object.assign(host, { state: 0, infected: false, unseen: false, ticks: 0 });
      await this.say(event.host, "Restored", TEAL);
    } else if (event.type === "reconnected") {
      host.state = 0;
      this.burst(place.x, place.y - 20, TEAL, 100, 26);
      await this.say(event.host, "Broke out!", RED);
    } else if (event.type === "sidestepped") {
      if (this.reveal) await this.say(event.host, "Ignored the decoy", RED);
    } else if (this.reveal && event.from !== undefined) {
      await this.playRed(event);
    }
  }

  async playAction({ name, hit }, host, { x, y }) {
    const c = this.ctx;
    const at = PLACES.findIndex((p) => p.x === x);
    if (name === "MONITOR") {
      await this.effect(500, (p) => this.eye(x, y - 78, 20 * ease(p), GOLD, ease(p)));
      host.watched = true;
    } else if (name === "SCAN") {
      await this.effect(750, (p) => {
        const sweep = y - 60 + 90 * (p < 0.5 ? p * 2 : 2 - p * 2);
        c.fillStyle = "rgb(53 214 196 / 16%)";
        c.fillRect(x - 48, y - 60, 96, sweep - y + 60);
        c.strokeStyle = TEAL;
        c.lineWidth = 3;
        this.line(x - 52, sweep, x + 52, sweep);
      });
      if (hit) Object.assign(host, { infected: true, unseen: false });
      await this.say(at, hit ? "Intruder found!" : "Nothing found", hit ? RED : TEAL);
    } else if (name === "DECOY") {
      await this.effect(420, (p) => this.decoy(x - 34, y + 22 - (1 - ease(p)) * 50, ease(p)));
      host.decoy = true;
    } else if (name === "KILL") {
      await this.effect(260, (p) => {
        this.argus.swing = Math.sin(p * Math.PI);
        c.strokeStyle = TEAL;
        c.lineWidth = 7 * (1 - p) + 1;
        c.beginPath();
        c.arc(x + 14, y - 10, 62, -1.9 - ease(p) * 2.2, -1.5 - ease(p) * 1.4, true);
        c.stroke();
      });
      this.argus.swing = 0;
      if (hit) {
        Object.assign(host, { infected: false, unseen: false });
        this.burst(x - 50, y, RED, 80, 24);
        if (!this.reveal) this.wraith.alpha = 0;
      }
      await this.say(at, hit ? "Thrown out!" : "No hit", hit ? TEAL : STEEL);
    } else if (name === "ISOLATE") {
      await this.effect(520, (p) => {
        this.argus.lift = ease(p);
        this.dome(x, y, ease(p));
      });
      this.argus.lift = 0;
      host.state = 1;
      await this.say(at, "Isolated", TEAL);
    } else if (name === "RESTORE") {
      Object.assign(host, { state: 2, ticks: 5 });
      await this.say(at, "Restoring", GOLD);
    }
  }

  async playRed({ type, from, to }) {
    const start = beside(from, -1);
    const end = beside(to, -1);
    if (type === "moved") {
      Object.assign(this.wraith, start, { alpha: 1 });
      this.effect(420, (p) => {
        const c = this.ctx;
        c.strokeStyle = RED;
        c.globalAlpha = 1 - p * 0.6;
        c.lineWidth = 9 * (1 - p) + 1;
        const tail = Math.max(0, ease(p) - 0.45);
        this.line(mix(start.x, end.x, tail), mix(start.y, end.y, tail) - 40, this.wraith.x, this.wraith.y - 40);
      });
      await this.move(this.wraith, end, 420, 10);
      Object.assign(this.hosts[to], { infected: true, unseen: true });
      if (!calmMotion.matches) this.shake = to === PLACES.length - 1 ? 16 : 5;
      await this.burst(PLACES[to].x, PLACES[to].y - 15, RED, 85, 20);
    } else if (type === "blocked") {
      const near = { x: mix(start.x, end.x, 0.4), y: mix(start.y, end.y, 0.4) };
      await this.move(this.wraith, near, 200);
      this.burst(near.x + 24, near.y - 40, GOLD, 70, 18);
      this.say(from, "Blocked!", GOLD);
      await this.move(this.wraith, start, 420, 24);
    } else if (type === "rerouted") {
      this.say(to, "New path!", RED);
      await this.move(this.wraith, end, 420, 40);
    } else if (type === "evicted") {
      this.wraith.lean = -0.7;
      await this.move(this.wraith, end, 560, 95);
      this.wraith.lean = 0;
    }
  }

  // ---- Drawing ---------------------------------------------------------- //

  frame(now) {
    const c = this.ctx;
    this.now = calmMotion.matches ? 0 : now / 1000;
    c.setTransform(this.canvas.width / WIDTH, 0, 0, this.canvas.height / HEIGHT, 0, 0);
    c.clearRect(0, 0, WIDTH, HEIGHT);
    if (this.shake > 0.3) {
      c.translate((Math.random() - 0.5) * this.shake, (Math.random() - 0.5) * this.shake);
      this.shake *= 0.9;
    }
    this.room();
    for (const cable of this.cables) this.cable(...cable);
    if (this.path) this.plannedPath();
    this.hosts.forEach((host, i) => this.host(host, PLACES[i], i));
    this.drawWraith();
    this.drawArgus();
    for (const effect of this.effects) {
      const p = Math.min(1, Math.max(0, (now - effect.start) / effect.duration));
      c.save();
      effect.draw(p);
      c.restore();
      if (p === 1) {
        this.effects.delete(effect);
        effect.done();
      }
    }
    requestAnimationFrame((t) => this.frame(t));
  }

  line(x1, y1, x2, y2) {
    this.ctx.beginPath();
    this.ctx.moveTo(x1, y1);
    this.ctx.lineTo(x2, y2);
    this.ctx.stroke();
  }

  text(text, x, y, colour, size = 16, alpha = 1) {
    const c = this.ctx;
    c.save();
    c.globalAlpha = Math.max(0, alpha);
    c.font = `700 ${size * this.textScale}px Bahnschrift, "DIN Alternate", "Roboto Condensed", "Ubuntu Condensed", system-ui, sans-serif`;
    c.textAlign = "center";
    c.lineWidth = 5;
    c.lineJoin = "round";
    c.strokeStyle = "#0a1020";
    c.strokeText(text, x, y);
    c.fillStyle = colour;
    c.fillText(text, x, y);
    c.restore();
  }

  room() {
    const c = this.ctx;
    const glow = c.createLinearGradient(0, 0, WIDTH, 0);
    glow.addColorStop(0, "#2a0f22");
    glow.addColorStop(0.25, "#0e1429");
    glow.addColorStop(1, "#0b2130");
    c.fillStyle = glow;
    c.fillRect(-20, -20, WIDTH + 40, HEIGHT + 40);

    c.strokeStyle = "rgb(120 150 210 / 9%)";
    c.lineWidth = 1;
    for (let i = -14; i <= 14; i++) this.line(500 + i * 42, 0, 500 + i * 105, HEIGHT);
    for (let i = 0; i < 12; i++) this.line(0, (i * i * HEIGHT) / 121, WIDTH, (i * i * HEIGHT) / 121);

    c.setLineDash([3, 9]);
    c.strokeStyle = "rgb(255 69 101 / 45%)";
    c.lineWidth = 2;
    this.line(228, 24, 228, HEIGHT - 24);
    c.setLineDash([]);
    if (this.textScale > 1.2) return; // No room for these on a phone
    this.text("Outside", 128, 30, "#c98a9c", 17);
    this.text("Your network", 296, 30, "#7fb9bd", 17);
  }

  cable(a, b) {
    const c = this.ctx;
    const from = PLACES[a];
    const to = PLACES[b];
    const cut = this.hosts[a].state === 1 || this.hosts[b].state === 1;
    c.save();
    c.strokeStyle = cut ? "#2a3350" : "#33589a";
    c.lineWidth = 4;
    if (cut) c.setLineDash([5, 12]);
    this.line(from.x, from.y, to.x, to.y);
    if (!cut) {
      c.fillStyle = "#8fc4ff";
      for (let i = 0; i < 2; i++) {
        const p = (this.now * 0.22 + i / 2 + a * 0.17) % 1;
        c.beginPath();
        c.arc(mix(from.x, to.x, p), mix(from.y, to.y, p), 3, 0, 7);
        c.fill();
      }
    }
    c.restore();
  }

  /** Where Wraith means to go, marching red dashes. */
  plannedPath() {
    const c = this.ctx;
    c.save();
    c.strokeStyle = RED;
    c.globalAlpha = 0.75;
    c.lineWidth = 2.5;
    c.setLineDash([10, 12]);
    c.lineDashOffset = -this.now * 30;
    c.beginPath();
    this.path.forEach((host, i) => {
      if (i === 0) c.moveTo(PLACES[host].x, PLACES[host].y + 9);
      else c.lineTo(PLACES[host].x, PLACES[host].y + 9);
    });
    c.stroke();
    c.restore();
  }

  host(host, { x, y }, id) {
    const c = this.ctx;
    const colour = host.infected ? RED : host.state === 0 ? "#6fa8ff" : "#5d6b8f";
    c.save();
    c.fillStyle = "#0d1530";
    c.strokeStyle = colour;
    c.lineWidth = 2.5;
    c.beginPath();
    c.ellipse(x, y + 26, 50, 15, 0, 0, 7);
    c.fill();
    c.stroke();
    c.translate(x, y);
    c.fillStyle = "#16224a";
    c.lineWidth = 3;
    c.lineJoin = c.lineCap = "round";
    this[SHAPES[this.kinds[id]]](c, colour, host.infected);
    if (host.infected) this.cracks(c, id);
    c.restore();

    if (host.state === 1) this.dome(x, y, 1);
    if (host.state === 2) this.drones(x, y, host.ticks);
    if (host.decoy) this.decoy(x - 34, y + 22, 1);
    if (host.watched) this.eye(x, y - 78, 17, GOLD, 1);
    const note = host.infected ? (host.unseen ? "breached, not yet seen" : "breached") : ["", "isolated", `restoring, ${host.ticks} left`][host.state];
    this.text(nameOf(id), x, y + 48 + 14 * this.textScale, "#dfe8f7", 18);
    if (note) this.text(note, x, y + 48 + 32 * this.textScale, host.infected ? "#ff8b9f" : STEEL, 14);
  }

  box(x, y, w, h, r = 4) {
    const c = this.ctx;
    c.beginPath();
    c.roundRect(x, y, w, h, r);
    c.fill();
    c.stroke();
  }

  globe(c) {
    c.beginPath();
    c.arc(0, -14, 34, 0, 7);
    c.fill();
    c.stroke();
    c.lineWidth = 1.5;
    for (const w of [12, 26]) {
      c.beginPath();
      c.ellipse(0, -14, w, 34, 0, 0, 7);
      c.stroke();
    }
    this.line(-34, -14, 34, -14);
    this.line(-29, -31, 29, -31);
    this.line(-29, 3, 29, 3);
  }

  wall(c) {
    for (let row = 0; row < 4; row++) {
      for (let i = 0; i < (row % 2 ? 3 : 2); i++) {
        if (row % 2) this.box(i === 0 ? -36 : i === 1 ? -17 : 19, 8 - row * 17, i === 1 ? 34 : 17, 14, 2);
        else this.box(-36 + i * 37, 8 - row * 17, 35, 14, 2);
      }
    }
  }

  computer(c, colour) {
    this.box(-36, -48, 72, 50, 5);
    this.line(0, 2, 0, 14);
    this.line(-18, 15, 18, 15);
    c.fillStyle = colour;
    c.globalAlpha = 0.75;
    for (let i = 0; i < 4; i++) c.fillRect(-27, -39 + i * 9, 18 + ((i * 23) % 34), 3);
    c.globalAlpha = 1;
  }

  rack(c, colour) {
    this.box(-28, -58, 56, 78, 5);
    for (let i = 0; i < 4; i++) {
      c.lineWidth = 1.5;
      this.box(-21, -51 + i * 17, 42, 12, 2);
      c.fillStyle = Math.sin(this.now * 5 + i * 2) > -0.3 ? colour : "#16224a";
      c.fillRect(10, -47 + i * 17, 5, 4);
      c.fillStyle = "#16224a";
    }
  }

  browser(c, colour) {
    this.box(-38, -52, 76, 66, 6);
    this.line(-38, -36, 38, -36);
    c.fillStyle = colour;
    for (let i = 0; i < 3; i++) c.fillRect(-31 + i * 9, -47, 5, 5);
    c.globalAlpha = 0.75;
    c.fillRect(-29, -27, 26, 18);
    for (let i = 0; i < 3; i++) c.fillRect(4, -27 + i * 8, 25, 3);
    c.fillRect(-29, -1, 58, 3);
    c.globalAlpha = 1;
  }

  envelope(c) {
    this.box(-38, -44, 76, 54, 5);
    c.beginPath();
    c.moveTo(-36, -41);
    c.lineTo(0, -12);
    c.lineTo(36, -41);
    c.stroke();
    c.lineWidth = 1.5;
    this.line(-36, 7, -11, -20);
    this.line(36, 7, 11, -20);
  }

  folder(c) {
    c.beginPath();
    c.moveTo(-38, 12);
    c.lineTo(-38, -46);
    c.lineTo(-12, -46);
    c.lineTo(-4, -36);
    c.lineTo(38, -36);
    c.lineTo(38, 12);
    c.closePath();
    c.fill();
    c.stroke();
    c.lineWidth = 1.5;
    this.box(-27, -27, 54, 30, 2);
    this.line(-19, -18, 19, -18);
    this.line(-19, -10, 10, -10);
  }

  discs(c) {
    for (let i = 0; i < 3; i++) {
      const y = 8 - i * 21;
      c.beginPath();
      c.ellipse(0, y, 33, 10, 0, 0, Math.PI);
      c.lineTo(-33, y - 15);
      c.ellipse(0, y - 15, 33, 10, 0, Math.PI, Math.PI * 2);
      c.lineTo(33, y);
      c.fill();
      c.stroke();
      c.beginPath();
      c.ellipse(0, y - 15, 33, 10, 0, 0, Math.PI * 2);
      c.stroke();
    }
  }

  vault(c, colour, infected) {
    c.strokeStyle = infected ? RED : GOLD;
    this.box(-40, -60, 80, 82, 8);
    c.beginPath();
    c.arc(0, -19, 27, 0, 7);
    c.stroke();
    const open = infected ? 0.8 : 0;
    for (let i = 0; i < 6; i++) {
      const a = (i * Math.PI) / 3 + open;
      this.line(Math.cos(a) * 8, -19 + Math.sin(a) * 8, Math.cos(a) * 19, -19 + Math.sin(a) * 19);
    }
    c.beginPath();
    c.arc(0, -19, 8, 0, 7);
    c.stroke();
  }

  cracks(c, seed) {
    c.strokeStyle = RED;
    c.lineWidth = 2;
    for (let i = 0; i < 5; i++) {
      const a = i * 1.26 + seed;
      c.beginPath();
      c.moveTo(0, -18);
      c.lineTo(Math.cos(a) * 14, -18 + Math.sin(a) * 14);
      c.lineTo(Math.cos(a + 0.35) * 25, -18 + Math.sin(a + 0.35) * 25);
      c.lineTo(Math.cos(a + 0.1) * 36, -18 + Math.sin(a + 0.1) * 34);
      c.stroke();
    }
  }

  dome(x, y, p) {
    const c = this.ctx;
    c.save();
    c.fillStyle = "rgb(53 214 196 / 13%)";
    c.strokeStyle = TEAL;
    c.lineWidth = 2.5;
    c.beginPath();
    c.ellipse(x, y + 26, 60, 92 * p, 0, Math.PI, 0);
    c.ellipse(x, y + 26, 60, 17, 0, 0, Math.PI);
    c.fill();
    c.stroke();
    c.lineWidth = 1;
    c.globalAlpha = 0.5;
    for (const w of [20, 42]) {
      c.beginPath();
      c.ellipse(x, y + 26, w, 92 * p, 0, Math.PI, 0);
      c.stroke();
    }
    c.restore();
  }

  drones(x, y, ticks) {
    const c = this.ctx;
    c.save();
    c.strokeStyle = c.fillStyle = GOLD;
    c.lineWidth = 2;
    for (let i = 0; i < 3; i++) {
      const a = this.now * 1.8 + (i * Math.PI * 2) / 3;
      const dx = x + Math.cos(a) * 52;
      const dy = y - 24 + Math.sin(a) * 26;
      c.fillRect(dx - 5, dy - 3, 10, 6);
      this.line(dx - 9, dy - 6, dx + 9, dy - 6);
    }
    c.lineWidth = 5;
    c.beginPath();
    c.arc(x, y - 18, 46, -Math.PI / 2, -Math.PI / 2 + ((5 - ticks) / 5) * Math.PI * 2);
    c.stroke();
    c.restore();
  }

  decoy(x, y, alpha) {
    const c = this.ctx;
    c.save();
    c.globalAlpha = alpha * (0.8 + Math.sin(this.now * 4) * 0.2);
    c.fillStyle = "#4a3a10";
    c.strokeStyle = GOLD;
    c.lineWidth = 2;
    c.beginPath();
    c.moveTo(x - 10, y - 14);
    c.lineTo(x + 4, y - 14);
    c.lineTo(x + 10, y - 8);
    c.lineTo(x + 10, y + 12);
    c.lineTo(x - 10, y + 12);
    c.closePath();
    c.fill();
    c.stroke();
    this.line(x - 5, y - 3, x + 5, y - 3);
    this.line(x - 5, y + 3, x + 5, y + 3);
    c.restore();
  }

  /** The eye motif: Argus's watch, on machines, shield and crest. */
  eye(x, y, size, colour, open) {
    const c = this.ctx;
    c.save();
    c.translate(x, y);
    c.strokeStyle = colour;
    c.fillStyle = "#0a1020";
    c.lineWidth = Math.max(1, size / 8);
    c.beginPath();
    c.moveTo(-size, 0);
    c.quadraticCurveTo(0, -size * open, size, 0);
    c.quadraticCurveTo(0, size * open, -size, 0);
    c.fill();
    c.stroke();
    c.fillStyle = colour;
    c.beginPath();
    c.arc(Math.sin(this.now * 0.9 + x) * size * 0.2, 0, size * 0.3 * open, 0, 7);
    c.fill();
    c.restore();
  }

  drawWraith() {
    const { x, y, alpha, lean } = this.wraith;
    if (alpha === 0) return;
    const c = this.ctx;
    c.save();
    c.globalAlpha = alpha;
    c.translate(x, y + Math.sin(this.now * 2.2) * 2);
    c.rotate(lean);
    const glitching = this.now % 2.7 < 0.16 && this.now > 0;
    if (glitching) {
      this.cloak(-6, "rgb(60 220 255 / 55%)");
      this.cloak(6, "rgb(255 40 150 / 55%)");
    }
    this.cloak(glitching ? (Math.random() - 0.5) * 5 : 0, null);
    c.restore();
  }

  cloak(shift, ghost) {
    const c = this.ctx;
    const sway = (i) => Math.sin(this.now * 3 + i * 1.7) * 3;
    c.save();
    c.translate(shift, 0);
    c.lineJoin = "round";
    c.beginPath();
    c.moveTo(3, -104);
    c.quadraticCurveTo(21, -96, 20, -72);
    c.quadraticCurveTo(33, -62, 34, -36);
    c.lineTo(31 + sway(5), 2);
    for (let i = 4; i >= 0; i--) {
      c.lineTo(-24 + i * 12 + 6, -12);
      c.lineTo(-30 + i * 12 + sway(i), 4);
    }
    c.lineTo(-34, -36);
    c.quadraticCurveTo(-33, -62, -20, -72);
    c.quadraticCurveTo(-22, -96, 3, -104);
    c.closePath();
    if (ghost) {
      c.fillStyle = ghost;
      c.fill();
      c.restore();
      return;
    }
    const cloth = c.createLinearGradient(0, -104, 0, 4);
    cloth.addColorStop(0, "#5a1230");
    cloth.addColorStop(0.45, "#2c0a1c");
    cloth.addColorStop(1, "#14060f");
    c.fillStyle = cloth;
    c.strokeStyle = RED;
    c.lineWidth = 2.5;
    c.fill();
    c.stroke();

    // Folds, then the empty hood with its eyes
    c.strokeStyle = "rgb(255 69 101 / 30%)";
    c.lineWidth = 1.5;
    this.line(-13, -54, -19, -14);
    this.line(12, -54, 19, -14);
    c.fillStyle = "#050208";
    c.beginPath();
    c.ellipse(0, -78, 13.5, 18, 0, 0, 7);
    c.fill();
    c.save();
    c.shadowColor = RED;
    c.shadowBlur = 14;
    c.fillStyle = "#ff8096";
    for (const side of [-1, 1]) {
      c.beginPath();
      c.moveTo(side * 2.5, -76);
      c.lineTo(side * 11, -84);
      c.lineTo(side * 9.5, -76.5);
      c.closePath();
      c.fill();
    }
    c.restore();

    // Clawed hands over a floating keyboard
    c.fillStyle = "rgb(255 69 101 / 22%)";
    c.strokeStyle = RED;
    c.lineWidth = 1.5;
    c.beginPath();
    c.moveTo(-20, -30);
    c.lineTo(20, -30);
    c.lineTo(26, -20);
    c.lineTo(-26, -20);
    c.closePath();
    c.fill();
    c.stroke();
    c.strokeStyle = "#f2b6c2";
    c.lineWidth = 2;
    for (const side of [-1, 1]) {
      const tap = Math.sin(this.now * 13 + side * 2) * 2;
      for (let f = 0; f < 3; f++) this.line(side * (18 - f * 3), -44, side * (15 - f * 5), -29 + (f === 1 ? tap : -tap));
    }
    c.restore();
  }

  drawArgus() {
    const c = this.ctx;
    const { x, y, swing, lift } = this.argus;
    const breath = Math.sin(this.now * 1.8) * 1.2;
    c.save();
    c.translate(x, y);
    c.lineJoin = c.lineCap = "round";

    // Peacock-feather crest, streaming behind the helmet
    [[30, -128], [40, -110], [42, -91]].forEach(([fx, fy], i) => {
      const wave = Math.sin(this.now * 2 + i) * 2.5;
      c.strokeStyle = "#1c8f8a";
      c.lineWidth = 3;
      c.beginPath();
      c.moveTo(5, -96);
      c.quadraticCurveTo(14, fy, fx, fy + wave);
      c.stroke();
      c.fillStyle = "#1c8f8a";
      c.beginPath();
      c.ellipse(fx, fy + wave, 10, 7, 0, 0, 7);
      c.fill();
      c.fillStyle = GOLD;
      c.beginPath();
      c.arc(fx, fy + wave, 4.5, 0, 7);
      c.fill();
      c.fillStyle = "#123a7a";
      c.beginPath();
      c.arc(fx, fy + wave, 2.3, 0, 7);
      c.fill();
    });

    // Legs
    c.fillStyle = "#1d3f66";
    c.strokeStyle = TEAL;
    c.lineWidth = 2;
    this.box(-13, -36, 11, 34, 3);
    this.box(3, -36, 11, 34, 3);
    c.fillStyle = "#2f6a8f";
    this.box(-17, -6, 16, 7, 2);
    this.box(1, -6, 16, 7, 2);

    // Sword arm
    c.save();
    c.translate(20, -62 + breath);
    c.rotate(0.35 - swing * 2.6);
    c.fillStyle = "#2f6a8f";
    this.box(-4, 0, 9, 24, 4);
    c.strokeStyle = GOLD;
    c.lineWidth = 3;
    this.line(-7, 25, 8, 25);
    c.shadowColor = TEAL;
    c.shadowBlur = 12;
    c.strokeStyle = "#c9fff7";
    c.lineWidth = 4;
    this.line(0, 28, 2, 66);
    c.restore();

    // Body
    c.fillStyle = "#24557f";
    c.beginPath();
    c.moveTo(-21, -70 + breath);
    c.lineTo(21, -70 + breath);
    c.lineTo(15, -34);
    c.lineTo(-15, -34);
    c.closePath();
    c.fill();
    c.stroke();
    this.eye(4, -54 + breath, 10, GOLD, 0.9);
    c.fillStyle = "#2f6a8f";
    c.beginPath();
    c.ellipse(20, -68 + breath, 10, 8, 0.3, 0, 7);
    c.fill();
    c.stroke();

    // Helmet, looking towards the attacker
    c.beginPath();
    c.moveTo(-14, -76 + breath);
    c.lineTo(-15, -92 + breath);
    c.quadraticCurveTo(-12, -108 + breath, 2, -108 + breath);
    c.quadraticCurveTo(15, -106 + breath, 15, -90 + breath);
    c.lineTo(12, -74 + breath);
    c.closePath();
    c.fill();
    c.stroke();
    c.save();
    c.shadowColor = TEAL;
    c.shadowBlur = 10;
    c.strokeStyle = "#c9fff7";
    c.lineWidth = 4;
    this.line(-12, -90 + breath, 2, -90 + breath);
    c.lineWidth = 2.5;
    this.line(-7, -88 + breath, -7, -79 + breath);
    c.restore();

    // Ringed star shield
    c.translate(-20, -44 + breath - lift * 26);
    c.lineWidth = 1.5;
    c.strokeStyle = "#0a1020";
    for (const [radius, colour] of [[28, "#d02a3c"], [22.5, "#eef2f8"], [17, "#d02a3c"], [11.5, "#2456b8"]]) {
      c.fillStyle = colour;
      c.beginPath();
      c.arc(0, 0, radius, 0, 7);
      c.fill();
      c.stroke();
    }
    c.fillStyle = "#eef2f8";
    c.beginPath();
    for (let i = 0; i < 10; i++) {
      const a = (i * Math.PI) / 5 - Math.PI / 2;
      const r = i % 2 ? 4 : 10;
      c.lineTo(Math.cos(a) * r, Math.sin(a) * r);
    }
    c.closePath();
    c.fill();
    // Light on the metal
    c.fillStyle = "rgb(255 255 255 / 20%)";
    c.beginPath();
    c.moveTo(0, 0);
    c.arc(0, 0, 27, -2.5, -1.8);
    c.closePath();
    c.fill();
    c.restore();
  }
}
