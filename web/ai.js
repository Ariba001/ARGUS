// Runs the trained graph network in the browser: the same sums as agents/gnn_encoder.py.
"use strict";

class Brain {
  /** @param data exported by scripts/export_web_data.py; brain.weights is base64 float32 */
  constructor(data) {
    const { shapes, weights, layers } = data.brain;
    const bytes = Uint8Array.from(atob(weights), (c) => c.charCodeAt(0));
    const numbers = new Float32Array(bytes.buffer);
    this.data = data;
    this.layers = layers;
    this.tensors = {};
    let start = 0;
    for (const [name, shape] of shapes) {
      const size = shape.reduce((a, b) => a * b, 1);
      this.tensors[name] = { shape, values: numbers.subarray(start, start + size) };
      start += size;
    }
  }

  linear(name, input) {
    const { shape, values } = this.tensors[`${name}.weight`];
    const bias = this.tensors[`${name}.bias`].values;
    return Array.from({ length: shape[0] }, (_, row) => {
      let sum = bias[row];
      for (let col = 0; col < shape[1]; col++) sum += values[row * shape[1] + col] * input[col];
      return sum;
    });
  }

  norm(name, input) {
    const scale = this.tensors[`${name}.weight`].values;
    const shift = this.tensors[`${name}.bias`].values;
    const mean = input.reduce((a, b) => a + b, 0) / input.length;
    const variance = input.reduce((a, b) => a + (b - mean) ** 2, 0) / input.length;
    return input.map((x, i) => ((x - mean) / Math.sqrt(variance + 1e-5)) * scale[i] + shift[i]);
  }

  head(name, input) {
    return this.linear(`${name}.2`, this.linear(`${name}.0`, input).map(relu));
  }

  /** Turn what the defender can see into a vector per host and a summary of the network. */
  encode(game) {
    const { adjacency, mapFeatures, maxSteps } = this.data;
    let hosts = mapFeatures.map((facts, host) => {
      const features = [
        ...game.seen(host), game.monitored[host] ? 1 : 0, ...facts, game.turn / maxSteps,
        ...game.evidence.features(host),
      ];
      return this.linear("embed", features).map(relu);
    });
    for (let layer = 0; layer < this.layers; layer++) {
      const name = `layers.${layer}`;
      hosts = hosts.map((own, host) => {
        const heard = own.map((_, i) => average(adjacency[host].map((other) => hosts[other][i])));
        const a = this.linear(`${name}.own`, own);
        const b = this.linear(`${name}.neighbours`, heard);
        return this.norm(`${name}.norm`, own.map((x, i) => x + relu(a[i] + b[i])));
      });
    }
    const column = (i) => hosts.map((h) => h[i]);
    const summary = [
      ...hosts[0].map((_, i) => average(column(i))),
      ...hosts[0].map((_, i) => Math.max(...column(i))),
    ];
    return { hosts, summary };
  }

  /** Score waiting and every action on every host. */
  scores(game) {
    const { hosts, summary } = this.encode(game);
    return {
      wait: this.head("noop", summary)[0],
      hosts: hosts.map((h) => this.head("host_actions", [...h, ...summary])), // [host][kind]
    };
  }

  decodeLogits(game) {
    return this.head("decoder", this.encode(game).summary);
  }

  /** Guess the attack from the evidence: a chance per trick and per route. */
  suspicions(game) {
    const logits = this.decodeLogits(game);
    const count = this.data.tricks.length;
    const tricks = logits.slice(0, count).map((x) => 1 / (1 + Math.exp(-x)));
    const top = Math.max(...logits.slice(count));
    const routes = logits.slice(count).map((x) => Math.exp(x - top));
    const total = routes.reduce((a, b) => a + b, 0);
    return { tricks, routes: routes.map((x) => x / total) };
  }

  /** The same guess as a chance for each attack in a list of all possible designs. */
  attackChances(game, designs) {
    const { tricks, routes } = this.suspicions(game);
    const weights = designs.map(({ route, tricks: used }) => this.data.tricks.reduce(
      (chance, trick, i) => chance * (used.includes(trick) ? tricks[i] : 1 - tricks[i]),
      routes[this.data.routes.findIndex((r) => r.join() === route.join())],
    ));
    const total = weights.reduce((a, b) => a + b, 0);
    return weights.map((w) => w / total);
  }

  /** Legal moves with their probabilities, best first. A null action means wait. */
  choices(game) {
    const { wait, hosts } = this.scores(game);
    const moves = [{ action: null, score: wait }];
    for (let kind = 0; kind < hosts[0].length; kind++) {
      for (let host = 0; host < hosts.length; host++) {
        if (game.isLegal(kind, host)) moves.push({ action: { kind, host }, score: hosts[host][kind] });
      }
    }
    const top = Math.max(...moves.map((m) => m.score));
    const total = moves.reduce((sum, m) => sum + Math.exp(m.score - top), 0);
    for (const move of moves) move.chance = Math.exp(move.score - top) / total;
    return moves.sort((a, b) => b.score - a.score);
  }
}

const relu = (x) => Math.max(0, x);
const average = (values) => values.reduce((a, b) => a + b, 0) / Math.max(1, values.length);

if (typeof module !== "undefined") module.exports = { Brain };
