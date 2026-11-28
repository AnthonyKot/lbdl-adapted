// Core for the Chapter 6 gridworld: tabular Q-learning with epsilon-greedy exploration.
(function (global) {
  "use strict";
  // Map legend: . empty, # wall, G goal (+10, terminal), P pit (-10, terminal), S start
  const MAP = [
    "S...#....",
    ".##.#.##.",
    "....#..#.",
    ".#.....#.",
    ".#.##P.#.",
    ".#.....#G"
  ];
  const H = MAP.length, W = MAP[0].length;
  const ACTS = [[0, -1], [1, 0], [0, 1], [-1, 0]]; // up right down left as [dx, dy]
  function cell(x, y) { return (x < 0 || y < 0 || x >= W || y >= H) ? "#" : MAP[y][x]; }
  function start() { for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) if (MAP[y][x] === "S") return [x, y]; }

  function Agent(seed) {
    this.Q = new Float64Array(W * H * 4);
    let s = seed || 1;
    this.rand = function () { s |= 0; s = s + 0x6d2b79f5 | 0; let t = Math.imul(s ^ s >>> 15, 1 | s); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
    this.pos = start(); this.episodes = 0; this.steps = 0; this.epSteps = 0; this.returns = [];
    this.epReturn = 0;
  }
  Agent.prototype.best = function (x, y) {
    const i = (y * W + x) * 4; let b = 0;
    for (let a = 1; a < 4; a++) if (this.Q[i + a] > this.Q[i + b]) b = a;
    return b;
  };
  Agent.prototype.value = function (x, y) { const i = (y * W + x) * 4; return Math.max(this.Q[i], this.Q[i + 1], this.Q[i + 2], this.Q[i + 3]); };
  // One environment step + Q update. Returns event string or null.
  Agent.prototype.step = function (gamma, eps, alpha) {
    const x = this.pos[0], y = this.pos[1];
    const a = this.rand() < eps ? Math.floor(this.rand() * 4) : this.best(x, y);
    let nx = x + ACTS[a][0], ny = y + ACTS[a][1];
    if (cell(nx, ny) === "#") { nx = x; ny = y; }
    const c = cell(nx, ny);
    let r = -0.1, done = false;
    if (c === "G") { r = 10; done = true; } else if (c === "P") { r = -10; done = true; }
    const target = done ? r : r + gamma * this.value(nx, ny);
    const i = (y * W + x) * 4 + a;
    this.Q[i] += alpha * (target - this.Q[i]);
    this.steps++; this.epSteps++; this.epReturn += r;
    if (done || this.epSteps > 200) {
      this.returns.push(this.epReturn); this.episodes++; this.epSteps = 0; this.epReturn = 0; this.pos = start();
      return done ? c : "timeout";
    }
    this.pos = [nx, ny];
    return null;
  };
  // Greedy rollout length from start (to check learning)
  Agent.prototype.greedyPath = function () {
    let p = start(); const path = [p.slice()];
    for (let k = 0; k < 60; k++) {
      const a = this.best(p[0], p[1]); let nx = p[0] + ACTS[a][0], ny = p[1] + ACTS[a][1];
      if (cell(nx, ny) === "#") { nx = p[0]; ny = p[1]; }
      p = [nx, ny]; path.push(p.slice());
      if (cell(nx, ny) === "G" || cell(nx, ny) === "P") break;
    }
    return path;
  };
  const api = { MAP: MAP, W: W, H: H, ACTS: ACTS, cell: cell, Agent: Agent };
  global.GridRL = api;
  if (typeof module !== "undefined") module.exports = api;
})(typeof window !== "undefined" ? window : globalThis);
