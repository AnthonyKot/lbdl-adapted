// Core for the "value of depth" demo: an 8-layer 2D tanh network trained with Adam on a toy task.
(function (global) {
  "use strict";
  function rng(s) { return function () { s |= 0; s = s + 0x6d2b79f5 | 0; let t = Math.imul(s ^ s >>> 15, 1 | s); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
  function gauss(r) { let u = 0, v = 0; while (!u) u = r(); while (!v) v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }

  // Two interleaved half-moons, scaled to roughly [-1, 1]^2.
  function moons(n, noise, seed) {
    const r = rng(seed), X = [], Y = [];
    for (let i = 0; i < n; i++) {
      const c = i % 2, t = Math.PI * r();
      let x = c ? 1 - Math.cos(t) : Math.cos(t), y = c ? 0.5 - Math.sin(t) : Math.sin(t);
      x = (x - 0.5) * 0.8 + noise * gauss(r); y = (y - 0.25) * 0.8 + noise * gauss(r);
      X.push([x, y]); Y.push(c);
    }
    return { X: X, Y: Y };
  }

  function Net(depth, seed) {
    const r = rng(seed);
    this.depth = depth;
    this.W = []; this.b = [];
    for (let d = 0; d < depth; d++) {
      this.W.push([1 + 0.5 * gauss(r), 0.5 * gauss(r), 0.5 * gauss(r), 1 + 0.5 * gauss(r)]);
      this.b.push([0.1 * gauss(r), 0.1 * gauss(r)]);
    }
    this.u = [gauss(r), gauss(r)]; this.c = 0;
    this.params = function () {
      const p = [];
      this.W.forEach(function (w) { p.push.apply(p, w); });
      this.b.forEach(function (b) { p.push.apply(p, b); });
      p.push(this.u[0], this.u[1], this.c);
      return p;
    };
    const n = depth * 6 + 3;
    this.m = new Float64Array(n); this.v = new Float64Array(n); this.t = 0;
  }

  // Forward: returns list of activations x^(0..D) and the logit.
  Net.prototype.forward = function (x) {
    const acts = [x];
    let h = x;
    for (let d = 0; d < this.depth; d++) {
      const W = this.W[d], b = this.b[d];
      h = [Math.tanh(W[0] * h[0] + W[1] * h[1] + b[0]), Math.tanh(W[2] * h[0] + W[3] * h[1] + b[1])];
      acts.push(h);
    }
    return { acts: acts, logit: this.u[0] * h[0] + this.u[1] * h[1] + this.c };
  };

  // One Adam step on the full batch with logistic (binary cross-entropy) loss. Returns loss & accuracy.
  Net.prototype.step = function (X, Y, lr) {
    const D = this.depth;
    const gW = this.W.map(function () { return [0, 0, 0, 0]; });
    const gb = this.b.map(function () { return [0, 0]; });
    const gu = [0, 0]; let gc = 0, loss = 0, correct = 0;
    for (let i = 0; i < X.length; i++) {
      const f = this.forward(X[i]);
      const p = 1 / (1 + Math.exp(-f.logit));
      loss += -(Y[i] ? Math.log(p + 1e-12) : Math.log(1 - p + 1e-12));
      if ((p > 0.5) === (Y[i] === 1)) correct++;
      const dl = p - Y[i];                       // dLoss/dlogit
      const hD = f.acts[D];
      gu[0] += dl * hD[0]; gu[1] += dl * hD[1]; gc += dl;
      let g = [dl * this.u[0], dl * this.u[1]];  // dLoss/dx^(D)
      for (let d = D - 1; d >= 0; d--) {
        const out = f.acts[d + 1], inp = f.acts[d], W = this.W[d];
        const z0 = g[0] * (1 - out[0] * out[0]), z1 = g[1] * (1 - out[1] * out[1]); // through tanh
        gW[d][0] += z0 * inp[0]; gW[d][1] += z0 * inp[1]; gW[d][2] += z1 * inp[0]; gW[d][3] += z1 * inp[1];
        gb[d][0] += z0; gb[d][1] += z1;
        g = [W[0] * z0 + W[2] * z1, W[1] * z0 + W[3] * z1]; // multiply by W^T (Jacobian transpose)
      }
    }
    const n = X.length;
    const grads = [];
    gW.forEach(function (w) { grads.push(w[0] / n, w[1] / n, w[2] / n, w[3] / n); });
    gb.forEach(function (b) { grads.push(b[0] / n, b[1] / n); });
    grads.push(gu[0] / n, gu[1] / n, gc / n);
    // Adam
    this.t++;
    const b1 = 0.9, b2 = 0.999, eps = 1e-8, t = this.t;
    let k = 0, self = this;
    const upd = function (val) {
      self.m[k] = b1 * self.m[k] + (1 - b1) * grads[k];
      self.v[k] = b2 * self.v[k] + (1 - b2) * grads[k] * grads[k];
      const mh = self.m[k] / (1 - Math.pow(b1, t)), vh = self.v[k] / (1 - Math.pow(b2, t));
      const nv = val - lr * mh / (Math.sqrt(vh) + eps); k++; return nv;
    };
    for (let d = 0; d < D; d++) for (let j = 0; j < 4; j++) this.W[d][j] = upd(this.W[d][j]);
    for (let d = 0; d < D; d++) for (let j = 0; j < 2; j++) this.b[d][j] = upd(this.b[d][j]);
    this.u[0] = upd(this.u[0]); this.u[1] = upd(this.u[1]); this.c = upd(this.c);
    return { loss: loss / n, acc: correct / n };
  };

  const api = { moons: moons, Net: Net, rng: rng };
  global.DeepWarp = api;
  if (typeof module !== "undefined") module.exports = api;
})(typeof window !== "undefined" ? window : globalThis);
