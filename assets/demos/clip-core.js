// Core for the Chapter 6 CLIP demo: two tiny linear encoders trained with the symmetric InfoNCE loss.
// Each "image" and "caption" is a raw feature vector produced from a hidden concept by a different random
// projection (so the two modalities look nothing alike); each encoder maps its modality to 2D and normalizes.
(function (global) {
  "use strict";
  function rng(s) { return function () { s |= 0; s = s + 0x6d2b79f5 | 0; let t = Math.imul(s ^ s >>> 15, 1 | s); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
  function gauss(r) { let u = 0, v = 0; while (!u) u = r(); while (!v) v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }
  const LABELS = ["dog", "cat", "car", "tree", "boat", "pizza", "guitar", "mountain"];
  const ZD = 4, DI = 6, DT = 5, E = 2;

  function World(seed) {
    const r = rng(seed);
    const mat = function (a, b) { const m = []; for (let i = 0; i < a; i++) { const row = []; for (let j = 0; j < b; j++) row.push(gauss(r)); m.push(row); } return m; };
    this.r = r;
    this.Z = LABELS.map(function () { return [0, 0, 0, 0].map(function () { return gauss(r); }); });
    this.A = mat(DI, ZD); this.B = mat(DT, ZD);
    this.Wi = mat(E, DI).map(function (row) { return row.map(function (v) { return 0.3 * v; }); });
    this.Wt = mat(E, DT).map(function (row) { return row.map(function (v) { return 0.3 * v; }); });
    this.adam = { m: new Float64Array(E * (DI + DT)), v: new Float64Array(E * (DI + DT)), t: 0 };
    this.steps = 0;
  }
  const mv = function (M, x) { return M.map(function (row) { return row.reduce(function (s, w, j) { return s + w * x[j]; }, 0); }); };
  World.prototype.raw = function (c, noise) {
    const z = this.Z[c], r = this.r;
    return {
      img: mv(this.A, z).map(function (v) { return v + noise * gauss(r); }),
      txt: mv(this.B, z).map(function (v) { return v + noise * 0.3 * gauss(r); })
    };
  };
  const norm = function (v) { const n = Math.hypot.apply(null, v) || 1e-9; return { u: v.map(function (x) { return x / n; }), n: n }; };
  World.prototype.embed = function (x, which) { return norm(mv(which === "img" ? this.Wi : this.Wt, x)).u; };

  // One training step on a batch containing every concept once. Returns {loss, acc, S} (S = similarity matrix).
  World.prototype.step = function (tau, lr, noise) {
    const N = LABELS.length, self = this;
    const data = LABELS.map(function (_, c) { return self.raw(c, noise); });
    const vi = data.map(function (d) { return mv(self.Wi, d.img); }), vt = data.map(function (d) { return mv(self.Wt, d.txt); });
    const ni = vi.map(norm), nt = vt.map(norm);
    const S = [];
    for (let i = 0; i < N; i++) { S.push([]); for (let j = 0; j < N; j++) S[i].push((ni[i].u[0] * nt[j].u[0] + ni[i].u[1] * nt[j].u[1]) / tau); }
    const G = S.map(function (row) { return row.map(function () { return 0; }); });
    let loss = 0, acc = 0;
    for (let i = 0; i < N; i++) { // rows: image -> which caption
      const m = Math.max.apply(null, S[i]); const e = S[i].map(function (v) { return Math.exp(v - m); }); const z = e.reduce(function (a, b) { return a + b; }, 0);
      loss += -Math.log(e[i] / z) / (2 * N);
      let arg = 0; for (let j = 0; j < N; j++) { G[i][j] += (e[j] / z - (i === j ? 1 : 0)) / (2 * N); if (S[i][j] > S[i][arg]) arg = j; }
      if (arg === i) acc += 0.5 / N;
    }
    for (let j = 0; j < N; j++) { // columns: caption -> which image
      const col = S.map(function (row) { return row[j]; });
      const m = Math.max.apply(null, col); const e = col.map(function (v) { return Math.exp(v - m); }); const z = e.reduce(function (a, b) { return a + b; }, 0);
      loss += -Math.log(e[j] / z) / (2 * N);
      let arg = 0; for (let i = 0; i < N; i++) { G[i][j] += (e[i] / z - (i === j ? 1 : 0)) / (2 * N); if (col[i] > col[arg]) arg = i; }
      if (arg === j) acc += 0.5 / N;
    }
    const gWi = this.Wi.map(function (r) { return r.map(function () { return 0; }); }), gWt = this.Wt.map(function (r) { return r.map(function () { return 0; }); });
    const back = function (du, nn, x, gW) { // through normalization then linear map
      const dot = du[0] * nn.u[0] + du[1] * nn.u[1];
      const dv = [(du[0] - dot * nn.u[0]) / nn.n, (du[1] - dot * nn.u[1]) / nn.n];
      for (let a = 0; a < E; a++) for (let b = 0; b < x.length; b++) gW[a][b] += dv[a] * x[b];
    };
    for (let i = 0; i < N; i++) {
      const du = [0, 0]; for (let j = 0; j < N; j++) { du[0] += G[i][j] * nt[j].u[0] / tau; du[1] += G[i][j] * nt[j].u[1] / tau; }
      back(du, ni[i], data[i].img, gWi);
    }
    for (let j = 0; j < N; j++) {
      const dt = [0, 0]; for (let i = 0; i < N; i++) { dt[0] += G[i][j] * ni[i].u[0] / tau; dt[1] += G[i][j] * ni[i].u[1] / tau; }
      back(dt, nt[j], data[j].txt, gWt);
    }
    // Adam over all weights
    const P = [], Gs = [];
    this.Wi.forEach(function (r, a) { r.forEach(function (_, b) { P.push([self.Wi, a, b]); Gs.push(gWi[a][b]); }); });
    this.Wt.forEach(function (r, a) { r.forEach(function (_, b) { P.push([self.Wt, a, b]); Gs.push(gWt[a][b]); }); });
    const ad = this.adam; ad.t++;
    for (let k = 0; k < P.length; k++) {
      ad.m[k] = 0.9 * ad.m[k] + 0.1 * Gs[k]; ad.v[k] = 0.999 * ad.v[k] + 0.001 * Gs[k] * Gs[k];
      const mh = ad.m[k] / (1 - Math.pow(0.9, ad.t)), vh = ad.v[k] / (1 - Math.pow(0.999, ad.t));
      P[k][0][P[k][1]][P[k][2]] -= lr * mh / (Math.sqrt(vh) + 1e-8);
    }
    this.steps++;
    return { loss: loss, acc: acc, S: S };
  };
  const api = { World: World, LABELS: LABELS };
  global.ClipToy = api;
  if (typeof module !== "undefined") module.exports = api;
})(typeof window !== "undefined" ? window : globalThis);
