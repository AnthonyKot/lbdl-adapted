// Core for the Chapter 7 2D diffusion demo. The denoiser is the exact MSE-optimal one for the (finite) dataset:
// E[x0 | xt] = softmax-weighted average of training points. A trained network approximates this function.
(function (global) {
  "use strict";
  function rng(s) { return function () { s |= 0; s = s + 0x6d2b79f5 | 0; let t = Math.imul(s ^ s >>> 15, 1 | s); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
  function gauss(r) { let u = 0, v = 0; while (!u) u = r(); while (!v) v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }

  function dataset(kind, n, seed) {
    const r = rng(seed), X = [], C = [];
    for (let i = 0; i < n; i++) {
      let x, y, c = 0;
      if (kind === "moons") {
        c = i % 2; const t = Math.PI * r();
        x = c ? 1 - Math.cos(t) : Math.cos(t); y = c ? 0.5 - Math.sin(t) : Math.sin(t);
        x = (x - 0.5) * 1.6; y = (y - 0.25) * 1.6;
        x += 0.06 * gauss(r); y += 0.06 * gauss(r);
      } else if (kind === "spiral") {
        const t = 0.6 + 3.6 * Math.PI * Math.sqrt(r()); const rad = 0.12 * t;
        x = rad * Math.cos(t); y = rad * Math.sin(t); x += 0.04 * gauss(r); y += 0.04 * gauss(r);
        c = t < 0.6 + 1.8 * Math.PI ? 0 : 1;
      } else { // ring of 8 gaussians
        c = i % 8; const a = 2 * Math.PI * c / 8;
        x = 1.3 * Math.cos(a) + 0.08 * gauss(r); y = 1.3 * Math.sin(a) + 0.08 * gauss(r); c = c % 2;
      }
      X.push([x, y]); C.push(c);
    }
    return { X: X, C: C };
  }

  // cosine schedule for abar(t), t in [0, 1]
  function abar(t) { const s = 0.008; const f = function (u) { return Math.pow(Math.cos((u + s) / (1 + s) * Math.PI / 2), 2); }; return Math.max(1e-5, Math.min(0.99999, f(t) / f(0))); }

  // optimal x0 prediction given xt, restricted to points of class cls (or all if cls < 0)
  function x0hat(xt, a, data, cls) {
    const sa = Math.sqrt(a), v = 1 - a;
    let mx = -Infinity; const lw = new Float64Array(data.X.length);
    for (let i = 0; i < data.X.length; i++) {
      if (cls >= 0 && data.C[i] !== cls) { lw[i] = -Infinity; continue; }
      const dx = xt[0] - sa * data.X[i][0], dy = xt[1] - sa * data.X[i][1];
      lw[i] = -(dx * dx + dy * dy) / (2 * v); if (lw[i] > mx) mx = lw[i];
    }
    let z = 0, ex = 0, ey = 0;
    for (let i = 0; i < data.X.length; i++) { if (lw[i] === -Infinity) continue; const w = Math.exp(lw[i] - mx); z += w; ex += w * data.X[i][0]; ey += w * data.X[i][1]; }
    return [ex / z, ey / z];
  }

  // One reverse step from time t to time s < t. guidance w: x0 = x0c + w (x0c - x0u). stochastic: DDPM-like (eta=1) vs DDIM (eta=0)
  function step(xt, t, s, data, cls, w, eta, r) {
    const at = abar(t), as = abar(s);
    let x0;
    if (cls >= 0) {
      const xc = x0hat(xt, at, data, cls);
      if (w !== 0) { const xu = x0hat(xt, at, data, -1); x0 = [xc[0] + w * (xc[0] - xu[0]), xc[1] + w * (xc[1] - xu[1])]; } else x0 = xc;
    } else x0 = x0hat(xt, at, data, -1);
    const eps = [(xt[0] - Math.sqrt(at) * x0[0]) / Math.sqrt(1 - at), (xt[1] - Math.sqrt(at) * x0[1]) / Math.sqrt(1 - at)];
    const sigma = eta * Math.sqrt((1 - as) / (1 - at) * (1 - at / as));
    const c = Math.sqrt(Math.max(0, 1 - as - sigma * sigma));
    return [Math.sqrt(as) * x0[0] + c * eps[0] + sigma * gauss(r), Math.sqrt(as) * x0[1] + c * eps[1] + sigma * gauss(r)];
  }

  const api = { dataset: dataset, abar: abar, x0hat: x0hat, step: step, rng: rng, gauss: gauss };
  global.Diffusion2D = api;
  if (typeof module !== "undefined") module.exports = api;
})(typeof window !== "undefined" ? window : globalThis);
