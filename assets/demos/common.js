// Small shared helpers for demos (Chapter 3 onwards).
(function (global) {
  "use strict";
  const K = {};
  K.cssVar = function (n) { return getComputedStyle(document.documentElement).getPropertyValue(n).trim(); };
  K.canvas = function (canvas, aspect) {
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth, h = Math.round(w * aspect);
    canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr); canvas.style.height = h + "px";
    const ctx = canvas.getContext("2d"); ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx: ctx, w: w, h: h };
  };
  K.rng = function (s) { return function () { s |= 0; s = s + 0x6d2b79f5 | 0; let t = Math.imul(s ^ s >>> 15, 1 | s); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; };
  K.gauss = function (r) { let u = 0, v = 0; while (!u) u = r(); while (!v) v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); };
  K.colors = function () {
    return { fg: K.cssVar("--fg"), muted: K.cssVar("--fg-muted"), rule: K.cssVar("--rule"), accent: K.cssVar("--accent"),
      added: K.cssVar("--added"), modern: K.cssVar("--modern"), warn: K.cssVar("--warn"), bg: K.cssVar("--bg"), red: "#d1495b", sans: K.cssVar("--sans") };
  };
  // Re-run fn on resize/theme change, plus once on start.
  K.live = function (fn) { window.addEventListener("resize", fn); document.addEventListener("themechange", fn); fn(); };
  K.onReady = function (selector, init) {
    document.addEventListener("DOMContentLoaded", function () { document.querySelectorAll(selector).forEach(init); });
  };
  // Solve A x = b (A is array of arrays, modified copy) with partial pivoting.
  K.solve = function (A, b) {
    const n = b.length, M = A.map(function (r, i) { return r.concat([b[i]]); });
    for (let c = 0; c < n; c++) {
      let p = c;
      for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
      const tmp = M[c]; M[c] = M[p]; M[p] = tmp;
      const d = M[c][c]; if (Math.abs(d) < 1e-300) continue;
      for (let r = 0; r < n; r++) { if (r === c) continue; const f = M[r][c] / d; if (!f) continue; for (let j = c; j <= n; j++) M[r][j] -= f * M[c][j]; }
    }
    return M.map(function (r, i) { return Math.abs(r[i]) < 1e-300 ? 0 : r[n] / r[i]; });
  };
  global.DemoKit = K;
})(window);
