// Chapter 5 demo: a one-hidden-layer ReLU MLP as a sum of "hinges" (universal approximation, constructively).
(function () {
  "use strict";
  const K = window.DemoKit;
  const TARGETS = {
    wave: function (x) { return Math.sin(2 * Math.PI * x) * 0.8 + 0.2 * Math.sin(9 * x); },
    bump: function (x) { return Math.exp(-Math.pow((x - 0.5) / 0.08, 2)) - 0.3; },
    step: function (x) { return x < 0.45 ? -0.6 : 0.6; },
    wiggle: function (x) { return 0.7 * Math.sin(2 * Math.PI * 6 * x * x); }
  };

  function fit(n, f) {
    // features: 1, x, relu(x - b_k) for k = 1..n-1 at evenly spaced knots  => n + 1 weights
    const knots = []; for (let k = 1; k < n; k++) knots.push(k / n);
    const feats = function (x) { const v = [1, x]; knots.forEach(function (b) { v.push(Math.max(0, x - b)); }); return v; };
    const P = knots.length + 2, A = [], bvec = [];
    for (let i = 0; i < P; i++) { A.push(new Array(P).fill(0)); bvec.push(0); }
    for (let s = 0; s <= 400; s++) {
      const x = s / 400, phi = feats(x), y = f(x);
      for (let i = 0; i < P; i++) { bvec[i] += phi[i] * y; for (let j = 0; j < P; j++) A[i][j] += phi[i] * phi[j]; }
    }
    for (let i = 0; i < P; i++) A[i][i] += 1e-9;
    const w = K.solve(A, bvec);
    return { w: w, knots: knots, feats: feats, predict: function (x) { const p = feats(x); let s = 0; for (let i = 0; i < P; i++) s += p[i] * w[i]; return s; } };
  }

  function init(root) {
    const canvas = root.querySelector("canvas");
    const q = function (k) { return root.querySelector('[data-k="' + k + '"]'); };
    function draw() {
      const n = Number(q("n").value), f = TARGETS[q("target").value];
      root.querySelector('[data-out="n"]').textContent = n;
      const m = fit(n, f);
      const c = K.colors(), g = K.canvas(canvas, 0.5), ctx = g.ctx;
      ctx.clearRect(0, 0, g.w, g.h);
      const X = function (x) { return 10 + x * (g.w - 20); }, Y = function (y) { return g.h / 2 - y * g.h * 0.38; };
      ctx.strokeStyle = c.rule; ctx.beginPath(); ctx.moveTo(0, Y(0)); ctx.lineTo(g.w, Y(0)); ctx.stroke();
      if (q("show").checked) {
        ctx.strokeStyle = c.accent; ctx.globalAlpha = 0.4; ctx.lineWidth = 1;
        m.knots.forEach(function (b, k) {
          const wk = m.w[k + 2];
          ctx.beginPath(); ctx.moveTo(X(0), Y(0)); ctx.lineTo(X(b), Y(0)); ctx.lineTo(X(1), Y(wk * (1 - b))); ctx.stroke();
        });
        ctx.globalAlpha = 1;
        ctx.fillStyle = c.accent;
        m.knots.forEach(function (b) { ctx.beginPath(); ctx.arc(X(b), Y(m.predict(b)), 2.5, 0, 2 * Math.PI); ctx.fill(); });
      }
      ctx.strokeStyle = c.muted; ctx.lineWidth = 1.5; ctx.setLineDash([5, 4]); ctx.beginPath();
      for (let i = 0; i <= 600; i++) { const x = i / 600; if (i === 0) ctx.moveTo(X(x), Y(f(x))); else ctx.lineTo(X(x), Y(f(x))); }
      ctx.stroke(); ctx.setLineDash([]);
      ctx.strokeStyle = c.red; ctx.lineWidth = 2.2; ctx.beginPath();
      let err = 0;
      for (let i = 0; i <= 600; i++) { const x = i / 600, y = m.predict(x); err = Math.max(err, Math.abs(y - f(x))); if (i === 0) ctx.moveTo(X(x), Y(y)); else ctx.lineTo(X(x), Y(y)); }
      ctx.stroke();
      root.querySelector('[data-out="err"]').textContent = err.toFixed(3);
      root.querySelector('[data-out="params"]').textContent = (3 * n + 1);
    }
    root.querySelectorAll("input, select").forEach(function (e) { e.addEventListener("input", draw); });
    K.live(draw);
  }
  K.onReady(".demo[data-demo='mlp-hinges']", init);
})();
