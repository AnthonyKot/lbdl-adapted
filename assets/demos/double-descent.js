// Chapter 3 demo: double descent with minimum-norm linear regression on a growing number of features.
// Setup: each input has D = 200 Gaussian features; the target uses all of them (equally, plus noise).
// A model of size p uses only the first p features, fitted by least squares (p < N) or the
// minimum-norm exact fit (p >= N), optionally with a ridge penalty.
(function () {
  "use strict";
  const K = window.DemoKit;
  const D = 200;

  function experiment(N, noise, lambda, trials) {
    const Ps = [];
    for (let p = 1; p <= D; p += (p < N - 6 ? 3 : p < N + 8 ? 1 : p < 80 ? 4 : 10)) Ps.push(p);
    if (Ps.indexOf(N) < 0) Ps.push(N);
    if (Ps[Ps.length - 1] !== D) Ps.push(D);
    Ps.sort(function (a, b) { return a - b; });
    const beta = []; for (let j = 0; j < D; j++) beta.push(1 / Math.sqrt(D));
    const risk = Ps.map(function () { return 0; }), train = Ps.map(function () { return 0; });
    for (let t = 0; t < trials; t++) {
      const r = K.rng(101 + t);
      const X = [], y = [];
      for (let n = 0; n < N; n++) {
        const x = []; let s = 0;
        for (let j = 0; j < D; j++) { const v = K.gauss(r); x.push(v); s += v * beta[j]; }
        X.push(x); y.push(s + noise * K.gauss(r));
      }
      // Gram matrix accumulated as p grows (for p >= N) and covariance (for p < N).
      Ps.forEach(function (p, i) {
        let w;
        if (p < N) {
          const A = [], b = [];
          for (let a = 0; a < p; a++) {
            const row = [];
            for (let c = 0; c < p; c++) { let s = 0; for (let n = 0; n < N; n++) s += X[n][a] * X[n][c]; row.push(s + (a === c ? lambda : 0)); }
            A.push(row);
            let sb = 0; for (let n = 0; n < N; n++) sb += X[n][a] * y[n]; b.push(sb);
          }
          w = K.solve(A, b);
        } else {
          const G = [];
          for (let a = 0; a < N; a++) {
            const row = [];
            for (let c = 0; c < N; c++) { let s = 0; for (let j = 0; j < p; j++) s += X[a][j] * X[c][j]; row.push(s + (a === c ? Math.max(lambda, 1e-9) : 0)); }
            G.push(row);
          }
          const al = K.solve(G, y);
          w = [];
          for (let j = 0; j < p; j++) { let s = 0; for (let n = 0; n < N; n++) s += X[n][j] * al[n]; w.push(s); }
        }
        // Expected test error for fresh Gaussian inputs: ||w - beta||^2 (all D coords) + noise^2.
        let e = noise * noise;
        for (let j = 0; j < D; j++) { const wj = j < p ? w[j] : 0; e += (wj - beta[j]) * (wj - beta[j]); }
        let tr = 0;
        for (let n = 0; n < N; n++) { let s = 0; for (let j = 0; j < p; j++) s += X[n][j] * w[j]; tr += (s - y[n]) * (s - y[n]); }
        risk[i] += e / trials; train[i] += tr / N / trials;
      });
    }
    return { Ps: Ps, risk: risk, train: train };
  }

  function init(root) {
    const canvas = root.querySelector("canvas");
    const q = function (k) { return root.querySelector('[data-k="' + k + '"]'); };
    let res = null, pending = null;

    function params() {
      const l = Number(q("lambda").value);
      return { N: Number(q("N").value), noise: Number(q("noise").value), lambda: l === 0 ? 0 : Math.pow(10, l - 4) };
    }
    function compute() {
      const p = params();
      root.querySelector('[data-out="N"]').textContent = p.N;
      root.querySelector('[data-out="noise"]').textContent = p.noise.toFixed(2);
      root.querySelector('[data-out="lambda"]').textContent = p.lambda === 0 ? "off" : p.lambda.toExponential(0);
      res = experiment(p.N, p.noise, p.lambda, 6);
      res.N = p.N;
      draw();
    }
    function schedule() { if (pending) clearTimeout(pending); pending = setTimeout(compute, 60); }

    function draw() {
      if (!res) return;
      const c = K.colors(), g = K.canvas(canvas, 0.5), ctx = g.ctx;
      ctx.clearRect(0, 0, g.w, g.h);
      const pad = { l: 44, r: 12, t: 14, b: 32 };
      const ymin = Math.log10(0.005), ymax = Math.log10(30);
      const X = function (p) { return pad.l + (p - 1) / (D - 1) * (g.w - pad.l - pad.r); };
      const Y = function (v) { const lv = Math.log10(Math.max(Math.pow(10, ymin), Math.min(v, Math.pow(10, ymax)))); return pad.t + (1 - (lv - ymin) / (ymax - ymin)) * (g.h - pad.t - pad.b); };
      ctx.strokeStyle = c.rule; ctx.beginPath(); ctx.moveTo(pad.l, pad.t); ctx.lineTo(pad.l, g.h - pad.b); ctx.lineTo(g.w - pad.r, g.h - pad.b); ctx.stroke();
      ctx.font = "11px " + c.sans; ctx.fillStyle = c.muted; ctx.textAlign = "right";
      [0.01, 0.1, 1, 10].forEach(function (v) { ctx.fillText(String(v), pad.l - 5, Y(v) + 4); ctx.globalAlpha = 0.3; ctx.beginPath(); ctx.moveTo(pad.l, Y(v)); ctx.lineTo(g.w - pad.r, Y(v)); ctx.stroke(); ctx.globalAlpha = 1; });
      ctx.textAlign = "center";
      [1, 50, 100, 150, 200].forEach(function (p) { ctx.fillText(String(p), X(p), g.h - pad.b + 14); });
      ctx.fillText("number of parameters p (model size) →", (pad.l + g.w) / 2, g.h - 4);

      // interpolation threshold
      ctx.strokeStyle = c.added; ctx.setLineDash([3, 3]);
      ctx.beginPath(); ctx.moveTo(X(res.N), pad.t); ctx.lineTo(X(res.N), g.h - pad.b); ctx.stroke(); ctx.setLineDash([]);
      ctx.fillStyle = c.added; ctx.textAlign = "left"; ctx.fillText("p = N (exact fit becomes possible)", X(res.N) + 5, pad.t + 10);

      const line = function (arr, color, w) {
        ctx.strokeStyle = color; ctx.lineWidth = w; ctx.beginPath();
        res.Ps.forEach(function (p, i) { const x = X(p), y = Y(arr[i]); if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y); });
        ctx.stroke();
      };
      line(res.train, c.fg, 1.5);
      line(res.risk, c.red, 2.4);
      ctx.textAlign = "right"; ctx.fillStyle = c.red; ctx.fillText("test error", g.w - pad.r, pad.t + 26);
      ctx.fillStyle = c.fg; ctx.fillText("train error", g.w - pad.r, pad.t + 40);

      // best points left and right of the threshold
      let bl = Infinity, br = Infinity;
      res.Ps.forEach(function (p, i) { if (p < res.N) bl = Math.min(bl, res.risk[i]); else br = Math.min(br, res.risk[i]); });
      root.querySelector('[data-out="bestl"]').textContent = bl.toFixed(3);
      root.querySelector('[data-out="bestr"]').textContent = br.toFixed(3);
    }

    root.querySelectorAll("input").forEach(function (e) { e.addEventListener("input", schedule); });
    window.addEventListener("resize", draw); document.addEventListener("themechange", draw);
    compute();
  }
  K.onReady(".demo[data-demo='double-descent']", init);
})();
