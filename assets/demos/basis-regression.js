// Chapter 1 demo: Gaussian basis-function regression, under/overfitting, capacity curve.
// Pure functions are exported on window.BasisRegression (also usable from Node for testing).
(function (global) {
  "use strict";

  // ---------- maths ----------
  function mulberry32(seed) {
    return function () {
      seed |= 0; seed = (seed + 0x6d2b79f5) | 0;
      let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function gaussian(rand) {
    let u = 0, v = 0;
    while (u === 0) u = rand();
    while (v === 0) v = rand();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  }

  // The "true" underlying structure the data comes from.
  function truth(x) {
    return 0.55 * Math.sin(2 * Math.PI * x * 1.3) + 0.35 * Math.cos(5 * x) - 0.1;
  }

  function centers(K) {
    if (K === 1) return [0.5];
    const c = [];
    for (let k = 0; k < K; k++) c.push(k / (K - 1));
    return c;
  }

  function basis(x, c, sigma) {
    const d = (x - c) / sigma;
    return Math.exp(-0.5 * d * d);
  }

  // Solve (A^T A + lambda I) w = A^T y with Gaussian elimination + partial pivoting.
  function fit(xs, ys, K, sigma, lambda) {
    const c = centers(K);
    const N = xs.length;
    const M = [];
    for (let i = 0; i < K; i++) M.push(new Float64Array(K + 1));
    for (let n = 0; n < N; n++) {
      const phi = c.map(function (ck) { return basis(xs[n], ck, sigma); });
      for (let i = 0; i < K; i++) {
        for (let j = 0; j < K; j++) M[i][j] += phi[i] * phi[j];
        M[i][K] += phi[i] * ys[n];
      }
    }
    for (let i = 0; i < K; i++) M[i][i] += lambda;
    for (let col = 0; col < K; col++) {
      let piv = col;
      for (let r = col + 1; r < K; r++) if (Math.abs(M[r][col]) > Math.abs(M[piv][col])) piv = r;
      const tmp = M[col]; M[col] = M[piv]; M[piv] = tmp;
      const p = M[col][col];
      if (Math.abs(p) < 1e-300) continue;
      for (let r = 0; r < K; r++) {
        if (r === col) continue;
        const f = M[r][col] / p;
        if (f === 0) continue;
        for (let j = col; j <= K; j++) M[r][j] -= f * M[col][j];
      }
    }
    const w = [];
    for (let i = 0; i < K; i++) w.push(Math.abs(M[i][i]) < 1e-300 ? 0 : M[i][K] / M[i][i]);
    return { w: w, c: c, sigma: sigma };
  }

  function predict(model, x) {
    let s = 0;
    for (let k = 0; k < model.w.length; k++) s += model.w[k] * basis(x, model.c[k], model.sigma);
    return s;
  }

  function mse(model, xs, ys) {
    if (!xs.length) return NaN;
    let s = 0;
    for (let n = 0; n < xs.length; n++) { const e = ys[n] - predict(model, xs[n]); s += e * e; }
    return s / xs.length;
  }

  function sample(N, noise, seed) {
    const rand = mulberry32(seed);
    const xs = [], ys = [];
    for (let n = 0; n < N; n++) {
      const x = 0.02 + 0.96 * rand();
      xs.push(x); ys.push(truth(x) + noise * gaussian(rand));
    }
    return { xs: xs, ys: ys };
  }

  function testSet(noise, seed) {
    const rand = mulberry32(seed ^ 0x9e3779b9);
    const xs = [], ys = [];
    for (let n = 0; n < 300; n++) {
      const x = (n + 0.5) / 300;
      xs.push(x); ys.push(truth(x) + noise * gaussian(rand));
    }
    return { xs: xs, ys: ys };
  }

  const api = { truth: truth, fit: fit, predict: predict, mse: mse, sample: sample, testSet: testSet, centers: centers, basis: basis };
  global.BasisRegression = api;
  if (typeof module !== "undefined") module.exports = api;

  // ---------- UI ----------
  if (typeof document === "undefined") return;

  const KMAX = 40;

  function cssVar(name) {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  }

  function setupCanvas(canvas, aspect) {
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth;
    const h = Math.round(w * aspect);
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    canvas.style.height = h + "px";
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx: ctx, w: w, h: h };
  }

  function init(root) {
    const plot = root.querySelector("canvas.plot");
    const curve = root.querySelector("canvas.capacity");
    const el = function (name) { return root.querySelector('[data-k="' + name + '"]'); };
    const inputs = { K: el("K"), sigma: el("sigma"), N: el("N"), noise: el("noise"), lambda: el("lambda") };
    const showBasis = el("showBasis"), showTruth = el("showTruth"), showTest = el("showTest");

    let seed = 7;
    let data = null;
    let dragging = -1;

    const params = function () {
      const lam = Number(inputs.lambda.value);
      return {
        K: Number(inputs.K.value),
        sigma: Number(inputs.sigma.value),
        N: Number(inputs.N.value),
        noise: Number(inputs.noise.value),
        lambda: lam === 0 ? 1e-9 : Math.pow(10, lam - 6)
      };
    };

    function resample() {
      const p = params();
      data = sample(p.N, p.noise, seed);
    }

    // Y range for plotting
    const Y0 = -1.4, Y1 = 1.4;

    function toPx(g, x, y) { return [x * g.w, g.h - ((y - Y0) / (Y1 - Y0)) * g.h]; }
    function fromPx(g, px, py) { return [px / g.w, Y0 + (1 - py / g.h) * (Y1 - Y0)]; }

    let lastGeom = null;

    function draw() {
      const p = params();
      root.querySelector('[data-out="K"]').textContent = p.K;
      root.querySelector('[data-out="sigma"]').textContent = p.sigma.toFixed(3);
      root.querySelector('[data-out="N"]').textContent = data.xs.length;
      root.querySelector('[data-out="noise"]').textContent = p.noise.toFixed(2);
      root.querySelector('[data-out="lambda"]').textContent =
        Number(inputs.lambda.value) === 0 ? "off" : p.lambda.toExponential(0);

      const model = fit(data.xs, data.ys, p.K, p.sigma, p.lambda);
      const test = testSet(p.noise, seed);

      const fg = cssVar("--fg"), muted = cssVar("--fg-muted"), rule = cssVar("--rule");
      const accent = cssVar("--accent"), red = "#d1495b", added = cssVar("--added");

      // ---- main plot ----
      const g = setupCanvas(plot, 0.58);
      lastGeom = g;
      const ctx = g.ctx;
      ctx.clearRect(0, 0, g.w, g.h);

      ctx.strokeStyle = rule; ctx.lineWidth = 1;
      const zero = toPx(g, 0, 0)[1];
      ctx.beginPath(); ctx.moveTo(0, zero); ctx.lineTo(g.w, zero); ctx.stroke();

      if (showBasis.checked) {
        ctx.strokeStyle = accent; ctx.globalAlpha = 0.45; ctx.lineWidth = 1;
        for (let k = 0; k < model.c.length; k++) {
          ctx.beginPath();
          for (let i = 0; i <= 300; i++) {
            const x = i / 300;
            const pt = toPx(g, x, model.w[k] * basis(x, model.c[k], p.sigma));
            if (i === 0) ctx.moveTo(pt[0], pt[1]); else ctx.lineTo(pt[0], pt[1]);
          }
          ctx.stroke();
        }
        ctx.globalAlpha = 1;
      }

      if (showTruth.checked) {
        ctx.strokeStyle = muted; ctx.lineWidth = 1.2; ctx.setLineDash([4, 4]);
        ctx.beginPath();
        for (let i = 0; i <= 300; i++) {
          const x = i / 300; const pt = toPx(g, x, truth(x));
          if (i === 0) ctx.moveTo(pt[0], pt[1]); else ctx.lineTo(pt[0], pt[1]);
        }
        ctx.stroke(); ctx.setLineDash([]);
      }

      if (showTest.checked) {
        ctx.fillStyle = muted; ctx.globalAlpha = 0.35;
        for (let n = 0; n < test.xs.length; n += 3) {
          const pt = toPx(g, test.xs[n], test.ys[n]);
          ctx.beginPath(); ctx.arc(pt[0], pt[1], 1.8, 0, 2 * Math.PI); ctx.fill();
        }
        ctx.globalAlpha = 1;
      }

      ctx.save();
      ctx.beginPath(); ctx.rect(0, 0, g.w, g.h); ctx.clip();
      ctx.strokeStyle = red; ctx.lineWidth = 2.2;
      ctx.beginPath();
      for (let i = 0; i <= 600; i++) {
        const x = i / 600; const pt = toPx(g, x, predict(model, x));
        const py = Math.max(-1e4, Math.min(1e4, pt[1]));
        if (i === 0) ctx.moveTo(pt[0], py); else ctx.lineTo(pt[0], py);
      }
      ctx.stroke();
      ctx.restore();

      ctx.fillStyle = fg;
      for (let n = 0; n < data.xs.length; n++) {
        const pt = toPx(g, data.xs[n], data.ys[n]);
        ctx.beginPath(); ctx.arc(pt[0], pt[1], 4, 0, 2 * Math.PI); ctx.fill();
      }

      const trainErr = mse(model, data.xs, data.ys);
      const testErr = mse(model, test.xs, test.ys);
      root.querySelector('[data-out="train"]').textContent = trainErr.toFixed(4);
      root.querySelector('[data-out="test"]').textContent = isFinite(testErr) ? (testErr > 99 ? testErr.toExponential(1) : testErr.toFixed(4)) : "∞";
      root.querySelector('[data-out="params"]').textContent = p.K + " weights / " + data.xs.length + " points";

      // ---- capacity curve ----
      const c = setupCanvas(curve, 0.36);
      const cx = c.ctx;
      cx.clearRect(0, 0, c.w, c.h);
      const tr = [], te = [];
      for (let K = 1; K <= KMAX; K++) {
        const m = fit(data.xs, data.ys, K, p.sigma, p.lambda);
        tr.push(mse(m, data.xs, data.ys));
        te.push(mse(m, test.xs, test.ys));
      }
      const floor = Math.max(1e-4, p.noise * p.noise * 0.25);
      const lmin = Math.log10(floor), lmax = Math.log10(Math.max(2, floor * 10));
      const pad = { l: 34, r: 8, t: 10, b: 22 };
      const X = function (K) { return pad.l + ((K - 1) / (KMAX - 1)) * (c.w - pad.l - pad.r); };
      const Yc = function (v) {
        const lv = Math.log10(Math.max(floor, Math.min(v, Math.pow(10, lmax))));
        return pad.t + (1 - (lv - lmin) / (lmax - lmin)) * (c.h - pad.t - pad.b);
      };
      cx.strokeStyle = rule; cx.lineWidth = 1;
      cx.beginPath(); cx.moveTo(pad.l, pad.t); cx.lineTo(pad.l, c.h - pad.b); cx.lineTo(c.w - pad.r, c.h - pad.b); cx.stroke();

      cx.font = "11px " + cssVar("--sans"); cx.fillStyle = muted;
      cx.textAlign = "center";
      cx.fillText("number of basis functions K (capacity) →", (pad.l + c.w) / 2, c.h - 6);
      cx.save(); cx.translate(11, (pad.t + c.h - pad.b) / 2); cx.rotate(-Math.PI / 2);
      cx.fillText("error (log)", 0, 0); cx.restore();

      // N marker: the interpolation threshold
      const Nn = data.xs.length;
      if (Nn >= 1 && Nn <= KMAX) {
        cx.strokeStyle = added; cx.setLineDash([3, 3]);
        cx.beginPath(); cx.moveTo(X(Nn), pad.t); cx.lineTo(X(Nn), c.h - pad.b); cx.stroke(); cx.setLineDash([]);
        cx.fillStyle = added; cx.textAlign = "left";
        cx.fillText("K = N", X(Nn) + 4, pad.t + 10);
      }

      const line = function (arr, color) {
        cx.strokeStyle = color; cx.lineWidth = 2; cx.beginPath();
        arr.forEach(function (v, i) { const x = X(i + 1), y = Yc(v); if (i === 0) cx.moveTo(x, y); else cx.lineTo(x, y); });
        cx.stroke();
      };
      line(tr, fg); line(te, red);

      cx.fillStyle = accent;
      cx.beginPath(); cx.arc(X(p.K), Yc(te[p.K - 1]), 5, 0, 2 * Math.PI); cx.fill();

      cx.textAlign = "right"; cx.fillStyle = fg; cx.fillText("train", c.w - pad.r, pad.t + 10);
      cx.fillStyle = red; cx.fillText("test", c.w - pad.r - 40, pad.t + 10);
    }

    function nearest(g, px, py) {
      let best = -1, bd = 14 * 14;
      for (let n = 0; n < data.xs.length; n++) {
        const pt = toPx(g, data.xs[n], data.ys[n]);
        const d = (pt[0] - px) * (pt[0] - px) + (pt[1] - py) * (pt[1] - py);
        if (d < bd) { bd = d; best = n; }
      }
      return best;
    }
    function localPos(e) {
      const r = plot.getBoundingClientRect();
      return [e.clientX - r.left, e.clientY - r.top];
    }

    plot.addEventListener("pointerdown", function (e) {
      if (!lastGeom) return;
      const pos = localPos(e);
      const idx = nearest(lastGeom, pos[0], pos[1]);
      if (e.shiftKey || e.altKey) {
        if (idx >= 0) { data.xs.splice(idx, 1); data.ys.splice(idx, 1); draw(); }
        return;
      }
      if (idx >= 0) { dragging = idx; }
      else {
        const xy = fromPx(lastGeom, pos[0], pos[1]);
        data.xs.push(Math.min(1, Math.max(0, xy[0]))); data.ys.push(xy[1]);
        dragging = data.xs.length - 1;
      }
      plot.setPointerCapture(e.pointerId);
      draw();
    });
    plot.addEventListener("pointermove", function (e) {
      if (dragging < 0 || !lastGeom) return;
      const pos = localPos(e);
      const xy = fromPx(lastGeom, pos[0], pos[1]);
      data.xs[dragging] = Math.min(1, Math.max(0, xy[0]));
      data.ys[dragging] = Math.min(Y1, Math.max(Y0, xy[1]));
      draw();
    });
    const stop = function () { dragging = -1; };
    plot.addEventListener("pointerup", stop);
    plot.addEventListener("pointercancel", stop);

    inputs.K.addEventListener("input", draw);
    inputs.sigma.addEventListener("input", draw);
    inputs.lambda.addEventListener("input", draw);
    inputs.N.addEventListener("input", function () { resample(); draw(); });
    inputs.noise.addEventListener("input", function () { resample(); draw(); });
    [showBasis, showTruth, showTest].forEach(function (b) { b.addEventListener("change", draw); });

    root.querySelector('[data-action="resample"]').addEventListener("click", function () { seed = (seed * 48271 + 11) % 2147483647; resample(); draw(); });
    root.querySelectorAll("[data-preset]").forEach(function (b) {
      b.addEventListener("click", function () {
        const preset = JSON.parse(b.getAttribute("data-preset"));
        Object.keys(preset).forEach(function (k) { inputs[k].value = preset[k]; });
        resample(); draw();
      });
    });

    window.addEventListener("resize", draw);
    document.addEventListener("themechange", draw);
    resample();
    draw();
  }

  document.addEventListener("DOMContentLoaded", function () {
    document.querySelectorAll(".demo[data-demo='basis-regression']").forEach(init);
  });
})(typeof window !== "undefined" ? window : globalThis);
