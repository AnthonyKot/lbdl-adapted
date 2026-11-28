// Chapter 4 demos: (1) attention as a soft dictionary lookup in 2D, (2) attention matrix with causal mask,
// (3) sinusoidal positional encoding.
(function () {
  "use strict";
  const K = window.DemoKit;

  // ---------------------------------------------------------------- 1. soft lookup
  function initLookup(root) {
    const canvas = root.querySelector("canvas");
    const sharp = root.querySelector('[data-k="sharp"]');
    const keys = [
      { p: [1.6, 0.4], col: [209, 73, 91], name: "k₁" },
      { p: [0.3, 1.7], col: [47, 143, 91], name: "k₂" },
      { p: [-1.5, 0.9], col: [47, 93, 138], name: "k₃" },
      { p: [-0.9, -1.5], col: [224, 165, 31], name: "k₄" },
      { p: [1.1, -1.3], col: [122, 75, 156], name: "k₅" }
    ];
    let query = [1.2, 1.0], drag = null, geom = null;
    const R = 2.4;

    function weights() {
      const s = Math.pow(10, Number(sharp.value));
      const sc = keys.map(function (k) { return s * (query[0] * k.p[0] + query[1] * k.p[1]); });
      const m = Math.max.apply(null, sc);
      const e = sc.map(function (v) { return Math.exp(v - m); });
      const z = e.reduce(function (a, b) { return a + b; }, 0);
      return { a: e.map(function (v) { return v / z; }), sc: sc, s: s };
    }

    function draw() {
      const c = K.colors(); geom = K.canvas(canvas, 0.62); const g = geom, ctx = g.ctx;
      ctx.clearRect(0, 0, g.w, g.h);
      const plotW = g.h; // square plot on the left
      const X = function (x) { return plotW / 2 + x / R * plotW / 2; };
      const Y = function (y) { return g.h / 2 - y / R * g.h / 2; };
      const w = weights();
      root.querySelector('[data-out="sharp"]').textContent = w.s.toFixed(2);

      ctx.strokeStyle = c.rule; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(X(-R), Y(0)); ctx.lineTo(X(R), Y(0)); ctx.moveTo(X(0), Y(-R)); ctx.lineTo(X(0), Y(R)); ctx.stroke();

      keys.forEach(function (k, i) {
        ctx.strokeStyle = "rgba(" + k.col.join(",") + "," + (0.15 + 0.85 * w.a[i]) + ")";
        ctx.lineWidth = 1 + 10 * w.a[i];
        ctx.beginPath(); ctx.moveTo(X(query[0]), Y(query[1])); ctx.lineTo(X(k.p[0]), Y(k.p[1])); ctx.stroke();
      });
      keys.forEach(function (k) {
        ctx.fillStyle = "rgb(" + k.col.join(",") + ")";
        ctx.beginPath(); ctx.arc(X(k.p[0]), Y(k.p[1]), 9, 0, 2 * Math.PI); ctx.fill();
        ctx.fillStyle = "#fff"; ctx.font = "bold 10px " + c.sans; ctx.textAlign = "center"; ctx.fillText(k.name, X(k.p[0]), Y(k.p[1]) + 3.5);
      });
      ctx.fillStyle = c.fg; ctx.strokeStyle = c.bg; ctx.lineWidth = 3;
      ctx.beginPath(); ctx.moveTo(X(query[0]), Y(query[1]) - 11); ctx.lineTo(X(query[0]) + 10, Y(query[1]) + 7); ctx.lineTo(X(query[0]) - 10, Y(query[1]) + 7); ctx.closePath(); ctx.stroke(); ctx.fill();
      ctx.font = "11px " + c.sans; ctx.fillText("query", X(query[0]), Y(query[1]) + 22);

      // right panel: bars + output colour
      const x0 = plotW + 24, bw = g.w - x0 - 10;
      ctx.textAlign = "left"; ctx.fillStyle = c.muted; ctx.font = "11px " + c.sans;
      ctx.fillText("attention weights (softmax of q·k)", x0, 16);
      keys.forEach(function (k, i) {
        const y = 30 + i * 26;
        ctx.fillStyle = c.rule; ctx.fillRect(x0 + 26, y, bw - 70, 14);
        ctx.fillStyle = "rgb(" + k.col.join(",") + ")"; ctx.fillRect(x0 + 26, y, (bw - 70) * w.a[i], 14);
        ctx.fillStyle = c.fg; ctx.fillText(k.name, x0, y + 11);
        ctx.fillText((w.a[i] * 100).toFixed(0) + "%", x0 + bw - 38, y + 11);
      });
      const mix = [0, 1, 2].map(function (ch) { return Math.round(keys.reduce(function (s, k, i) { return s + w.a[i] * k.col[ch]; }, 0)); });
      const yy = 30 + keys.length * 26 + 14;
      ctx.fillStyle = c.muted; ctx.fillText("output = Σ weight × value colour", x0, yy);
      ctx.fillStyle = "rgb(" + mix.join(",") + ")"; ctx.fillRect(x0, yy + 8, Math.min(bw, 120), Math.max(20, g.h - yy - 18));
    }

    function pick(e) {
      const r = canvas.getBoundingClientRect(), plotW = geom.h;
      const x = (e.clientX - r.left - plotW / 2) / (plotW / 2) * R, y = -(e.clientY - r.top - geom.h / 2) / (geom.h / 2) * R;
      return [x, y];
    }
    canvas.addEventListener("pointerdown", function (e) {
      const p = pick(e);
      if (Math.abs(p[0]) > R) return;
      let best = "q", bd = Math.hypot(p[0] - query[0], p[1] - query[1]);
      keys.forEach(function (k, i) { const d = Math.hypot(p[0] - k.p[0], p[1] - k.p[1]); if (d < bd) { bd = d; best = i; } });
      drag = bd < 0.45 ? best : "q";
      if (drag === "q") query = p;
      canvas.setPointerCapture(e.pointerId); draw();
    });
    canvas.addEventListener("pointermove", function (e) {
      if (drag === null) return;
      const p = pick(e).map(function (v) { return Math.max(-R + 0.1, Math.min(R - 0.1, v)); });
      if (drag === "q") query = p; else keys[drag].p = p;
      draw();
    });
    canvas.addEventListener("pointerup", function () { drag = null; });
    sharp.addEventListener("input", draw);
    K.live(draw);
  }

  // ---------------------------------------------------------------- 2. attention matrix
  const SENT = "the model reads every token and decides which earlier tokens matter most for the next prediction".split(" ");
  function initMatrix(root) {
    const canvas = root.querySelector("canvas");
    const q = function (k) { return root.querySelector('[data-k="' + k + '"]'); };
    // toy embeddings: deterministic random vectors per word, plus a mild recency bias
    const emb = {};
    SENT.forEach(function (w, i) { const r = K.rng(1000 + w.length * 31 + w.charCodeAt(0)); emb[w] = [0, 1, 2, 3, 4, 5, 6, 7].map(function () { return K.gauss(r); }); });
    let hoverRow = null;

    function draw() {
      const T = Number(q("T").value), causal = q("causal").checked;
      root.querySelector('[data-out="T"]').textContent = T;
      root.querySelector('[data-out="cells"]').textContent = (T * T).toLocaleString();
      root.querySelector('[data-out="cells4k"]').textContent = causal ? "half of the matrix is masked, but it is still computed in naive implementations" : "every query sees every key";
      const toks = SENT.slice(0, T);
      const A = [];
      for (let i = 0; i < T; i++) {
        const sc = [];
        for (let j = 0; j < T; j++) {
          if (causal && j > i) { sc.push(-Infinity); continue; }
          const a = emb[toks[i]], b = emb[toks[j]];
          let s = 0; for (let k = 0; k < 8; k++) s += a[k] * b[k];
          sc.push(s / Math.sqrt(8) - 0.25 * Math.abs(i - j));
        }
        const m = Math.max.apply(null, sc);
        const e = sc.map(function (v) { return v === -Infinity ? 0 : Math.exp(v - m); });
        const z = e.reduce(function (x, y) { return x + y; }, 0);
        A.push(e.map(function (v) { return v / z; }));
      }
      const c = K.colors(), g = K.canvas(canvas, 0.75), ctx = g.ctx;
      ctx.clearRect(0, 0, g.w, g.h);
      const lab = 88, top = 70, cell = Math.min((g.w - lab - 10) / T, (g.h - top - 10) / T);
      ctx.font = "11px " + c.sans;
      for (let i = 0; i < T; i++) {
        ctx.fillStyle = hoverRow === i ? c.fg : c.muted; ctx.textAlign = "right";
        ctx.fillText(toks[i], lab - 6, top + i * cell + cell / 2 + 4);
        ctx.save(); ctx.translate(lab + i * cell + cell / 2 + 3, top - 6); ctx.rotate(-Math.PI / 3);
        ctx.textAlign = "left"; ctx.fillStyle = c.muted; ctx.fillText(toks[i], 0, 0); ctx.restore();
        for (let j = 0; j < T; j++) {
          const masked = causal && j > i;
          ctx.fillStyle = masked ? c.rule : "rgba(47,93,138," + (0.06 + 0.94 * Math.sqrt(A[i][j])) + ")";
          ctx.fillRect(lab + j * cell + 0.5, top + i * cell + 0.5, cell - 1, cell - 1);
        }
      }
      if (hoverRow !== null && hoverRow < T) { ctx.strokeStyle = c.red; ctx.lineWidth = 2; ctx.strokeRect(lab, top + hoverRow * cell, T * cell, cell); }
      ctx.fillStyle = c.muted; ctx.textAlign = "left";
      ctx.fillText("rows: queries →", 4, 14); ctx.fillText("columns: keys ↓", 4, 30);
    }
    canvas.addEventListener("pointermove", function (e) {
      const r = canvas.getBoundingClientRect(), T = Number(q("T").value);
      const w = canvas.clientWidth, h = canvas.clientHeight, lab = 88, top = 70, cell = Math.min((w - lab - 10) / T, (h - top - 10) / T);
      const i = Math.floor((e.clientY - r.top - top) / cell);
      hoverRow = (i >= 0 && i < T) ? i : null; draw();
    });
    canvas.addEventListener("pointerleave", function () { hoverRow = null; draw(); });
    root.querySelectorAll("input").forEach(function (e) { e.addEventListener("input", draw); });
    K.live(draw);
  }

  // ---------------------------------------------------------------- 3. positional encoding
  function initPosEnc(root) {
    const heat = root.querySelector("canvas.heat"), sim = root.querySelector("canvas.sim");
    const Tn = 64, Dm = 64;
    let t0 = 20;
    const pe = function (t, d) { const i = Math.floor(d / 2); const f = t / Math.pow(1e4, 2 * i / Dm); return d % 2 === 0 ? Math.sin(f) : Math.cos(f); };
    function draw() {
      const c = K.colors();
      const g = K.canvas(heat, 0.5), ctx = g.ctx, cw = g.w / Tn, ch = g.h / Dm;
      for (let t = 0; t < Tn; t++) for (let d = 0; d < Dm; d++) {
        const v = pe(t, d);
        ctx.fillStyle = v >= 0 ? "rgba(224,122,31," + v + ")" : "rgba(47,93,138," + (-v) + ")";
        ctx.fillRect(t * cw, d * ch, cw + 0.5, ch + 0.5);
      }
      ctx.strokeStyle = c.red; ctx.lineWidth = 2; ctx.strokeRect(t0 * cw, 0, cw, g.h);
      const g2 = K.canvas(sim, 0.28), c2 = g2.ctx;
      c2.clearRect(0, 0, g2.w, g2.h);
      const vals = []; for (let t = 0; t < Tn; t++) { let s = 0; for (let d = 0; d < Dm; d++) s += pe(t, d) * pe(t0, d); vals.push(s / (Dm / 2)); }
      const Y = function (v) { return g2.h - 14 - (v + 0.2) / 1.25 * (g2.h - 24); };
      c2.strokeStyle = c.rule; c2.beginPath(); c2.moveTo(0, Y(0)); c2.lineTo(g2.w, Y(0)); c2.stroke();
      c2.strokeStyle = c.accent; c2.lineWidth = 2; c2.beginPath();
      vals.forEach(function (v, t) { const x = (t + 0.5) / Tn * g2.w; if (t === 0) c2.moveTo(x, Y(v)); else c2.lineTo(x, Y(v)); });
      c2.stroke();
      c2.fillStyle = c.red; c2.beginPath(); c2.arc((t0 + 0.5) / Tn * g2.w, Y(vals[t0]), 4, 0, 2 * Math.PI); c2.fill();
      c2.fillStyle = c.muted; c2.font = "11px " + c.sans; c2.fillText("similarity of position " + t0 + " to every other position (dot product)", 6, 12);
      root.querySelector('[data-out="t0"]').textContent = t0;
    }
    heat.addEventListener("pointermove", function (e) { const r = heat.getBoundingClientRect(); t0 = Math.max(0, Math.min(Tn - 1, Math.floor((e.clientX - r.left) / r.width * Tn))); draw(); });
    K.live(draw);
  }

  K.onReady(".demo[data-demo='attention-lookup']", initLookup);
  K.onReady(".demo[data-demo='attention-matrix']", initMatrix);
  K.onReady(".demo[data-demo='posenc']", initPosEnc);
})();
