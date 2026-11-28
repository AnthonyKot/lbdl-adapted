// Chapter 3 demo UI: watch an 8-layer 2D network deform space until the classes are linearly separable.
(function () {
  "use strict";
  const K = window.DemoKit, DW = window.DeepWarp;
  const DEPTH = 8;

  function init(root) {
    const canvas = root.querySelector("canvas");
    let seed = 1, data = DW.moons(200, 0.08, 5), net = new DW.Net(DEPTH, seed), steps = 0, last = { loss: NaN, acc: NaN }, timer = null;

    function panelBounds(d) { return d === 0 ? [-1.6, 1.6] : [-1.1, 1.1]; }

    function draw() {
      const c = K.colors();
      const g = K.canvas(canvas, 1.0), ctx = g.ctx;
      ctx.clearRect(0, 0, g.w, g.h);
      const cols = 3, gap = 8, size = (g.w - gap * (cols - 1)) / cols;
      const blue = c.accent, orange = "#e07a1f";

      // Precompute forward passes for data and grid lines.
      const dataActs = data.X.map(function (x) { return net.forward(x).acts; });
      const lines = [];
      const R = 1.5, M = 13, S = 40;
      for (let i = 0; i < M; i++) {
        const t = -R + 2 * R * i / (M - 1);
        const h = [], v = [];
        for (let k = 0; k <= S; k++) { const s = -R + 2 * R * k / S; h.push(net.forward([s, t]).acts); v.push(net.forward([t, s]).acts); }
        lines.push(h, v);
      }

      for (let d = 0; d <= DEPTH; d++) {
        const ox = (d % cols) * (size + gap), oy = Math.floor(d / cols) * (size + gap);
        const b = panelBounds(d);
        const P = function (p) { return [ox + (p[0] - b[0]) / (b[1] - b[0]) * size, oy + size - (p[1] - b[0]) / (b[1] - b[0]) * size]; };
        ctx.save();
        ctx.beginPath(); ctx.rect(ox, oy, size, size); ctx.clip();
        ctx.fillStyle = c.bg; ctx.fillRect(ox, oy, size, size);
        ctx.strokeStyle = c.rule; ctx.strokeRect(ox + 0.5, oy + 0.5, size - 1, size - 1);

        ctx.strokeStyle = c.muted; ctx.globalAlpha = 0.35; ctx.lineWidth = 0.8;
        lines.forEach(function (ln) {
          ctx.beginPath();
          ln.forEach(function (acts, k) { const q = P(acts[d]); if (k === 0) ctx.moveTo(q[0], q[1]); else ctx.lineTo(q[0], q[1]); });
          ctx.stroke();
        });
        ctx.globalAlpha = 1;

        if (d === DEPTH) {
          // decision line u . h + c = 0
          const u = net.u, cc = net.c;
          ctx.strokeStyle = c.fg; ctx.lineWidth = 1.6; ctx.setLineDash([5, 4]);
          ctx.beginPath();
          if (Math.abs(u[1]) > Math.abs(u[0])) {
            const y = function (x) { return -(u[0] * x + cc) / u[1]; };
            const a = P([b[0], y(b[0])]), e = P([b[1], y(b[1])]); ctx.moveTo(a[0], a[1]); ctx.lineTo(e[0], e[1]);
          } else {
            const x = function (y) { return -(u[1] * y + cc) / u[0]; };
            const a = P([x(b[0]), b[0]]), e = P([x(b[1]), b[1]]); ctx.moveTo(a[0], a[1]); ctx.lineTo(e[0], e[1]);
          }
          ctx.stroke(); ctx.setLineDash([]);
        }

        dataActs.forEach(function (acts, i) {
          const q = P(acts[d]);
          ctx.fillStyle = data.Y[i] ? orange : blue;
          ctx.beginPath(); ctx.arc(q[0], q[1], 2.4, 0, 2 * Math.PI); ctx.fill();
        });
        ctx.restore();
        ctx.fillStyle = c.muted; ctx.font = "11px " + c.sans; ctx.textAlign = "left";
        ctx.fillText(d === 0 ? "input (d = 0)" : "after layer " + d, ox + 6, oy + 14);
      }
      root.querySelector('[data-out="steps"]').textContent = steps;
      root.querySelector('[data-out="loss"]').textContent = isFinite(last.loss) ? last.loss.toFixed(3) : "–";
      root.querySelector('[data-out="acc"]').textContent = isFinite(last.acc) ? (last.acc * 100).toFixed(0) + "%" : "–";
    }

    function stop() { if (timer) cancelAnimationFrame(timer); timer = null; root.querySelector('[data-action="train"]').textContent = "▶ Train"; }
    function train() {
      if (timer) { stop(); return; }
      root.querySelector('[data-action="train"]').textContent = "❚❚ Pause";
      const tick = function () {
        for (let k = 0; k < 4; k++) { last = net.step(data.X, data.Y, 0.02); steps++; }
        draw();
        if (steps < 2000) timer = requestAnimationFrame(tick); else stop();
      };
      timer = requestAnimationFrame(tick);
    }
    function reset(newSeed) {
      stop(); if (newSeed) seed++; net = new DW.Net(DEPTH, seed); steps = 0; last = { loss: NaN, acc: NaN }; draw();
    }
    root.querySelector('[data-action="train"]').addEventListener("click", train);
    root.querySelector('[data-action="reset"]').addEventListener("click", function () { reset(false); });
    root.querySelector('[data-action="newinit"]').addEventListener("click", function () { reset(true); });
    K.live(draw);
  }
  K.onReady(".demo[data-demo='deepwarp']", init);
})();
