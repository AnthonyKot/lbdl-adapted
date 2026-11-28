// Chapter 4 demo: 2D convolution with kernel presets, stride, padding and dilation.
(function () {
  "use strict";
  const K = window.DemoKit;
  const N = 20; // input is N x N

  const PRESETS = {
    identity: [0, 0, 0, 0, 1, 0, 0, 0, 0],
    blur: [1 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9],
    edgex: [-1, 0, 1, -2, 0, 2, -1, 0, 1],
    edgey: [-1, -2, -1, 0, 0, 0, 1, 2, 1],
    sharpen: [0, -1, 0, -1, 5, -1, 0, -1, 0],
    diag: [2, -1, -1, -1, 2, -1, -1, -1, 2]
  };

  function makeImage() {
    const img = [];
    for (let y = 0; y < N; y++) {
      const row = [];
      for (let x = 0; x < N; x++) {
        let v = 0;
        if (x >= 3 && x <= 8 && y >= 3 && y <= 9) v = 1;                    // square
        const dx = x - 13.5, dy = y - 6; if (dx * dx + dy * dy <= 12) v = 1;  // disc
        if (Math.abs((x - 2) - (y - 11)) <= 0 && y >= 11 && y <= 18) v = 1;  // diagonal
        if (y === 15 && x >= 10 && x <= 18) v = 1;                           // horizontal bar
        if (x === 16 && y >= 11 && y <= 18) v = 0.6;                         // vertical bar
        row.push(v);
      }
      img.push(row);
    }
    return img;
  }

  function init(root) {
    const inC = root.querySelector("canvas.in"), outC = root.querySelector("canvas.out");
    const q = function (k) { return root.querySelector('[data-k="' + k + '"]'); };
    const cells = Array.from(root.querySelectorAll(".kernel input"));
    const img = makeImage();
    let hover = null; // output cell [i, j]

    function setPreset(name) { PRESETS[name].forEach(function (v, i) { cells[i].value = +v.toFixed(3); }); }

    function geometry() {
      const s = Number(q("stride").value), p = Number(q("pad").value), d = Number(q("dil").value);
      const span = d * 2 + 1; // effective kernel size for a 3x3 kernel
      const out = Math.floor((N + 2 * p - span) / s) + 1;
      return { s: s, p: p, d: d, span: span, out: out };
    }

    function px(x, y, p) { // padded access
      const xx = x - p, yy = y - p;
      return (xx < 0 || yy < 0 || xx >= N || yy >= N) ? 0 : img[yy][xx];
    }

    function compute(g) {
      const w = cells.map(function (c) { return Number(c.value) || 0; });
      const out = [];
      for (let i = 0; i < g.out; i++) {
        const row = [];
        for (let j = 0; j < g.out; j++) {
          let s = 0;
          for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) s += w[a * 3 + b] * px(j * g.s + b * g.d, i * g.s + a * g.d, g.p);
          row.push(s);
        }
        out.push(row);
      }
      return out;
    }

    function draw() {
      const c = K.colors();
      const g = geometry();
      root.querySelector('[data-out="stride"]').textContent = g.s;
      root.querySelector('[data-out="pad"]').textContent = g.p;
      root.querySelector('[data-out="dil"]').textContent = g.d;
      const formula = root.querySelector('[data-out="formula"]');
      if (g.out < 1) { formula.textContent = "kernel larger than padded input"; return; }
      formula.textContent = "⌊(" + N + " + 2·" + g.p + " − " + g.span + ") / " + g.s + "⌋ + 1 = " + g.out;
      if (hover && (hover[0] >= g.out || hover[1] >= g.out)) hover = null;
      const out = compute(g);

      // input (with padding ring)
      const M = N + 2 * g.p;
      const gi = K.canvas(inC, 1), ci = gi.ctx, cs = gi.w / M;
      ci.clearRect(0, 0, gi.w, gi.h);
      for (let y = 0; y < M; y++) for (let x = 0; x < M; x++) {
        const inPad = x < g.p || y < g.p || x >= g.p + N || y >= g.p + N;
        const v = px(x, y, g.p);
        ci.fillStyle = inPad ? c.rule : "rgb(" + Array(3).fill(Math.round(245 - 210 * v)).join(",") + ")";
        ci.fillRect(x * cs + 0.5, y * cs + 0.5, cs - 1, cs - 1);
      }
      const h = hover || [Math.floor(g.out / 2), Math.floor(g.out / 2)];
      ci.strokeStyle = c.red; ci.lineWidth = 2;
      for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) {
        const x = h[1] * g.s + b * g.d, y = h[0] * g.s + a * g.d;
        ci.strokeRect(x * cs + 1, y * cs + 1, cs - 2, cs - 2);
      }
      ci.strokeStyle = c.accent; ci.lineWidth = 1.5; ci.setLineDash([4, 3]);
      ci.strokeRect(h[1] * g.s * cs, h[0] * g.s * cs, g.span * cs, g.span * cs); ci.setLineDash([]);

      // output
      const go = K.canvas(outC, 1), co = go.ctx, os = go.w / Math.max(g.out, 1);
      co.clearRect(0, 0, go.w, go.h);
      let mx = 1e-9; out.forEach(function (r) { r.forEach(function (v) { mx = Math.max(mx, Math.abs(v)); }); });
      for (let i = 0; i < g.out; i++) for (let j = 0; j < g.out; j++) {
        const v = out[i][j] / mx;
        const t = Math.abs(v);
        const col = v >= 0 ? [224, 122, 31] : [47, 93, 138];
        co.fillStyle = "rgb(" + col.map(function (ch) { return Math.round(248 - (248 - ch) * t); }).join(",") + ")";
        co.fillRect(j * os + 0.5, i * os + 0.5, os - 1, os - 1);
      }
      co.strokeStyle = c.red; co.lineWidth = 2;
      co.strokeRect(h[1] * os + 1, h[0] * os + 1, os - 2, os - 2);
      root.querySelector('[data-out="val"]').textContent = out[h[0]][h[1]].toFixed(2);
      root.querySelector('[data-out="size"]').textContent = g.out + " × " + g.out;
    }

    outC.addEventListener("pointermove", function (e) {
      const g = geometry(); const r = outC.getBoundingClientRect();
      const j = Math.floor((e.clientX - r.left) / r.width * g.out), i = Math.floor((e.clientY - r.top) / r.height * g.out);
      if (i >= 0 && j >= 0 && i < g.out && j < g.out) { hover = [i, j]; draw(); }
    });
    outC.addEventListener("pointerdown", function (e) { outC.dispatchEvent(new PointerEvent("pointermove", e)); });
    root.querySelectorAll("[data-preset]").forEach(function (b) {
      b.addEventListener("click", function () { setPreset(b.getAttribute("data-preset")); draw(); });
    });
    cells.forEach(function (cell) { cell.addEventListener("input", draw); });
    ["stride", "pad", "dil"].forEach(function (k) { q(k).addEventListener("input", draw); });
    setPreset("edgex");
    K.live(draw);
  }
  K.onReady(".demo[data-demo='conv2d']", init);
})();
