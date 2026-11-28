// Chapter 3 demo: gradient descent, momentum and Adam on 2D loss landscapes.
(function () {
  "use strict";
  const K = window.DemoKit;
  const X0 = -3, X1 = 3, Y0 = -2, Y1 = 2;
  const ROT = 25 * Math.PI / 180, CR = Math.cos(ROT), SR = Math.sin(ROT);

  const LANDSCAPES = {
    valley: {
      f: function (x, y) { const u = CR * x + SR * y, v = -SR * x + CR * y; return 0.05 * u * u + 1.0 * v * v; },
      start: [-2.6, 0.2], lr: -1.5
    },
    banana: {
      f: function (x, y) { const a = 1 - x, b = y - x * x; return 0.1 * (a * a + 10 * b * b); },
      start: [-1.8, 1.6], lr: -1.5
    },
    twomin: {
      f: function (x, y) { const q = x * x - 2.25; return 0.15 * q * q + 0.25 * x + 0.6 * y * y + 1; },
      start: [2.6, 1.5], lr: -1
    }
  };

  function grad(f, x, y) {
    const h = 1e-4;
    return [(f(x + h, y) - f(x - h, y)) / (2 * h), (f(x, y + h) - f(x, y - h)) / (2 * h)];
  }

  function makeRunners(start) {
    return [
      { name: "Gradient descent", color: "#d1495b", p: start.slice(), path: [start.slice()], state: {} , kind: "gd" },
      { name: "Momentum (β = 0.9)", color: "#2f8f5b", p: start.slice(), path: [start.slice()], state: { v: [0, 0] }, kind: "mom" },
      { name: "Adam", color: "#7a4b9c", p: start.slice(), path: [start.slice()], state: { m: [0, 0], s: [0, 0], t: 0 }, kind: "adam" }
    ];
  }

  function stepRunner(r, f, lr, noise, rand) {
    if (r.dead) return;
    const g = grad(f, r.p[0], r.p[1]);
    g[0] += noise * K.gauss(rand); g[1] += noise * K.gauss(rand);
    let d;
    if (r.kind === "gd") d = [lr * g[0], lr * g[1]];
    else if (r.kind === "mom") {
      const v = r.state.v; v[0] = 0.9 * v[0] + g[0]; v[1] = 0.9 * v[1] + g[1];
      d = [lr * v[0], lr * v[1]];
    } else {
      const S = r.state; S.t++;
      d = [0, 0];
      for (let i = 0; i < 2; i++) {
        S.m[i] = 0.9 * S.m[i] + 0.1 * g[i];
        S.s[i] = 0.999 * S.s[i] + 0.001 * g[i] * g[i];
        const mh = S.m[i] / (1 - Math.pow(0.9, S.t)), sh = S.s[i] / (1 - Math.pow(0.999, S.t));
        d[i] = lr * mh / (Math.sqrt(sh) + 1e-8);
      }
    }
    r.p = [r.p[0] - d[0], r.p[1] - d[1]];
    if (!isFinite(r.p[0]) || !isFinite(r.p[1]) || Math.abs(r.p[0]) > 50 || Math.abs(r.p[1]) > 50) r.dead = true;
    r.path.push(r.p.slice());
  }

  function init(root) {
    const canvas = root.querySelector("canvas");
    const q = function (k) { return root.querySelector('[data-k="' + k + '"]'); };
    const enabled = { gd: q("gd"), mom: q("mom"), adam: q("adam") };
    let land = LANDSCAPES[q("land").value];
    let start = land.start.slice();
    let runners = makeRunners(start);
    let rand = K.rng(1), steps = 0, timer = null, bg = null, geom = null;

    const lr = function () { return Math.pow(10, Number(q("lr").value)); };
    const noise = function () { return Number(q("noise").value); };

    function buildBackground() {
      const c = K.colors();
      geom = K.canvas(canvas, 0.6);
      const W = Math.max(1, Math.round(geom.w / 3)), H = Math.max(1, Math.round(geom.h / 3));
      const off = document.createElement("canvas"); off.width = W; off.height = H;
      const octx = off.getContext("2d"), img = octx.createImageData(W, H);
      const vals = new Float64Array(W * H);
      let mn = Infinity, mx = -Infinity;
      for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) {
        const x = X0 + (i + 0.5) / W * (X1 - X0), y = Y1 - (j + 0.5) / H * (Y1 - Y0);
        const v = land.f(x, y); vals[j * W + i] = v; if (v < mn) mn = v; if (v > mx) mx = v;
      }
      const dark = document.documentElement.getAttribute("data-theme") === "dark" ||
        (!document.documentElement.getAttribute("data-theme") && window.matchMedia("(prefers-color-scheme: dark)").matches);
      for (let k = 0; k < vals.length; k++) {
        const t = Math.log(vals[k] - mn + 0.01) - Math.log(0.01);
        const T = t / (Math.log(mx - mn + 0.01) - Math.log(0.01));
        const band = Math.floor(T * 14) % 2;
        let L = dark ? 20 + 40 * (1 - T) : 98 - 40 * (1 - T);
        L += band ? (dark ? 3 : -3) : 0;
        const base = dark ? [40, 70, 110] : [47, 93, 138];
        const mix = (1 - T) * 0.55;
        const lum = L / 100 * 255;
        img.data[k * 4] = lum * (1 - mix) + base[0] * mix;
        img.data[k * 4 + 1] = lum * (1 - mix) + base[1] * mix;
        img.data[k * 4 + 2] = lum * (1 - mix) + base[2] * mix;
        img.data[k * 4 + 3] = 255;
      }
      octx.putImageData(img, 0, 0);
      bg = off;
      return c;
    }

    const toPx = function (p) { return [(p[0] - X0) / (X1 - X0) * geom.w, (Y1 - p[1]) / (Y1 - Y0) * geom.h]; };

    function draw() {
      if (!bg || !geom) buildBackground();
      const ctx = geom.ctx;
      ctx.imageSmoothingEnabled = true;
      ctx.drawImage(bg, 0, 0, geom.w, geom.h);
      runners.forEach(function (r) {
        if (!enabled[r.kind].checked) return;
        ctx.strokeStyle = r.color; ctx.lineWidth = 2; ctx.beginPath();
        r.path.forEach(function (p, i) {
          const s = toPx([Math.max(-60, Math.min(60, p[0])), Math.max(-60, Math.min(60, p[1]))]);
          if (i === 0) ctx.moveTo(s[0], s[1]); else ctx.lineTo(s[0], s[1]);
        });
        ctx.stroke();
        const e = toPx(r.p); ctx.fillStyle = r.color;
        ctx.beginPath(); ctx.arc(e[0], e[1], 4.5, 0, 2 * Math.PI); ctx.fill();
      });
      const s = toPx(start); ctx.fillStyle = "#111"; ctx.strokeStyle = "#fff"; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.arc(s[0], s[1], 5, 0, 2 * Math.PI); ctx.fill(); ctx.stroke();

      root.querySelector('[data-out="lr"]').textContent = lr().toPrecision(2);
      root.querySelector('[data-out="noise"]').textContent = noise().toFixed(2);
      root.querySelector('[data-out="steps"]').textContent = steps;
      const out = root.querySelector(".opt-status");
      out.innerHTML = "";
      runners.forEach(function (r) {
        if (!enabled[r.kind].checked) return;
        const sp = document.createElement("span");
        const val = r.dead ? "diverged" : land.f(r.p[0], r.p[1]).toFixed(3);
        sp.innerHTML = '<b style="color:' + r.color + '">●</b> ' + r.name + ": loss <b>" + val + "</b>";
        out.appendChild(sp);
      });
    }

    function reset() {
      stop(); runners = makeRunners(start); rand = K.rng(1); steps = 0; draw();
    }
    function stop() { if (timer) { cancelAnimationFrame(timer); timer = null; } root.querySelector('[data-action="run"]').textContent = "▶ Run"; }
    function run() {
      if (timer) { stop(); return; }
      root.querySelector('[data-action="run"]').textContent = "❚❚ Pause";
      const tick = function () {
        for (let k = 0; k < 2 && steps < 400; k++) { runners.forEach(function (r) { stepRunner(r, land.f, lr(), noise(), rand); }); steps++; }
        draw();
        if (steps < 400) timer = requestAnimationFrame(tick); else stop();
      };
      timer = requestAnimationFrame(tick);
    }

    canvas.addEventListener("pointerdown", function (e) {
      const r = canvas.getBoundingClientRect();
      start = [X0 + (e.clientX - r.left) / r.width * (X1 - X0), Y1 - (e.clientY - r.top) / r.height * (Y1 - Y0)];
      reset(); run();
    });
    q("land").addEventListener("change", function () { land = LANDSCAPES[q("land").value]; start = land.start.slice(); q("lr").value = land.lr; bg = null; reset(); });
    q("lr").addEventListener("input", function () { reset(); });
    q("noise").addEventListener("input", function () { reset(); });
    Object.keys(enabled).forEach(function (k) { enabled[k].addEventListener("change", draw); });
    root.querySelector('[data-action="run"]').addEventListener("click", run);
    root.querySelector('[data-action="reset"]').addEventListener("click", reset);
    K.live(function () { bg = null; draw(); });
  }
  K.onReady(".demo[data-demo='optimizers']", init);
})();
