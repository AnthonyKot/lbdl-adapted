// Chapter 7 demos: forward noising of an image, and a 2D diffusion sampler with guidance.
(function () {
  "use strict";
  const K = window.DemoKit, D = window.Diffusion2D;

  // ------------------------------------------------------------------ forward process on an image
  const S = 96;
  function paint(ctx) {
    const g = ctx.createLinearGradient(0, 0, 0, S); g.addColorStop(0, "#8ec5ff"); g.addColorStop(0.62, "#e9f4ff"); g.addColorStop(0.62, "#6aa84f"); g.addColorStop(1, "#3f7d2e");
    ctx.fillStyle = g; ctx.fillRect(0, 0, S, S);
    ctx.fillStyle = "#ffd34d"; ctx.beginPath(); ctx.arc(76, 19, 10, 0, 7); ctx.fill();
    ctx.fillStyle = "#c0504d"; ctx.fillRect(16, 40, 32, 22);
    ctx.fillStyle = "#7a3b2e"; ctx.beginPath(); ctx.moveTo(12, 41); ctx.lineTo(32, 25); ctx.lineTo(52, 41); ctx.fill();
    ctx.fillStyle = "#5b3a1e"; ctx.fillRect(68, 42, 5, 20); ctx.fillStyle = "#2e6b2a"; ctx.beginPath(); ctx.arc(70, 38, 11, 0, 7); ctx.fill();
  }
  function initForward(root) {
    const canvas = root.querySelector("canvas"), slider = root.querySelector('[data-k="t"]');
    const src = document.createElement("canvas"); src.width = S; src.height = S; paint(src.getContext("2d"));
    const base = src.getContext("2d").getImageData(0, 0, S, S).data;
    const r = K.rng(2), eps = new Float32Array(S * S * 3); for (let i = 0; i < eps.length; i++) eps[i] = K.gauss(r);
    function noisy(t) {
      const a = D.abar(t), sa = Math.sqrt(a), sn = Math.sqrt(1 - a);
      const c = document.createElement("canvas"); c.width = S; c.height = S; const cx = c.getContext("2d"), img = cx.createImageData(S, S);
      for (let p = 0; p < S * S; p++) for (let ch = 0; ch < 3; ch++) {
        const x0 = base[p * 4 + ch] / 127.5 - 1, xt = sa * x0 + sn * eps[p * 3 + ch];
        img.data[p * 4 + ch] = Math.max(0, Math.min(255, (xt + 1) * 127.5));
      }
      for (let p = 0; p < S * S; p++) img.data[p * 4 + 3] = 255;
      cx.putImageData(img, 0, 0); return { c: c, a: a };
    }
    function draw() {
      const c = K.colors(), g = K.canvas(canvas, 0.21), ctx = g.ctx; ctx.clearRect(0, 0, g.w, g.h);
      const levels = [0, 0.2, 0.4, 0.6, 0.8, 1.0], n = levels.length + 1, gap = 8, sz = Math.min((g.w - gap * (n - 1)) / n, g.h - 30);
      ctx.imageSmoothingEnabled = false; ctx.font = "11px " + c.sans; ctx.textAlign = "center";
      levels.forEach(function (t, i) {
        const o = noisy(t), x = i * (sz + gap);
        ctx.drawImage(o.c, x, 0, sz, sz); ctx.fillStyle = c.muted;
        ctx.fillText("t = " + t.toFixed(1), x + sz / 2, sz + 14); ctx.fillText("signal " + (100 * Math.sqrt(o.a)).toFixed(0) + "%", x + sz / 2, sz + 27);
      });
      const t = Number(slider.value), o = noisy(t), x = levels.length * (sz + gap);
      ctx.drawImage(o.c, x, 0, sz, sz); ctx.strokeStyle = c.red; ctx.lineWidth = 2; ctx.strokeRect(x, 0, sz, sz);
      ctx.fillStyle = c.red; ctx.fillText("yours: t = " + t.toFixed(2), x + sz / 2, sz + 14); ctx.fillText("signal " + (100 * Math.sqrt(o.a)).toFixed(0) + "%", x + sz / 2, sz + 27);
    }
    slider.addEventListener("input", draw);
    K.live(draw);
  }

  // ------------------------------------------------------------------ 2D sampler
  function initSampler(root) {
    const canvas = root.querySelector("canvas");
    const q = function (k) { return root.querySelector('[data-k="' + k + '"]'); };
    let data = null, P = [], trails = [], k = 0, steps = 50, timer = null, r = K.rng(11), mode = "idle";
    const NP = 350;
    function load() { data = D.dataset(q("data").value, 1200, 1); }
    function startSampling() {
      stop(); steps = Number(q("steps").value); k = steps; P = []; trails = [];
      for (let i = 0; i < NP; i++) { const p = [K.gauss(r), K.gauss(r)]; P.push(p); trails.push([p.slice()]); }
      mode = "reverse"; run();
    }
    function startForward() {
      stop(); steps = Number(q("steps").value); k = 0; P = []; trails = [];
      const eps = [];
      for (let i = 0; i < NP; i++) { const x0 = data.X[Math.floor(r() * data.X.length)]; eps.push([K.gauss(r), K.gauss(r)]); P.push(x0.slice()); trails.push([x0.slice()]); }
      mode = "forward"; P.x0 = P.map(function (p) { return p.slice(); }); P.eps = eps; run();
    }
    function run() {
      root.querySelector('[data-action="gen"]').disabled = true; root.querySelector('[data-action="fwd"]').disabled = true;
      const tick = function () {
        const cls = Number(q("cls").value), w = Number(q("w").value), eta = q("sampler").value === "ddpm" ? 1 : 0;
        if (mode === "reverse" && k > 0) {
          const t = k / steps, s = (k - 1) / steps;
          P = P.map(function (p, i) { const n = D.step(p, t, s, data, cls, cls >= 0 ? w : 0, eta, r); trails[i].push(n.slice()); return n; });
          k--;
        } else if (mode === "forward" && k < steps) {
          k++; const a = D.abar(k / steps), x0 = P.x0, eps = P.eps;
          const nP = x0.map(function (p, i) { return [Math.sqrt(a) * p[0] + Math.sqrt(1 - a) * eps[i][0], Math.sqrt(a) * p[1] + Math.sqrt(1 - a) * eps[i][1]]; });
          nP.x0 = x0; nP.eps = eps; P = nP; P.forEach(function (p, i) { trails[i].push(p.slice()); });
        }
        draw();
        const done = (mode === "reverse" && k === 0) || (mode === "forward" && k === steps);
        if (!done) timer = setTimeout(tick, Math.max(10, 600 / steps)); else stop();
      };
      tick();
    }
    function stop() { if (timer) clearTimeout(timer); timer = null; root.querySelector('[data-action="gen"]').disabled = false; root.querySelector('[data-action="fwd"]').disabled = false; }

    function draw() {
      const c = K.colors(), g = K.canvas(canvas, 0.62), ctx = g.ctx; ctx.clearRect(0, 0, g.w, g.h);
      const L = 3.2, sc = Math.min(g.w, g.h) / (2 * L);
      const X = function (x) { return g.w / 2 + x * sc; }, Y = function (y) { return g.h / 2 - y * sc; };
      const cols = ["#2f5d8a", "#e07a1f"];
      ctx.globalAlpha = 0.18;
      data.X.forEach(function (p, i) { ctx.fillStyle = cols[data.C[i]]; ctx.fillRect(X(p[0]) - 1, Y(p[1]) - 1, 2, 2); });
      ctx.globalAlpha = 1;
      if (q("trails").checked) {
        ctx.strokeStyle = c.muted; ctx.globalAlpha = 0.25; ctx.lineWidth = 0.8;
        trails.forEach(function (tr, i) { if (i % 3) return; ctx.beginPath(); tr.forEach(function (p, j) { if (j === 0) ctx.moveTo(X(p[0]), Y(p[1])); else ctx.lineTo(X(p[0]), Y(p[1])); }); ctx.stroke(); });
        ctx.globalAlpha = 1;
      }
      ctx.fillStyle = c.red;
      P.forEach(function (p) { ctx.beginPath(); ctx.arc(X(p[0]), Y(p[1]), 2.4, 0, 2 * Math.PI); ctx.fill(); });
      const t = mode === "forward" ? k / steps : (steps ? k / steps : 0);
      root.querySelector('[data-out="t"]').textContent = P.length ? t.toFixed(2) : "–";
      root.querySelector('[data-out="sig"]').textContent = P.length ? (100 * Math.sqrt(D.abar(t))).toFixed(0) + "%" : "–";
      root.querySelector('[data-out="steps"]').textContent = q("steps").value;
      root.querySelector('[data-out="w"]').textContent = Number(q("w").value).toFixed(1);
      ctx.fillStyle = c.muted; ctx.font = "11px " + c.sans; ctx.textAlign = "left";
      ctx.fillText("faint dots: training data (blue = class A, orange = class B) · red: samples", 6, 14);
    }
    root.querySelector('[data-action="gen"]').addEventListener("click", startSampling);
    root.querySelector('[data-action="fwd"]').addEventListener("click", startForward);
    q("data").addEventListener("input", function () { stop(); load(); P = []; trails = []; draw(); });
    ["steps", "w", "trails", "cls", "sampler"].forEach(function (key) { q(key).addEventListener("input", draw); });
    load(); K.live(draw);
  }

  K.onReady(".demo[data-demo='diffuse-image']", initForward);
  K.onReady(".demo[data-demo='diffuse-2d']", initSampler);
})();
