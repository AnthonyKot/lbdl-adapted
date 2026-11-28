// Chapter 6 demos: log-mel spectrogram (Whisper front end), CLIP contrastive training, gridworld Q-learning.
(function () {
  "use strict";
  const K = window.DemoKit;

  // ------------------------------------------------------------------ 1. spectrogram
  const SR = 16000, DUR = 1.6, NS = Math.round(SR * DUR);
  function synth(kind) {
    const x = new Float32Array(NS), r = K.rng(3);
    const harmonic = function (i0, i1, f0, formants) {
      i0 = Math.floor(i0); i1 = Math.floor(i1);
      let ph = 0;
      for (let i = i0; i < i1; i++) {
        const t = i / SR, env = Math.min(1, (i - i0) / 400, (i1 - i) / 400);
        const f = f0 * (1 + 0.03 * Math.sin(2 * Math.PI * 4 * t)); ph += 2 * Math.PI * f / SR;
        let s = 0;
        for (let h = 1; h * f0 < 7500; h++) {
          let a = 0; formants.forEach(function (F) { a += Math.exp(-Math.pow((h * f0 - F[0]) / F[1], 2)); });
          s += (a + 0.02) / h * Math.sin(h * ph);
        }
        x[i] += 0.25 * env * s;
      }
    };
    const noise = function (i0, i1, lo, hi, amp) {
      i0 = Math.floor(i0); i1 = Math.floor(i1);
      let y1 = 0;
      for (let i = i0; i < i1; i++) {
        const env = Math.min(1, (i - i0) / 200, (i1 - i) / 200);
        const w = K.gauss(r);
        // crude band emphasis: high-pass by differencing for "s", keep raw for broadband
        const v = hi > 5000 ? w - y1 : w; y1 = w;
        x[i] += amp * env * v * (lo > 3000 ? 0.6 : 0.3);
      }
    };
    if (kind === "vowels") {
      harmonic(0, NS / 2, 120, [[730, 120], [1090, 150], [2440, 200]]);           // /a/
      harmonic(NS / 2, NS, 120, [[270, 80], [2290, 200], [3010, 250]]);            // /i/
    } else if (kind === "chirp") {
      let ph = 0; for (let i = 0; i < NS; i++) { const f = 200 * Math.pow(20, i / NS); ph += 2 * Math.PI * f / SR; x[i] = 0.35 * Math.sin(ph) * Math.min(1, i / 400, (NS - i) / 400); }
    } else if (kind === "syllables") {
      const seg = NS / 6;
      noise(0, seg * 0.6, 4000, 8000, 0.5);                          // "s"
      harmonic(seg * 0.6, seg * 2, 130, [[730, 120], [1090, 150]]);   // "a"
      noise(seg * 2.3, seg * 2.6, 0, 8000, 0.9);                       // "t" burst
      harmonic(seg * 2.6, seg * 4, 125, [[270, 80], [2290, 200]]);    // "i"
      noise(seg * 4.2, seg * 4.9, 4000, 8000, 0.5);                    // "s"
      harmonic(seg * 4.9, NS, 115, [[500, 100], [1500, 150], [2500, 200]]); // neutral "uh"
    } else {
      for (let i = 0; i < NS; i++) {
        const t = i / SR; let v = 0;
        if (t < 0.5) v = Math.sin(2 * Math.PI * 440 * t) + 0.5 * Math.sin(2 * Math.PI * 880 * t);
        else if (t < 1.0) v = Math.sin(2 * Math.PI * 660 * t) + 0.5 * Math.sin(2 * Math.PI * 1320 * t);
        x[i] = 0.25 * v * Math.min(1, ((t % 0.5) * SR) / 300, ((0.5 - t % 0.5) * SR) / 300);
      }
      noise(Math.round(1.1 * SR), NS, 0, 8000, 0.7);
    }
    return x;
  }
  function fft(re, im) {
    const n = re.length;
    for (let i = 1, j = 0; i < n; i++) { let bit = n >> 1; for (; j & bit; bit >>= 1) j ^= bit; j ^= bit; if (i < j) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; } }
    for (let len = 2; len <= n; len <<= 1) {
      const ang = -2 * Math.PI / len, wr = Math.cos(ang), wi = Math.sin(ang);
      for (let i = 0; i < n; i += len) {
        let cr = 1, ci = 0;
        for (let j = 0; j < len / 2; j++) {
          const ur = re[i + j], ui = im[i + j], vr = re[i + j + len / 2] * cr - im[i + j + len / 2] * ci, vi = re[i + j + len / 2] * ci + im[i + j + len / 2] * cr;
          re[i + j] = ur + vr; im[i + j] = ui + vi; re[i + j + len / 2] = ur - vr; im[i + j + len / 2] = ui - vi;
          const nr = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = nr;
        }
      }
    }
  }
  const hz2mel = function (f) { return 2595 * Math.log10(1 + f / 700); }, mel2hz = function (m) { return 700 * (Math.pow(10, m / 2595) - 1); };
  function melBank(nMel, nfft) {
    const pts = []; const m0 = hz2mel(0), m1 = hz2mel(SR / 2);
    for (let i = 0; i < nMel + 2; i++) pts.push(mel2hz(m0 + (m1 - m0) * i / (nMel + 1)) / (SR / 2) * (nfft / 2));
    const bank = [];
    for (let m = 1; m <= nMel; m++) {
      const row = new Float32Array(nfft / 2 + 1);
      for (let k = 0; k <= nfft / 2; k++) {
        if (k >= pts[m - 1] && k <= pts[m]) row[k] = (k - pts[m - 1]) / (pts[m] - pts[m - 1] || 1);
        else if (k > pts[m] && k <= pts[m + 1]) row[k] = (pts[m + 1] - k) / (pts[m + 1] - pts[m] || 1);
      }
      bank.push(row);
    }
    return bank;
  }
  function logMel(x) {
    const win = 400, hop = 160, nfft = 512, nMel = 80, bank = melBank(nMel, nfft), frames = [];
    for (let s = 0; s + win <= x.length; s += hop) {
      const re = new Float64Array(nfft), im = new Float64Array(nfft);
      for (let i = 0; i < win; i++) re[i] = x[s + i] * (0.5 - 0.5 * Math.cos(2 * Math.PI * i / win));
      fft(re, im);
      const pw = new Float64Array(nfft / 2 + 1); for (let k = 0; k <= nfft / 2; k++) pw[k] = re[k] * re[k] + im[k] * im[k];
      frames.push(bank.map(function (row) { let e = 0; for (let k = 0; k < row.length; k++) e += row[k] * pw[k]; return Math.log10(Math.max(e, 1e-10)); }));
    }
    let mx = -Infinity; frames.forEach(function (f) { f.forEach(function (v) { if (v > mx) mx = v; }); });
    return frames.map(function (f) { return f.map(function (v) { return (Math.max(v, mx - 8) + 4) / 4; }); }); // Whisper's normalisation
  }
  function initSpectro(root) {
    const wave = root.querySelector("canvas.wave"), spec = root.querySelector("canvas.spec"), sel = root.querySelector('[data-k="sound"]');
    let x = null, M = null, actx = null;
    function compute() { x = synth(sel.value); M = logMel(x); }
    function draw() {
      const c = K.colors();
      const g = K.canvas(wave, 0.12), ctx = g.ctx; ctx.clearRect(0, 0, g.w, g.h);
      ctx.strokeStyle = c.accent; ctx.lineWidth = 1; ctx.beginPath();
      for (let px = 0; px < g.w; px++) {
        const i0 = Math.floor(px / g.w * NS), i1 = Math.floor((px + 1) / g.w * NS); let lo = 0, hi = 0;
        for (let i = i0; i < i1; i++) { lo = Math.min(lo, x[i]); hi = Math.max(hi, x[i]); }
        ctx.moveTo(px + 0.5, g.h / 2 - hi * g.h * 0.9); ctx.lineTo(px + 0.5, g.h / 2 - lo * g.h * 0.9);
      }
      ctx.stroke();
      const g2 = K.canvas(spec, 0.32), c2 = g2.ctx;
      const T = M.length, F = 80, off = document.createElement("canvas"); off.width = T; off.height = F;
      const oc = off.getContext("2d"), img = oc.createImageData(T, F);
      let mn = Infinity, mx = -Infinity; M.forEach(function (f) { f.forEach(function (v) { mn = Math.min(mn, v); mx = Math.max(mx, v); }); });
      for (let t = 0; t < T; t++) for (let m = 0; m < F; m++) {
        const v = (M[t][m] - mn) / (mx - mn || 1), k = ((F - 1 - m) * T + t) * 4;
        // perceptual-ish dark-blue -> orange -> yellow ramp
        img.data[k] = Math.round(20 + 235 * Math.min(1, v * 1.4)); img.data[k + 1] = Math.round(20 + 200 * Math.max(0, v - 0.35) / 0.65); img.data[k + 2] = Math.round(60 + 120 * (1 - v) * (v < 0.5 ? 1 : 0.3)); img.data[k + 3] = 255;
      }
      oc.putImageData(img, 0, 0);
      c2.imageSmoothingEnabled = false; c2.drawImage(off, 0, 0, g2.w, g2.h);
      c2.fillStyle = "rgba(255,255,255,.85)"; c2.font = "11px " + c.sans; c2.textAlign = "left";
      c2.fillText("high pitch", 4, 12); c2.fillText("low pitch", 4, g2.h - 4);
      c2.textAlign = "right"; c2.fillText("time →", g2.w - 4, g2.h - 4);
      root.querySelector('[data-out="frames"]').textContent = T + " frames × 80 mel bands";
    }
    root.querySelector('[data-action="play"]').addEventListener("click", function () {
      try {
        actx = actx || new (window.AudioContext || window.webkitAudioContext)();
        const buf = actx.createBuffer(1, NS, SR); buf.copyToChannel(x, 0);
        const src = actx.createBufferSource(); src.buffer = buf; src.connect(actx.destination); src.start();
      } catch (e) { /* audio unavailable */ }
    });
    sel.addEventListener("input", function () { compute(); draw(); });
    compute(); K.live(draw);
  }

  // ------------------------------------------------------------------ 2. CLIP toy
  function initClip(root) {
    const C = window.ClipToy, plane = root.querySelector("canvas.plane"), mat = root.querySelector("canvas.mat");
    const q = function (k) { return root.querySelector('[data-k="' + k + '"]'); };
    const palette = ["#d1495b", "#e07a1f", "#e0b21f", "#2f8f5b", "#2fa6a6", "#2f5d8a", "#7a4b9c", "#8a8f98"];
    let world = new C.World(1), last = null, timer = null, picked = 0;
    function embedAll() {
      return C.LABELS.map(function (_, c) { const d = world.raw(c, 0); return { i: world.embed(d.img, "img"), t: world.embed(d.txt, "txt") }; });
    }
    function draw() {
      const c = K.colors(), E = embedAll(), N = C.LABELS.length, tau = 0.1;
      const g = K.canvas(plane, 0.62), ctx = g.ctx; ctx.clearRect(0, 0, g.w, g.h);
      const R = Math.min(g.h, g.w * 0.6) / 2 - 22, cx = R + 24, cy = g.h / 2;
      ctx.strokeStyle = c.rule; ctx.beginPath(); ctx.arc(cx, cy, R, 0, 2 * Math.PI); ctx.stroke();
      E.forEach(function (e, k) {
        const ix = cx + e.i[0] * R, iy = cy - e.i[1] * R, tx = cx + e.t[0] * R, ty = cy - e.t[1] * R;
        ctx.strokeStyle = palette[k]; ctx.globalAlpha = 0.5; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(ix, iy); ctx.lineTo(tx, ty); ctx.stroke(); ctx.globalAlpha = 1;
        ctx.fillStyle = palette[k]; ctx.fillRect(ix - 6, iy - 6, 12, 12);
        ctx.beginPath(); ctx.arc(tx, ty, 6, 0, 2 * Math.PI); ctx.fill();
        if (k === picked) { ctx.strokeStyle = c.fg; ctx.lineWidth = 2; ctx.strokeRect(ix - 8, iy - 8, 16, 16); }
      });
      // zero-shot readout for picked image
      const sims = E.map(function (e) { return (E[picked].i[0] * e.t[0] + E[picked].i[1] * e.t[1]) / tau; });
      const m = Math.max.apply(null, sims), ex = sims.map(function (v) { return Math.exp(v - m); }), z = ex.reduce(function (a, b) { return a + b; }, 0);
      const x0 = cx + R + 30, bw = g.w - x0 - 8;
      ctx.fillStyle = c.muted; ctx.font = "11px " + c.sans; ctx.textAlign = "left";
      ctx.fillText("image of a " + C.LABELS[picked] + ": which caption?", x0, 14);
      C.LABELS.forEach(function (lab, k) {
        const y = 26 + k * ((g.h - 34) / N), p = ex[k] / z;
        ctx.fillStyle = c.rule; ctx.fillRect(x0 + 140, y, bw - 180, 11);
        ctx.fillStyle = palette[k]; ctx.fillRect(x0 + 140, y, (bw - 180) * p, 11);
        ctx.fillStyle = c.fg; ctx.fillText('"a photo of a ' + lab + '"', x0, y + 10);
        ctx.fillText((p * 100).toFixed(0) + "%", x0 + bw - 34, y + 10);
      });
      // similarity matrix
      const g2 = K.canvas(mat, 0.42), c2 = g2.ctx; c2.clearRect(0, 0, g2.w, g2.h);
      const cell = Math.min((g2.h - 20) / N, (g2.w - 80) / N), ox = 70;
      for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) {
        const s = E[i].i[0] * E[j].t[0] + E[i].i[1] * E[j].t[1];
        c2.fillStyle = s >= 0 ? "rgba(47,93,138," + s + ")" : "rgba(209,73,91," + (-s) + ")";
        c2.fillRect(ox + j * cell + 0.5, 16 + i * cell + 0.5, cell - 1, cell - 1);
      }
      c2.fillStyle = c.muted; c2.font = "10px " + c.sans; c2.textAlign = "right";
      C.LABELS.forEach(function (lab, i) { c2.fillText("img: " + lab, ox - 4, 16 + i * cell + cell / 2 + 3); });
      c2.textAlign = "left"; c2.fillText("captions →  (blue = similar, red = opposite; training should light up the diagonal)", ox, 11);
      root.querySelector('[data-out="steps"]').textContent = world.steps;
      root.querySelector('[data-out="loss"]').textContent = last ? last.loss.toFixed(3) : "–";
      root.querySelector('[data-out="acc"]').textContent = last ? (last.acc * 100).toFixed(0) + "%" : "–";
    }
    function stop() { if (timer) cancelAnimationFrame(timer); timer = null; root.querySelector('[data-action="train"]').textContent = "▶ Train"; }
    root.querySelector('[data-action="train"]').addEventListener("click", function () {
      if (timer) { stop(); return; }
      root.querySelector('[data-action="train"]').textContent = "❚❚ Pause";
      const tick = function () { for (let k = 0; k < 3; k++) last = world.step(0.1, 0.03, 0.05); draw(); if (world.steps < 900) timer = requestAnimationFrame(tick); else stop(); };
      timer = requestAnimationFrame(tick);
    });
    root.querySelector('[data-action="reset"]').addEventListener("click", function () { stop(); world = new C.World(1 + Math.floor(Math.random() * 1000)); last = null; draw(); });
    plane.addEventListener("pointerdown", function (e) {
      const r = plane.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
      const g = { w: plane.clientWidth, h: plane.clientHeight }, R = Math.min(g.h, g.w * 0.6) / 2 - 22, cx = R + 24, cy = g.h / 2;
      let best = picked, bd = 400; embedAll().forEach(function (em, k) { const d = Math.pow(cx + em.i[0] * R - x, 2) + Math.pow(cy - em.i[1] * R - y, 2); if (d < bd) { bd = d; best = k; } });
      picked = best; draw();
    });
    K.live(draw);
  }

  // ------------------------------------------------------------------ 3. gridworld
  function initGrid(root) {
    const G = window.GridRL, canvas = root.querySelector("canvas.grid"), curve = root.querySelector("canvas.curve");
    const q = function (k) { return root.querySelector('[data-k="' + k + '"]'); };
    let agent = new G.Agent(1), timer = null;
    const arrows = ["↑", "→", "↓", "←"];
    function draw() {
      const c = K.colors(), g = K.canvas(canvas, G.H / G.W), ctx = g.ctx, cs = g.w / G.W;
      ctx.clearRect(0, 0, g.w, g.h);
      let vmax = 1e-9; for (let y = 0; y < G.H; y++) for (let x = 0; x < G.W; x++) if (G.cell(x, y) === "." || G.cell(x, y) === "S") vmax = Math.max(vmax, Math.abs(agent.value(x, y)));
      const showPol = q("policy").checked;
      for (let y = 0; y < G.H; y++) for (let x = 0; x < G.W; x++) {
        const t = G.cell(x, y), px = x * cs, py = y * cs;
        if (t === "#") { ctx.fillStyle = c.fg; ctx.globalAlpha = 0.75; ctx.fillRect(px, py, cs, cs); ctx.globalAlpha = 1; continue; }
        if (t === "G") { ctx.fillStyle = "#2f8f5b"; ctx.fillRect(px, py, cs, cs); ctx.fillStyle = "#fff"; ctx.font = "bold " + Math.round(cs * 0.3) + "px " + c.sans; ctx.textAlign = "center"; ctx.fillText("+10", px + cs / 2, py + cs * 0.6); continue; }
        if (t === "P") { ctx.fillStyle = "#d1495b"; ctx.fillRect(px, py, cs, cs); ctx.fillStyle = "#fff"; ctx.font = "bold " + Math.round(cs * 0.3) + "px " + c.sans; ctx.textAlign = "center"; ctx.fillText("−10", px + cs / 2, py + cs * 0.6); continue; }
        const v = agent.value(x, y) / vmax;
        ctx.fillStyle = v >= 0 ? "rgba(47,143,91," + (0.08 + 0.6 * v) + ")" : "rgba(209,73,91," + (0.08 - 0.6 * v) + ")";
        ctx.fillRect(px, py, cs, cs);
        ctx.strokeStyle = c.rule; ctx.strokeRect(px + 0.5, py + 0.5, cs - 1, cs - 1);
        if (showPol && agent.value(x, y) !== 0) { ctx.fillStyle = c.fg; ctx.font = Math.round(cs * 0.36) + "px " + c.sans; ctx.textAlign = "center"; ctx.fillText(arrows[agent.best(x, y)], px + cs / 2, py + cs * 0.62); }
        if (t === "S") { ctx.fillStyle = c.muted; ctx.font = "10px " + c.sans; ctx.textAlign = "left"; ctx.fillText("start", px + 3, py + 11); }
      }
      ctx.fillStyle = "#e0a51f"; ctx.beginPath(); ctx.arc((agent.pos[0] + 0.5) * cs, (agent.pos[1] + 0.5) * cs, cs * 0.18, 0, 2 * Math.PI); ctx.fill();
      ctx.strokeStyle = "#000"; ctx.lineWidth = 1; ctx.stroke();
      // learning curve: moving average of episode returns
      const g2 = K.canvas(curve, 0.22), c2 = g2.ctx; c2.clearRect(0, 0, g2.w, g2.h);
      const R = agent.returns, avg = [];
      for (let i = 0; i < R.length; i++) { let s = 0, n = 0; for (let j = Math.max(0, i - 19); j <= i; j++) { s += R[j]; n++; } avg.push(s / n); }
      const Y = function (v) { return 8 + (1 - (v + 25) / 35) * (g2.h - 20); };
      c2.strokeStyle = c.rule; c2.beginPath(); c2.moveTo(0, Y(0)); c2.lineTo(g2.w, Y(0)); c2.stroke();
      c2.strokeStyle = c.accent; c2.lineWidth = 2; c2.beginPath();
      const n = Math.max(avg.length, 50);
      avg.forEach(function (v, i) { const x = i / (n - 1) * g2.w, y = Y(Math.max(-25, Math.min(10, v))); if (i === 0) c2.moveTo(x, y); else c2.lineTo(x, y); });
      c2.stroke();
      c2.fillStyle = c.muted; c2.font = "11px " + c.sans; c2.textAlign = "left"; c2.fillText("return per episode (moving average) — episodes →", 4, g2.h - 3);
      root.querySelector('[data-out="eps"]').textContent = agent.episodes;
      root.querySelector('[data-out="steps"]').textContent = agent.steps.toLocaleString();
      root.querySelector('[data-out="gamma"]').textContent = Number(q("gamma").value).toFixed(2);
      root.querySelector('[data-out="epsilon"]').textContent = Number(q("epsilon").value).toFixed(2);
    }
    function stop() { if (timer) cancelAnimationFrame(timer); timer = null; root.querySelector('[data-action="run"]').textContent = "▶ Run"; }
    root.querySelector('[data-action="run"]').addEventListener("click", function () {
      if (timer) { stop(); return; }
      root.querySelector('[data-action="run"]').textContent = "❚❚ Pause";
      const tick = function () {
        const sp = Number(q("speed").value), n = [1, 5, 50, 500][sp];
        for (let k = 0; k < n; k++) agent.step(Number(q("gamma").value), Number(q("epsilon").value), 0.5);
        draw(); timer = requestAnimationFrame(tick);
      };
      timer = requestAnimationFrame(tick);
    });
    root.querySelector('[data-action="reset"]').addEventListener("click", function () { stop(); agent = new G.Agent(1 + Math.floor(Math.random() * 1000)); draw(); });
    root.querySelectorAll("input").forEach(function (e) { e.addEventListener("input", draw); });
    K.live(draw);
  }

  K.onReady(".demo[data-demo='spectro']", initSpectro);
  K.onReady(".demo[data-demo='clip']", initClip);
  K.onReady(".demo[data-demo='gridworld']", initGrid);
})();
