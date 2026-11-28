// Chapter 6 vision demos: denoising posterior, augmentation, SSD-style detection, segmentation resolution.
(function () {
  "use strict";
  const K = window.DemoKit;
  const S = 224;

  // ------------------------------------------------------------------ shared scene
  const CLASSES = [
    { name: "sky", color: [142, 197, 255] },
    { name: "grass", color: [94, 160, 70] },
    { name: "house", color: [192, 80, 77] },
    { name: "tree", color: [46, 107, 42] },
    { name: "sun", color: [255, 211, 77] },
    { name: "car", color: [60, 60, 70] }
  ];
  function classAt(x, y) {
    const dx = x - 178, dy = y - 44; if (dx * dx + dy * dy <= 22 * 22) return 4;
    if (x >= 120 && x <= 150 && y >= 168 && y <= 182) return 5;
    const wx1 = x - 125, wy1 = y - 182, wx2 = x - 145; if ((wx1 * wx1 + wy1 * wy1 <= 16) || (wx2 * wx2 + wy1 * wy1 <= 16)) return 5;
    if (x >= 160 && x <= 170 && y >= 100 && y <= 144) return 3;
    const tx = x - 165, ty = y - 88; if (tx * tx + ty * ty <= 26 * 26) return 3;
    if (x >= 34 && x <= 116 && y >= 94 && y <= 146) return 2;
    if (y >= 56 && y <= 96) { const half = (y - 56) / 40 * 50; if (Math.abs(x - 75) <= half) return 2; }
    return y > 140 ? 1 : 0;
  }
  const BOXES = [
    { cls: 2, b: [25, 56, 125, 146] },   // house
    { cls: 3, b: [139, 62, 191, 144] },  // tree
    { cls: 4, b: [156, 22, 200, 66] },   // sun
    { cls: 5, b: [118, 164, 152, 186] }  // car
  ];
  function paintScene(ctx) {
    const img = ctx.createImageData(S, S);
    for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) {
      const c = classAt(x, y); let col = CLASSES[c].color.slice();
      if (c === 0) { const t = y / 140; col = [142 + 90 * t, 197 + 45 * t, 255]; }
      if (c === 1) { const t = (y - 140) / 84; col = [94 - 30 * t, 160 - 40 * t, 70 - 25 * t]; }
      if (c === 2 && y < 96 && !(x >= 34 && x <= 116 && y >= 94)) col = [122, 59, 46];
      if (c === 2 && ((x >= 48 && x <= 62 && y >= 104 && y <= 116) || (x >= 88 && x <= 102 && y >= 104 && y <= 116))) col = [207, 232, 255];
      if (c === 2 && x >= 66 && x <= 84 && y >= 118) col = [74, 50, 33];
      if (c === 3 && y >= 100 && x >= 160 && x <= 170 && (Math.pow(x - 165, 2) + Math.pow(y - 88, 2) > 26 * 26)) col = [91, 58, 30];
      const k = (y * S + x) * 4; img.data[k] = col[0]; img.data[k + 1] = col[1]; img.data[k + 2] = col[2]; img.data[k + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  }
  let sceneCanvas = null;
  function scene() {
    if (!sceneCanvas) { sceneCanvas = document.createElement("canvas"); sceneCanvas.width = S; sceneCanvas.height = S; paintScene(sceneCanvas.getContext("2d")); }
    return sceneCanvas;
  }

  // ------------------------------------------------------------------ 1. denoising posterior
  function initDenoise(root) {
    const canvas = root.querySelector("canvas");
    const q = function (k) { return root.querySelector('[data-k="' + k + '"]'); };
    const T = 64, U = []; for (let u = 6; u <= 58; u++) U.push(u);
    let seed = 4, trueU = 30, obs = null;
    const blurStep = function (u, sb) { const out = []; for (let t = 0; t < T; t++) { out.push(sb < 0.05 ? (t >= u ? 1 : 0) : 0.5 * (1 + erf((t - u + 0.5) / (sb * Math.SQRT2)))); } return out; };
    function erf(x) { const s = Math.sign(x); x = Math.abs(x); const t = 1 / (1 + 0.3275911 * x); return s * (1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x)); }
    function observe() {
      const r = K.rng(seed), sb = Number(q("blur").value), sn = Number(q("noise").value);
      trueU = U[Math.floor(r() * U.length)];
      obs = blurStep(trueU, sb).map(function (v) { return v + sn * K.gauss(r); });
    }
    function draw() {
      const sb = Number(q("blur").value), sn = Math.max(0.02, Number(q("noise").value));
      root.querySelector('[data-out="blur"]').textContent = sb.toFixed(1);
      root.querySelector('[data-out="noise"]').textContent = sn.toFixed(2);
      const logp = U.map(function (u) { const m = blurStep(u, sb); let s = 0; for (let t = 0; t < T; t++) s += (obs[t] - m[t]) * (obs[t] - m[t]); return -s / (2 * sn * sn); });
      const mx = Math.max.apply(null, logp); const p = logp.map(function (v) { return Math.exp(v - mx); }); const z = p.reduce(function (a, b) { return a + b; }, 0);
      const post = p.map(function (v) { return v / z; });
      const mean = []; for (let t = 0; t < T; t++) { let s = 0; U.forEach(function (u, i) { if (t >= u) s += post[i]; }); mean.push(s); }
      const r = K.rng(seed * 7 + 1), samples = [];
      for (let k = 0; k < 3; k++) { let a = r(), i = 0; while (i < post.length - 1 && a > post[i]) { a -= post[i]; i++; } samples.push(U[i]); }
      const c = K.colors(), g = K.canvas(canvas, 0.5), ctx = g.ctx;
      ctx.clearRect(0, 0, g.w, g.h);
      const X = function (t) { return 10 + t / (T - 1) * (g.w - 20); }, Y = function (v) { return g.h * 0.78 - v * g.h * 0.58; };
      ctx.strokeStyle = c.rule; ctx.beginPath(); ctx.moveTo(0, Y(0)); ctx.lineTo(g.w, Y(0)); ctx.moveTo(0, Y(1)); ctx.lineTo(g.w, Y(1)); ctx.stroke();
      // posterior bars
      const ph = g.h * 0.14, base = g.h - 4, pm = Math.max.apply(null, post);
      ctx.fillStyle = c.added; ctx.globalAlpha = 0.6;
      U.forEach(function (u, i) { ctx.fillRect(X(u) - 3, base - post[i] / pm * ph, 6, post[i] / pm * ph); });
      ctx.globalAlpha = 1; ctx.fillStyle = c.muted; ctx.font = "11px " + c.sans; ctx.textAlign = "left";
      const lbl = "purple bars: where could the edge be? (posterior)"; const lw = ctx.measureText(lbl).width; ctx.fillStyle = c.bg; ctx.globalAlpha = 0.85; ctx.fillRect(8, base - ph - 16, lw + 8, 16); ctx.globalAlpha = 1; ctx.fillStyle = c.muted; ctx.fillText(lbl, 12, base - ph - 4);
      // samples
      ctx.strokeStyle = c.modern; ctx.lineWidth = 1.5; ctx.globalAlpha = 0.8;
      samples.forEach(function (u) { ctx.beginPath(); ctx.moveTo(X(0), Y(0)); ctx.lineTo(X(u - 0.5), Y(0)); ctx.lineTo(X(u - 0.5), Y(1)); ctx.lineTo(X(T - 1), Y(1)); ctx.stroke(); });
      ctx.globalAlpha = 1;
      // truth
      ctx.strokeStyle = c.fg; ctx.setLineDash([5, 4]); ctx.lineWidth = 1.5; ctx.beginPath();
      ctx.moveTo(X(0), Y(0)); ctx.lineTo(X(trueU - 0.5), Y(0)); ctx.lineTo(X(trueU - 0.5), Y(1)); ctx.lineTo(X(T - 1), Y(1)); ctx.stroke(); ctx.setLineDash([]);
      // observation
      ctx.fillStyle = c.muted; obs.forEach(function (v, t) { ctx.beginPath(); ctx.arc(X(t), Y(v), 2.6, 0, 2 * Math.PI); ctx.fill(); });
      // MSE estimate
      ctx.strokeStyle = c.red; ctx.lineWidth = 2.6; ctx.beginPath();
      mean.forEach(function (v, t) { if (t === 0) ctx.moveTo(X(t), Y(v)); else ctx.lineTo(X(t), Y(v)); }); ctx.stroke();
    }
    ["blur", "noise"].forEach(function (k) { q(k).addEventListener("input", function () { observe(); draw(); }); });
    root.querySelector('[data-action="new"]').addEventListener("click", function () { seed++; observe(); draw(); });
    observe(); K.live(draw);
  }

  // ------------------------------------------------------------------ 2. augmentation
  function initAugment(root) {
    const canvas = root.querySelector("canvas");
    let seed = 1;
    function draw() {
      const c = K.colors(), g = K.canvas(canvas, 0.52), ctx = g.ctx, src = scene();
      ctx.clearRect(0, 0, g.w, g.h);
      const cols = 4, gap = 8, sz = (g.w - gap * (cols - 1)) / cols;
      const r = K.rng(seed);
      const names = ["original", "random crop + resize", "horizontal flip", "colour jitter", "small rotation", "greyscale", "cutout", "everything at once"];
      for (let k = 0; k < 8; k++) {
        const ox = (k % cols) * (sz + gap), oy = Math.floor(k / cols) * (sz + gap + 16);
        const tmp = document.createElement("canvas"); tmp.width = S; tmp.height = S; const t = tmp.getContext("2d");
        const all = k === 7;
        t.save();
        if (k === 4 || all) { t.translate(S / 2, S / 2); t.rotate((r() - 0.5) * 0.5); t.scale(1.25, 1.25); t.translate(-S / 2, -S / 2); }
        if (k === 2 || (all && r() < 0.5)) { t.translate(S, 0); t.scale(-1, 1); }
        if (k === 1 || all) { const cs = S * (0.5 + 0.3 * r()), cx = r() * (S - cs), cy = r() * (S - cs); t.drawImage(src, cx, cy, cs, cs, 0, 0, S, S); }
        else t.drawImage(src, 0, 0);
        t.restore();
        if (k === 3 || k === 5 || all) {
          const d = t.getImageData(0, 0, S, S), px = d.data;
          const br = 0.7 + 0.6 * r(), ct = 0.7 + 0.6 * r(), sh = [r() * 60 - 30, r() * 60 - 30, r() * 60 - 30];
          for (let i = 0; i < px.length; i += 4) {
            if (k === 5) { const l = 0.3 * px[i] + 0.59 * px[i + 1] + 0.11 * px[i + 2]; px[i] = px[i + 1] = px[i + 2] = l; continue; }
            for (let ch = 0; ch < 3; ch++) px[i + ch] = Math.max(0, Math.min(255, ((px[i + ch] - 128) * ct + 128) * br + sh[ch]));
          }
          t.putImageData(d, 0, 0);
        }
        if (k === 6 || all) { t.fillStyle = "#000"; t.fillRect(r() * (S - 70), r() * (S - 70), 70, 70); }
        ctx.drawImage(tmp, ox, oy, sz, sz);
        ctx.fillStyle = c.muted; ctx.font = "11px " + c.sans; ctx.textAlign = "left"; ctx.fillText(names[k], ox, oy + sz + 12);
      }
    }
    root.querySelector('[data-action="again"]').addEventListener("click", function () { seed++; draw(); });
    K.live(draw);
  }

  // ------------------------------------------------------------------ 3. detection
  function iou(a, b) {
    const x1 = Math.max(a[0], b[0]), y1 = Math.max(a[1], b[1]), x2 = Math.min(a[2], b[2]), y2 = Math.min(a[3], b[3]);
    const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
    const ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
    return inter / ua;
  }
  const GRIDS = [8, 4, 2, 1];
  function assign(b) {
    const size = Math.max(b[2] - b[0], b[3] - b[1]);
    let best = 0, bd = Infinity;
    GRIDS.forEach(function (n, s) { const d = Math.abs(Math.log(size / (1.5 * S / n))); if (d < bd) { bd = d; best = s; } });
    const n = GRIDS[best], cs = S / n;
    return { s: best, n: n, h: Math.floor((b[1] + b[3]) / 2 / cs), w: Math.floor((b[0] + b[2]) / 2 / cs) };
  }
  function initDetect(root) {
    const canvas = root.querySelector("canvas");
    const q = function (k) { return root.querySelector('[data-k="' + k + '"]'); };
    const palette = ["#d1495b", "#2f8f5b", "#e0a51f", "#7a4b9c"];
    let hover = null, candidates = [];
    function makeCandidates() {
      const r = K.rng(9); candidates = [];
      BOXES.forEach(function (bx, i) {
        for (let k = 0; k < 6; k++) {
          const w = bx.b[2] - bx.b[0], h = bx.b[3] - bx.b[1], j = 0.18;
          const b = [bx.b[0] + (r() - 0.5) * j * w, bx.b[1] + (r() - 0.5) * j * h, bx.b[2] + (r() - 0.5) * j * w, bx.b[3] + (r() - 0.5) * j * h];
          candidates.push({ b: b, cls: bx.cls, gt: i, score: 0.55 + 0.44 * r() });
        }
      });
      for (let k = 0; k < 5; k++) { const x = r() * 180, y = r() * 180, s = 20 + r() * 40; candidates.push({ b: [x, y, x + s, y + s], cls: Math.floor(r() * 4) + 2, gt: -1, score: 0.05 + 0.3 * r() }); }
    }
    function nms(cands, thr, minScore) {
      const sorted = cands.filter(function (c) { return c.score >= minScore; }).sort(function (a, b) { return b.score - a.score; });
      const keep = [];
      sorted.forEach(function (c) { if (keep.every(function (k) { return k.cls !== c.cls || iou(k.b, c.b) < thr; })) keep.push(c); });
      return keep;
    }
    function draw() {
      const mode = q("mode").value, si = Number(q("scale").value), thr = Number(q("iou").value);
      root.querySelector('[data-out="iou"]').textContent = thr.toFixed(2);
      root.querySelector('[data-out="scale"]').textContent = GRIDS[si] + " × " + GRIDS[si];
      root.querySelectorAll(".det-anchor").forEach(function (e) { e.style.display = mode === "anchors" ? "" : "none"; });
      root.querySelectorAll(".det-nms").forEach(function (e) { e.style.display = mode === "anchors" ? "none" : ""; });
      const c = K.colors(), g = K.canvas(canvas, 1), ctx = g.ctx, k = g.w / S;
      ctx.drawImage(scene(), 0, 0, g.w, g.h);
      const box = function (b, color, wd, dash) { ctx.strokeStyle = color; ctx.lineWidth = wd; ctx.setLineDash(dash || []); ctx.strokeRect(b[0] * k, b[1] * k, (b[2] - b[0]) * k, (b[3] - b[1]) * k); ctx.setLineDash([]); };
      if (mode === "anchors") {
        const n = GRIDS[si], cs = g.w / n;
        ctx.strokeStyle = "rgba(255,255,255,0.8)"; ctx.lineWidth = 1;
        for (let i = 1; i < n; i++) { ctx.beginPath(); ctx.moveTo(i * cs, 0); ctx.lineTo(i * cs, g.h); ctx.moveTo(0, i * cs); ctx.lineTo(g.w, i * cs); ctx.stroke(); }
        let info = [];
        BOXES.forEach(function (bx, i) {
          const a = assign(bx.b);
          box(bx.b, palette[i], 2.5);
          if (a.s === si) {
            ctx.fillStyle = palette[i]; ctx.globalAlpha = 0.35; ctx.fillRect(a.w * cs, a.h * cs, cs, cs); ctx.globalAlpha = 1;
          }
          info.push('<span><b style="color:' + palette[i] + '">■</b> ' + CLASSES[bx.cls].name + " → grid " + a.n + "×" + a.n + ", cell (" + a.h + ", " + a.w + ")</span>");
        });
        if (hover) {
          const cx = (hover[1] + 0.5) * cs, cy = (hover[0] + 0.5) * cs, base = 1.5 * cs;
          [[1, 1], [1.6, 0.62], [0.62, 1.6]].forEach(function (ar) {
            const w = base * ar[0], h = base * ar[1];
            ctx.strokeStyle = "#fff"; ctx.lineWidth = 1.5; ctx.setLineDash([4, 3]); ctx.strokeRect(cx - w / 2, cy - h / 2, w, h); ctx.setLineDash([]);
          });
          ctx.fillStyle = "#fff"; ctx.beginPath(); ctx.arc(cx, cy, 3, 0, 2 * Math.PI); ctx.fill();
        }
        root.querySelector(".det-info").innerHTML = info.join("");
      } else {
        const shown = mode === "raw" ? candidates : nms(candidates, thr, 0.4);
        shown.forEach(function (cd) {
          const col = cd.gt >= 0 ? palette[cd.gt] : "#ffffff";
          box(cd.b, col, mode === "raw" ? 1.2 : 2.5, cd.gt < 0 ? [3, 3] : null);
          if (mode !== "raw") { ctx.fillStyle = col; ctx.font = "bold 11px " + c.sans; ctx.textAlign = "left"; ctx.fillText(CLASSES[cd.cls].name + " " + cd.score.toFixed(2), cd.b[0] * k + 2, cd.b[1] * k - 3); }
        });
        root.querySelector(".det-info").innerHTML = "<span>" + (mode === "raw" ? "Raw detector output: <b>" + candidates.length + "</b> candidate boxes (several per object, plus low-score false alarms)" :
          "After dropping scores &lt; 0.4 and non-maximum suppression: <b>" + shown.length + "</b> boxes") + "</span>";
      }
    }
    canvas.addEventListener("pointermove", function (e) {
      const r = canvas.getBoundingClientRect(), n = GRIDS[Number(q("scale").value)];
      hover = [Math.floor((e.clientY - r.top) / r.height * n), Math.floor((e.clientX - r.left) / r.width * n)]; draw();
    });
    canvas.addEventListener("pointerleave", function () { hover = null; draw(); });
    root.querySelectorAll("input, select").forEach(function (e) { e.addEventListener("input", draw); });
    makeCandidates(); K.live(draw);
  }

  // ------------------------------------------------------------------ 4. segmentation resolution
  function initSegment(root) {
    const canvas = root.querySelector("canvas");
    const q = function (k) { return root.querySelector('[data-k="' + k + '"]'); };
    const truth = new Uint8Array(S * S);
    for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) truth[y * S + x] = classAt(x + 0.5, y + 0.5);
    function draw() {
      const stride = [32, 16, 8, 4, 1][Number(q("stride").value)];
      root.querySelector('[data-out="stride"]').textContent = stride === 1 ? "1 (full resolution)" : stride + " (" + (S / stride) + " × " + (S / stride) + " grid)";
      const n = S / stride, coarse = new Uint8Array(n * n);
      for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
        const cnt = new Array(CLASSES.length).fill(0);
        for (let y = i * stride; y < (i + 1) * stride; y++) for (let x = j * stride; x < (j + 1) * stride; x++) cnt[truth[y * S + x]]++;
        let b = 0; for (let k = 1; k < cnt.length; k++) if (cnt[k] > cnt[b]) b = k; coarse[i * n + j] = b;
      }
      const c = K.colors(), g = K.canvas(canvas, 0.5), ctx = g.ctx;
      ctx.clearRect(0, 0, g.w, g.h);
      const half = (g.w - 12) / 2;
      const off = document.createElement("canvas"); off.width = S; off.height = S;
      const octx = off.getContext("2d"), img = octx.createImageData(S, S);
      let correct = 0; const inter = new Array(CLASSES.length).fill(0), uni = new Array(CLASSES.length).fill(0);
      for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) {
        const p = coarse[Math.floor(y / stride) * n + Math.floor(x / stride)], t = truth[y * S + x];
        if (p === t) { correct++; inter[t]++; uni[t]++; } else { uni[t]++; uni[p]++; }
        const col = CLASSES[p].color, kk = (y * S + x) * 4;
        img.data[kk] = col[0]; img.data[kk + 1] = col[1]; img.data[kk + 2] = col[2]; img.data[kk + 3] = 255;
      }
      octx.putImageData(img, 0, 0);
      const offT = document.createElement("canvas"); offT.width = S; offT.height = S;
      const tctx = offT.getContext("2d"), timg = tctx.createImageData(S, S);
      for (let i = 0; i < S * S; i++) { const col = CLASSES[truth[i]].color; timg.data[i * 4] = col[0]; timg.data[i * 4 + 1] = col[1]; timg.data[i * 4 + 2] = col[2]; timg.data[i * 4 + 3] = 255; }
      tctx.putImageData(timg, 0, 0);
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(offT, 0, 0, half, half); ctx.drawImage(off, half + 12, 0, half, half);
      ctx.fillStyle = "rgba(0,0,0,.55)"; ctx.font = "11px " + c.sans; ctx.fillRect(0, 0, 86, 18); ctx.fillRect(half + 12, 0, 150, 18);
      ctx.fillStyle = "#fff"; ctx.textAlign = "left"; ctx.fillText("ground truth", 6, 13); ctx.fillText("best prediction at stride " + stride, half + 18, 13);
      const ious = CLASSES.map(function (_, k) { return uni[k] ? inter[k] / uni[k] : null; });
      root.querySelector('[data-out="acc"]').textContent = (100 * correct / (S * S)).toFixed(1) + "%";
      root.querySelector(".seg-iou").innerHTML = CLASSES.map(function (cl, k) { return ious[k] === null ? "" : '<span><b style="color:rgb(' + cl.color.join(",") + ')">■</b> ' + cl.name + " IoU <b>" + (100 * ious[k]).toFixed(0) + "%</b></span>"; }).join("");
    }
    q("stride").addEventListener("input", draw);
    K.live(draw);
  }

  K.onReady(".demo[data-demo='denoise']", initDenoise);
  K.onReady(".demo[data-demo='augment']", initAugment);
  K.onReady(".demo[data-demo='detect']", initDetect);
  K.onReady(".demo[data-demo='segment']", initSegment);
})();
