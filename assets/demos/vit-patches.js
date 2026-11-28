// Chapter 5 demo: how a Vision Transformer turns an image into a sequence of patch tokens.
(function () {
  "use strict";
  const K = window.DemoKit;
  const S = 224;

  function paintScene(ctx) {
    const sky = ctx.createLinearGradient(0, 0, 0, S); sky.addColorStop(0, "#8ec5ff"); sky.addColorStop(0.62, "#e9f4ff"); sky.addColorStop(0.62, "#6aa84f"); sky.addColorStop(1, "#3f7d2e");
    ctx.fillStyle = sky; ctx.fillRect(0, 0, S, S);
    ctx.fillStyle = "#ffd34d"; ctx.beginPath(); ctx.arc(178, 44, 22, 0, 2 * Math.PI); ctx.fill();
    ctx.fillStyle = "#c0504d"; ctx.fillRect(40, 92, 70, 52);
    ctx.fillStyle = "#7a3b2e"; ctx.beginPath(); ctx.moveTo(32, 94); ctx.lineTo(75, 60); ctx.lineTo(118, 94); ctx.closePath(); ctx.fill();
    ctx.fillStyle = "#4a3221"; ctx.fillRect(66, 116, 18, 28);
    ctx.fillStyle = "#cfe8ff"; ctx.fillRect(48, 102, 14, 12); ctx.fillRect(90, 102, 14, 12);
    ctx.fillStyle = "#5b3a1e"; ctx.fillRect(160, 100, 10, 44);
    ctx.fillStyle = "#2e6b2a"; ctx.beginPath(); ctx.arc(165, 92, 24, 0, 2 * Math.PI); ctx.fill();
    ctx.fillStyle = "#ffffff"; [[60, 30], [78, 26], [96, 32]].forEach(function (p) { ctx.beginPath(); ctx.arc(p[0], p[1], 12, 0, 2 * Math.PI); ctx.fill(); });
    ctx.fillStyle = "#333"; ctx.fillRect(118, 178, 40, 5);
  }

  function init(root) {
    const canvas = root.querySelector("canvas.img"), strip = root.querySelector("canvas.seq");
    const sel = root.querySelector('[data-k="P"]');
    const src = document.createElement("canvas"); src.width = S; src.height = S; paintScene(src.getContext("2d"));
    let picked = null;

    function draw() {
      const P = Number(sel.value), n = S / P, M = n * n, c = K.colors();
      root.querySelector('[data-out="P"]').textContent = P + " × " + P;
      root.querySelector('[data-out="M"]').textContent = n + " × " + n + " = " + M;
      root.querySelector('[data-out="dim"]').textContent = (3 * P * P).toLocaleString();
      root.querySelector('[data-out="attn"]').textContent = ((M + 1) * (M + 1)).toLocaleString();
      const g = K.canvas(canvas, 1), ctx = g.ctx, sc = g.w / S;
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(src, 0, 0, g.w, g.h);
      ctx.strokeStyle = "rgba(255,255,255,0.85)"; ctx.lineWidth = 1;
      for (let i = 1; i < n; i++) { ctx.beginPath(); ctx.moveTo(i * P * sc, 0); ctx.lineTo(i * P * sc, g.h); ctx.moveTo(0, i * P * sc); ctx.lineTo(g.w, i * P * sc); ctx.stroke(); }
      if (picked !== null && picked < M) {
        const r = Math.floor(picked / n), cc = picked % n;
        ctx.strokeStyle = c.red; ctx.lineWidth = 3; ctx.strokeRect(cc * P * sc, r * P * sc, P * sc, P * sc);
      }
      // the sequence: [CLS] + patches in raster order
      const g2 = K.canvas(strip, 0.1), c2 = g2.ctx;
      c2.clearRect(0, 0, g2.w, g2.h);
      const shown = Math.min(M + 1, 24), cell = Math.min(g2.h - 18, (g2.w - 4) / shown - 3);
      for (let t = 0; t < shown; t++) {
        const x = 2 + t * (cell + 3), y = 2;
        if (t === 0) { c2.fillStyle = c.added; c2.fillRect(x, y, cell, cell); c2.fillStyle = "#fff"; c2.font = "bold 9px " + c.sans; c2.textAlign = "center"; c2.fillText("CLS", x + cell / 2, y + cell / 2 + 3); continue; }
        const p = t - 1, r = Math.floor(p / n), cc = p % n;
        c2.drawImage(src, cc * P, r * P, P, P, x, y, cell, cell);
        if (p === picked) { c2.strokeStyle = c.red; c2.lineWidth = 2; c2.strokeRect(x, y, cell, cell); }
      }
      c2.fillStyle = c.muted; c2.font = "11px " + c.sans; c2.textAlign = "left";
      c2.fillText(shown < M + 1 ? "first " + (shown - 1) + " of " + M + " patch tokens (raster order), each flattened to a vector and multiplied by W_E" : "all " + M + " patch tokens, plus the CLS token", 2, g2.h - 3);
    }
    canvas.addEventListener("pointermove", function (e) {
      const r = canvas.getBoundingClientRect(), P = Number(sel.value), n = S / P;
      const cc = Math.floor((e.clientX - r.left) / r.width * n), rr = Math.floor((e.clientY - r.top) / r.height * n);
      picked = (cc >= 0 && rr >= 0 && cc < n && rr < n) ? rr * n + cc : null; draw();
    });
    canvas.addEventListener("pointerleave", function () { picked = null; draw(); });
    sel.addEventListener("input", draw);
    K.live(draw);
  }
  K.onReady(".demo[data-demo='vit-patches']", init);
})();
