// Chapter 8 demos: block quantization, LoRA parameter budget, toy retrieval-augmented generation.
(function () {
  "use strict";
  const K = window.DemoKit;

  // ------------------------------------------------------------------ 1. quantization
  function initQuant(root) {
    const canvas = root.querySelector("canvas");
    const q = function (k) { return root.querySelector('[data-k="' + k + '"]'); };
    const N = 4096, r = K.rng(3), W = new Float64Array(N);
    for (let i = 0; i < N; i++) W[i] = 0.02 * K.gauss(r);
    [37, 900, 2500].forEach(function (i) { W[i] = 0.2 * (i % 2 ? -1 : 1); }); // a few outlier weights, as in real LLMs
    const X = []; for (let s = 0; s < 40; s++) { const x = new Float64Array(N); for (let i = 0; i < N; i++) x[i] = K.gauss(r); X.push(x); }

    function quantize(bits, block) {
      const out = new Float64Array(N), levels = Math.pow(2, bits) - 1;
      for (let s = 0; s < N; s += block) {
        let mn = Infinity, mx = -Infinity;
        for (let i = s; i < s + block; i++) { mn = Math.min(mn, W[i]); mx = Math.max(mx, W[i]); }
        const d = (mx - mn) / levels || 1e-12;
        for (let i = s; i < s + block; i++) out[i] = mn + d * Math.round((W[i] - mn) / d);
      }
      return out;
    }
    function draw() {
      const bits = Number(q("bits").value), block = Number(q("block").value);
      root.querySelector('[data-out="bits"]').textContent = bits;
      const Wq = quantize(bits, block);
      let ew = 0, sw = 0; for (let i = 0; i < N; i++) { ew += (Wq[i] - W[i]) * (Wq[i] - W[i]); sw += W[i] * W[i]; }
      let ey = 0, sy = 0;
      X.forEach(function (x) { let y = 0, yq = 0; for (let i = 0; i < N; i++) { y += W[i] * x[i]; yq += Wq[i] * x[i]; } ey += (yq - y) * (yq - y); sy += y * y; });
      const bytesBlock = block * bits / 8 + 4, bpw = 8 * bytesBlock / block;
      root.querySelector('[data-out="bpw"]').textContent = bpw.toFixed(2) + " bits";
      root.querySelector('[data-out="size"]').textContent = (8.03e9 * bpw / 8 / 1e9).toFixed(1) + " GB (vs 16.1 GB in FP16)";
      root.querySelector('[data-out="ew"]').textContent = (100 * Math.sqrt(ew / sw)).toFixed(1) + "%";
      root.querySelector('[data-out="ey"]').textContent = (100 * Math.sqrt(ey / sy)).toFixed(1) + "%";
      root.querySelector('[data-out="block"]').textContent = block + " weights: " + (block * 2) + " bytes in FP16 → " + bytesBlock + " bytes";

      const c = K.colors(), g = K.canvas(canvas, 0.36), ctx = g.ctx; ctx.clearRect(0, 0, g.w, g.h);
      const show = 64, bw = g.w / show, lim = 0.07, Y = function (v) { return g.h / 2 - Math.max(-1, Math.min(1, v / lim)) * (g.h / 2 - 12); };
      // block boundaries + quantization levels
      for (let s = 0; s < show; s += Math.min(block, show)) {
        if (s > 0) { ctx.strokeStyle = c.added; ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(s * bw, 0); ctx.lineTo(s * bw, g.h); ctx.stroke(); ctx.setLineDash([]); }
        let mn = Infinity, mx = -Infinity; const bs = Math.floor(s / block) * block;
        for (let i = bs; i < bs + block; i++) { mn = Math.min(mn, W[i]); mx = Math.max(mx, W[i]); }
        const levels = Math.pow(2, bits) - 1, d = (mx - mn) / levels;
        if (levels <= 63) { ctx.strokeStyle = c.rule; ctx.lineWidth = 1; for (let l = 0; l <= levels; l++) { const y = Y(mn + l * d); if (y < 0 || y > g.h) continue; ctx.beginPath(); ctx.moveTo(s * bw, y); ctx.lineTo(Math.min(show, s + block) * bw, y); ctx.stroke(); } }
      }
      ctx.strokeStyle = c.muted; ctx.beginPath(); ctx.moveTo(0, Y(0)); ctx.lineTo(g.w, Y(0)); ctx.stroke();
      for (let i = 0; i < show; i++) {
        ctx.fillStyle = c.accent; ctx.globalAlpha = 0.5; ctx.fillRect(i * bw + bw * 0.15, Math.min(Y(0), Y(W[i])), bw * 0.7, Math.abs(Y(W[i]) - Y(0))); ctx.globalAlpha = 1;
        ctx.fillStyle = c.red; ctx.fillRect(i * bw + bw * 0.15, Y(Wq[i]) - 1.5, bw * 0.7, 3);
      }
      ctx.fillStyle = c.muted; ctx.font = "11px " + c.sans; ctx.textAlign = "left";
      ctx.fillText("first 64 of 4,096 weights · blue: original · red: quantized · grey: allowed values", 4, 12);
      if (W[37] !== undefined) { ctx.fillStyle = c.warn; ctx.fillText("outlier ↓", 37 * bw - 14, 26); }
    }
    root.querySelectorAll("input, select").forEach(function (e) { e.addEventListener("input", draw); });
    K.live(draw);
  }

  // ------------------------------------------------------------------ 2. LoRA
  const LLAMA8 = { L: 32, mats: { q: [4096, 4096], k: [1024, 4096], v: [1024, 4096], o: [4096, 4096], gate: [14336, 4096], up: [14336, 4096], down: [4096, 14336] }, total: 8.03e9 };
  function initLora(root) {
    const canvas = root.querySelector("canvas");
    const q = function (k) { return root.querySelector('[data-k="' + k + '"]'); };
    function fmt(n) { return n >= 1e9 ? (n / 1e9).toFixed(2) + " B" : n >= 1e6 ? (n / 1e6).toFixed(1) + " M" : n >= 1e3 ? (n / 1e3).toFixed(1) + " K" : String(n); }
    function draw() {
      const rank = Math.pow(2, Number(q("rank").value)), where = q("where").value;
      root.querySelector('[data-out="rank"]').textContent = rank;
      const d = 4096, full = d * d, lora = 2 * d * rank;
      root.querySelector('[data-out="one"]').textContent = fmt(lora) + " trainable vs " + fmt(full) + " (" + (100 * lora / full).toFixed(2) + "%)";
      const names = where === "attn" ? ["q", "k", "v", "o"] : ["q", "k", "v", "o", "gate", "up", "down"];
      let tot = 0; names.forEach(function (n) { const m = LLAMA8.mats[n]; tot += LLAMA8.L * rank * (m[0] + m[1]); });
      root.querySelector('[data-out="model"]').textContent = fmt(tot) + " trainable (" + (100 * tot / LLAMA8.total).toFixed(2) + "% of 8.03 B)";
      // memory: full fine-tune ~16 bytes/param (§3.8); LoRA: frozen BF16 base + 16 bytes per adapter param; QLoRA: ~4.5-bit base
      const memFull = 16 * LLAMA8.total, memLora = 2 * LLAMA8.total + 16 * tot, memQ = 0.56 * LLAMA8.total + 16 * tot;
      root.querySelector('[data-out="mem"]').innerHTML = "full fine-tune ≈ <b>" + (memFull / 1e9).toFixed(0) + " GB</b> · LoRA ≈ <b>" + (memLora / 1e9).toFixed(1) + " GB</b> · QLoRA ≈ <b>" + (memQ / 1e9).toFixed(1) + " GB</b> <span style='color:var(--fg-muted)'>(weights + training state, before activations)</span>";
      root.querySelector('[data-out="file"]').textContent = (tot * 2 / 1e6).toFixed(0) + " MB";

      const c = K.colors(), g = K.canvas(canvas, 0.34), ctx = g.ctx; ctx.clearRect(0, 0, g.w, g.h);
      const S = g.h - 40, rw = Math.max(2, S * rank / 512), y0 = 22;
      ctx.font = "13px " + c.sans; ctx.textAlign = "center"; ctx.fillStyle = c.fg;
      let x = 10;
      ctx.fillStyle = c.rule; ctx.fillRect(x, y0, S, S); ctx.fillStyle = c.fg; ctx.fillText("W (frozen)", x + S / 2, y0 + S / 2); ctx.fillStyle = c.muted; ctx.font = "11px " + c.sans; ctx.fillText("4096 × 4096", x + S / 2, y0 + S / 2 + 16);
      x += S + 16; ctx.font = "20px " + c.sans; ctx.fillStyle = c.fg; ctx.fillText("+", x, y0 + S / 2 + 6); x += 16;
      ctx.fillStyle = c.added; ctx.fillRect(x, y0, rw, S); ctx.font = "12px " + c.sans; ctx.fillStyle = c.fg; ctx.fillText("B", x + rw / 2, y0 - 6);
      ctx.fillStyle = c.muted; ctx.font = "11px " + c.sans; ctx.textAlign = "left"; ctx.fillText("4096 × " + rank, x + rw + 4, y0 + S - 4);
      x += rw + 70; ctx.fillStyle = c.added; ctx.fillRect(x, y0, S, rw); ctx.fillStyle = c.fg; ctx.font = "12px " + c.sans; ctx.textAlign = "center"; ctx.fillText("A", x + S / 2, y0 - 6);
      ctx.fillStyle = c.muted; ctx.font = "11px " + c.sans; ctx.fillText(rank + " × 4096", x + S / 2, y0 + rw + 14);
      ctx.textAlign = "left"; ctx.fillText("drawn to scale", 10, g.h - 4);
    }
    root.querySelectorAll("input, select").forEach(function (e) { e.addEventListener("input", draw); });
    K.live(draw);
  }

  // ------------------------------------------------------------------ 3. toy RAG
  const DOCS = [
    ["Cafeteria hours", "The office cafeteria at Northwind Labs is open from 8 am to 3 pm, and closes at 1 pm on Fridays."],
    ["Laptop policy", "New employees receive a laptop on their first day. Laptops are replaced every three years; request a replacement through the IT portal."],
    ["VPN access", "To work remotely, connect to the company VPN with the Northwind Connect app and approve the login on your phone."],
    ["Parental leave", "Northwind Labs offers 20 weeks of paid parental leave to all parents, which can be split into two blocks."],
    ["Expense claims", "Submit expense claims within 30 days with a photo of the receipt. Meals during travel are covered up to 60 euros per day."],
    ["Office pets", "Dogs are welcome on the third floor on Wednesdays, provided they are friendly and on a leash."],
    ["Training budget", "Every employee has an annual training budget of 1,500 euros for courses, books and conferences, approved by their manager."],
    ["Holidays", "Employees get 27 days of paid holiday per year. Unused days can be carried over until the end of March."],
    ["Meeting rooms", "Meeting rooms are booked through the calendar. The large room on the second floor seats 20 and has video conferencing."],
    ["Security badge", "If you lose your security badge, report it to reception immediately so it can be deactivated and replaced."]
  ];
  const STOP = new Set("a an the is are to of and or in on at for with by be can it its your you my i we our do does how what when where which who many much much there their this that as from into per up if so".split(" "));
  function toks(s) { return s.toLowerCase().replace(/[^a-z0-9 ]/g, " ").split(/\s+/).filter(function (w) { return w && !STOP.has(w); }).map(function (w) { return w.replace(/(ies)$/, "y").replace(/s$/, ""); }); }
  function initRag(root) {
    const qIn = root.querySelector('[data-k="query"]'), list = root.querySelector(".rag-hits"), prompt = root.querySelector(".rag-prompt");
    const docT = DOCS.map(function (d) { return toks(d[0] + " " + d[1]); });
    const df = new Map(); docT.forEach(function (t) { new Set(t).forEach(function (w) { df.set(w, (df.get(w) || 0) + 1); }); });
    const idf = function (w) { return Math.log((DOCS.length + 1) / ((df.get(w) || 0) + 1)) + 1; };
    const vec = function (t) { const v = new Map(); t.forEach(function (w) { v.set(w, (v.get(w) || 0) + idf(w)); }); let n = 0; v.forEach(function (x) { n += x * x; }); n = Math.sqrt(n) || 1; v.forEach(function (x, w) { v.set(w, x / n); }); return v; };
    const docV = docT.map(vec);
    function run() {
      const qv = vec(toks(qIn.value));
      const scores = docV.map(function (dv, i) { let s = 0; qv.forEach(function (x, w) { s += x * (dv.get(w) || 0); }); return [i, s]; }).sort(function (a, b) { return b[1] - a[1]; });
      list.innerHTML = "";
      scores.slice(0, 3).forEach(function (sc, rank) {
        const li = document.createElement("li");
        li.innerHTML = "<b>" + DOCS[sc[0]][0] + "</b> <span class='rag-score'>similarity " + sc[1].toFixed(2) + "</span><br>" + DOCS[sc[0]][1];
        if (sc[1] === 0) li.style.opacity = 0.5;
        list.appendChild(li);
      });
      const ctx = scores.slice(0, 3).filter(function (s) { return s[1] > 0; }).map(function (s, i) { return "[" + (i + 1) + "] " + DOCS[s[0]][1]; }).join("\n");
      prompt.textContent = "Answer the question using only the documents below. If they do not contain the answer, say you don't know.\n\n" + (ctx || "(no relevant document found)") + "\n\nQuestion: " + qIn.value + "\nAnswer:";
    }
    qIn.addEventListener("input", run);
    root.querySelectorAll("[data-q]").forEach(function (b) { b.addEventListener("click", function () { qIn.value = b.getAttribute("data-q"); run(); }); });
    run();
  }

  K.onReady(".demo[data-demo='quant']", initQuant);
  K.onReady(".demo[data-demo='lora']", initLora);
  K.onReady(".demo[data-demo='rag']", initRag);
})();
