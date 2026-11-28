// Chapter 5 demo: parameter breakdown, tensor shapes and inference costs of real transformer configurations.
(function () {
  "use strict";
  const K = window.DemoKit;
  const MODELS = {
    gpt2: { name: "GPT-2 small (2019)", V: 50257, d: 768, L: 12, h: 12, kv: 12, ff: 3072, ctx: 1024, glu: false, bias: true, tied: true, learnedPos: true, norm: "LayerNorm", pos: "learned absolute", E: 1, topk: 1 },
    gpt3: { name: "GPT-3 175B (2020)", V: 50257, d: 12288, L: 96, h: 96, kv: 96, ff: 49152, ctx: 2048, glu: false, bias: true, tied: true, learnedPos: true, norm: "LayerNorm", pos: "learned absolute", E: 1, topk: 1 },
    llama8: { name: "Llama 3 8B (2024)", V: 128256, d: 4096, L: 32, h: 32, kv: 8, ff: 14336, ctx: 8192, glu: true, bias: false, tied: false, learnedPos: false, norm: "RMSNorm", pos: "RoPE", E: 1, topk: 1 },
    llama70: { name: "Llama 3 70B (2024)", V: 128256, d: 8192, L: 80, h: 64, kv: 8, ff: 28672, ctx: 8192, glu: true, bias: false, tied: false, learnedPos: false, norm: "RMSNorm", pos: "RoPE", E: 1, topk: 1 },
    mixtral: { name: "Mixtral 8×7B (2023, MoE)", V: 32000, d: 4096, L: 32, h: 32, kv: 8, ff: 14336, ctx: 32768, glu: true, bias: false, tied: false, learnedPos: false, norm: "RMSNorm", pos: "RoPE", E: 8, topk: 2 }
  };

  function breakdown(c) {
    const dh = c.d / c.h;
    const nparam = c.norm === "LayerNorm" ? 2 * c.d : c.d;
    const attn = c.d * c.h * dh + 2 * c.d * c.kv * dh + c.h * dh * c.d + (c.bias ? c.h * dh + 2 * c.kv * dh + c.d : 0);
    const expert = c.glu ? 3 * c.d * c.ff : 2 * c.d * c.ff + (c.bias ? c.ff + c.d : 0);
    const router = c.E > 1 ? c.d * c.E : 0;
    const r = {
      emb: c.V * c.d + (c.learnedPos ? c.ctx * c.d : 0),
      attn: c.L * attn,
      mlp: c.L * (expert * c.E + router),
      norms: c.L * 2 * nparam + nparam,
      out: c.tied ? 0 : c.V * c.d
    };
    r.total = r.emb + r.attn + r.mlp + r.norms + r.out;
    r.active = r.total - c.L * expert * (c.E - c.topk);
    // parameters actually multiplied per token (embedding lookup is free; tied output still multiplies)
    r.matmul = r.active - r.emb + (c.tied ? c.V * c.d : 0);
    r.dh = dh;
    return r;
  }

  function fmt(n) {
    if (n >= 1e12) return (n / 1e12).toFixed(2) + " T";
    if (n >= 1e9) return (n / 1e9).toFixed(2) + " B";
    if (n >= 1e6) return (n / 1e6).toFixed(1) + " M";
    if (n >= 1e3) return (n / 1e3).toFixed(1) + " K";
    return String(n);
  }
  function bytes(n) {
    if (n >= 1e12) return (n / 1e12).toFixed(2) + " TB";
    if (n >= 1e9) return (n / 1e9).toFixed(1) + " GB";
    if (n >= 1e6) return (n / 1e6).toFixed(1) + " MB";
    return (n / 1e3).toFixed(1) + " KB";
  }

  function init(root) {
    const q = function (k) { return root.querySelector('[data-k="' + k + '"]'); };
    const bar = root.querySelector(".tx-bar"), legend = root.querySelector(".tx-legend"), table = root.querySelector(".tx-shapes"), facts = root.querySelector(".tx-facts");

    function draw() {
      const c = MODELS[q("model").value];
      const maxLog = Math.round(Math.log2(Math.max(c.ctx, 1024)));
      const tIn = q("T"); tIn.max = maxLog; if (Number(tIn.value) > maxLog) tIn.value = maxLog;
      const T = Math.pow(2, Number(tIn.value));
      root.querySelector('[data-out="T"]').textContent = T.toLocaleString();
      const r = breakdown(c);
      const cats = [
        ["Token embedding" + (c.learnedPos ? " + positions" : ""), r.emb, "#8a8f98"],
        ["Attention (Q, K, V, O)", r.attn, "#2f5d8a"],
        [c.E > 1 ? "MLP experts (" + c.E + " per layer, " + c.topk + " used)" : "MLP / feed-forward", r.mlp, "#d1495b"],
        ["Output layer (unembedding)", r.out, "#7a4b9c"],
        ["Norms", r.norms, "#2e7d5b"]
      ];
      bar.innerHTML = ""; legend.innerHTML = "";
      cats.forEach(function (ct) {
        if (!ct[1]) return;
        const seg = document.createElement("span"); seg.style.width = (100 * ct[1] / r.total) + "%"; seg.style.background = ct[2]; seg.title = ct[0];
        bar.appendChild(seg);
        const li = document.createElement("span");
        li.innerHTML = '<i style="background:' + ct[2] + '"></i>' + ct[0] + ": <b>" + fmt(ct[1]) + "</b> (" + (100 * ct[1] / r.total).toFixed(1) + "%)";
        legend.appendChild(li);
      });
      if (c.tied) { const li = document.createElement("span"); li.innerHTML = '<i style="background:transparent;border:1px dashed var(--fg-muted)"></i>Output layer reuses the embedding matrix (tied)'; legend.appendChild(li); }

      const kvPerTok = 2 * c.kv * r.dh * c.L * 2; // bf16
      const flopsTok = 2 * r.matmul + 4 * c.L * T * c.d;
      facts.innerHTML =
        "<span>Total parameters <b>" + fmt(r.total) + "</b></span>" +
        (c.E > 1 ? "<span>Active per token <b>" + fmt(r.active) + "</b></span>" : "") +
        "<span>Weights in BF16 <b>" + bytes(2 * r.total) + "</b></span>" +
        "<span>KV cache <b>" + bytes(kvPerTok) + "</b>/token → <b>" + bytes(kvPerTok * T) + "</b> at T</span>" +
        "<span>Compute per generated token at T <b>" + (flopsTok >= 1e12 ? (flopsTok / 1e12).toFixed(2) + " TFLOP" : flopsTok >= 1e9 ? (flopsTok / 1e9).toFixed(1) + " GFLOP" : (flopsTok / 1e6).toFixed(0) + " MFLOP") + "</b></span>" +
        "<span>Norm <b>" + c.norm + "</b> · positions <b>" + c.pos + "</b> · MLP <b>" + (c.glu ? "SwiGLU" : "GELU") + "</b> · " + (c.kv < c.h ? "<b>grouped-query</b> attention (" + c.h + " query / " + c.kv + " KV heads)" : "<b>" + c.h + "</b> attention heads") + "</span>";

      const rows = [
        ["Input token IDs", "T", [T]],
        ["Embeddings → residual stream", "T × d", [T, c.d]],
        ["Inside each of the " + c.L + " blocks:", "", null],
        ["\u2003queries", "T × h × d_h", [T, c.h, r.dh]],
        ["\u2003keys, values (each)", "T × h_kv × d_h", [T, c.kv, r.dh]],
        ["\u2003attention scores", "h × T × T", [c.h, T, T]],
        ["\u2003MLP hidden layer" + (c.E > 1 ? " (per expert used)" : ""), "T × d_ff", [T, c.ff]],
        ["\u2003block output, added to the stream", "T × d", [T, c.d]],
        ["Output logits", "T × V", [T, c.V]]
      ];
      let html = "<tr><th>Tensor (batch of 1)</th><th>Shape</th><th>Size here</th><th>Elements</th></tr>";
      rows.forEach(function (rw) {
        if (!rw[2]) { html += '<tr><td colspan="4" style="font-weight:600;color:var(--fg-muted);text-align:left;font-family:var(--sans);font-size:.82rem">' + rw[0] + "</td></tr>"; return; }
        const n = rw[2].reduce(function (a, b) { return a * b; }, 1);
        html += "<tr><td>" + rw[0] + "</td><td>" + rw[1] + "</td><td>" + rw[2].map(function (v) { return v.toLocaleString(); }).join(" × ") + "</td><td>" + fmt(n) + "</td></tr>";
      });
      table.innerHTML = html;
    }
    root.querySelectorAll("input, select").forEach(function (e) { e.addEventListener("input", draw); });
    draw();
  }
  K.onReady(".demo[data-demo='transformer-explorer']", init);
})();
