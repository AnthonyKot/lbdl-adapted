// Chapter 2 demo: roofline model of one linear layer, showing why batching matters.
(function () {
  "use strict";

  const GPUS = {
    datacenter: { name: "Datacenter GPU (H100-class)", flops: 989e12, bw: 3.35e12 },
    consumer: { name: "Consumer GPU (RTX 4090-class)", flops: 165e12, bw: 1.0e12 },
    laptop: { name: "Laptop / Apple M-series-class", flops: 30e12, bw: 0.4e12 }
  };
  const PRECISION = { fp32: 4, bf16: 2, int8: 1, int4: 0.5 };

  function cost(B, d, bytesPer, gpu) {
    // FP32 runs on slower (non-tensor-core) units on most GPUs; approximate with a 1/8 throughput.
    const peak = bytesPer >= 4 ? gpu.flops / 8 : gpu.flops;
    const flops = 2 * B * d * d;
    const bytes = bytesPer * d * d + 2 * bytesPer * B * d;
    const tCompute = flops / peak;
    const tMemory = bytes / gpu.bw;
    const t = Math.max(tCompute, tMemory);
    return { flops: flops, bytes: bytes, t: t, tCompute: tCompute, tMemory: tMemory, peak: peak,
      intensity: flops / bytes, util: tCompute / t, throughput: B / t };
  }

  function cssVar(n) { return getComputedStyle(document.documentElement).getPropertyValue(n).trim(); }

  function fmtNum(x) {
    if (x >= 1e9) return (x / 1e9).toFixed(1) + " B";
    if (x >= 1e6) return (x / 1e6).toFixed(1) + " M";
    if (x >= 1e3) return (x / 1e3).toFixed(1) + " k";
    return x.toFixed(0);
  }
  function fmtTime(t) {
    if (t < 1e-6) return (t * 1e9).toFixed(0) + " ns";
    if (t < 1e-3) return (t * 1e6).toFixed(1) + " µs";
    return (t * 1e3).toFixed(2) + " ms";
  }

  function init(root) {
    const canvas = root.querySelector("canvas");
    const q = function (k) { return root.querySelector('[data-k="' + k + '"]'); };
    const out = function (k, v) { root.querySelector('[data-out="' + k + '"]').textContent = v; };

    function draw() {
      const B = Math.round(Math.pow(2, Number(q("logB").value)));
      const d = Math.round(Math.pow(2, Number(q("logd").value)));
      const gpu = GPUS[q("gpu").value];
      const p = PRECISION[q("prec").value];
      const c = cost(B, d, p, gpu);

      out("B", B); out("d", d + " × " + d);
      out("time", fmtTime(c.t));
      out("intensity", c.intensity.toFixed(1) + " FLOP/byte");
      out("bound", c.tMemory > c.tCompute ? "memory-bound" : "compute-bound");
      out("util", (c.util * 100).toFixed(1) + "%");
      out("tput", fmtNum(c.throughput) + " samples/s");
      out("weights", (p * d * d / 1e6).toFixed(1) + " MB");
      root.querySelector('[data-out="bound"]').style.color = c.tMemory > c.tCompute ? cssVar("--warn") : cssVar("--modern");

      // plot throughput vs batch (log-log)
      const dpr = window.devicePixelRatio || 1;
      const w = canvas.clientWidth, h = Math.round(w * 0.45);
      canvas.width = w * dpr; canvas.height = h * dpr; canvas.style.height = h + "px";
      const ctx = canvas.getContext("2d"); ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);
      const pad = { l: 46, r: 22, t: 12, b: 30 };
      const bmin = 0, bmax = 12; // log2 B
      const pts = [];
      for (let lb = bmin; lb <= bmax + 1e-9; lb += 0.05) pts.push([lb, cost(Math.pow(2, lb), d, p, gpu).throughput]);
      const ymin = Math.log10(pts[0][1]) - 0.2, ymax = Math.log10(pts[pts.length - 1][1]) + 0.3;
      const X = function (lb) { return pad.l + (lb - bmin) / (bmax - bmin) * (w - pad.l - pad.r); };
      const Y = function (v) { return pad.t + (1 - (Math.log10(v) - ymin) / (ymax - ymin)) * (h - pad.t - pad.b); };

      const muted = cssVar("--fg-muted"), rule = cssVar("--rule"), accent = cssVar("--accent");
      ctx.strokeStyle = rule; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(pad.l, pad.t); ctx.lineTo(pad.l, h - pad.b); ctx.lineTo(w - pad.r, h - pad.b); ctx.stroke();
      ctx.font = "11px " + cssVar("--sans"); ctx.fillStyle = muted; ctx.textAlign = "center";
      for (let lb = 0; lb <= 12; lb += 2) ctx.fillText(String(Math.pow(2, lb)), X(lb), h - pad.b + 13);
      ctx.fillText("batch size (log scale) →", (pad.l + w) / 2, h - 3);
      ctx.save(); ctx.translate(11, (pad.t + h - pad.b) / 2); ctx.rotate(-Math.PI / 2);
      ctx.fillText("samples / second (log)", 0, 0); ctx.restore();

      // knee: where memory time == compute time
      let knee = null;
      for (let i = 1; i < pts.length; i++) {
        const a = cost(Math.pow(2, pts[i][0]), d, p, gpu);
        if (a.tCompute >= a.tMemory) { knee = pts[i][0]; break; }
      }
      if (knee !== null) {
        ctx.fillStyle = cssVar("--warn-soft");
        ctx.fillRect(pad.l, pad.t, X(knee) - pad.l, h - pad.t - pad.b);
        ctx.fillStyle = cssVar("--warn"); ctx.textAlign = "left";
        ctx.fillText("memory-bound", pad.l + 6, pad.t + 12);
        ctx.fillStyle = cssVar("--modern");
        ctx.fillText("compute-bound", X(knee) + 6, pad.t + 12);
      }

      ctx.strokeStyle = accent; ctx.lineWidth = 2.2; ctx.beginPath();
      pts.forEach(function (pt, i) { const x = X(pt[0]), y = Y(pt[1]); if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y); });
      ctx.stroke();

      const lbB = Math.log2(B);
      ctx.fillStyle = cssVar("--fg");
      ctx.beginPath(); ctx.arc(X(lbB), Y(c.throughput), 5, 0, 2 * Math.PI); ctx.fill();
    }

    root.querySelectorAll("input, select").forEach(function (e) { e.addEventListener("input", draw); });
    window.addEventListener("resize", draw);
    document.addEventListener("themechange", draw);
    draw();
  }

  document.addEventListener("DOMContentLoaded", function () {
    document.querySelectorAll(".demo[data-demo='batching']").forEach(init);
  });
})();
