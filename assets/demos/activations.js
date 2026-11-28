// Chapter 4 demo: activation functions and their derivatives.
(function () {
  "use strict";
  const K = window.DemoKit;

  function erf(x) { // Abramowitz-Stegun 7.1.26
    const s = Math.sign(x); x = Math.abs(x);
    const t = 1 / (1 + 0.3275911 * x);
    const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
    return s * y;
  }
  const Phi = function (x) { return 0.5 * (1 + erf(x / Math.SQRT2)); };
  const sig = function (x) { return 1 / (1 + Math.exp(-x)); };

  const FNS = {
    sigmoid: { label: "Sigmoid", color: "#8a8f98", f: sig },
    tanh: { label: "Tanh", color: "#2f5d8a", f: Math.tanh },
    relu: { label: "ReLU", color: "#d1495b", f: function (x) { return Math.max(0, x); } },
    leaky: { label: "Leaky ReLU (a = 0.1)", color: "#e07a1f", f: function (x) { return x < 0 ? 0.1 * x : x; } },
    gelu: { label: "GELU", color: "#2e7d5b", f: function (x) { return x * Phi(x); } },
    silu: { label: "SiLU / Swish", color: "#7a4b9c", f: function (x) { return x * sig(x); } }
  };

  function init(root) {
    const canvas = root.querySelector("canvas");
    const boxes = Array.from(root.querySelectorAll("[data-fn]"));
    const deriv = root.querySelector('[data-k="deriv"]');
    let hx = null;

    function draw() {
      const c = K.colors(), g = K.canvas(canvas, 0.55), ctx = g.ctx;
      ctx.clearRect(0, 0, g.w, g.h);
      const x0 = -4, x1 = 4, y0 = deriv.checked ? -0.3 : -1.5, y1 = deriv.checked ? 1.3 : 3;
      const X = function (x) { return (x - x0) / (x1 - x0) * g.w; };
      const Y = function (y) { return g.h - (y - y0) / (y1 - y0) * g.h; };
      ctx.strokeStyle = c.rule; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(0, Y(0)); ctx.lineTo(g.w, Y(0)); ctx.moveTo(X(0), 0); ctx.lineTo(X(0), g.h); ctx.stroke();
      ctx.font = "11px " + c.sans; ctx.fillStyle = c.muted;
      [-4, -2, 2, 4].forEach(function (v) { ctx.fillText(String(v), X(v) - 4, Y(0) + 13); });
      [1, deriv.checked ? null : 2].forEach(function (v) { if (v) { ctx.fillText(String(v), X(0) + 4, Y(v) + 4); ctx.globalAlpha = .3; ctx.beginPath(); ctx.moveTo(0, Y(v)); ctx.lineTo(g.w, Y(v)); ctx.stroke(); ctx.globalAlpha = 1; } });
      const readout = [];
      boxes.forEach(function (b) {
        if (!b.checked) return;
        const fn = FNS[b.getAttribute("data-fn")];
        const val = function (x) { return deriv.checked ? (fn.f(x + 1e-4) - fn.f(x - 1e-4)) / 2e-4 : fn.f(x); };
        ctx.strokeStyle = fn.color; ctx.lineWidth = 2.2; ctx.beginPath();
        for (let i = 0; i <= 400; i++) { const x = x0 + (x1 - x0) * i / 400; const y = val(x); if (i === 0) ctx.moveTo(X(x), Y(y)); else ctx.lineTo(X(x), Y(y)); }
        ctx.stroke();
        if (hx !== null) {
          const y = val(hx); ctx.fillStyle = fn.color; ctx.beginPath(); ctx.arc(X(hx), Y(y), 4, 0, 2 * Math.PI); ctx.fill();
          readout.push('<span><b style="color:' + fn.color + '">●</b> ' + fn.label + " <b>" + y.toFixed(3) + "</b></span>");
        }
      });
      if (hx !== null) { ctx.strokeStyle = c.muted; ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(X(hx), 0); ctx.lineTo(X(hx), g.h); ctx.stroke(); ctx.setLineDash([]); }
      root.querySelector(".act-readout").innerHTML = hx === null ? '<span style="color:var(--fg-muted)">Hover over the plot to read values.</span>' :
        "<span>" + (deriv.checked ? "slope" : "value") + " at x = <b>" + hx.toFixed(2) + "</b></span>" + readout.join("");
    }
    canvas.addEventListener("pointermove", function (e) { const r = canvas.getBoundingClientRect(); hx = -4 + 8 * (e.clientX - r.left) / r.width; draw(); });
    canvas.addEventListener("pointerleave", function () { hx = null; draw(); });
    root.querySelectorAll("input").forEach(function (e) { e.addEventListener("change", draw); });
    K.live(draw);
  }
  K.onReady(".demo[data-demo='activations']", init);
})();
