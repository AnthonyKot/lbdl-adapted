// Chapter 4 demo: which activations BatchNorm, LayerNorm and RMSNorm normalize together.
(function () {
  "use strict";
  const K = window.DemoKit;
  const D = 6;

  function init(root) {
    const q = function (k) { return root.querySelector('[data-k="' + k + '"]'); };
    const inT = root.querySelector("table.norm-in"), outT = root.querySelector("table.norm-out");
    let seed = 3, X = [], hover = null;

    function sample() {
      const r = K.rng(seed), B = Number(q("B").value);
      const featMean = [5, -2, 0.5, 10, 0, 3], featStd = [1, 4, 0.2, 3, 1, 0.5];
      X = [];
      for (let b = 0; b < B; b++) {
        const scale = 0.5 + 1.5 * r(); // per-sample scale, e.g. a louder audio clip
        const row = [];
        for (let d = 0; d < D; d++) row.push(scale * (featMean[d] + featStd[d] * K.gauss(r)));
        X.push(row);
      }
    }

    function normalize(mode) {
      const B = X.length, eps = 1e-5;
      const Y = X.map(function (r) { return r.slice(); });
      if (mode === "batch") {
        for (let d = 0; d < D; d++) {
          let m = 0, v = 0; for (let b = 0; b < B; b++) m += X[b][d]; m /= B;
          for (let b = 0; b < B; b++) v += (X[b][d] - m) * (X[b][d] - m); v /= B;
          for (let b = 0; b < B; b++) Y[b][d] = (X[b][d] - m) / Math.sqrt(v + eps);
        }
      } else {
        for (let b = 0; b < B; b++) {
          let m = 0, v = 0, ms = 0;
          for (let d = 0; d < D; d++) { m += X[b][d]; ms += X[b][d] * X[b][d]; } m /= D; ms /= D;
          for (let d = 0; d < D; d++) v += (X[b][d] - m) * (X[b][d] - m); v /= D;
          for (let d = 0; d < D; d++) Y[b][d] = mode === "layer" ? (X[b][d] - m) / Math.sqrt(v + eps) : X[b][d] / Math.sqrt(ms + eps);
        }
      }
      return Y;
    }

    function inGroup(mode, b, d) {
      if (!hover) return false;
      return mode === "batch" ? d === hover[1] : b === hover[0];
    }

    function fill(table, M, mode, colorize) {
      const B = M.length;
      let html = "<tr><th></th>";
      for (let d = 0; d < D; d++) html += "<th>d=" + (d + 1) + "</th>";
      html += "</tr>";
      for (let b = 0; b < B; b++) {
        html += "<tr><th>b=" + (b + 1) + "</th>";
        for (let d = 0; d < D; d++) {
          const v = M[b][d];
          const t = Math.min(1, Math.abs(v) / (colorize ? 2.5 : 12));
          const bg = v >= 0 ? "rgba(224,122,31," + (0.12 + 0.6 * t) + ")" : "rgba(47,93,138," + (0.12 + 0.6 * t) + ")";
          const cls = inGroup(mode, b, d) ? ' class="grp"' : "";
          html += '<td data-b="' + b + '" data-d="' + d + '"' + cls + ' style="background:' + bg + '">' + v.toFixed(2) + "</td>";
        }
        html += "</tr>";
      }
      table.innerHTML = html;
    }

    function draw() {
      const mode = q("mode").value;
      root.querySelector('[data-out="B"]').textContent = X.length;
      fill(inT, X, mode, false);
      fill(outT, normalize(mode), mode, true);
      const desc = {
        batch: "BatchNorm: each <b>column</b> (one feature, across the batch) is shifted and scaled to mean 0, variance 1.",
        layer: "LayerNorm: each <b>row</b> (one sample, across its features) is shifted and scaled to mean 0, variance 1.",
        rms: "RMSNorm: each <b>row</b> is divided by its root-mean-square. There's no mean subtraction, so it's slightly cheaper."
      };
      root.querySelector(".norm-desc").innerHTML = desc[mode];
    }

    [inT, outT].forEach(function (t) {
      t.addEventListener("pointerover", function (e) {
        const td = e.target.closest("td"); if (!td) return;
        hover = [Number(td.dataset.b), Number(td.dataset.d)]; draw();
      });
      t.addEventListener("pointerleave", function () { hover = null; draw(); });
    });
    q("mode").addEventListener("input", draw);
    q("B").addEventListener("input", function () { sample(); draw(); });
    root.querySelector('[data-action="new"]').addEventListener("click", function () { seed++; sample(); draw(); });
    sample(); draw();
  }
  K.onReady(".demo[data-demo='norms']", init);
})();
