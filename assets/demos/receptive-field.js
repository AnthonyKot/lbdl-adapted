// Chapter 4 demo: receptive field growth through a stack of 1D convolutions.
(function () {
  "use strict";
  const K = window.DemoKit;
  const NIN = 64;

  function init(root) {
    const canvas = root.querySelector("canvas");
    const q = function (k) { return root.querySelector('[data-k="' + k + '"]'); };

    function draw() {
      const L = Number(q("layers").value), Ks = Number(q("kernel").value), mode = q("mode").value;
      root.querySelector('[data-out="layers"]').textContent = L;
      root.querySelector('[data-out="kernel"]').textContent = Ks;
      const layers = [];
      for (let l = 1; l <= L; l++) {
        layers.push({
          s: mode === "stride" ? 2 : 1,
          d: mode === "dilate" ? Math.pow(2, l - 1) : 1
        });
      }
      // jump (spacing in input units) of each layer's units
      const jump = [1]; layers.forEach(function (ly, i) { jump.push(jump[i] * ly.s); });
      // receptive field size
      let rf = 1; layers.forEach(function (ly, i) { rf += (Ks - 1) * ly.d * jump[i]; });
      root.querySelector('[data-out="rf"]').textContent = rf + " inputs";
      const params = L * Ks;
      root.querySelector('[data-out="params"]').textContent = params + " weights per channel pair";

      // Which units are involved: start at the top unit nearest the centre.
      const c = K.colors(), g = K.canvas(canvas, 0.08 + 0.07 * (L + 1)), ctx = g.ctx;
      ctx.clearRect(0, 0, g.w, g.h);
      const padX = 10, rowH = (g.h - 20) / (L + 1);
      const X = function (pos) { return padX + (pos + 0.5) / NIN * (g.w - 2 * padX); };
      const Y = function (l) { return g.h - 12 - l * rowH; };
      const half = (Ks - 1) / 2;
      let active = new Map(); // pos -> true at current layer
      const topJ = jump[L];
      const topPos = Math.round((NIN / 2) / topJ) * topJ;
      active.set(topPos, true);
      const activeByLayer = [];
      activeByLayer[L] = active;
      const edges = [];
      for (let l = L; l >= 1; l--) {
        const ly = layers[l - 1], next = new Map();
        activeByLayer[l].forEach(function (_, pos) {
          for (let k = 0; k < Ks; k++) {
            const child = pos + (k - Math.floor(half)) * ly.d * jump[l - 1];
            if (child >= 0 && child < NIN) { next.set(child, true); edges.push([l, pos, child]); }
          }
        });
        activeByLayer[l - 1] = next;
      }
      // edges
      ctx.strokeStyle = c.red; ctx.globalAlpha = 0.35; ctx.lineWidth = 1;
      edges.forEach(function (e) { ctx.beginPath(); ctx.moveTo(X(e[1]), Y(e[0])); ctx.lineTo(X(e[2]), Y(e[0] - 1)); ctx.stroke(); });
      ctx.globalAlpha = 1;
      // units
      for (let l = 0; l <= L; l++) {
        for (let pos = 0; pos < NIN; pos += jump[l]) {
          const on = activeByLayer[l] && activeByLayer[l].has(pos);
          ctx.fillStyle = on ? (l === L ? c.red : (l === 0 ? c.accent : c.red)) : c.rule;
          ctx.beginPath(); ctx.arc(X(pos), Y(l), on ? 3.6 : 2.4, 0, 2 * Math.PI); ctx.fill();
        }
        ctx.fillStyle = c.muted; ctx.font = "10px " + c.sans; ctx.textAlign = "left";
      }
      ctx.fillStyle = c.muted; ctx.font = "11px " + c.sans; ctx.textAlign = "right";
      ctx.fillText("input", g.w - padX, Y(0) - 7);
      ctx.fillText("layer " + L, g.w - padX, Y(L) - 7);
    }
    root.querySelectorAll("input, select").forEach(function (e) { e.addEventListener("input", draw); });
    K.live(draw);
  }
  K.onReady(".demo[data-demo='receptive-field']", init);
})();
