// Chapter 3 demo: logits -> softmax probabilities -> cross-entropy loss and its gradient.
(function () {
  "use strict";
  const K = window.DemoKit;
  const CLASSES = ["cat", "dog", "fox", "car", "cup"];

  function init(root) {
    const sliders = root.querySelector(".logit-sliders");
    const canvas = root.querySelector("canvas");
    const temp = root.querySelector('[data-k="temp"]');
    const truthSel = root.querySelector('[data-k="truth"]');
    const init = [2.0, 1.2, 0.8, -1.5, -2.0];
    const inputs = CLASSES.map(function (name, i) {
      const lab = document.createElement("label");
      lab.innerHTML = '<span>logit “' + name + '” = <b></b></span>';
      const inp = document.createElement("input");
      inp.type = "range"; inp.min = -6; inp.max = 6; inp.step = 0.1; inp.value = init[i];
      lab.appendChild(inp); sliders.appendChild(lab);
      const opt = document.createElement("option"); opt.value = i; opt.textContent = name; truthSel.appendChild(opt);
      return inp;
    });

    function draw() {
      const T = Number(temp.value);
      const z = inputs.map(function (i) { return Number(i.value); });
      inputs.forEach(function (inp, i) { inp.parentNode.querySelector("b").textContent = z[i].toFixed(1); });
      root.querySelector('[data-out="temp"]').textContent = T.toFixed(2);
      const m = Math.max.apply(null, z.map(function (v) { return v / T; }));
      const e = z.map(function (v) { return Math.exp(v / T - m); });
      const s = e.reduce(function (a, b) { return a + b; }, 0);
      const p = e.map(function (v) { return v / s; });
      const y = Number(truthSel.value);
      const ce = -Math.log(p[y]);
      const H = -p.reduce(function (a, v) { return a + (v > 0 ? v * Math.log(v) : 0); }, 0);
      root.querySelector('[data-out="ce"]').textContent = ce.toFixed(3);
      root.querySelector('[data-out="ptrue"]').textContent = (p[y] * 100).toFixed(1) + "%";
      root.querySelector('[data-out="ppl"]').textContent = Math.exp(H).toFixed(2);

      const c = K.colors(), g = K.canvas(canvas, 0.42), ctx = g.ctx;
      ctx.clearRect(0, 0, g.w, g.h);
      const n = CLASSES.length, colW = g.w / n, mid = g.h * 0.62, top = 18, barMax = mid - top - 4, gradMax = g.h - mid - 22;
      ctx.font = "12px " + c.sans; ctx.textAlign = "center";
      ctx.strokeStyle = c.rule; ctx.beginPath(); ctx.moveTo(0, mid); ctx.lineTo(g.w, mid); ctx.stroke();
      for (let i = 0; i < n; i++) {
        const x = colW * i + colW * 0.2, bw = colW * 0.6;
        const h = p[i] * barMax;
        ctx.fillStyle = i === y ? c.modern : c.accent;
        ctx.fillRect(x, mid - h, bw, h);
        ctx.fillStyle = c.fg; ctx.fillText((p[i] * 100).toFixed(1) + "%", x + bw / 2, mid - h - 5);
        // gradient wrt logit = p - onehot  (scaled by 1/T for temperature)
        const grad = (p[i] - (i === y ? 1 : 0)) / T;
        const gh = Math.max(-1, Math.min(1, grad)) * gradMax;
        ctx.fillStyle = grad > 0 ? c.red : c.modern; ctx.globalAlpha = 0.75;
        ctx.fillRect(x + bw * 0.25, mid + 2, bw * 0.5, Math.abs(gh));
        ctx.globalAlpha = 1;
        ctx.fillStyle = c.muted;
        ctx.fillText(CLASSES[i] + (i === y ? " ✓" : ""), x + bw / 2, g.h - 4);
        ctx.fillText((grad >= 0 ? "+" : "") + grad.toFixed(2), x + bw / 2, mid + Math.abs(gh) + 14 > g.h - 18 ? g.h - 20 : mid + Math.abs(gh) + 14);
      }
      ctx.textAlign = "left"; ctx.fillStyle = c.muted;
      ctx.fillText("probabilities (softmax)", 4, 12);
      ctx.fillText("∂loss/∂logit", 4, mid + 14);
    }
    root.querySelectorAll("input, select").forEach(function (e) { e.addEventListener("input", draw); });
    K.live(draw);
  }
  K.onReady(".demo[data-demo='softmax']", init);
})();
