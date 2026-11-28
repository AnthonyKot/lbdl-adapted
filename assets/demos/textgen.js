// Chapter 7 demo: a character-level n-gram language model, "trained" (counted) in the browser on a small text,
// sampled autoregressively with temperature, top-k and top-p.
(function () {
  "use strict";
  const K = window.DemoKit;
  const CORPUS = [
    "the model reads the text one token at a time and predicts the next one. it does not plan the whole sentence in advance. ",
    "it looks at what came before, turns it into a probability for every possible next token, picks one, and then starts again. ",
    "a language model is trained on a very large amount of text. it sees a piece of a sentence, makes a guess about the next word, ",
    "and is corrected when the guess is wrong. after billions of such corrections, the model has learned the spelling of words, ",
    "the grammar of sentences, the facts that appear again and again in the text, and the style of many different kinds of writing. ",
    "when we ask the model to write, we feed it a prompt and let it continue. the prompt sets the context, and the context ",
    "shapes every prediction that follows. a short context gives a model that only knows which letters tend to follow which letters. ",
    "a longer context gives a model that knows words, then phrases, then whole sentences. but a longer context also needs far more ",
    "text to learn from, because most long contexts were never seen during training. a model that only counts what it has seen ",
    "will simply copy its training text when the context is long. this is memorization, not understanding. ",
    "a neural network does something better: it learns representations that let it generalize to contexts it has never seen, ",
    "by noticing that similar contexts should lead to similar predictions. the temperature controls how adventurous the sampling is. ",
    "a low temperature always picks the most likely token and quickly falls into loops. a high temperature picks rare tokens ",
    "and the text falls apart. somewhere in between, the text is varied but still reads well. this is the same knob you can turn ",
    "in the settings of a chat assistant, and the same trade between surprise and sense that every writer knows. "
  ].join("");

  function build(order) {
    const tables = []; // tables[k]: Map context(len k) -> Map char -> count
    for (let k = 0; k <= order; k++) {
      const m = new Map();
      for (let i = k; i < CORPUS.length; i++) {
        const ctx = CORPUS.slice(i - k, i), ch = CORPUS[i];
        let row = m.get(ctx); if (!row) { row = new Map(); m.set(ctx, row); }
        row.set(ch, (row.get(ch) || 0) + 1);
      }
      tables.push(m);
    }
    return tables;
  }

  function dist(tables, text, order) {
    for (let k = Math.min(order, text.length); k >= 0; k--) {
      const row = tables[k].get(text.slice(text.length - k));
      if (row) { const tot = Array.from(row.values()).reduce(function (a, b) { return a + b; }, 0); return { k: k, items: Array.from(row.entries()).map(function (e) { return [e[0], e[1] / tot]; }).sort(function (a, b) { return b[1] - a[1]; }) }; }
    }
    return { k: 0, items: [[" ", 1]] };
  }

  function shape(items, T, topk, topp) {
    let it = items.map(function (e) { return [e[0], Math.pow(e[1], 1 / Math.max(T, 0.01))]; });
    let z = it.reduce(function (a, e) { return a + e[1]; }, 0); it = it.map(function (e) { return [e[0], e[1] / z]; }).sort(function (a, b) { return b[1] - a[1]; });
    if (topk > 0) it = it.slice(0, topk);
    if (topp < 1) { let c = 0, out = []; for (const e of it) { out.push(e); c += e[1]; if (c >= topp) break; } it = out; }
    z = it.reduce(function (a, e) { return a + e[1]; }, 0);
    return it.map(function (e) { return [e[0], e[1] / z]; });
  }

  function longestCopy(gen) {
    // longest substring of the generated part that appears verbatim in the corpus
    let best = 0;
    for (let i = 0; i < gen.length; i++) {
      let lo = best + 1, j = i + lo;
      while (j <= gen.length && CORPUS.indexOf(gen.slice(i, j)) >= 0) { best = j - i; j++; }
    }
    return best;
  }

  function init(root) {
    const q = function (k) { return root.querySelector('[data-k="' + k + '"]'); };
    const out = root.querySelector(".tg-out"), canvas = root.querySelector("canvas");
    let tables = null, builtOrder = -1, text = "", prompt = "", r = K.rng(5);

    function ensure() { const o = Number(q("order").value); if (o !== builtOrder) { tables = build(8); builtOrder = o; } }
    function params() { return { order: Number(q("order").value), T: Number(q("temp").value), topk: Number(q("topk").value), topp: Number(q("topp").value) }; }
    function sampleOne() {
      const p = params(), d = dist(tables, text, p.order), s = shape(d.items, p.T, p.topk, p.topp);
      let a = r(), ch = s[s.length - 1][0];
      for (const e of s) { if (a < e[1]) { ch = e[0]; break; } a -= e[1]; }
      text += ch;
    }
    function render() {
      const p = params();
      root.querySelector('[data-out="order"]').textContent = p.order;
      root.querySelector('[data-out="temp"]').textContent = p.T.toFixed(2);
      root.querySelector('[data-out="topk"]').textContent = p.topk === 0 ? "off" : p.topk;
      root.querySelector('[data-out="topp"]').textContent = p.topp >= 1 ? "off" : p.topp.toFixed(2);
      const gen = text.slice(prompt.length);
      out.innerHTML = "";
      const b = document.createElement("b"); b.textContent = prompt; out.appendChild(b);
      out.appendChild(document.createTextNode(gen));
      const cur = document.createElement("span"); cur.className = "tg-cursor"; cur.textContent = "▌"; out.appendChild(cur);
      root.querySelector('[data-out="copy"]').textContent = gen.length ? longestCopy(gen) + " characters" : "–";
      // next-token distribution
      const d = dist(tables, text, p.order), raw = d.items.slice(0, 14), sh = shape(d.items, p.T, p.topk, p.topp);
      const shMap = new Map(sh);
      const c = K.colors(), g = K.canvas(canvas, 0.28), ctx = g.ctx; ctx.clearRect(0, 0, g.w, g.h);
      const n = raw.length, bw = g.w / 14, top = 18, hmax = g.h - top - 20;
      ctx.font = "11px " + c.sans; ctx.fillStyle = c.muted; ctx.textAlign = "left";
      ctx.fillText("next character after \"" + text.slice(-Math.max(d.k, 1)).replace(/ /g, "␣") + "\" (context used: " + d.k + " chars) — grey: model, blue: after temperature / top-k / top-p", 2, 12);
      raw.forEach(function (e, i) {
        const x = i * bw + 4, w = bw - 8;
        ctx.fillStyle = c.rule; ctx.fillRect(x, top + hmax * (1 - e[1]), w / 2, hmax * e[1]);
        const sp = shMap.get(e[0]) || 0;
        ctx.fillStyle = c.accent; ctx.fillRect(x + w / 2, top + hmax * (1 - sp), w / 2, hmax * sp);
        ctx.fillStyle = c.fg; ctx.textAlign = "center"; ctx.font = "12px " + c.sans;
        ctx.fillText(e[0] === " " ? "␣" : e[0], x + w / 2, g.h - 4);
      });
    }
    function reset() { prompt = q("prompt").value.toLowerCase(); text = prompt; r = K.rng(Math.floor(Math.random() * 1e6)); }
    root.querySelector('[data-action="gen"]').addEventListener("click", function () { ensure(); for (let i = 0; i < 200; i++) sampleOne(); render(); });
    root.querySelector('[data-action="step"]').addEventListener("click", function () { ensure(); sampleOne(); render(); });
    root.querySelector('[data-action="reset"]').addEventListener("click", function () { reset(); render(); });
    q("prompt").addEventListener("change", function () { reset(); render(); });
    ["order", "temp", "topk", "topp"].forEach(function (k) { q(k).addEventListener("input", function () { ensure(); render(); }); });
    root.querySelector('[data-out="size"]').textContent = CORPUS.length.toLocaleString();
    ensure(); reset();
    for (let i = 0; i < 160; i++) sampleOne();
    K.live(render);
  }
  K.onReady(".demo[data-demo='textgen']", init);
})();
