// Chapter 3 demo: Byte Pair Encoding, one merge at a time.
(function () {
  "use strict";
  const K = window.DemoKit;

  function initState(text) {
    // Words keep their leading space as "▁", as in SentencePiece-style tokenizers.
    const words = text.replace(/\s+/g, " ").trim().split(" ").filter(Boolean);
    const counts = new Map();
    words.forEach(function (w) { const k = "▁" + w; counts.set(k, (counts.get(k) || 0) + 1); });
    const seqs = [];
    counts.forEach(function (cnt, w) { seqs.push({ toks: Array.from(w), count: cnt }); });
    return { seqs: seqs, merges: [], words: words };
  }

  function bestPair(state) {
    const pc = new Map();
    state.seqs.forEach(function (s) {
      for (let i = 0; i + 1 < s.toks.length; i++) {
        const k = s.toks[i] + "\u0000" + s.toks[i + 1];
        pc.set(k, (pc.get(k) || 0) + s.count);
      }
    });
    let best = null, bc = 1;
    pc.forEach(function (c, k) { if (c > bc) { bc = c; best = k; } });
    return best ? { a: best.split("\u0000")[0], b: best.split("\u0000")[1], count: bc } : null;
  }

  function merge(state) {
    const bp = bestPair(state);
    if (!bp) return false;
    const m = bp.a + bp.b;
    state.seqs.forEach(function (s) {
      const out = [];
      for (let i = 0; i < s.toks.length; i++) {
        if (i + 1 < s.toks.length && s.toks[i] === bp.a && s.toks[i + 1] === bp.b) { out.push(m); i++; }
        else out.push(s.toks[i]);
      }
      s.toks = out;
    });
    state.merges.push({ a: bp.a, b: bp.b, count: bp.count });
    return true;
  }

  function tokenizeWord(w, merges) {
    let toks = Array.from("▁" + w);
    merges.forEach(function (mg) {
      const out = [];
      for (let i = 0; i < toks.length; i++) {
        if (i + 1 < toks.length && toks[i] === mg.a && toks[i + 1] === mg.b) { out.push(mg.a + mg.b); i++; }
        else out.push(toks[i]);
      }
      toks = out;
    });
    return toks;
  }

  function init(root) {
    const ta = root.querySelector("textarea");
    const probe = root.querySelector('[data-k="probe"]');
    const view = root.querySelector(".bpe-view");
    const mergesEl = root.querySelector(".bpe-merges");
    let state = initState(ta.value);

    // Tokens are shown as running text (spaces kept as spaces), with backgrounds cycling
    // through a few colours so neighbouring tokens are easy to tell apart.
    const HUES = [210, 140, 35, 280, 350];
    let idx = 0;
    const chip = function (tok) {
      const s = document.createElement("span");
      s.className = "tok"; s.textContent = tok.replace(/▁/g, " ");
      s.style.setProperty("--h", HUES[idx++ % HUES.length]);
      return s;
    };

    function render() {
      const merges = state.merges;
      const nChars = state.words.reduce(function (a, w) { return a + w.length + 1; }, 0);
      view.innerHTML = ""; idx = 0;
      let nTok = 0;
      state.words.slice(0, 80).forEach(function (w) { tokenizeWord(w, merges).forEach(function (t) { view.appendChild(chip(t)); }); });
      state.words.forEach(function (w) { nTok += tokenizeWord(w, merges).length; });
      const probeOut = root.querySelector(".bpe-probe");
      probeOut.innerHTML = ""; idx = 0;
      probe.value.replace(/\s+/g, " ").trim().split(" ").filter(Boolean).forEach(function (w) {
        tokenizeWord(w, merges).forEach(function (t) { probeOut.appendChild(chip(t)); });
      });
      const base = new Set(Array.from(state.words.join("▁") + "▁"));
      root.querySelector('[data-out="merges"]').textContent = merges.length;
      root.querySelector('[data-out="vocab"]').textContent = base.size + merges.length;
      root.querySelector('[data-out="tokens"]').textContent = nTok;
      root.querySelector('[data-out="ratio"]').textContent = (nChars / nTok).toFixed(2);
      mergesEl.innerHTML = "";
      merges.slice(-12).reverse().forEach(function (mg, i) {
        const li = document.createElement("li");
        li.textContent = "#" + (merges.length - i) + "  " + mg.a.replace(/▁/g, "␣") + " + " + mg.b.replace(/▁/g, "␣") + " → " + (mg.a + mg.b).replace(/▁/g, "␣") + "   (×" + mg.count + ")";
        mergesEl.appendChild(li);
      });
    }

    root.querySelector('[data-action="step"]').addEventListener("click", function () { merge(state); render(); });
    root.querySelector('[data-action="step10"]').addEventListener("click", function () { for (let i = 0; i < 10; i++) merge(state); render(); });
    root.querySelector('[data-action="reset"]').addEventListener("click", function () { state = initState(ta.value); render(); });
    ta.addEventListener("change", function () { state = initState(ta.value); render(); });
    probe.addEventListener("input", render);
    render();
  }
  K.onReady(".demo[data-demo='bpe']", init);
})();
