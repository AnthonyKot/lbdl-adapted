// Shared behaviour for every page: theme toggle, reading progress, math rendering.
(function () {
  const root = document.documentElement;

  function currentTheme() {
    const set = root.getAttribute("data-theme");
    if (set) return set;
    return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  }

  function updateToggle(btn) {
    btn.textContent = currentTheme() === "dark" ? "☀︎ Light" : "☾ Dark";
  }

  document.addEventListener("DOMContentLoaded", function () {
    const btn = document.querySelector(".theme-toggle");
    if (btn) {
      updateToggle(btn);
      btn.addEventListener("click", function () {
        const next = currentTheme() === "dark" ? "light" : "dark";
        root.setAttribute("data-theme", next);
        try { localStorage.setItem("lbdl-theme", next); } catch (e) {}
        updateToggle(btn);
        document.dispatchEvent(new CustomEvent("themechange"));
      });
    }

    const bar = document.querySelector(".progress");
    if (bar) {
      const onScroll = function () {
        const h = document.documentElement.scrollHeight - window.innerHeight;
        bar.style.width = (h > 0 ? (window.scrollY / h) * 100 : 0) + "%";
      };
      window.addEventListener("scroll", onScroll, { passive: true });
      onScroll();
    }

    if (window.renderMathInElement) {
      window.renderMathInElement(document.body, {
        delimiters: [
          { left: "$$", right: "$$", display: true },
          { left: "\\(", right: "\\)", display: false }
        ],
        throwOnError: false
      });
    }
  });
})();
