/* Portfolio de Tony Weng : thème clair/sombre, filtres de projets, copie de l'e-mail */
(function () {
  var root = document.documentElement;

  // Thème : bascule clair/sombre, mémorisée pour ce navigateur
  var toggle = document.getElementById("theme");
  if (toggle) {
    toggle.addEventListener("click", function () {
      var cur = root.getAttribute("data-theme");
      if (!cur) cur = window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
      var next = cur === "dark" ? "light" : "dark";
      root.setAttribute("data-theme", next);
      try { localStorage.setItem("tw-theme", next); } catch (e) {}
    });
  }

  // Filtres de projets (page d'accueil)
  var chips = [].slice.call(document.querySelectorAll(".chip[data-filter]"));
  var rows = [].slice.call(document.querySelectorAll(".row[data-cat]"));
  var count = document.getElementById("count");
  var total = count ? count.textContent : "";
  chips.forEach(function (chip) {
    chip.addEventListener("click", function () {
      var f = chip.getAttribute("data-filter");
      var n = 0;
      chips.forEach(function (c) { c.setAttribute("aria-pressed", String(c === chip)); });
      rows.forEach(function (r) {
        var show = f === "all" || (" " + r.getAttribute("data-cat") + " ").indexOf(" " + f + " ") !== -1;
        r.hidden = !show;
        if (show) n++;
      });
      if (count) count.textContent = f === "all" ? total : n + (n > 1 ? " projets" : " projet");
    });
  });

  // Copie de l'adresse e-mail
  var copy = document.getElementById("copy-email");
  if (copy) {
    var status = document.getElementById("copy-status");
    var address = copy.getAttribute("data-email");
    copy.addEventListener("click", function () {
      var done = function () { if (status) status.textContent = "Adresse copiée"; };
      var fallback = function () {
        var code = document.getElementById("email-text");
        if (!code) return;
        var range = document.createRange();
        range.selectNodeContents(code);
        var sel = window.getSelection();
        sel.removeAllRanges();
        sel.addRange(range);
        if (status) status.textContent = "Adresse sélectionnée : copiez-la avec Ctrl+C";
      };
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(address).then(done, fallback);
      } else {
        fallback();
      }
    });
  }
})();
