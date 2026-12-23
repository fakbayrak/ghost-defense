// Katlanır lejant (mac.html ve index.html): varsayılan kapalı, aria-expanded ile açılır.
const d = document.getElementById("lejantDugme"), g = document.getElementById("lejantGov");
d.onclick = () => { const a = d.getAttribute("aria-expanded") !== "true"; d.setAttribute("aria-expanded", String(a)); g.hidden = !a; };
