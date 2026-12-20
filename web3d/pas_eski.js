// Pas isabet modeli demosu (S2). Düz JS + Canvas 2D; veri: outputs/pas_demo/paslar.json (scripts/pas_aktar.py).
"use strict";
const VERI_URL = "/outputs/pas_demo/paslar.json";
const SX = 105, SY = 68, KENAR = 30;                       // saha (m) ve tuval kenar boşluğu (px)
const $ = (id) => document.getElementById(id);
const yuzde = (p) => (p * 100).toFixed(1).replace(".", ",") + " %";
const tuval = $("tuval"), ctx = tuval.getContext("2d");
let veri, paslar, secili = 0, isiTuru = "yok", imlec = null, olcek = 1, ox = 0, oy = 0;

function b64Coz(s) {                                        // uint8 ısı haritası: değer/255 = olasılık
  const ikili = atob(s), a = new Float32Array(ikili.length);
  for (let i = 0; i < a.length; i++) a[i] = ikili.charCodeAt(i) / 255;
  return a;
}
function olasilikRenk(p, a = 1) {                           // kırmızı → sarı → yeşil
  const t = Math.min(1, Math.max(0, p));
  const h = t < 0.5 ? 55 * (t / 0.5) : 55 + 85 * ((t - 0.5) / 0.5);   // 0 (kırmızı) → 55 (sarı) → 140 (yeşil)
  return `hsla(${h},85%,52%,${a})`;
}
function farkRenk(f) {                                      // gerçek − hayalet: − kırmızı (gerçek zor), + yeşil (gerçek kolay)
  const t = Math.min(1, Math.abs(f) / 0.3);
  return f < 0 ? `rgba(255,70,60,${0.75 * t})` : `rgba(70,220,120,${0.75 * t})`;
}

function boyutla() {
  const k = $("kapsayici"), dpr = window.devicePixelRatio || 1;
  tuval.width = k.clientWidth * dpr; tuval.height = k.clientHeight * dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const w = k.clientWidth - 2 * KENAR, h = k.clientHeight - 2 * KENAR;
  olcek = Math.max(1, Math.min(w / SX, h / SY));
  ox = (k.clientWidth - SX * olcek) / 2; oy = (k.clientHeight - SY * olcek) / 2;
  ciz();
}
// saha (m; y yukarı değil aşağı: sol üst orijin) → piksel
const px = (x) => ox + x * olcek, py = (y) => oy + (SY - y) * olcek;

function sahaCiz() {
  const W = tuval.clientWidth, H = tuval.clientHeight;
  ctx.fillStyle = "#0b140f"; ctx.fillRect(0, 0, W, H);
  for (let i = 0; i < 12; i++) {                            // çim şeritleri
    ctx.fillStyle = i % 2 ? "#14532d" : "#166534";
    ctx.fillRect(px(i * SX / 12), py(SY), SX / 12 * olcek + 1, SY * olcek);
  }
  ctx.strokeStyle = "rgba(255,255,255,0.75)"; ctx.lineWidth = 1.5;
  const dik = (x, y, w, h) => ctx.strokeRect(px(x), py(y + h), w * olcek, h * olcek);
  dik(0, 0, SX, SY);
  ctx.beginPath(); ctx.moveTo(px(SX / 2), py(0)); ctx.lineTo(px(SX / 2), py(SY)); ctx.stroke();
  ctx.beginPath(); ctx.arc(px(SX / 2), py(SY / 2), 9.15 * olcek, 0, 7); ctx.stroke();
  dik(0, SY / 2 - 20.16, 16.5, 40.32); dik(SX - 16.5, SY / 2 - 20.16, 16.5, 40.32);
  dik(0, SY / 2 - 9.16, 5.5, 18.32); dik(SX - 5.5, SY / 2 - 9.16, 5.5, 18.32);
  ctx.fillStyle = "rgba(255,255,255,0.15)"; ctx.font = "12px sans-serif";
  ctx.fillText("Hücum yönü →", px(SX / 2 - 8), py(-2.5) + 12);
}

function isiCiz(p) {
  if (isiTuru === "yok") return;
  const { nx, ny } = veri.izgara, g = p.isi_g, h = p.isi_h;
  const hx = SX / (nx - 1), hy = SY / (ny - 1);
  for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const k = j * nx + i;
    ctx.fillStyle = isiTuru === "gercek" ? olasilikRenk(g[k], 0.55) : isiTuru === "hayalet" ? olasilikRenk(h[k], 0.55) : farkRenk(g[k] - h[k]);
    ctx.fillRect(px(i * hx - hx / 2), py(j * hy + hy / 2), hx * olcek + 0.5, hy * olcek + 0.5);
  }
}

function nokta(x, y, r, dolgu, cizgi, etiket) {
  ctx.beginPath(); ctx.arc(px(x), py(y), r, 0, 7);
  ctx.fillStyle = dolgu; ctx.fill();
  ctx.lineWidth = 1.5; ctx.strokeStyle = cizgi; ctx.stroke();
  if (etiket !== undefined) { ctx.fillStyle = "#fff"; ctx.font = "bold 10px sans-serif"; ctx.textAlign = "center"; ctx.fillText(etiket, px(x), py(y) + 3.5); ctx.textAlign = "start"; }
}

function ciz() {
  if (!paslar) return;
  const p = paslar[secili], r = Math.max(7, olcek * 0.9);
  sahaCiz(); isiCiz(p);
  if ($("cHayalet").checked) p.hayalet_sav.forEach((q) => nokta(q[0], q[1], r, "rgba(51,224,240,0.4)", "rgba(51,224,240,0.9)"));
  if ($("cGercek").checked) p.gercek_sav.forEach((q) => nokta(q[0], q[1], r, "#e5483c", "#fff"));
  p.hucum.forEach((q, i) => q && nokta(q[0], q[1], r, i === p.pasor_no ? "#ffd23f" : "#3b82f6", i === p.hedef_no ? "#fff" : "#0b140f", i === p.pasor_no ? "P" : i === p.hedef_no ? "A" : undefined));
  // pas oku: rengi p_gerçek
  const [ax, ay] = p.pasor, [bx, by] = p.hedef, a = Math.atan2(py(by) - py(ay), px(bx) - px(ax)), ac = olasilikRenk(p.p.gercek);
  ctx.strokeStyle = ac; ctx.fillStyle = ac; ctx.lineWidth = 3;
  ctx.beginPath(); ctx.moveTo(px(ax), py(ay)); ctx.lineTo(px(bx) - 10 * Math.cos(a), py(by) - 10 * Math.sin(a)); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(px(bx), py(by));
  ctx.lineTo(px(bx) - 14 * Math.cos(a - 0.4), py(by) - 14 * Math.sin(a - 0.4));
  ctx.lineTo(px(bx) - 14 * Math.cos(a + 0.4), py(by) - 14 * Math.sin(a + 0.4)); ctx.fill();
  // lejant
  ctx.font = "11px sans-serif"; ctx.fillStyle = "rgba(0,0,0,0.5)"; ctx.fillRect(8, 8, 232, 78);
  [["#3b82f6", "Hücum (P: pasör, A: alıcı)"], ["#e5483c", "Gerçek savunma"], ["rgba(51,224,240,0.6)", "Hayalet (tipik) savunma"]].forEach(([c, t], i) => {
    ctx.fillStyle = c; ctx.beginPath(); ctx.arc(20, 22 + i * 20, 6, 0, 7); ctx.fill(); ctx.fillStyle = "#fff"; ctx.fillText(t, 34, 26 + i * 20);
  });
  imlecYaz();
}

function imlecYaz() {
  const kutu = $("imlec");
  if (isiTuru === "yok" || !imlec) { kutu.textContent = "Isı haritasını açın ve sahada gezinin: imlecin altındaki hedef noktası için pas başarı olasılığı görünür."; return; }
  const p = paslar[secili], { nx, ny } = veri.izgara;
  const i = Math.min(nx - 1, Math.max(0, Math.round(imlec[0] / SX * (nx - 1)))), j = Math.min(ny - 1, Math.max(0, Math.round(imlec[1] / SY * (ny - 1))));
  const g = p.isi_g[j * nx + i], h = p.isi_h[j * nx + i];
  kutu.innerHTML = `Hedef (${imlec[0].toFixed(0)} m, ${imlec[1].toFixed(0)} m)<br>Gerçek savunma: <b>${yuzde(g)}</b><br>Hayalet savunma: <b>${yuzde(h)}</b><br>Fark: <b>${((g - h) * 100).toFixed(1).replace(".", ",")} puan</b>`;
}

function panel() {
  const p = paslar[secili];
  $("baslik").textContent = `Hücum: ${p.hucum_takim} · Savunan: ${p.savunan_takim}`;
  $("altbaslik").textContent = `Maç ${p.mac} · ${p.donem}. devre, ${p.dakika.toString().replace(".", ",")}. dk · pas uzunluğu ${p.uzunluk.toString().replace(".", ",")} m · ${p.kategori}`;
  const s = $("sonuc");
  s.textContent = p.basari ? "Gerçek sonuç: başarılı pas ✓" : "Gerçek sonuç: başarısız pas ✗";
  s.style.background = p.basari ? "#17402a" : "#4a1f1b";
  const satirlar = [["Gerçek savunma", p.p.gercek, "#e5483c"], ["Hayalet savunma (tipik)", p.p.hayalet, "#33e0f0"], ["Savunmasız", p.p.savunmasiz, "#8fa396"]];
  $("cubuklar").innerHTML = satirlar.map(([ad, v, c]) => `<div class="cubuk"><div class="ad"><span>${ad}</span><b>${yuzde(v)}</b></div><div class="zemin"><div class="dolgu" style="width:${v * 100}%;background:${c}"></div></div></div>`).join("");
  const d = p.p.gercek - p.p.hayalet, mutlak = Math.abs(d * 100).toFixed(1).replace(".", ",");
  const yorum = Math.abs(d) < 0.02 ? "Gerçek savunma bu pasta tipik savunmaya yakındı."
    : d < 0 ? `Gerçek savunma bu pası tipik savunmadan ${mutlak} puan daha zor hale getirdi.` : `Gerçek savunma bu pası tipik savunmadan ${mutlak} puan daha kolay bıraktı.`;
  $("aciklama").textContent = `Model, pas anındaki tüm oyuncu konumlarından başarı olasılığını tahmin eder. Hayalet savunma, aynı hücum hareketine tipik bir savunmanın nerede olacağını gösterir. ${yorum} Bu fark savunmanın iyi ya da kötü olduğunu değil, tipikten sapmasını gösterir.`;
}

function listeKur() {
  $("liste").innerHTML = "";
  paslar.forEach((p, i) => {
    const e = document.createElement("div");
    e.className = "oge"; e.dataset.i = i;
    e.innerHTML = `<div class="s"><span class="${p.basari ? "ok" : "yok"}">${p.basari ? "✓" : "✗"}</span> #${i + 1} · gerçek ${yuzde(p.p.gercek)} / hayalet ${yuzde(p.p.hayalet)}</div><div class="k"></div>`;
    e.querySelector(".k").textContent = p.kategori;
    e.onclick = () => sec(i);
    $("liste").appendChild(e);
  });
}
function sec(i) {
  secili = (i + paslar.length) % paslar.length;
  document.querySelectorAll(".oge").forEach((e) => e.classList.toggle("sec", +e.dataset.i === secili));
  document.querySelector(".oge.sec")?.scrollIntoView({ block: "nearest" });
  panel(); ciz();
}

async function basla() {
  try {
    const r = await fetch(VERI_URL);
    if (!r.ok) throw new Error(`${VERI_URL} → HTTP ${r.status}`);
    veri = await r.json();
  } catch (e) {
    $("ozet").textContent = "Veri yüklenemedi: " + e.message + " (sunucuyu proje kökünde başlatın: python -m http.server 8000)";
    return;
  }
  paslar = veri.paslar;
  paslar.forEach((p) => { p.isi_g = b64Coz(p.isi_gercek); p.isi_h = b64Coz(p.isi_hayalet); });
  const o = veri.ozet, ll = o.log_loss, f = (x) => x.toFixed(3).replace(".", ",");
  $("ozet").innerHTML = `Pas modeli (PFF 2022 DK, ${o.n.toLocaleString("tr-TR")} pas, maç bazlı çapraz doğrulama) · Log-loss (düşük iyi): gerçek savunma <b>${f(ll.gercek)}</b> &lt; hayalet (difüzyon) <b>${f(ll.hayalet)}</b> &lt; hayalet (deterministik) <b>${f(ll.hayalet_det)}</b> &lt; savunmasız <b>${f(ll.savunmasiz)}</b> · Tipik (hayalet) savunma, savunmasız–gerçek arasındaki farkın yaklaşık <b>%${Math.round(o.kapanan_bosluk * 100)}</b>'ünü kapatıyor.`;
  const q = new URLSearchParams(location.search);          // ?isi=gercek|hayalet|fark&pas=N (doğrudan bağlantı)
  if (["gercek", "hayalet", "fark"].includes(q.get("isi"))) { isiTuru = q.get("isi"); document.querySelector(`input[name=isi][value=${isiTuru}]`).checked = true; }
  listeKur(); boyutla(); sec(Math.max(0, (+q.get("pas") || 1) - 1));
}

window.addEventListener("resize", boyutla);
["cGercek", "cHayalet"].forEach((id) => $(id).addEventListener("change", ciz));
document.querySelectorAll("input[name=isi]").forEach((e) => e.addEventListener("change", () => { isiTuru = e.value; ciz(); }));
window.addEventListener("keydown", (e) => {
  if (!paslar) return;
  if (e.key === "ArrowRight") { sec(secili + 1); e.preventDefault(); } else if (e.key === "ArrowLeft") { sec(secili - 1); e.preventDefault(); }
});
tuval.addEventListener("mousemove", (e) => {
  const b = tuval.getBoundingClientRect(), x = (e.clientX - b.left - ox) / olcek, y = SY - (e.clientY - b.top - oy) / olcek;
  imlec = x >= 0 && x <= SX && y >= 0 && y <= SY ? [x, y] : null;
  imlecYaz();
});
basla();
