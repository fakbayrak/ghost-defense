// Sade pas sayfası. Düz JS + Canvas 2D; veri: outputs/pas_demo/paslar.json (scripts/pas_aktar.py).
"use strict";
const VERI_URL = "/outputs/pas_demo/paslar.json";
const SECKI = [4, 0, 26, 7, 19, 10, 34, 6, 1, 30, 24, 3, 27, 23, 16];   // paslar.json indeksleri: 4 zorlaştırdı, 4 kolaylaştırdı, 3 aynı, 7 başarısız (kısa/uzun karışık)
const SX = 105, SY = 68, KENAR = 24;
const $ = (id) => document.getElementById(id);
const tuval = $("tuval"), ctx = tuval.getContext("2d");
let veri, paslar, secili = 0, isi = false, hayalet = false, olcek = 1, ox = 0, oy = 0;
const yuz = (p) => "%" + Math.round(p * 100);

function b64Coz(s) {
  const t = atob(s), a = new Float32Array(t.length);
  for (let i = 0; i < a.length; i++) a[i] = t.charCodeAt(i) / 255;
  return a;
}
function renk(p, a = 1) {                                   // kırmızı → sarı → yeşil
  const t = Math.min(1, Math.max(0, p));
  return `hsla(${t < 0.5 ? 110 * t : 55 + 85 * (t - 0.5) / 0.5},85%,52%,${a})`;
}
function boyutla() {
  const k = $("kapsayici"), dpr = window.devicePixelRatio || 1;
  tuval.width = k.clientWidth * dpr; tuval.height = k.clientHeight * dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  olcek = Math.max(1, Math.min((k.clientWidth - 2 * KENAR) / SX, (k.clientHeight - 2 * KENAR) / SY));
  ox = (k.clientWidth - SX * olcek) / 2; oy = (k.clientHeight - SY * olcek) / 2;
  ciz();
}
const px = (x) => ox + x * olcek, py = (y) => oy + (SY - y) * olcek;

function saha() {
  ctx.fillStyle = "#0b140f"; ctx.fillRect(0, 0, tuval.clientWidth, tuval.clientHeight);
  for (let i = 0; i < 12; i++) { ctx.fillStyle = i % 2 ? "#14532d" : "#166534"; ctx.fillRect(px(i * SX / 12), py(SY), SX / 12 * olcek + 1, SY * olcek); }
  ctx.strokeStyle = "rgba(255,255,255,0.7)"; ctx.lineWidth = 1.5;
  const dik = (x, y, w, h) => ctx.strokeRect(px(x), py(y + h), w * olcek, h * olcek);
  dik(0, 0, SX, SY);
  ctx.beginPath(); ctx.moveTo(px(SX / 2), py(0)); ctx.lineTo(px(SX / 2), py(SY)); ctx.stroke();
  ctx.beginPath(); ctx.arc(px(SX / 2), py(SY / 2), 9.15 * olcek, 0, 7); ctx.stroke();
  dik(0, SY / 2 - 20.16, 16.5, 40.32); dik(SX - 16.5, SY / 2 - 20.16, 16.5, 40.32);
}
function isiCiz(p) {
  const { nx, ny } = veri.izgara, g = p.isi_g, hx = SX / (nx - 1), hy = SY / (ny - 1);
  for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    ctx.fillStyle = renk(g[j * nx + i], 0.55);
    ctx.fillRect(px(i * hx - hx / 2), py(j * hy + hy / 2), hx * olcek + 0.5, hy * olcek + 0.5);
  }
}
function nokta(x, y, r, dolgu, cizgi, etiket) {
  ctx.beginPath(); ctx.arc(px(x), py(y), r, 0, 7); ctx.fillStyle = dolgu; ctx.fill();
  ctx.lineWidth = 2; ctx.strokeStyle = cizgi; ctx.stroke();
  if (etiket) { ctx.fillStyle = "#fff"; ctx.font = "bold 14px sans-serif"; ctx.textAlign = "center"; ctx.fillText(etiket, px(x), py(y) + 5); ctx.textAlign = "start"; }
}
function ciz() {
  if (!paslar) return;
  const p = paslar[secili], r = Math.max(8, olcek * 1.0);
  saha(); if (isi) isiCiz(p);
  if (hayalet) p.hayalet_sav.forEach((q) => nokta(q[0], q[1], r, "rgba(51,224,240,0.35)", "rgba(51,224,240,0.9)"));
  p.gercek_sav.forEach((q) => nokta(q[0], q[1], r, "#ff5a4d", "#fff"));
  // pas oku (kalın; renk = gerçek savunmayla ihtimal)
  const [ax, ay] = p.pasor, [bx, by] = p.hedef, a = Math.atan2(py(by) - py(ay), px(bx) - px(ax)), c = renk(p.p.gercek);
  ctx.strokeStyle = "#0008"; ctx.lineWidth = 9; ctx.beginPath(); ctx.moveTo(px(ax), py(ay)); ctx.lineTo(px(bx), py(by)); ctx.stroke();
  ctx.strokeStyle = c; ctx.fillStyle = c; ctx.lineWidth = 6;
  ctx.beginPath(); ctx.moveTo(px(ax), py(ay)); ctx.lineTo(px(bx) - 14 * Math.cos(a), py(by) - 14 * Math.sin(a)); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(px(bx), py(by));
  ctx.lineTo(px(bx) - 24 * Math.cos(a - 0.4), py(by) - 24 * Math.sin(a - 0.4));
  ctx.lineTo(px(bx) - 24 * Math.cos(a + 0.4), py(by) - 24 * Math.sin(a + 0.4)); ctx.fill();
  p.hucum.forEach((q, i) => q && nokta(q[0], q[1], r, i === p.pasor_no ? "#ffd23f" : "#4a9bff", i === p.pasor_no || i === p.hedef_no ? "#fff" : "#0b140f", i === p.pasor_no ? "P" : i === p.hedef_no ? "A" : ""));
}
function panel() {
  const p = paslar[secili], d = p.p.gercek - p.p.hayalet, puan = Math.round(Math.abs(d) * 100);
  $("bilgi").textContent = `${p.hucum_takim} hücumda · ${p.donem}. devre, ${Math.floor(p.dakika)}. dakika · pas ${Math.round(p.uzunluk)} m`;
  $("pG").textContent = yuz(p.p.gercek); $("pH").textContent = yuz(p.p.hayalet);
  $("sonuc").textContent = puan < 2 ? "Gerçek savunma bu pasta tipik bir savunmayla hemen hemen aynıydı."
    : d < 0 ? `Gerçek savunma bu pası tipik bir savunmadan ${puan} puan daha zorlaştırdı.` : `Gerçek savunma bu pası tipik bir savunmadan ${puan} puan daha kolay bıraktı.`;
  const g = $("gercek"); g.textContent = p.basari ? "Gerçekte: ✓ başarılı pas" : "Gerçekte: ✗ başarısız pas"; g.className = p.basari ? "ok" : "yok";
  $("savunmasiz").textContent = `Savunmasız ihtimal: ${yuz(p.p.savunmasiz)}`;
  $("sayac").textContent = `${secili + 1} / ${paslar.length}`;
}
function sec(i) { secili = (i + paslar.length) % paslar.length; panel(); ciz(); }
function ac(id, durum) { $(id).classList.toggle("acik", durum); }

async function basla() {
  try {
    const r = await fetch(VERI_URL);
    if (!r.ok) throw new Error(`${VERI_URL} → HTTP ${r.status}`);
    veri = await r.json();
  } catch (e) { $("hata").textContent = "Veri yüklenemedi: " + e.message + " (sunucuyu proje kökünde başlatın: python -m http.server 8000)"; return; }
  paslar = SECKI.map((i) => veri.paslar[i]);
  paslar.forEach((p) => { p.isi_g = b64Coz(p.isi_gercek); });
  $("dipnot").textContent = `Model 115 bin pasla, maç bazlı çapraz doğrulamayla sınandı. Hayalet savunma, savunmasız ile gerçek savunma arasındaki tahmin farkının ~%${Math.round(veri.ozet.kapanan_bosluk * 100)}'ünü kapatıyor.`;
  boyutla(); sec(0);
}
$("bHayalet").onclick = () => { hayalet = !hayalet; ac("bHayalet", hayalet); ciz(); };
$("bIsi").onclick = () => { isi = !isi; ac("bIsi", isi); $("isiOlcek").style.display = isi ? "flex" : "none"; ciz(); };
$("bOnce").onclick = () => paslar && sec(secili - 1);
$("bSonra").onclick = () => paslar && sec(secili + 1);
window.addEventListener("resize", boyutla);
window.addEventListener("keydown", (e) => { if (!paslar) return; if (e.key === "ArrowRight") sec(secili + 1); else if (e.key === "ArrowLeft") sec(secili - 1); });
basla();
