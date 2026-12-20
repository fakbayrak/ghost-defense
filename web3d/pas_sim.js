// Canlı pas ihtimali simülasyonu. Düz JS + Canvas 2D; veri: outputs/pas_demo/sim_*.json (scripts/pas_sim_aktar.py).
"use strict";
const KLASOR = "/outputs/pas_demo/";
const SX = 105, SY = 68, KENAR = 24, ETIKET_SURE = 3.0;   // s: pas etiketinin ekranda kalma süresi
const $ = (id) => document.getElementById(id);
const tuval = $("tuval"), ctx = tuval.getContext("2d");
let an, t = 0, oynuyor = true, onceki = 0, olcek = 1, ox = 0, oy = 0;
const yuz = (p) => "%" + Math.round(p * 100);

function renk(p, a = 1) {
  const q = Math.min(1, Math.max(0, p));
  return `hsla(${q < 0.5 ? 110 * q : 55 + 85 * (q - 0.5) / 0.5},90%,55%,${a})`;
}
function boyutla() {
  const k = tuval.parentElement, dpr = window.devicePixelRatio || 1;
  tuval.width = k.clientWidth * dpr; tuval.height = k.clientHeight * dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  olcek = Math.max(1, Math.min((k.clientWidth - 2 * KENAR) / SX, (k.clientHeight - 2 * KENAR) / SY));
  ox = (k.clientWidth - SX * olcek) / 2; oy = (k.clientHeight - SY * olcek) / 2;
  ciz();
}
const px = (x) => ox + x * olcek, py = (y) => oy + (SY - y) * olcek;
const ara = (a, b, w) => [a[0] + (b[0] - a[0]) * w, a[1] + (b[1] - a[1]) * w];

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
function nokta(q, r, dolgu, cizgi) {
  ctx.beginPath(); ctx.arc(px(q[0]), py(q[1]), r, 0, 7); ctx.fillStyle = dolgu; ctx.fill();
  ctx.lineWidth = 2; ctx.strokeStyle = cizgi; ctx.stroke();
}
function etiket(x, y, s, renkli) {
  ctx.font = "bold 22px sans-serif"; const w = ctx.measureText(s).width + 14;
  ctx.fillStyle = "rgba(8,12,16,0.82)"; ctx.fillRect(x - w / 2, y - 16, w, 30);
  ctx.fillStyle = renkli; ctx.textAlign = "center"; ctx.fillText(s, x, y + 7); ctx.textAlign = "start";
}
function ciz() {
  if (!an) return;
  const F = an.kareler, f = Math.min(F.length - 2, Math.floor(t * an.hz)), w = t * an.hz - f, A = F[f], B = F[f + 1];
  const r = Math.max(8, olcek * 0.95);
  saha();
  const sav = A.sav.map((q, i) => ara(q, B.sav[i], w)), ark = A.ark.map((q, i) => ara(q, B.ark[i], w)), top = ara(A.top, B.top, w);
  sav.forEach((q) => nokta(q, r, "#ff5a4d", "#fff"));
  const tut = A.tutan, pasKare = an.pas_kare, pasT = pasKare / an.hz, atildi = t >= pasT;
  // pas çizgileri: topu tutandan her arkadaşa; renk ve yüzde = ihtimal (kare arası ara değer)
  if (tut >= 0 && A.p) {
    ark.forEach((q, j) => {
      if (j === tut) return;
      const p = B.tutan === tut && B.p ? A.p[j] + (B.p[j] - A.p[j]) * w : A.p[j];
      const gercek = j === an.hedef && !atildi;
      ctx.strokeStyle = renk(p, gercek ? 0.95 : 0.7); ctx.lineWidth = gercek ? 5 : 2.5;
      ctx.beginPath(); ctx.moveTo(px(ark[tut][0]), py(ark[tut][1])); ctx.lineTo(px(q[0]), py(q[1])); ctx.stroke();
      const m = ara(ark[tut], q, 0.55);
      ctx.font = "bold 17px sans-serif"; ctx.fillStyle = renk(p); ctx.textAlign = "center";
      ctx.fillStyle = "rgba(8,12,16,0.7)"; ctx.fillRect(px(m[0]) - 24, py(m[1]) - 12, 48, 22);
      ctx.fillStyle = renk(p); ctx.fillText(yuz(p), px(m[0]), py(m[1]) + 5); ctx.textAlign = "start";
    });
  }
  ark.forEach((q, i) => nokta(q, r, i === tut ? "#ffd23f" : "#4a9bff", i === tut ? "#fff" : "#0b140f"));
  nokta(top, Math.max(5, r * 0.5), "#fff", "#000");
  // gerçek pas atıldı: kalın ok + etiket
  if (atildi && t < pasT + ETIKET_SURE) {
    const a = F[pasKare].ark[an.pasor], b = ark[an.hedef];
    ctx.strokeStyle = renk(an.p_pas); ctx.lineWidth = 7; ctx.beginPath(); ctx.moveTo(px(a[0]), py(a[1])); ctx.lineTo(px(b[0]), py(b[1])); ctx.stroke();
    const kutu = `Pas atıldı: model ${yuz(an.p_pas)} dedi → ${an.basari ? "başarılı ✓" : "başarısız ✗"}`;
    etiket(tuval.clientWidth / 2, 36, kutu, an.basari ? "#4be08a" : "#ff5a4d");
    etiket(tuval.clientWidth / 2, 72, `tipik (hayalet) savunmayla ${yuz(an.p_tipik)}`, "#33e0f0");
  }
  const sn = Math.floor(t);
  const yazi = `${an.hucum_takim} hücumda · ${an.donem}. devre ~${Math.round(an.dakika)}. dk · ${sn} / ${Math.floor((F.length - 1) / an.hz)} sn`;
  ctx.font = "bold 20px sans-serif"; ctx.fillStyle = "rgba(8,12,16,0.8)"; ctx.fillRect(10, tuval.clientHeight - 40, ctx.measureText(yazi).width + 20, 30); ctx.fillStyle = "#c3cfdb"; ctx.fillText(yazi, 20, tuval.clientHeight - 18);
}
function dongu(ms) {
  const dt = Math.min(0.1, (ms - onceki) / 1000); onceki = ms;
  if (an && oynuyor) {
    t += dt; const son = (an.kareler.length - 2) / an.hz;
    if (t >= son) { t = son; oynuyor = false; $("bOynat").textContent = "▶ Oynat"; }
    ciz();
  }
  requestAnimationFrame(dongu);
}
async function yukle(dosya) {
  const r = await fetch(KLASOR + dosya);
  if (!r.ok) throw new Error(`${dosya} → HTTP ${r.status}`);
  an = await r.json(); t = 0; oynuyor = true; $("bOynat").textContent = "⏸ Duraklat"; ciz();
}
async function basla() {
  try {
    const r = await fetch(KLASOR + "sim_liste.json");
    if (!r.ok) throw new Error(`sim_liste.json → HTTP ${r.status}`);
    const liste = await r.json();
    $("secim").innerHTML = liste.map((l) => `<option value="${l.dosya}">${l.ad}</option>`).join("");
    const q = +new URLSearchParams(location.search).get("an");
    if (q) $("secim").selectedIndex = q - 1;
    await yukle($("secim").value);
    const ts = new URLSearchParams(location.search).get("t"); if (ts) { t = +ts; oynuyor = false; ciz(); }   // ?t=sn: sabit kare (sunum / test)
  } catch (e) { $("hata").textContent = "Veri yüklenemedi: " + e.message + " (sunucuyu proje kökünde başlatın)"; }
}
$("secim").onchange = () => yukle($("secim").value);
$("bOynat").onclick = () => { oynuyor = !oynuyor; $("bOynat").textContent = oynuyor ? "⏸ Duraklat" : "▶ Oynat"; };
$("bBas").onclick = () => { t = 0; oynuyor = true; $("bOynat").textContent = "⏸ Duraklat"; };
window.addEventListener("keydown", (e) => { if (e.key === " ") { e.preventDefault(); $("bOynat").click(); } });
window.addEventListener("resize", boyutla);
boyutla(); basla(); requestAnimationFrame(dongu);
