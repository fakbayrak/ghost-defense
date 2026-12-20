// Tepki veren hücum: 2D taktik tahta (düz JS + Canvas 2D). Veri: scripts/tepki_aktar.py çıktısı (sahne3d JSON biçimi).
// Oyuncu sırası: xy/maske 0–10 hücum, 11–21 savunma; hayalet = 11 savunma yuvası; hayalet_hucum = 11 hücum yuvası.
const SEGMENTLER = [
  ["J03WOH 101", "/outputs/sahne3d/J03WOH_seg101_tepki.json"],
  ["J03WPY 77", "/outputs/sahne3d/J03WPY_seg77_tepki.json"],
  ["J03WQQ 71", "/outputs/sahne3d/J03WQQ_seg71_tepki.json"],
];
const AL = 105, EN = 68, KENAR = 3;              // saha (m) ve tuval kenar boşluğu (m)
const IZ_S = 1.0;                                 // iz uzunluğu (s)
const K = { gHucum: true, uHucum: true, hayalet: true, gSavunma: false, fark: true, iz: true };

const tuval = document.getElementById("tuval"), c = tuval.getContext("2d");
const $ = (id) => document.getElementById(id);
let V = null, saat = 0, oynuyor = false, hiz = 1, onceki = 0, olcek = 1;

// --- ara değer ---
function nokta(arr, tf, i) {                      // arr[kare][2*i], [2*i+1]; tf kesirli kare
  const n = arr.length, f = Math.min(Math.max(tf, 0), n - 1), a = Math.floor(f), b = Math.min(a + 1, n - 1), w = f - a;
  return [arr[a][2 * i] * (1 - w) + arr[b][2 * i] * w, arr[a][2 * i + 1] * (1 - w) + arr[b][2 * i + 1] * w];
}
const yakin = (tf, n) => Math.min(Math.max(Math.round(tf), 0), n - 1);

// --- çizim ---
const px = (x) => (x + KENAR) * olcek, py = (y) => (y + KENAR) * olcek;
function boyutla() {
  const w = tuval.clientWidth, dpr = window.devicePixelRatio || 1;
  olcek = w / (AL + 2 * KENAR);
  tuval.width = Math.round(w * dpr); tuval.height = Math.round((EN + 2 * KENAR) * olcek * dpr);
  tuval.style.height = (EN + 2 * KENAR) * olcek + "px";
  c.setTransform(dpr, 0, 0, dpr, 0, 0);
}
function saha() {
  c.fillStyle = "#14502b"; c.fillRect(0, 0, tuval.width, tuval.height);
  for (let i = 0; i < 10; i++) { c.fillStyle = i % 2 ? "#ffffff08" : "#00000010"; c.fillRect(px(i * AL / 10), py(0), AL / 10 * olcek, EN * olcek); }
  c.strokeStyle = "#ffffffd0"; c.lineWidth = Math.max(1.2, olcek * 0.12);
  const d = (x, y, w, h) => c.strokeRect(px(x), py(y), w * olcek, h * olcek);
  d(0, 0, AL, EN);
  c.beginPath(); c.moveTo(px(AL / 2), py(0)); c.lineTo(px(AL / 2), py(EN)); c.stroke();
  c.beginPath(); c.arc(px(AL / 2), py(EN / 2), 9.15 * olcek, 0, 7); c.stroke();
  for (const s of [0, 1]) {                       // ceza alanı, kale alanı, penaltı noktası, kale
    const x0 = s ? AL : 0, e = s ? -1 : 1;
    const dik = (x, y, w, h) => c.strokeRect(px(e > 0 ? x : x0 - x - w), py(y), w * olcek, h * olcek);
    dik(0, (EN - 40.32) / 2, 16.5, 40.32); dik(0, (EN - 18.32) / 2, 5.5, 18.32);
    c.beginPath(); c.arc(px(x0 + e * 11), py(EN / 2), 0.25 * olcek, 0, 7); c.fillStyle = "#ffffffd0"; c.fill();
    c.strokeRect(px(s ? AL : -2), py((EN - 7.32) / 2), 2 * olcek, 7.32 * olcek);
  }
  c.fillStyle = "#ffffff80"; c.font = `${Math.max(11, olcek * 1.1)}px "Segoe UI",sans-serif`; c.textAlign = "center";
  c.fillText("Hücum yönü  →", px(AL / 2), py(EN) + olcek * 2.2);
}
function daire(x, y, r, dolgu, kenar, kalin = 1.5) {
  c.beginPath(); c.arc(px(x), py(y), r * olcek, 0, 7);
  if (dolgu) { c.fillStyle = dolgu; c.fill(); }
  if (kenar) { c.strokeStyle = kenar; c.lineWidth = kalin; c.stroke(); }
}
function elmas(x, y, r, kenar) {
  c.beginPath(); const X = px(x), Y = py(y), R = r * olcek;
  c.moveTo(X, Y - R); c.lineTo(X + R, Y); c.lineTo(X, Y + R); c.lineTo(X - R, Y); c.closePath();
  c.fillStyle = "#ffffff30"; c.fill(); c.strokeStyle = kenar; c.lineWidth = 2; c.stroke();
}
function cizgi(a, b, renk, kesik) {
  c.beginPath(); c.setLineDash(kesik ? [4, 4] : []); c.moveTo(px(a[0]), py(a[1])); c.lineTo(px(b[0]), py(b[1]));
  c.strokeStyle = renk; c.lineWidth = 1.2; c.stroke(); c.setLineDash([]);
}
function iz(arr, tf, i, renk, ayrik = () => true) {   // son IZ_S saniye, parça başına solan opaklık
  const adim = 1, N = Math.round(IZ_S * V.hz);
  for (let k = N; k > 0; k -= adim) {
    const t1 = tf - k + adim, t0 = tf - k;
    if (t0 < 0) continue;
    if (!ayrik(t0) || !ayrik(t1)) continue;
    c.globalAlpha = 0.55 * (1 - k / N); cizgi(nokta(arr, t0, i), nokta(arr, t1, i), renk, false);
  }
  c.globalAlpha = 1;
}

function ciz() {
  if (!V) return;
  const n = V.t.length, tf = Math.min(saat * V.hz, n - 1);
  saha();
  const xy = V.xy, m = V.maske, hh = V.hayalet_hucum, uret = V.hayalet_hucum_uretilen, ya = yakin(tf, n);
  const gec = (i) => m[ya][i] === 1;              // gerçek oyuncu bu karede izleniyor mu
  const uretildi = (i) => gec(i) && uret[ya][i] === 1;
  // gerçek hücum (soluk)
  if (K.gHucum) for (let i = 0; i < 11; i++) if (gec(i)) {
    if (K.iz) iz(xy, tf, i, "#ffffff55");
    const [x, y] = nokta(xy, tf, i); daire(x, y, 0.9, "#ffffff22", "#ffffff66", 1.2);
  }
  // gerçek savunma (isteğe bağlı)
  if (K.gSavunma) for (let i = 11; i < 22; i++) if (gec(i)) {
    if (K.iz) iz(xy, tf, i, "#ff7b7b66");
    const [x, y] = nokta(xy, tf, i); daire(x, y, 0.9, null, "#ff7b7bcc", 1.8);
  }
  // fark çizgileri
  if (K.fark) {
    for (let i = 0; i < 11; i++) if (uretildi(i)) cizgi(nokta(xy, tf, i), nokta(hh, tf, i), "#f5c54299", true);
    for (let i = 0; i < 11; i++) if (gec(11 + i)) cizgi(nokta(xy, tf, 11 + i), nokta(V.hayalet, tf, i), "#22d3ee77", true);
  }
  // hayalet savunma
  if (K.hayalet) for (let i = 0; i < 11; i++) {
    if (K.iz) iz(V.hayalet, tf, i, "#22d3ee");
    const [x, y] = nokta(V.hayalet, tf, i); daire(x, y, 1.0, "#22d3ee66", "#22d3ee", 1.8);
  }
  // üretilen hücum (altın); üretilmeyen / topa sahip: gerçek konumda elmas
  if (K.uHucum) for (let i = 0; i < 11; i++) if (gec(i)) {
    const [x, y] = nokta(hh, tf, i);
    if (uretildi(i)) {
      if (K.iz) iz(hh, tf, i, "#f5c542", (t) => uret[yakin(t, n)][i] === 1);
      daire(x, y, 1.0, "#f5c542cc", "#fff3c4", 1.5);
    } else elmas(x, y, 1.15, "#ffffff");
  }
  // top
  if (K.iz) {
    const N = Math.round(IZ_S * V.hz);
    for (let k = N; k > 0; k--) if (tf - k >= 0) {
      c.globalAlpha = 0.6 * (1 - k / N); cizgi(nokta(V.top, tf - k, 0), nokta(V.top, tf - k + 1, 0), "#fff", false);
    }
    c.globalAlpha = 1;
  }
  const [bx, by] = nokta(V.top, tf, 0);
  daire(bx, by, 0.55, "#ffffff", "#000000aa", 1.2);
  // arayüz
  $("zaman").value = Math.round(1000 * tf / Math.max(n - 1, 1));
  const tom = (n - 1) / V.hz, f = (v) => v.toFixed(1).replace(".", ",");
  $("saat").textContent = `${f(Math.min(saat, tom))} / ${f(tom)} s`;
}

// --- oynatma ---
function dongu(ts) {
  if (oynuyor && V) {
    saat += Math.min((ts - onceki) / 1000, 0.1) * hiz;
    const tom = (V.t.length - 1) / V.hz;
    if (saat >= tom) { saat = tom; oynat(false); }
  }
  onceki = ts; ciz(); requestAnimationFrame(dongu);
}
function oynat(ac) {
  if (ac && V && saat >= (V.t.length - 1) / V.hz - 1e-6) saat = 0;
  oynuyor = ac; $("oynat").textContent = ac ? "Duraklat" : "Oynat";
}

// --- veri ---
function hataGoster(s) { const e = $("hata"); e.textContent = s; e.style.display = s ? "block" : "none"; }
function dogrula(j) {
  const n = (j.t || []).length;
  if (!n || !j.hz) throw new Error("t/hz yok");
  for (const [a, w] of [["xy", 44], ["maske", 22], ["top", 3], ["hayalet", 22], ["hayalet_hucum", 22], ["hayalet_hucum_uretilen", 11]])
    if (!j[a] || j[a].length !== n || j[a][0].length !== w) throw new Error(`"${a}" alanı yok ya da biçimi yanlış (bu sayfa tepki dışa aktarımı ister: scripts/tepki_aktar.py)`);
}
async function yukle(url) {
  oynat(false); hataGoster("");
  try {
    const r = await fetch(url);
    if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
    const j = await r.json(); dogrula(j); V = j; saat = 0;
  } catch (e) { V = null; hataGoster("Veri yüklenemedi: " + e.message); c.clearRect(0, 0, tuval.width, tuval.height); return; }
  const u = new URL(location.href); u.searchParams.set("veri", url); history.replaceState(null, "", u);
}

// --- olaylar ---
const sec = $("segment"), q = new URLSearchParams(location.search).get("veri");
const liste = SEGMENTLER.slice();
if (q && !liste.some((s) => s[1] === q)) liste.unshift([q.split("/").pop(), q]);
for (const [ad, url] of liste) sec.add(new Option(ad, url));
sec.value = q || liste[0][1];
sec.onchange = () => { yukle(sec.value); sec.blur(); };
$("oynat").onclick = (e) => { oynat(!oynuyor); e.target.blur(); };
$("zaman").oninput = (e) => { if (V) saat = e.target.value / 1000 * (V.t.length - 1) / V.hz; };
document.querySelectorAll("[data-k]").forEach((e) => { e.onchange = () => { K[e.dataset.k] = e.checked; e.blur(); }; });
document.querySelectorAll("#hiz button").forEach((b) => {
  b.onclick = () => { hiz = +b.dataset.h; document.querySelectorAll("#hiz button").forEach((x) => x.classList.toggle("sec", x === b)); b.blur(); };
});
document.addEventListener("keydown", (e) => {
  if (e.code === "Space" && e.target.tagName !== "SELECT") { e.preventDefault(); oynat(!oynuyor); }
});
window.addEventListener("resize", boyutla);
boyutla(); yukle(sec.value); requestAnimationFrame(dongu);
