// Maç modu: tam maçın canlı oyununu mutlak görünümde (gerçek oyun yönü, sabit takım rengi) oynatır.
// URL: ?mac=J03WOH → /outputs/mac3d/J03WOH.json + .bin  |  ?veri=<json url> (bin aynı adla yan yana)  |  &kamera=yayin|goz|serbest&kalite=yuksek|dusuk&kare=<n>&oynat=1
// Veri şeması: scripts/mac_aktar.py (meta JSON + Float32 LE ikili). Şema v2 (meta.surum 2): tam maç zaman çizgisi (ölü toplar dahil), canli [n], hayalet_hucum [n,P,2]; v1'de ikisi yok. Sahne/oyuncu/top/kamera modülleri segment sahnesiyle (main.js) ortak.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { sahaKur } from "./saha.js";
import { stadyumKur } from "./stadyum.js";
import { kameraKur, KAMERA_AD } from "./kamera.js";
import { topKur } from "./top.js";
import {
  oyuncularKur, oyuncularGuncelle, oyuncuNesne, oyuncuNo, oyuncuBul, numaralar, hayaletAc, baglantiAc, etiketAc, hayaletHucumAc, hucumBagAc, hucumEtiketAc, hayaletHucumVar, topKonum, egriOrnek, segAyni, rolAd,
} from "./oyuncular.js";

const $ = (s) => document.querySelector(s);
const E = Object.fromEntries(["durum", "izlek", "cizgi", "imlec", "saat", "fps", "oynat", "onceki", "sonraki", "duyuru", "kartAd", "kartAlt", "kart", "oyuncu", "hayaletAc", "bagAc", "etiketAc", "baslik", "perde", "ad0", "ad1", "olu", "hucumAc", "hucumBagAc", "atlaOlu", "atlaCip", "lgHucum", "lgNot"].map((i) => [i, $("#" + i)]));
const SX = (x) => x - 52.5, SZ = (y) => 34 - y;
const kenet = (x, a, b) => Math.min(Math.max(x, a), b);
const virgul = (x, n = 1) => x.toFixed(n).replace(".", ",");
const iki = (x) => String(Math.floor(x)).padStart(2, "0");
const AZALT = matchMedia("(prefers-reduced-motion: reduce)").matches;
const IKON = {
  oynat: '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M4 2.5v11l9.5-5.5z"/></svg>',
  durdur: '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M3.5 2.5h3v11h-3zM9.5 2.5h3v11h-3z"/></svg>',
};
const TAKIM_RENK = ["#e0546a", "#1fa5b8"]; // ev / deplasman (oyuncular.js RENK.hucum / savunma ile aynı)
const q = new URLSearchParams(location.search);
const yaz = (m) => { E.durum.textContent = m; };

// --- Renderer, sahne, kamera ---
const tuval = $("#sahne");
const renderer = new THREE.WebGLRenderer({ canvas: tuval, antialias: true, powerPreference: "high-performance" });
const sahne = new THREE.Scene();
sahne.background = new THREE.Color(0x0f1613);
const kamera = new THREE.PerspectiveCamera(32, 1, 0.3, 500);
const orbit = new OrbitControls(kamera, tuval);
orbit.maxPolarAngle = Math.PI / 2 - 0.02; orbit.enableDamping = true; orbit.enabled = false;
const kd = kameraKur(kamera, orbit);
let kalite = q.get("kalite") === "dusuk" ? "dusuk" : "yuksek";
const piksel = () => (kalite === "dusuk" ? 1 : Math.min(devicePixelRatio, 1.5));
renderer.setPixelRatio(piksel());
const saha = sahaKur(sahne, { kalite });
const stadyum = stadyumKur(sahne, { kalite, renderer });
const topNesne = topKur(sahne);
const halka = new THREE.Mesh(new THREE.RingGeometry(0.5, 0.64, 40).rotateX(-Math.PI / 2), new THREE.MeshBasicMaterial({ color: 0xf2c14e, transparent: true, opacity: 0.95, depthWrite: false, side: THREE.DoubleSide }));
halka.renderOrder = 1; halka.visible = false; sahne.add(halka);

// --- Durum ---
let meta = null, veri = null, segler = [], kare = 0, si = 0, oynuyor = false, hiz = 1, secili = 0, hazir = false, kurNo = 0;
let kaydirildi = false, sonZ = -1, sonSeg = -1, kare6 = 0, kaliteMesgul = false, oluSimdi = false, atlaOlu = false;
const tt = new Array(6), gze = new Array(4), gozKonum = { x: 0, z: 0 };

// --- Veri: meta JSON + ikili → oyuncular.js'in beklediği "veri" nesnesi ---
// Her alan tek Float32Array; kare satırları subarray görünümü (kopya yok, kare başına bellek ayırma yok).
function dogrula(m, buf) {
  if (!m || typeof m !== "object") throw new Error("meta JSON bir nesne değil");
  if (!(typeof m.hz === "number" && m.hz > 0 && Number.isFinite(m.hz))) throw new Error("hz sonlu ve pozitif olmalı");
  if (!Number.isInteger(m.n) || m.n < 2) throw new Error("n en az 2 olmalı");
  if (!Array.isArray(m.oyuncular) || m.oyuncular.length < 2 || m.oyuncular.some((o) => !o || (o.takim !== 0 && o.takim !== 1) || typeof o.rol !== "string")) throw new Error("oyuncular: takim 0|1 ve rol metin olmalı");
  if (!Array.isArray(m.segmentler) || !m.segmentler.length) throw new Error("segmentler boş");
  let onceki = 0;
  for (const s of m.segmentler) {
    if (!(Number.isInteger(s.bas) && Number.isInteger(s.son) && s.bas >= onceki && s.son > s.bas && s.son <= m.n) || (s.savunan !== 0 && s.savunan !== 1)) throw new Error(`segment ${s.no}: geçersiz aralık/savunan`);
    onceki = s.son;
  }
  const P = m.oyuncular.length, beklenen = { t: [m.n], period: [m.n], xy: [m.n, P, 2], top: [m.n, 3], hayalet: [m.n, P, 2], canli: [m.n], hayalet_hucum: [m.n, P, 2] };
  for (const [ad, sekil] of Object.entries(beklenen)) {
    const a = m.ikili?.[ad];
    if (!a) { if (["hayalet", "canli", "hayalet_hucum"].includes(ad)) continue; throw new Error(`ikili alan yok: ${ad}`); }
    if (!Number.isInteger(a.ofset) || a.ofset < 0 || !Array.isArray(a.sekil)) throw new Error(`${ad}: ofset/şekil geçersiz`);
    if (a.sekil.join() !== sekil.join()) throw new Error(`${ad} şekli ${a.sekil} ≠ ${sekil}`);
    if (a.ofset % 4 || a.ofset + 4 * sekil.reduce((x, y) => x * y, 1) > buf.byteLength) throw new Error(`${ad} ikili dosyada sığmıyor`);
  }
}
function uyarla(m, buf) {
  dogrula(m, buf);
  const n = m.n, P = m.oyuncular.length;
  const f32 = (ad) => (m.ikili[ad] ? new Float32Array(buf, m.ikili[ad].ofset, m.ikili[ad].sekil.reduce((x, y) => x * y, 1)) : null);
  const satir = (a, w) => { const r = new Array(n); for (let k = 0; k < n; k++) r[k] = a.subarray(k * w, (k + 1) * w); return r; };
  const xyA = f32("xy"), hayA = f32("hayalet"), topA = f32("top"), canliA = f32("canli"), hucA = f32("hayalet_hucum");
  for (let k = 3; k < topA.length; k++) if (Number.isNaN(topA[k])) topA[k] = topA[k - 3]; // top boşluğu: son geçerli değer
  for (let k = 0; k < 3; k++) if (Number.isNaN(topA[k])) topA[k] = [52.5, 34, 0][k];
  const maske = new Uint8Array(n * P), hm = hayA ? new Uint8Array(n * P) : null, hu = hucA ? new Uint8Array(n * P) : null, hucVar = new Uint8Array(P);
  const canli = canliA ? Uint8Array.from(canliA, (x) => (x > 0.5 ? 1 : 0)) : null; // v2: ölü karede hayalet ve üretilen hücum her zaman gizli
  const gecerli = (a, i) => !Number.isNaN(a[2 * i]) && !Number.isNaN(a[2 * i + 1]) ? 1 : 0;
  for (let k = 0; k < n; k++) for (let p = 0; p < P; p++) {
    const i = k * P + p, c = canli ? canli[k] : 1;
    maske[i] = gecerli(xyA, i);
    if (hm) hm[i] = c & gecerli(hayA, i);
    if (hu) { hu[i] = c & gecerli(hucA, i); hucVar[p] |= hu[i]; }
  }
  const segId = new Int32Array(n).fill(-1);
  m.segmentler.forEach((s, j) => segId.fill(j, s.bas, s.son));
  // oyuncular.js takım anahtarı "hucum" | "savunma" (renk kiti); maç modunda yalnız sabit takım rengi: 0 ev → "hucum" kiti, 1 deplasman → "savunma" kiti
  const oyuncular = m.oyuncular.map((o) => ({ ...o, takim: o.takim === 0 ? "hucum" : "savunma" }));
  const oto = numaralar(oyuncular); // forma numarası: takım içinde 1–99 ve çakışmasızsa veriden, değilse mevkiden
  const no = oyuncular.map((o, i) => o.no ?? oto[i]);
  for (const t of [0, 1]) {
    const ids = m.oyuncular.map((o, i) => (o.takim === t ? i : -1)).filter((i) => i >= 0);
    const gecerli = ids.every((i) => Number.isInteger(m.oyuncular[i].no) && m.oyuncular[i].no >= 1 && m.oyuncular[i].no <= 99) && new Set(ids.map((i) => m.oyuncular[i].no)).size === ids.length;
    if (!gecerli) for (const i of ids) no[i] = oto[i];
  }
  return {
    mac: m.mac, hz: m.hz, t: f32("t"), period: f32("period"), oyuncular, no,
    xy: satir(xyA, 2 * P), top: satir(topA, 3), maske: satir(maske, P), hayalet: hayA ? satir(hayA, 2 * P) : null, hayaletMaske: hm ? satir(hm, P) : null,
    hayaletGercek: Array.from({ length: P }, (_, i) => i), segId, canli, surekli: !!canli, hucumRenk: 0xffc83d, // altın: takım renginden bağımsız (hücum takımı ev de olabilir deplasman da)
   
    ...(hu && hucVar.includes(1) ? { hayalet_hucum: satir(hucA, 2 * P), hayalet_hucum_uretilen: satir(hu, P), hucumGercek: Array.from(hucVar.keys()).filter((p) => hucVar[p]) } : {}),
  };
}

async function yukleVeri(jsonUrl) {
  const r = await fetch(jsonUrl);
  if (!r.ok) throw new Error(`HTTP ${r.status} (${jsonUrl})`);
  const m = await r.json();
  const binUrl = jsonUrl.replace(/\.json(\?.*)?$/, ".bin$1");
  const rb = await fetch(binUrl);
  if (!rb.ok) throw new Error(`HTTP ${rb.status} (${binUrl})`);
  return [m, await rb.arrayBuffer()];
}

// --- Kurulum ---
async function kur(m, buf) {
  const no = ++kurNo;
  veri = null; hazir = false;
  const v = uyarla(m, buf);
  yaz("Oyuncular yükleniyor…");
  if (!(await oyuncularKur(sahne, v, { kalite })) || no !== kurNo) return;
  meta = m; veri = v; segler = m.segmentler; hazir = true; sonZ = sonSeg = -1;
  const ad = (t) => m.takimlar?.find((x) => x.takim === t)?.ad || (t ? "Deplasman" : "Ev");
  E.ad0.textContent = `Ev · ${ad(0)}`; E.ad1.textContent = `Deplasman · ${ad(1)}`;
  const dk = m.n / m.hz / 60;
  E.baslik.innerHTML = "";
  for (const t of [0, 1]) {
    const b = document.createElement("b"); b.textContent = ad(t); b.style.color = TAKIM_RENK[t];
    E.baslik.append(b, t ? "" : " – ");
  }
  const canliDk = segler.reduce((a, s) => a + s.son - s.bas, 0) / m.hz / 60;
  E.baslik.append(v.surekli
    ? ` · ${m.mac} · ${virgul(dk, 0)} dk maç (${virgul(canliDk, 0)} dk canlı) · ${segler.length} canlı segment · ${m.hz} Hz`
    : ` · ${m.mac} · ${virgul(dk, 0)} dk canlı oyun · ${segler.length} segment · ${m.hz} Hz`);
  E.lgNot.textContent = v.surekli ? "Oyun yönü gerçek. Tam maç oynatılır; zaman çizgisinde taramalı aralıklar ölü toptur, orada hayalet gösterilmez." : "Oyun yönü gerçek. Ölü toplar atlanır; yalnız canlı oyun oynatılır.";
  E.atlaCip.hidden = !v.surekli; E.atlaOlu.checked = atlaOlu = false; oluSimdi = false;
  E.cizgi.setAttribute("aria-valuemax", m.n - 1);
  izlekCiz();
  const sec = E.oyuncu; sec.replaceChildren();
  for (const t of [0, 1]) {
    const g = document.createElement("optgroup"); g.label = `${t ? "Deplasman" : "Ev"} · ${ad(t)}`;
    m.oyuncular.map((o, i) => i).filter((i) => m.oyuncular[i].takim === t).sort((a, b) => oyuncuNo(a) - oyuncuNo(b)).forEach((i) => {
      const o = new Option(`Nº ${oyuncuNo(i)} · ${rolAd(m.oyuncular[i].rol)}`, i); o.title = m.oyuncular[i].rol; g.append(o);
    });
    sec.append(g);
  }
  katmanDurum();
  atla(kenet(q.has("kare") ? +q.get("kare") || 0 : segler[0].bas, 0, m.n - 1));
  oynuyor = q.get("oynat") === "1"; oynatGuncelle();
  oyuncuSec(topaYakin(), true);
  kd.sifirla(); katmanlariUygula();
  modAyarla(q.get("kamera") === "goz" ? "goz" : q.get("kamera") === "serbest" ? "serbest" : "yayin", true);
  yaz("");
}
function katmanlariUygula() {
  hayaletAc(E.hayaletAc.checked); baglantiAc(E.bagAc.checked); etiketAc(E.etiketAc.checked);
  hayaletHucumAc(E.hucumAc.checked); hucumBagAc(E.hucumBagAc.checked); hucumEtiketAc(E.etiketAc.checked);
}
function katmanDurum() { // hayalet hücum: veride yoksa ya da düşük kalitede (figürler kurulmaz) kutular kapalı
  for (const e of [E.hayaletAc, E.bagAc, E.etiketAc]) e.disabled = !veri.hayalet;
  const hv = hayaletHucumVar();
  E.lgHucum.hidden = !veri.hayalet_hucum;
  for (const e of [E.hucumAc, E.hucumBagAc]) { e.disabled = !hv; e.parentElement.title = e.parentElement.title.replace(/ · .*$/, "") + (hv || !veri.hayalet_hucum ? "" : " · düşük kalitede kapalı"); }
  E.hucumAc.parentElement.hidden = E.hucumBagAc.parentElement.hidden = !veri.hayalet_hucum;
}

// Başlangıç oyuncusu: topa en yakın görünür oyuncu (kaleci hariç).
function topaYakin() {
  const t = topKonum(veri, kare, tt), a = Math.round(kare);
  let en = 0, d = Infinity;
  veri.oyuncular.forEach((o, i) => {
    if (!veri.maske[a][i] || o.rol === "TW" || o.rol === "GK") return;
    const m = Math.hypot(veri.xy[a][2 * i] - t[0], veri.xy[a][2 * i + 1] - t[1]);
    if (m < d) { d = m; en = i; }
  });
  return en;
}

// --- Zaman / segment ---
function segBul(f) { // f'yi içeren (yoksa sonraki) segment indeksi; ikili arama
  let a = 0, b = segler.length - 1;
  while (a < b) { const o = (a + b + 1) >> 1; if (segler[o].bas <= f) a = o; else b = o - 1; }
  return a;
}
const SON_PAY = 1e-3; // segmentin son karesine tam inmeyiz: ara değerin sağ komşusu hep aynı segmentte kalır
const oluMu = (f) => !!veri.canli && !veri.canli[kenet(Math.round(f), 0, meta.n - 1)];
const sonrakiBas = (f) => segler.findIndex((s) => s.bas > f); // f'den sonra başlayan ilk canlı segment (yoksa -1)
function atla(f) { // zaman çizgisinde / segment düğmelerinde: v1'de kareyi segment içine kenetler; v2'de tam zaman çizgisi (isteğe bağlı ölü atlama)
  if (veri.surekli) {
    kare = kenet(f, 0, meta.n - 1); si = segBul(kare); kaydirildi = true;
    if (atlaOlu && oluMu(kare)) { const j = sonrakiBas(kare); if (j >= 0) { si = j; kare = segler[j].bas; } else { kare = segler[si].son - 1 - SON_PAY; si = segBul(kare); } }
    return;
  }
  si = segBul(kenet(f, 0, meta.n - 1));
  const s = segler[si];
  kare = kenet(f, s.bas, Math.max(s.bas, s.son - 1 - SON_PAY)); kaydirildi = true;
}
function segGit(j) { if (j >= 0 && j < segler.length) { atla(segler[j].bas); if (!oynuyor) saat(); } }
function oncekiSeg() { segGit(kare - segler[si].bas > 2 * veri.hz ? si : si - 1); } // ölü topta si = önceki canlı segment: başına gider
const sonrakiSeg = () => segGit(kare < segler[si].bas ? si : si + 1);

let perdeVar = false;
function perdeGoster() { // segment kesmesi: figürler kaymaz, kısa solma
  if (AZALT || perdeVar) return;
  perdeVar = true;
  E.perde.style.transition = "none"; E.perde.style.opacity = "0.85";
  requestAnimationFrame(() => requestAnimationFrame(() => { E.perde.style.transition = "opacity .45s ease-out"; E.perde.style.opacity = "0"; perdeVar = false; }));
}
function ilerle(dt) {
  kare += dt * hiz * veri.hz;
  if (veri.surekli) {
    if (kare >= meta.n - 1) { kare = meta.n - 1; oynuyor = false; oynatGuncelle(); }
    si = segBul(kare);
    if (atlaOlu && oluMu(kare)) { // ölü topları atla: sonraki canlı segmentin başına (yoksa dur)
      const j = sonrakiBas(kare);
      if (j >= 0) { si = j; kare = segler[j].bas; kaydirildi = true; perdeGoster(); } else { oynuyor = false; oynatGuncelle(); }
    }
    return;
  }
  const s = segler[si];
  if (kare < s.son - 1) return;
  if (si + 1 < segler.length) { si++; kare = segler[si].bas; kaydirildi = true; perdeGoster(); }
  else { kare = Math.max(s.bas, s.son - 1 - SON_PAY); oynuyor = false; oynatGuncelle(); }
}

function saat() { // yalnız kare numarası değişince; metin ve imleç her çizimde yeniden yazılmaz
  const k = Math.round(kare);
  if (k === sonZ) return;
  sonZ = k;
  const a = Math.floor(kare), t = veri.t[a] + (kare - a) / veri.hz, s = segler[si];
  const olu = oluSimdi = oluMu(kare), seg = olu ? "ölü top" : `segment ${si + 1}/${segler.length}`;
  E.olu.hidden = !olu;
  E.saat.textContent = `${veri.period[a]}. yarı ${iki(t / 60)}:${iki(t % 60)} · ${seg}`;
  E.imlec.style.left = `${(kare / (meta.n - 1)) * 100}%`;
  E.cizgi.setAttribute("aria-valuenow", k);
  E.cizgi.setAttribute("aria-valuetext", `${veri.period[a]}. yarı ${iki(t / 60)}:${iki(t % 60)}, ${olu ? "ölü top" : `segment ${si + 1} / ${segler.length}`}`);
  const anahtar = olu ? -2 : si;
  if (anahtar !== sonSeg) {
    sonSeg = anahtar;
    E.duyuru.textContent = olu ? "Ölü top: hayalet gösterilmiyor" : `Segment ${si + 1} / ${segler.length}: ${TAD(1 - s.savunan)} hücumda, ${TAD(s.savunan)} savunmada`;
  }
}
const TAD = (t) => meta.takimlar?.find((x) => x.takim === t)?.ad || (t ? "Deplasman" : "Ev");

// Zaman çizgisi "biçme şeridi": canlı segmentler açık/koyu şerit dönüşümlü, üst kenar = savunan takım rengi (veri rengi),
// ölü top aralıkları tebeşir taramalı, devre ayracı tebeşir orta çizgi. Üstte 18 px etiket bandı.
function izlekCiz() {
  if (!meta) return;
  const c = E.izlek, d = Math.min(devicePixelRatio, 2), w = c.clientWidth, h = c.clientHeight;
  c.width = Math.round(w * d); c.height = Math.round(h * d);
  const g = c.getContext("2d"); g.scale(d, d); g.clearRect(0, 0, w, h);
  const X = (k) => (k / meta.n) * w, y0 = 18, bh = h - y0 - 1, TEBESIR = "#f3f0e6";
  g.fillStyle = "#10291b"; g.fillRect(0, y0, w, bh);
  if (veri?.surekli) { // ölü top: tebeşir tarama (canlı segmentler üstüne opak çizilir)
    g.save(); g.beginPath(); g.rect(0, y0, w, bh); g.clip();
    g.strokeStyle = "rgba(243,240,230,.14)"; g.lineWidth = 1; g.beginPath(); // soluk: baskın olan canlı biçme şeridi
    for (let x = -bh; x < w; x += 16) { g.moveTo(x, y0 + bh); g.lineTo(x + bh, y0); }
    g.stroke(); g.restore();
  }
  segler.forEach((s, j) => {
    const x = X(s.bas), sw = Math.max(X(s.son) - x, 1.5);
    g.fillStyle = j % 2 ? "#133823" : "#2a6a43"; g.fillRect(x, y0, sw, bh);
    g.fillStyle = TAKIM_RENK[s.savunan]; g.fillRect(x, y0, sw, 4);
  });
  g.strokeStyle = "rgba(243,240,230,.6)"; g.lineWidth = 1; g.strokeRect(0.5, y0 + 0.5, w - 1, bh - 1);
  g.font = '600 12px "Barlow Condensed", system-ui, sans-serif'; g.textBaseline = "top"; g.fillStyle = TEBESIR;
  const yaz = (k, per) => g.fillText(`${per}. YARI`, X(k) + 5, 2);
  let per = null;
  if (veri?.surekli) { for (let k = 0; k < meta.n; k++) if (veri.period[k] !== per) { if (per !== null) g.fillRect(Math.round(X(k)) - 1, 0, 2, h); yaz(k, veri.period[k]); per = veri.period[k]; } }
  else for (const s of segler) if (s.period !== per) {
    if (per !== null) g.fillRect(Math.round(X(s.bas)) - 1, 0, 2, h);
    yaz(s.bas, s.period); per = s.period;
  }
}

// --- Oyuncu seçimi ---
function oyuncuSec(i, sessiz = false) {
  const P = veri.oyuncular.length;
  secili = (i + P) % P; kd.gozSifirla();
  E.oyuncu.value = secili;
  kartGuncelle();
  if (!sessiz) E.duyuru.textContent = `Oyuncu Nº ${oyuncuNo(secili)} seçildi`;
}
let sonKart = "";
function kartGuncelle() {
  if (!veri) return;
  const o = veri.oyuncular[secili], ad = `Nº ${oyuncuNo(secili)} · ${rolAd(o.rol)}`;
  const alt = `${TAD(meta.oyuncular[secili].takim)}${!oluSimdi && segler[si].savunan === meta.oyuncular[secili].takim ? " · savunuyor" : ""}`;
  if (ad + alt === sonKart) return;
  sonKart = ad + alt; E.kartAd.textContent = ad; E.kartAlt.textContent = alt; E.kart.hidden = false;
}

// --- Kamera ---
function gozKonumu() { // seçili oyuncu gizlenir (modeli göz önünde olmasın): konum veriden, oyuncular.js ile aynı eğriyle
  const a = Math.floor(kare), b = Math.min(a + 1, meta.n - 1);
  if (!veri.maske[a][secili] || !veri.maske[b][secili]) return null;
  const e = egriOrnek(veri.xy, 2 * secili, kare, 2, gze, gecSecili);
  gozKonum.x = SX(e[0]); gozKonum.z = SZ(e[1]);
  return gozKonum;
}
const gecSecili = (k) => !!veri.maske[k][secili] && (veri.surekli || segAyni(k));
function modAyarla(m, ilkKur = false) {
  kd.modAyarla(m, ilkKur, veri ? topKonum(veri, kare, tt) : null);
  document.querySelectorAll("#kameralar button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.mod === m)));
  E.duyuru.textContent = ilkKur ? "" : `Kamera: ${KAMERA_AD[m]}`;
}

// --- Oynatma ---
function oynatGuncelle() {
  E.oynat.innerHTML = oynuyor ? IKON.durdur : IKON.oynat;
  E.oynat.setAttribute("aria-label", oynuyor ? "Durdur" : "Oynat");
}
function oynatDegistir() {
  if (!veri) return;
  const son = segler[segler.length - 1];
  if (!oynuyor && (veri.surekli ? kare >= meta.n - 1 : kare >= son.son - 1 - 2 * SON_PAY && si === segler.length - 1)) atla(0);
  oynuyor = !oynuyor; oynatGuncelle();
}
function hizAyarla(h) {
  hiz = h;
  document.querySelectorAll("#hizlar button").forEach((b) => b.setAttribute("aria-pressed", String(+b.dataset.hiz === h)));
}
async function kaliteAyarla(k) {
  if (kaliteMesgul || !veri) return; // yeniden kurulum sürerken yeni istek reddedilir
  kaliteMesgul = true;
  try {
    kalite = k;
    document.querySelectorAll("#kalite button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.kalite === k)));
    renderer.setPixelRatio(piksel()); boyutla();
    saha.kaliteAyarla(k); stadyum.kaliteAyarla(k);
    const u = new URL(location.href); u.searchParams.set("kalite", k); history.replaceState(null, "", u);
    fpsN = 0; fpsT = performance.now();
    const no = ++kurNo; yaz("Kalite değiştiriliyor…"); hazir = false;
    if (await oyuncularKur(sahne, veri, { kalite }) && no === kurNo) { hazir = true; katmanDurum(); katmanlariUygula(); kd.sifirla(); kd.gecisYok(); sonZ = -1; kaydirildi = true; }
    yaz("");
  } catch (err) { hazir = true; yaz(`Kalite değiştirilemedi: ${err.message}`); console.error(err); }
  finally { kaliteMesgul = false; }
}

// --- Girdiler ---
E.oynat.onclick = oynatDegistir; E.onceki.onclick = oncekiSeg; E.sonraki.onclick = sonrakiSeg;
$("#hizlar").onclick = (e) => e.target.dataset.hiz && hizAyarla(+e.target.dataset.hiz);
$("#kameralar").onclick = (e) => e.target.dataset.mod && modAyarla(e.target.dataset.mod);
$("#kalite").onclick = (e) => e.target.dataset.kalite && e.target.dataset.kalite !== kalite && kaliteAyarla(e.target.dataset.kalite);
E.oyuncu.onchange = (e) => hazir && oyuncuSec(+e.target.value);
E.hayaletAc.onchange = (e) => hayaletAc(e.target.checked);
E.bagAc.onchange = (e) => baglantiAc(e.target.checked);
E.etiketAc.onchange = (e) => { etiketAc(e.target.checked); hucumEtiketAc(e.target.checked); };
E.hucumAc.onchange = (e) => hayaletHucumAc(e.target.checked);
E.hucumBagAc.onchange = (e) => hucumBagAc(e.target.checked);
E.atlaOlu.onchange = (e) => { atlaOlu = e.target.checked; if (atlaOlu && veri?.surekli && oluMu(kare)) git(kare); };
const cevir = (e) => { if (!e.disabled) { e.checked = !e.checked; e.dispatchEvent(new Event("change")); } };
const git = (f) => { atla(f); saat(); };
// Zaman çizgisi: sürükleyerek atlama (işaretçi yakalanır; oynatma sürerken de çalışır)
let surukle = false;
const cizgiKare = (e) => { const r = E.cizgi.getBoundingClientRect(); return kenet((e.clientX - r.left) / r.width, 0, 1) * (meta.n - 1); };
E.cizgi.addEventListener("pointerdown", (e) => { if (!veri) return; surukle = true; E.cizgi.setPointerCapture(e.pointerId); git(cizgiKare(e)); });
E.cizgi.addEventListener("pointermove", (e) => { if (surukle) git(cizgiKare(e)); });
for (const o of ["pointerup", "pointercancel"]) E.cizgi.addEventListener(o, () => (surukle = false));
const kameralar = ["yayin", "goz", "serbest"];
addEventListener("keydown", (e) => {
  const h = e.target.tagName, tip = e.target.type;
  if (h === "SELECT" || (h === "INPUT" && !["range", "checkbox"].includes(tip))) return;
  if (e.repeat && !e.code.startsWith("Arrow")) return;
  if ((h === "BUTTON" || tip === "checkbox") && (e.code === "Space" || e.code === "Enter")) return; // kendi davranışı
  if (e.ctrlKey || e.metaKey || e.altKey || !veri) return;
  const bas = {
    Space: oynatDegistir, Home: () => git(0), End: () => git(meta.n - 1),
    ArrowRight: () => git(kare + 5 * veri.hz), ArrowLeft: () => git(kare - 5 * veri.hz),
    KeyN: sonrakiSeg, KeyP: oncekiSeg,
    Digit1: () => hizAyarla(0.5), Digit2: () => hizAyarla(1), Digit3: () => hizAyarla(2), Digit4: () => hizAyarla(4), Digit5: () => hizAyarla(8),
    KeyY: () => modAyarla("yayin"), KeyG: () => modAyarla("goz"), KeyS: () => modAyarla("serbest"),
    KeyK: () => modAyarla(kameralar[(kameralar.indexOf(kd.mod) + 1) % 3]),
    Period: () => oyuncuSec(secili + 1), Comma: () => oyuncuSec(secili - 1),
    KeyH: () => cevir(E.hayaletAc), KeyB: () => cevir(E.bagAc), KeyT: () => cevir(E.etiketAc),
    KeyU: () => cevir(E.hucumAc), KeyV: () => cevir(E.hucumBagAc), KeyO: () => veri.surekli && cevir(E.atlaOlu),
    KeyQ: () => kaliteAyarla(kalite === "yuksek" ? "dusuk" : "yuksek"),
  }[e.code];
  if (bas) { e.preventDefault(); bas(); }
});
// Tıkla: oyuncu seç (sürükleme tık sayılmaz). oyuncuBul: görünür oyuncuların görünmez silindirleri; yuva = oyuncu indeksi
const rc = new THREE.Raycaster(), nokta = new THREE.Vector2();
let basXY = null;
tuval.addEventListener("pointerdown", (e) => (basXY = [e.clientX, e.clientY]));
tuval.addEventListener("pointerup", (e) => {
  if (!hazir || !basXY || Math.hypot(e.clientX - basXY[0], e.clientY - basXY[1]) > 4) return;
  const r = tuval.getBoundingClientRect();
  nokta.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
  rc.setFromCamera(nokta, kamera);
  const i = oyuncuBul(rc);
  if (i >= 0) oyuncuSec(i);
});
new ResizeObserver(izlekCiz).observe(E.izlek);
document.fonts?.ready.then(izlekCiz); // Barlow yüklenince etiketler yeniden çizilir
const dok = $(".dok"); // lejant ve kart dokun üstünde durur: yükseklik CSS değişkeni
new ResizeObserver(() => document.documentElement.style.setProperty("--dok", `${dok.offsetHeight}px`)).observe(dok);

// --- Döngü ---
function boyutla() {
  const w = innerWidth, h = innerHeight;
  renderer.setSize(w, h, false); kamera.aspect = w / h; kamera.updateProjectionMatrix();
}
addEventListener("resize", boyutla); boyutla();
let onceki = performance.now(), fpsN = 0, fpsT = onceki, hataMetni = "", golgeSay = 0;
const ogOpt = { gizle: -1, kamera, anlik: false }; // her çizimde yeniden kullanılır (nesne ayırma yok)
renderer.shadowMap.autoUpdate = false;
renderer.setAnimationLoop((now) => {
  const dt = Math.min((now - onceki) / 1000, 0.1); onceki = now;
  try {
    if (hazir && veri) {
      if (oynuyor) ilerle(dt);
      ogOpt.gizle = kd.mod === "goz" ? secili : -1; ogOpt.anlik = kaydirildi; kaydirildi = false;
      oyuncularGuncelle(kare, oynuyor ? dt * hiz : 0.0001, ogOpt);
      const t = topKonum(veri, kare, tt);
      topNesne.guncelle(t, veri.hz, dt * hiz, oynuyor);
      const g = kd.mod !== "goz" ? oyuncuNesne(secili) : null;
      halka.visible = !!g?.visible; if (g) halka.position.set(g.position.x, 0.05, g.position.z);
      kd.guncelle(dt, t, veri.hz, kd.mod === "goz" ? gozKonumu() : null);
      saat();
      if ((++kare6 & 7) === 0) kartGuncelle();
    }
    if ((++golgeSay & 1) === 0) renderer.shadowMap.needsUpdate = true;
    renderer.render(sahne, kamera);
    fpsN++;
    if (now - fpsT > 1000) { E.fps.textContent = `${Math.round((fpsN * 1000) / (now - fpsT))} fps`; fpsN = 0; fpsT = now; window.__fps = E.fps.textContent; }
  } catch (err) { if (err.message !== hataMetni) { hataMetni = err.message; console.error(err); yaz(`Çizim hatası: ${err.message}`); } }
});
window.__mac = { kamera, orbit, sahne, renderer, kd, modAyarla, oyuncuSec, durum: () => ({ kare, si, oynuyor, hiz, secili, veri, meta }), atla: git };

// --- Açılış ---
document.querySelectorAll("#kalite button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.kalite === kalite)));
oynatGuncelle();
Promise.all([saha.hazir, stadyum.hazir]).catch(() => {});
const mac = q.get("mac"), url = q.get("veri") ?? (mac && /^[\w.-]+$/.test(mac) ? `/outputs/mac3d/${mac}.json` : null);
if (url) {
  yaz("Maç yükleniyor…");
  yukleVeri(url).then(([m, buf]) => kur(m, buf)).catch((err) => { console.error(err); yaz(`Maç açılamadı: ${err.message}`); });
} else yaz("Bir maç seçin: ?mac=J03WOH ya da ?veri=…/maç.json");
