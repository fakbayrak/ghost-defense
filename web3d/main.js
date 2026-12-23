// Hayalet savunma 3D maç görünümü: saha.js + stadyum.js + oyuncular.js; kameralar (yayın / oyuncu gözü / serbest) ve arayüz.
// Koordinat: veri (x, y) metre, sol alt orijin → sahne (x-52.5, yükseklik, 34-y); saha.js ve oyuncular.js ile aynı.
// Kamera/URL: ?veri=…&kare=<n>&kamera=yayin|goz|serbest&kalite=yuksek|dusuk&oyuncu=<0–21>&oynat=1
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { sahaKur } from "./saha.js";
import { stadyumKur } from "./stadyum.js";
import { kameraKur } from "./kamera.js";
import { topKur } from "./top.js";
import {
  oyuncularKur, oyuncularGuncelle, oyuncuNesne, oyuncuNo, oyuncuBul, savunmaSec, savunmaUzerinde,
  hayaletAc, hayaletHucumAc, baglantiAc, etiketAc, hucumEtiketAc, hucumBagAc, topKonum, egriOrnek, rolAd, hayaletHucumVar,
} from "./oyuncular.js";

const $ = (s) => document.querySelector(s);
const E = Object.fromEntries(["durum", "zaman", "saat", "fps", "oynat", "duyuru", "kartAd", "kartFark", "kart", "oyuncu", "hayaletAc", "bagAc", "etiketAc", "hucumAc", "hucumEtiketAc", "hucumBagAc", "yumusatAc", "baslik"].map((i) => [i, $("#" + i)])); // kare başına sorgu yok
const SX = (x) => x - 52.5, SZ = (y) => 34 - y;
const kenet = (x, a, b) => Math.min(Math.max(x, a), b);
const virgul = (x, n = 1) => x.toFixed(n).replace(".", ",");
const IKON = {
  oynat: '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M4 2.5v11l9.5-5.5z"/></svg>',
  durdur: '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M3.5 2.5h3v11h-3zM9.5 2.5h3v11h-3z"/></svg>',
};
const q = new URLSearchParams(location.search);

// --- Renderer, sahne, kamera ---
const tuval = $("#sahne");
const renderer = new THREE.WebGLRenderer({ canvas: tuval, antialias: true, powerPreference: "high-performance" });
const sahne = new THREE.Scene();
sahne.background = new THREE.Color(0x0f1613);
const kamera = new THREE.PerspectiveCamera(32, 1, 0.3, 500);
const orbit = new OrbitControls(kamera, tuval);
orbit.maxPolarAngle = Math.PI / 2 - 0.02; orbit.enableDamping = true; orbit.enabled = false;

let kalite = q.get("kalite") === "dusuk" ? "dusuk" : "yuksek";
const piksel = () => (kalite === "dusuk" ? 1 : Math.min(devicePixelRatio, 1.5));
renderer.setPixelRatio(piksel());
const saha = sahaKur(sahne, { kalite });
const stadyum = stadyumKur(sahne, { kalite, renderer });

const topNesne = topKur(sahne);
// Seçili hücum oyuncusu halkası (savunmacılar için oyuncular.js halkası var).
const halka = new THREE.Mesh(new THREE.RingGeometry(0.5, 0.64, 40).rotateX(-Math.PI / 2), new THREE.MeshBasicMaterial({ color: 0xf2c14e, transparent: true, opacity: 0.95, depthWrite: false, side: THREE.DoubleSide }));
halka.renderOrder = 1; halka.visible = false; sahne.add(halka);

// --- Durum ---
let veri = null, kare = 0, oynuyor = false, hiz = 1, secili = 0, hazir = false, kurNo = 0;
const tt = new Array(6), gze = new Array(4), kd = kameraKur(kamera, orbit), gozKonum = { x: 0, z: 0 };
let sonZ = -1, kaydirildi = false, ptrX = 0, ptrY = 0, ptrVar = false, hataMetni = "", kare6 = 0;
const yaz = (m) => { E.durum.textContent = m; };

// --- Kurulum ---
async function kur(j) {
  const no = ++kurNo;
  yaz("Oyuncular yükleniyor…"); hazir = false;
  if (!(await oyuncularKur(sahne, j, { kalite })) || no !== kurNo) return;
  veri = j; hazir = true; sonZ = -1;
  const zaman = E.zaman; zaman.max = j.t.length - 1; zaman.value = 0;
  E.baslik.textContent = `${j.mac} · segment ${j.segment} · ${virgul((j.t.length - 1) / j.hz)} sn · ${j.hz} Hz`;
  araclariAyarla(j);
  const sec = E.oyuncu;
  const grup = (ad, ilk, son) => { // numaraya göre sıralı; kod ipucu (title) olarak kalır
    const g = document.createElement("optgroup"); g.label = ad;
    const idx = Array.from({ length: son - ilk }, (_, k) => ilk + k).sort((a, b) => oyuncuNo(a) - oyuncuNo(b));
    for (const i of idx) { const o = new Option(`Nº ${oyuncuNo(i)} · ${rolAd(j.oyuncular[i].rol)}`, i); o.title = j.oyuncular[i].rol; g.append(o); }
    return g;
  };
  sec.replaceChildren(grup("Hücum", 0, 11), grup("Savunma", 11, 22));
  kare = kenet(+q.get("kare") || 0, 0, j.t.length - 1); oynuyor = q.get("oynat") === "1"; oynatGuncelle();
  const sor = q.get("oyuncu");
  oyuncuSec(sor !== null && +sor >= 0 && +sor < 22 ? +sor : topaYakin(kare), true);
  kd.sifirla();
  katmanlariUygula();
  modAyarla(q.get("kamera") === "goz" ? "goz" : q.get("kamera") === "serbest" ? "serbest" : "yayin", true);
  yaz("");
}

// Katman kutuları: düşük kalitede hayalet hücum kurulmaz.
function araclariAyarla(j) {
  const ac = (e, var_, ipucu) => { e.disabled = !var_; if (ipucu !== undefined) e.parentElement.title = ipucu; };
  ac(E.hayaletAc, j.hayalet); ac(E.bagAc, j.hayalet); ac(E.etiketAc, j.hayalet);
  const hucum = !!(j.hayalet_hucum && j.hayalet_hucum_uretilen);
  ac(E.hucumAc, hucum && kalite === "yuksek", hucum && kalite !== "yuksek" ? "Hayalet hücum yalnız yüksek kalitede çizilir" : "Hayalet hücum (tepki veren hücum çıktısı olan dosyalarda)");
  E.yumusatAc.parentElement.style.display = j._ham ? "" : "none"; E.yumusatAc.disabled = !j._ham;
  if (j._ham) yumusatmaUygula(E.yumusatAc.checked);
  for (const e of [E.hucumEtiketAc, E.hucumBagAc]) { e.parentElement.style.display = hucum && kalite === "yuksek" ? "" : "none"; e.disabled = !(hucum && kalite === "yuksek"); }
}

// Başlangıç oyuncusu: topa en yakın hücum oyuncusu (kaleci hariç).
function topaYakin(f) {
  const t = topKonum(veri, f, tt), a = Math.round(f);
  let en = 1, d = Infinity;
  for (let i = 0; i < 11; i++) {
    if (!veri.maske[a][i] || veri.oyuncular[i].rol === "TW") continue;
    const m = Math.hypot(veri.xy[a][2 * i] - t[0], veri.xy[a][2 * i + 1] - t[1]);
    if (m < d) { d = m; en = i; }
  }
  return en;
}

function katmanlariUygula() {
  hayaletAc(E.hayaletAc.checked); baglantiAc(E.bagAc.checked);
  etiketAc(E.etiketAc.checked); hayaletHucumAc(E.hucumAc.checked);
  hucumEtiketAc(E.hucumEtiketAc.checked); hucumBagAc(E.hucumBagAc.checked);
}

// --- Oyuncu seçimi ---
let sonKart = "", sonDuyuru = "";
function oyuncuSec(i, sessiz = false) {
  secili = (i + 22) % 22; kd.gozSifirla();
  E.oyuncu.value = secili;
  savunmaSec(secili >= 11 ? secili - 11 : -1);
  kartGuncelle(true);
  if (!sessiz) E.duyuru.textContent = sonDuyuru = `${secili < 11 ? "Hücum" : "Savunma"} oyuncusu Nº ${oyuncuNo(secili)} seçildi`;
}
const _e1 = new Array(4), _e2 = new Array(4);
function farkMesafe(s) { // gerçek–hayalet yatay mesafe (m); iki konum da geçerli değilse null
  if (!veri.hayalet) return null;
  const a = Math.floor(kare), b = Math.min(a + 1, veri.t.length - 1);
  if (![a, b].every((k) => veri.maske[k][11 + s])) return null;
  const g = egriOrnek(veri.xy, 22 + 2 * s, kare, 2, _e1, (k) => veri.maske[k][11 + s]), h = egriOrnek(veri.hayalet, 2 * s, kare, 2, _e2, (k) => veri.maske[k][11 + s]);
  return Math.hypot(g[0] - h[0], g[1] - h[1]);
}
function kartGuncelle(zorla = false) {
  if (!veri) return;
  const o = veri.oyuncular[secili], ad = `Nº ${oyuncuNo(secili)} · ${rolAd(o.rol)}`;
  let alt = "hücum oyuncusu", fark = false;
  if (secili >= 11) {
    const m = farkMesafe(secili - 11), acik = E.hayaletAc.checked && m != null; // gizli (oyuncu gözü) modelde savunmaBilgi mesafesi boş: veriden
    alt = acik ? `hayalet farkı ${virgul(m)} m` : "hayalet kapalı";
    fark = acik;
  }
  const anahtar = ad + alt;
  if (anahtar === sonKart && !zorla) return;
  sonKart = anahtar;
  E.kartAd.textContent = ad;
  const s = E.kartFark; s.textContent = alt; s.className = fark ? "fark" : "";
  E.kart.hidden = false; E.kart.title = o.rol;
}

// --- Kamera ---
// Göz modunda seçili oyuncunun konumu veriden (gizle: model saklanır ve konumu güncellenmez), oyuncular.js ile aynı eğriyle.
function gozKonumu() {
  const a = Math.floor(kare), b = Math.min(a + 1, veri.t.length - 1);
  if (!veri.maske[a][secili] || !veri.maske[b][secili]) return null;
  const e = egriOrnek(veri.xy, 2 * secili, kare, 2, gze, (k) => veri.maske[k][secili]);
  gozKonum.x = SX(e[0]); gozKonum.z = SZ(e[1]);
  return gozKonum;
}
function kameraGuncelle(dt) {
  if (!veri) return;
  kd.guncelle(dt, topKonum(veri, kare, tt), veri.hz, kd.mod === "goz" ? gozKonumu() : null);
}

function modAyarla(m, ilkKur = false) {
  kd.modAyarla(m, ilkKur, veri ? topKonum(veri, kare, tt) : null);
  document.querySelectorAll("#kameralar button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.mod === m)));
  E.duyuru.textContent = ilkKur ? "" : `Kamera: ${{ yayin: "yayın", goz: "oyuncu gözü", serbest: "serbest" }[m]}`;
}

// --- Oynatma ---
function oynatGuncelle() {
  const b = E.oynat;
  b.innerHTML = oynuyor ? IKON.durdur : IKON.oynat;
  b.setAttribute("aria-label", oynuyor ? "Durdur" : "Oynat");
}
function oynatDegistir() {
  if (!veri) return;
  if (!oynuyor && kare >= veri.t.length - 1) kare = 0;
  oynuyor = !oynuyor; oynatGuncelle();
}
function hizAyarla(h) {
  hiz = h;
  document.querySelectorAll("#hizlar button").forEach((b) => b.setAttribute("aria-pressed", String(+b.dataset.hiz === h)));
}
function saat() { // yalnız kare numarası değişince (veri 10 Hz); metin ve kaydırıcı her çizimde yeniden yazılmaz
  const k = Math.round(kare);
  if (k === sonZ) return;
  sonZ = k; E.zaman.value = k;
  E.saat.textContent = `${virgul(kare / veri.hz)} / ${virgul((veri.t.length - 1) / veri.hz)} sn`;
}

let kaliteMesgul = false;
async function kaliteAyarla(k) {
  if (kaliteMesgul) return; // yeniden kurulum sürerken yeni istek reddedilir (art arda Q)
  kaliteMesgul = true;
  try {
    kalite = k;
    document.querySelectorAll("#kalite button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.kalite === k)));
    renderer.setPixelRatio(piksel()); boyutla();
    saha.kaliteAyarla(k); stadyum.kaliteAyarla(k);
    const u = new URL(location.href); u.searchParams.set("kalite", k); history.replaceState(null, "", u);
    fpsN = 0; fpsT = performance.now();
    if (veri) await kur2(veri);
  } catch (err) { yaz(`Kalite değiştirilemedi: ${err.message}`); console.error(err); }
  finally { kaliteMesgul = false; }
}
// Kalite değişince oyuncular yeniden kurulur (gölge/numara/hayalet efekti); kare, mod, seçim korunur.
async function kur2(j) {
  const no = ++kurNo, s = secili, f = kare, o = oynuyor;
  yaz("Kalite değiştiriliyor…"); hazir = false;
  try {
    if (!(await oyuncularKur(sahne, j, { kalite })) || no !== kurNo) return;
  } catch (err) { hazir = true; throw err; } // GLB yoksa eski oyuncular kalır, "değiştiriliyor" takılı kalmasın (kaliteAyarla mesajı yazar)
  hazir = true; araclariAyarla(j); katmanlariUygula(); oyuncuSec(s, true); kare = f; oynuyor = o; kd.sifirla(); sonZ = -1; yaz("");
  kd.gecisYok();
}

// --- Girdiler ---
E.oynat.onclick = oynatDegistir;
E.zaman.oninput = (e) => { kare = +e.target.value; kaydirildi = true; if (veri) saat(); };
$("#hizlar").onclick = (e) => e.target.dataset.hiz && hizAyarla(+e.target.dataset.hiz);
$("#kameralar").onclick = (e) => e.target.dataset.mod && modAyarla(e.target.dataset.mod);
$("#kalite").onclick = (e) => e.target.dataset.kalite && e.target.dataset.kalite !== kalite && kaliteAyarla(e.target.dataset.kalite).catch(console.error);
E.oyuncu.onchange = (e) => hazir && oyuncuSec(+e.target.value);
E.hayaletAc.onchange = (e) => { hayaletAc(e.target.checked); kartGuncelle(true); };
E.bagAc.onchange = (e) => baglantiAc(e.target.checked);
E.etiketAc.onchange = (e) => etiketAc(e.target.checked);
E.hucumAc.onchange = (e) => hayaletHucumAc(e.target.checked);
E.yumusatAc.onchange = (e) => yumusatmaUygula(e.target.checked);
E.hucumEtiketAc.onchange = (e) => hucumEtiketAc(e.target.checked);
E.hucumBagAc.onchange = (e) => hucumBagAc(e.target.checked);
const dok = $(".dok"); // lejant ve kart dokun üstünde durur: yükseklik CSS değişkeni
new ResizeObserver(() => document.documentElement.style.setProperty("--dok", `${dok.offsetHeight}px`)).observe(dok);
$("#dosya").onchange = async (e) => { const f = e.target.files[0]; if (f) yukle(await f.text()); };
const cevir = (id) => { const e = $(id); if (!e.disabled) { e.checked = !e.checked; e.dispatchEvent(new Event("change")); } };
const kameralar = ["yayin", "goz", "serbest"];
addEventListener("keydown", (e) => {
  const h = e.target.tagName, tip = e.target.type;
  if (h === "SELECT" || (h === "INPUT" && !["range", "checkbox"].includes(tip))) return;
  if (e.repeat) return; // basılı tutma: Q / K / Space vb. art arda tetiklenmesin
  if ((h === "BUTTON" || tip === "checkbox") && (e.code === "Space" || e.code === "Enter")) return; // kendi davranışı
  if (e.ctrlKey || e.metaKey || e.altKey || !veri) return;
  const bas = {
    Space: oynatDegistir, Home: () => { kare = 0; kaydirildi = true; },
    ArrowRight: () => { kare = Math.min(kare + veri.hz, veri.t.length - 1); kaydirildi = true; }, ArrowLeft: () => { kare = Math.max(kare - veri.hz, 0); kaydirildi = true; },
    Digit1: () => hizAyarla(0.5), Digit2: () => hizAyarla(1), Digit3: () => hizAyarla(2),
    KeyY: () => modAyarla("yayin"), KeyG: () => modAyarla("goz"), KeyS: () => modAyarla("serbest"),
    KeyK: () => modAyarla(kameralar[(kameralar.indexOf(kd.mod) + 1) % 3]),
    Period: () => oyuncuSec(secili + 1), Comma: () => oyuncuSec(secili - 1),
    KeyH: () => cevir("#hayaletAc"), KeyB: () => cevir("#bagAc"), KeyT: () => cevir("#etiketAc"),
    KeyQ: () => kaliteAyarla(kalite === "yuksek" ? "dusuk" : "yuksek").catch(console.error),
    Escape: () => { savunmaSec(-1); savunmaUzerinde(-1); },
  }[e.code];
  if (bas) { e.preventDefault(); bas(); saat(); }
});

// Işın: savunma yuvası (oyuncuBul) veya hücum oyuncusu (kapsül ekseni ≤ 0,45 m); ikisi de varsa kameraya yakın olan.
const rc = new THREE.Raycaster(), nokta = new THREE.Vector2(), _a = new THREE.Vector3(), _b = new THREE.Vector3(), _c = new THREE.Vector3(), _d = new THREE.Vector3();
function bul(x, y) {
  const r = tuval.getBoundingClientRect();
  nokta.set(((x - r.left) / r.width) * 2 - 1, -((y - r.top) / r.height) * 2 + 1);
  rc.setFromCamera(nokta, kamera);
  const s = oyuncuBul(rc);
  let hi = -1, en = Infinity;
  for (let i = 0; i < 11; i++) {
    const g = oyuncuNesne(i);
    if (!g?.visible || (kd.mod === "goz" && i === secili)) continue;
    _a.copy(g.position); _b.copy(g.position).y = 1.9;
    if (rc.ray.distanceSqToSegment(_a, _b, _c, _d) < 0.2 && rc.ray.origin.distanceTo(_c) < en) { en = rc.ray.origin.distanceTo(_c); hi = i; }
  }
  if (s >= 0 && hi >= 0) return oyuncuNesne(11 + s).position.distanceTo(kamera.position) < en ? 11 + s : hi;
  return s >= 0 ? 11 + s : hi;
}
let basXY = null, uzerinde = -1;
tuval.addEventListener("pointerdown", (e) => (basXY = [e.clientX, e.clientY]));
tuval.addEventListener("pointermove", (e) => { if (!e.buttons) { ptrX = e.clientX; ptrY = e.clientY; ptrVar = true; } }); // ışın çizim döngüsünde, kare başına en çok bir kez
function ustundeGuncelle() {
  ptrVar = false;
  const i = bul(ptrX, ptrY); tuval.style.cursor = i >= 0 ? "pointer" : "";
  const s = i >= 11 ? i - 11 : -1;
  if (s !== uzerinde) { uzerinde = s; savunmaUzerinde(s); }
}
tuval.addEventListener("pointerup", (e) => {
  if (!hazir || !basXY || Math.hypot(e.clientX - basXY[0], e.clientY - basXY[1]) > 4) return; // sürükleme tık sayılmaz
  const i = bul(e.clientX, e.clientY);
  if (i >= 0) oyuncuSec(i);
});

// Güven sınırı: kullanıcı rastgele JSON açabilir; uzunluklar t ile aynı, satır genişlikleri beklenen, değerler sonlu olmalı.
function dogrula(j) {
  if (!j || typeof j !== "object") throw new Error("JSON bir nesne değil");
  for (const a of ["xy", "t", "oyuncular", "top", "maske"]) if (!Array.isArray(j[a])) throw new Error(`beklenen alan yok: ${a}`);
  const n = j.t.length;
  if (n < 2) throw new Error("en az 2 kare gerekir");
  if (!(typeof j.hz === "number" && Number.isFinite(j.hz) && j.hz > 0)) throw new Error("hz sonlu ve pozitif bir sayı olmalı");
  if (j.oyuncular.length !== 22 || j.oyuncular.some((o) => !o || (o.takim !== "hucum" && o.takim !== "savunma") || typeof o.rol !== "string")) throw new Error("oyuncular: 22 kayıt, takım hucum|savunma, rol metin");
  const satir = (ad, genislik, sonlu) => {
    const d = j[ad];
    if (d == null) return;
    if (!Array.isArray(d) || d.length !== n) throw new Error(`${ad} uzunluğu (${d?.length}) t uzunluğuna (${n}) eşit değil`);
    for (let k = 0; k < n; k++) {
      const r = d[k];
      if (!r || r.length < genislik) throw new Error(`${ad}[${k}] en az ${genislik} değer içermeli`);
      if (sonlu) for (let m = 0; m < genislik; m++) if (!Number.isFinite(r[m])) throw new Error(`${ad}[${k}][${m}] sonlu bir sayı değil`);
    }
  };
  satir("xy", 44, true); satir("top", 3, true); satir("maske", 22, false);
  satir("hayalet", 22, true); satir("hayalet_hucum", 22, true); satir("hayalet_hucum_uretilen", 11, false);
  if (j.hayalet_hucum_uretilen && !j.hayalet_hucum) throw new Error("hayalet_hucum_uretilen var, hayalet_hucum yok");
}
// Video kaynaklı (GSR/TRT) konumlar kalibrasyon gürültüsüyle kareden kareye titriyor (ivme IDSSE'nin ~10 katı).
// Yalnız görüntü için sıfır fazlı Gauss yumuşatma; ölçümler ve dosyalar ham veriyle kalır.
const YUMUSAT_SIGMA_S = 0.2;
function yumusat(d, genislik, sigma) {
  const n = d.length, r = Math.ceil(3 * sigma), w = Array.from({ length: 2 * r + 1 }, (_, k) => Math.exp(-0.5 * ((k - r) / sigma) ** 2));
  const cikis = new Array(n);
  for (let k = 0; k < n; k++) {
    const satir = d[k].slice(); // fazladan sütunlar (varsa) aynen kalır
    for (let m = 0; m < genislik; m++) {
      let top = 0, ag = 0;
      for (let o = -r; o <= r; o++) { const i = k + o; if (i < 0 || i >= n) continue; top += w[o + r] * d[i][m]; ag += w[o + r]; } // uçlarda yeniden normalize
      satir[m] = top / ag;
    }
    cikis[k] = satir;
  }
  return cikis;
}
// Kimlik karışması / kalibrasyon atlaması kaynaklı sıçramalar Gauss ile yalnız yayılır: önce oyuncu adımını fiziksel üst hızla sınırla.
// İleri ve geri geçişin ortalaması: tek yönlü sınırlamanın gecikmesi simetrik dengelenir.
const OYUNCU_VMAX = 10; // m/s, elit sprint üst sınırı
function hizSinirla(d, oyuncuSayisi, vmax, hz) {
  const m = vmax / hz, n = d.length;
  const gec = (sira) => {
    const o = new Array(n); o[sira[0]] = d[sira[0]].slice();
    for (let s = 1; s < n; s++) {
      const k = sira[s], p = o[sira[s - 1]], r = d[k].slice();
      for (let i = 0; i < oyuncuSayisi; i++) {
        const dx = r[2 * i] - p[2 * i], dy = r[2 * i + 1] - p[2 * i + 1], L = Math.hypot(dx, dy);
        if (L > m) { r[2 * i] = p[2 * i] + (dx * m) / L; r[2 * i + 1] = p[2 * i + 1] + (dy * m) / L; }
      }
      o[k] = r;
    }
    return o;
  };
  const ileri = gec([...Array(n).keys()]), geri = gec([...Array(n).keys()].reverse());
  return ileri.map((r, k) => r.map((v, c) => (c < 2 * oyuncuSayisi ? (v + geri[k][c]) / 2 : v)));
}
function yumusatmaHazirla(j) {
  if (!(j.video || j.gsr)) return;
  const s = YUMUSAT_SIGMA_S * j.hz;
  j._ham = { xy: j.xy, top: j.top };
  j._yum = { xy: yumusat(hizSinirla(j.xy, 22, OYUNCU_VMAX, j.hz), 44, s), top: yumusat(j.top, 3, s) }; // top muaf: şut/pas gerçekten hızlı
}
function yumusatmaUygula(ac) {
  if (!veri?._ham) return;
  const k = ac ? veri._yum : veri._ham;
  veri.xy = k.xy; veri.top = k.top;
}
// Öz-denetim: sabit dizi değişmez, tek sıçrama yayılır ve toplam korunur.
console.assert(hizSinirla([[0, 0], [5, 0], [5, 0]], 1, 10, 10)[1][0] <= 1 + 1e-9 + 2.5 && hizSinirla([[0, 0], [0.5, 0]], 1, 10, 10)[1][0] === 0.5, "hizSinirla öz-denetimi");
console.assert(yumusat([[1], [1], [1]], 1, 1).every((r) => Math.abs(r[0] - 1) < 1e-12) && Math.abs(yumusat([[0], [0], [9], [0], [0]], 1, 1)[2][0] - 9) > 1, "yumusat öz-denetimi");
function yukle(metin) {
  try {
    const j = JSON.parse(metin);
    dogrula(j);
    yumusatmaHazirla(j);
    kur(j).catch((err) => yaz(`Sahne kurulamadı: ${err.message}`));
  } catch (err) { yaz(`Dosya okunamadı: ${err.message}`); }
}

// --- Döngü ---
function boyutla() {
  const w = innerWidth, h = innerHeight;
  renderer.setSize(w, h, false); kamera.aspect = w / h; kamera.updateProjectionMatrix();
}
addEventListener("resize", boyutla); boyutla();
let onceki = performance.now(), fpsN = 0, fpsT = onceki;
const ogOpt = { gizle: -1, kamera, anlik: false }; // her çizimde yeniden kullanılır (nesne ayırma yok)
renderer.shadowMap.autoUpdate = false; // gölge haritası 2 çizimde bir yenilenir (aşağıda needsUpdate)
let golgeSay = 0;
function hataBildir(err) {
  if (err.message === hataMetni) return; // aynı hata her karede yazılmasın
  hataMetni = err.message; console.error(err); yaz(`Çizim hatası: ${err.message}`);
}
renderer.setAnimationLoop((now) => {
  const dt = Math.min((now - onceki) / 1000, 0.1); onceki = now;
  try {
    if (hazir && veri) {
      if (oynuyor) {
        kare += dt * hiz * veri.hz;
        if (kare >= veri.t.length - 1) { kare = veri.t.length - 1; oynuyor = false; oynatGuncelle(); }
      }
      ogOpt.gizle = kd.mod === "goz" ? secili : -1; ogOpt.anlik = kaydirildi; kaydirildi = false;
      oyuncularGuncelle(kare, oynuyor ? dt * hiz : 0.0001, ogOpt);
      if (ptrVar) ustundeGuncelle();
      topNesne.guncelle(topKonum(veri, kare, tt), veri.hz, dt * hiz, oynuyor);
      const g = secili < 11 && kd.mod !== "goz" ? oyuncuNesne(secili) : null;
      halka.visible = !!g?.visible; if (g) halka.position.set(g.position.x, 0.05, g.position.z);
      kameraGuncelle(dt);
      saat();
      if ((++kare6 & 7) === 0) kartGuncelle(); // kart metni seyrek (yaklaşık 7 Hz); seçim değişince zorla yenilenir
    }
    if ((++golgeSay & 1) === 0) renderer.shadowMap.needsUpdate = true;
    renderer.render(sahne, kamera);
    fpsN++;
    if (now - fpsT > 1000) {
      E.fps.textContent = `${Math.round((fpsN * 1000) / (now - fpsT))} fps`; fpsN = 0; fpsT = now; window.__fps = E.fps.textContent;
    }
  } catch (err) { hataBildir(err); }
});
window.__d = { kamera, orbit, sahne, renderer, modAyarla, oyuncuSec, kur: () => veri, kareAyarla: (f) => (kare = f) };

// --- Açılış ---
document.querySelectorAll("#kalite button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.kalite === kalite)));
oynatGuncelle();
Promise.all([saha.hazir, stadyum.hazir]).catch(() => {});
const param = q.get("veri");
if (param) {
  yaz("Yükleniyor…");
  fetch(param).then((r) => { if (!r.ok) throw new Error(`HTTP ${r.status}`); return r.text(); }).then(yukle)
    .catch((err) => yaz(`Veri yüklenemedi (${param}): ${err.message}`));
} else yaz("Bir JSON dosyası seçin veya ?veri=… ile açın.");
