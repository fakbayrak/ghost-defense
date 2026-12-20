// Hayalet savunma 3D maç görünümü: saha.js + stadyum.js + oyuncular.js; kameralar (yayın / oyuncu gözü / serbest) ve arayüz.
// Koordinat: veri (x, y) metre, sol alt orijin → sahne (x-52.5, yükseklik, 34-y); saha.js ve oyuncular.js ile aynı.
// Kamera/URL: ?veri=…&kare=<n>&kamera=yayin|goz|serbest&kalite=yuksek|dusuk&oyuncu=<0–21>&oynat=1
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { sahaKur } from "./saha.js";
import { stadyumKur } from "./stadyum.js";
import {
  oyuncularKur, oyuncularGuncelle, oyuncuNesne, oyuncuNo, oyuncuBul, savunmaSec, savunmaUzerinde,
  hayaletAc, hayaletHucumAc, baglantiAc, etiketAc, hucumEtiketAc, hucumBagAc, topKonum, egriOrnek, rolAd, hayaletHucumVar,
} from "./oyuncular.js";

const $ = (s) => document.querySelector(s);
const E = Object.fromEntries(["durum", "zaman", "saat", "fps", "oynat", "duyuru", "kartAd", "kartFark", "kart", "oyuncu", "hayaletAc", "bagAc", "etiketAc", "hucumAc", "hucumEtiketAc", "hucumBagAc", "baslik"].map((i) => [i, $("#" + i)])); // kare başına sorgu yok
const SX = (x) => x - 52.5, SZ = (y) => 34 - y;
const kenet = (x, a, b) => Math.min(Math.max(x, a), b);
const aciSar = (a) => Math.atan2(Math.sin(a), Math.cos(a));
const virgul = (x, n = 1) => x.toFixed(n).replace(".", ",");
const duz = (t) => t * t * (3 - 2 * t);
const AZALT = matchMedia("(prefers-reduced-motion: reduce)").matches;

const _q = new URLSearchParams(location.search); // ?yayinY=&yayinZ=&yayinBak= : yayın kamerası ayarı (deneme)
const GOZ_Y = 1.7, YAYIN_Y = +_q.get("yayinY") || 9, YAYIN_Z = +_q.get("yayinZ") || 48, YAYIN_BAK = +_q.get("yayinBak") || 0.85, GECIS_S = AZALT ? 0.001 : 0.9, BAKIS_SINIR = 1.75; // 100° baş dönüşü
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

// --- Top: ekose desen (12 beşgen) + yuvarlanma + yer gölgesi ---
function topDokusu() {
  const c = document.createElement("canvas"); c.width = 512; c.height = 256;
  const g = c.getContext("2d"); g.fillStyle = "#f4f4f2"; g.fillRect(0, 0, 512, 256); g.fillStyle = "#1b1d21";
  const f = (1 + Math.sqrt(5)) / 2, tepe = [];
  for (const a of [-1, 1]) for (const b of [-f, f]) tepe.push([0, a, b], [a, b, 0], [b, 0, a]); // ikosahedron köşeleri
  for (const [x, y, z] of tepe) {
    const L = Math.hypot(x, y, z), lon = Math.atan2(z, x), lat = Math.asin(y / L);
    for (const kay of [-1, 0, 1]) { // dikiş boyunca sarma
      const cx = ((lon / (2 * Math.PI) + 0.5) + kay) * 512, cy = (0.5 - lat / Math.PI) * 256, r = 17, rx = r / Math.max(Math.cos(lat), 0.35);
      g.beginPath();
      for (let i = 0; i < 5; i++) { const a = (i / 5) * 2 * Math.PI - Math.PI / 2; g.lineTo(cx + Math.cos(a) * rx, cy + Math.sin(a) * r); }
      g.fill();
    }
  }
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 4;
  return t;
}
const top = new THREE.Mesh(new THREE.SphereGeometry(0.11, 24, 16), new THREE.MeshStandardMaterial({ map: topDokusu(), roughness: 0.5, envMapIntensity: 0.6 }));
top.castShadow = true; sahne.add(top);
const topGolge = new THREE.Mesh(new THREE.CircleGeometry(0.2, 20), new THREE.MeshBasicMaterial({ color: 0x000000, transparent: true, opacity: 0.4, depthWrite: false }));
topGolge.rotation.x = -Math.PI / 2; topGolge.renderOrder = 1; sahne.add(topGolge);
// Seçili hücum oyuncusu halkası (savunmacılar için oyuncular.js halkası var).
const halka = new THREE.Mesh(new THREE.RingGeometry(0.5, 0.64, 40).rotateX(-Math.PI / 2), new THREE.MeshBasicMaterial({ color: 0xf2c14e, transparent: true, opacity: 0.95, depthWrite: false, side: THREE.DoubleSide }));
halka.renderOrder = 1; halka.visible = false; sahne.add(halka);

// --- Durum ---
let veri = null, kare = 0, oynuyor = false, hiz = 1, mod = "yayin", secili = 0, hazir = false, kurNo = 0;
const tt = new Array(6), ref = { pos: new THREE.Vector3(), quat: new THREE.Quaternion(), fov: 32, near: 0.3 };
const gecis = { t: 1, pos: new THREE.Vector3(), quat: new THREE.Quaternion(), fov: 32 };
const yy = { ilk: true, x: 0, z: 0, fov: 30 };
const gz = { ilk: true, e: new Array(4), prev: new THREE.Vector3(), vx: 0, vz: 0, heading: 0, yaw: 0, pitch: 0 };
let sonFov = 0, sonZ = -1, kaydirildi = false, ptrX = 0, ptrY = 0, ptrVar = false, hataMetni = "", kare6 = 0;
const _p = new THREE.Vector3(), _m = new THREE.Matrix4(), _up = new THREE.Vector3(0, 1, 0), _t = new THREE.Vector3();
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
  yy.ilk = true; gz.ilk = true;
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
  secili = (i + 22) % 22; gz.ilk = true;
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
function lookQuat(pos, hedef, out) { _m.lookAt(pos, hedef, _up); return out.setFromRotationMatrix(_m); }

// Yayın: ana tribün yüksekliğinden, topu (hız önceden okunarak) yumuşak izleyen pan + hafif zoom.
function yayinPozu(dt, t) {
  const hz = veri.hz, bx = SX(t[0]), bz = SZ(t[1]), vx = t[3] * hz, vz = -t[4] * hz;
  const ax = kenet(bx + vx * 0.6, -46, 46), az = kenet(bz + vz * 0.6, -30, 30);
  if (yy.ilk || Math.hypot(ax - yy.x, az - yy.z) > 40) { yy.x = ax; yy.z = az; yy.fov = 30; yy.ilk = false; }
  const k = 1 - Math.exp(-dt / 0.8);
  yy.x += (ax - yy.x) * k; yy.z += (az - yy.z) * k;
  yy.fov += (30 + Math.min(Math.hypot(vx, vz), 25) * 0.3 - yy.fov) * (1 - Math.exp(-dt / 1.2)); // hızlı top: hafif uzaklaş
  ref.pos.set(yy.x * 0.6, YAYIN_Y, YAYIN_Z);
  lookQuat(ref.pos, _t.set(yy.x, 0.5, yy.z * YAYIN_BAK), ref.quat);
  ref.fov = yy.fov; ref.near = 0.5;
  return true;
}

// Oyuncu gözü: göz hizası 1,7 m; baş yönü = yumuşatılmış hareket yönü, topa doğru ±100° dönebilir.
function gozPozu(dt, t) {
  const a = Math.floor(kare), b = Math.min(a + 1, veri.t.length - 1);
  if (!veri.maske[a][secili] || !veri.maske[b][secili]) return false;
  // gizle: seçili modeli saklar ve konumunu güncellemez → konum veriden, oyuncular.js ile aynı eğriyle
  const e = egriOrnek(veri.xy, 2 * secili, kare, 2, gz.e, (k) => veri.maske[k][secili]), p = _p.set(SX(e[0]), 0, SZ(e[1]));
  const bx = SX(t[0]), bz = SZ(t[1]), by = Math.max(t[2], 0.11);
  const dx = p.x - gz.prev.x, dz = p.z - gz.prev.z, adim = Math.hypot(dx, dz);
  const dBall = Math.hypot(bx - p.x, bz - p.z), topYon = Math.atan2(bx - p.x, bz - p.z);
  if (gz.ilk) { gz.heading = gz.yaw = dBall > 0.5 ? topYon : 0; gz.vx = gz.vz = 0; gz.pitch = -0.1; }
  else if (adim > 1e-5 && adim < 3 && dt > 1e-3) { // kare sıçramasında (kaydırma) hız tahmini yapılmaz; duraklatmada donuk
    const k = 1 - Math.exp(-dt / 0.25);
    gz.vx += (dx / dt - gz.vx) * k; gz.vz += (dz / dt - gz.vz) * k;
    const yon = Math.hypot(gz.vx, gz.vz) > 1.3 ? Math.atan2(gz.vx, gz.vz) : dBall > 1 ? topYon : gz.heading;
    gz.heading += aciSar(yon - gz.heading) * (1 - Math.exp(-dt / 0.3));
  }
  gz.prev.copy(p); gz.ilk = false;
  const bak = dBall > 0.8 ? gz.heading + kenet(aciSar(topYon - gz.heading), -BAKIS_SINIR, BAKIS_SINIR) : gz.yaw;
  gz.yaw += aciSar(bak - gz.yaw) * (1 - Math.exp(-dt / 0.18));
  gz.pitch += (dBall > 1 ? kenet(Math.atan2(by - GOZ_Y, dBall), -0.6, 0.3) : -0.3) * (1 - Math.exp(-dt / 0.2)) - gz.pitch * (1 - Math.exp(-dt / 0.2));
  const cp = Math.cos(gz.pitch), sy = Math.sin(gz.yaw), cy = Math.cos(gz.yaw);
  ref.pos.set(p.x + sy * 0.12, GOZ_Y, p.z + cy * 0.12);
  lookQuat(ref.pos, _t.set(ref.pos.x + sy * cp, GOZ_Y + Math.sin(gz.pitch), ref.pos.z + cy * cp), ref.quat);
  ref.fov = 78; ref.near = 0.1;
  return true;
}

function kameraGuncelle(dt) {
  if (!veri) return;
  if (mod === "serbest") { orbit.update(); return; }
  const t = topKonum(veri, kare, tt);
  if (!(mod === "yayin" ? yayinPozu(dt, t) : gozPozu(dt, t))) return;
  if (gecis.t < 1) { // yumuşak kamera geçişi
    gecis.t = Math.min(1, gecis.t + dt / GECIS_S);
    const k = duz(gecis.t);
    kamera.position.lerpVectors(gecis.pos, ref.pos, k); kamera.quaternion.slerpQuaternions(gecis.quat, ref.quat, k);
    kamera.fov = gecis.fov + (ref.fov - gecis.fov) * k;
  } else { kamera.position.copy(ref.pos); kamera.quaternion.copy(ref.quat); kamera.fov = ref.fov; }
  if (kamera.near !== ref.near || kamera.fov !== sonFov) { kamera.near = ref.near; kamera.updateProjectionMatrix(); }
  sonFov = kamera.fov;
}

function modAyarla(m, ilkKur = false) {
  const onceki = mod; mod = m;
  orbit.enabled = m === "serbest";
  if (m === "serbest") {
    if (ilkKur || onceki === "serbest") { kamera.position.set(0, 42, 78); kamera.lookAt(0, 0, 0); }
    kamera.fov = 45; kamera.near = 0.3; kamera.updateProjectionMatrix(); // yayın/göz kamerasından gelen fov (78°) ve near kalmasın
    const t = veri ? topKonum(veri, kare, tt) : [52.5, 34, 0];
    orbit.target.set(SX(t[0]), 0, SZ(t[1])); orbit.update();
  } else {
    gecis.pos.copy(kamera.position); gecis.quat.copy(kamera.quaternion); gecis.fov = kamera.fov;
    gecis.t = ilkKur ? 1 : 0; // ilk kurulumda geçiş yok
    if (m === "goz") gz.ilk = true;
  }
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
  const no = ++kurNo, m = mod, s = secili, f = kare, o = oynuyor;
  yaz("Kalite değiştiriliyor…"); hazir = false;
  try {
    if (!(await oyuncularKur(sahne, j, { kalite })) || no !== kurNo) return;
  } catch (err) { hazir = true; throw err; } // GLB yoksa eski oyuncular kalır, "değiştiriliyor" takılı kalmasın (kaliteAyarla mesajı yazar)
  hazir = true; araclariAyarla(j); katmanlariUygula(); oyuncuSec(s, true); kare = f; oynuyor = o; yy.ilk = true; gz.ilk = true; sonZ = -1; yaz("");
  if (m === "goz" || m === "yayin") { gecis.t = 1; }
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
E.hucumEtiketAc.onchange = (e) => hucumEtiketAc(e.target.checked);
E.hucumBagAc.onchange = (e) => hucumBagAc(e.target.checked);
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
    KeyK: () => modAyarla(kameralar[(kameralar.indexOf(mod) + 1) % 3]),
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
    if (!g?.visible || (mod === "goz" && i === secili)) continue;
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
function yukle(metin) {
  try {
    const j = JSON.parse(metin);
    dogrula(j);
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
      ogOpt.gizle = mod === "goz" ? secili : -1; ogOpt.anlik = kaydirildi; kaydirildi = false;
      oyuncularGuncelle(kare, oynuyor ? dt * hiz : 0.0001, ogOpt);
      if (ptrVar) ustundeGuncelle();
      const t = topKonum(veri, kare, tt), y = Math.max(t[2], 0.11);
      top.position.set(SX(t[0]), y, SZ(t[1]));
      topGolge.position.set(top.position.x, 0.03, top.position.z);
      topGolge.scale.setScalar(1 + Math.min(y, 6) * 0.15); topGolge.material.opacity = 0.4 / (1 + y * 0.5);
      if (oynuyor) { // yuvarlanma: dönüş ekseni = yukarı × hız
        const hx = t[3] * veri.hz, hz = -t[4] * veri.hz, v = Math.hypot(hx, hz);
        if (v > 0.05) top.rotateOnWorldAxis(_a.set(hz, 0, -hx).normalize(), (v * dt * hiz) / 0.11);
      }
      const g = secili < 11 && mod !== "goz" ? oyuncuNesne(secili) : null;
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
