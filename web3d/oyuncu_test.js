// oyuncular.js denemesi: düz zemin, ?veri=…&kare=<n>&kam=yakin|genis&dusuk=1 · hayalet/gerçek savunmacıya tıkla = bağı vurgula
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { oyuncularKur, oyuncularGuncelle, hayaletAc, hayaletHucumAc, baglantiAc, etiketAc, savunmaSec, savunmaUzerinde, oyuncuBul, savunmaBilgi, topKonum, egriOrnek } from "./oyuncular.js";

const $ = (s) => document.querySelector(s), q = new URLSearchParams(location.search);
const renderer = new THREE.WebGLRenderer({ canvas: $("#sahne"), antialias: true });
const dusuk = !!q.get("dusuk");
renderer.setPixelRatio(dusuk ? 1 : Math.min(devicePixelRatio, 1.5));
renderer.shadowMap.enabled = !dusuk;
const sahne = new THREE.Scene();
sahne.background = new THREE.Color(0x0f1613);
const kamera = new THREE.PerspectiveCamera(50, 1, 0.1, 400);
const orbit = new OrbitControls(kamera, $("#sahne"));
orbit.enableDamping = true; orbit.maxPolarAngle = Math.PI / 2 - 0.02;
sahne.add(new THREE.HemisphereLight(0xdfeee6, 0x1a2a22, 1.6));
const gunes = new THREE.DirectionalLight(0xffffff, 2.2);
gunes.position.set(-30, 60, 40); gunes.castShadow = !dusuk;
Object.assign(gunes.shadow.camera, { left: -58, right: 58, top: 38, bottom: -38, near: 20, far: 110 }); // saha 105×68 + pay, ışık ekseninde sıkı
gunes.shadow.mapSize.set(1024, 1024);
sahne.add(gunes);
const zemin = new THREE.Mesh(new THREE.PlaneGeometry(125, 88), new THREE.MeshStandardMaterial({ color: 0x2b5a3a, roughness: 1 }));
zemin.rotation.x = -Math.PI / 2; zemin.receiveShadow = true; sahne.add(zemin);
const top = new THREE.Mesh(new THREE.SphereGeometry(0.11, 16, 12), new THREE.MeshStandardMaterial({ color: 0xffffff }));
sahne.add(top);

const tt = new Array(6);
let veri, kare = +q.get("kare") || 0, oynuyor = q.get("dur") !== "1", fpsN = 0, fpsT = performance.now(), hazir = false;
const yaz = (m) => ($("#baslik").textContent = m);

async function ac() {
  const r = await fetch(q.get("veri") || "/outputs/sahne3d/J03WOH_seg101.json");
  if (!r.ok) throw new Error(`veri HTTP ${r.status}`);
  veri = await r.json();
  await oyuncularKur(sahne, veri, { kalite: dusuk ? "dusuk" : "yuksek" });
  $("#zaman").max = veri.t.length - 1;
  yaz(`${veri.mac} · segment ${veri.segment} · ${veri.t.length} kare · 22 oyuncu${veri.hayalet ? " + hayalet" : ""}`);
  const tp = topKonum(veri, kare);
  const yakin = q.get("kam") !== "genis";
  kamera.position.set(tp[0] - 52.5 + (yakin ? 12 : 0), yakin ? 9 : 45, 34 - tp[1] + (yakin ? 18 : 55));
  orbit.target.set(tp[0] - 52.5, 1, 34 - tp[1]);
  hazir = true;
}
ac().catch((e) => yaz(`Hata: ${e.message}`));

$("#oynat").onclick = () => (oynuyor = !oynuyor);
$("#zaman").oninput = (e) => (kare = +e.target.value);
$("#hayaletAc").onchange = (e) => hayaletAc(e.target.checked);
$("#hucumAc").onchange = (e) => hayaletHucumAc(e.target.checked);
$("#bagAc").onchange = (e) => baglantiAc(e.target.checked);
$("#etiketAc").onchange = (e) => etiketAc(e.target.checked);
// hayalet / savunmacı seçimi: üzerine gel = geçici vurgu, tıkla = sabitle (sürükleme orbit'tir, tık sayılmaz)
const isin = new THREE.Raycaster(), p2 = new THREE.Vector2();
let basili = null, secili = -1;
const kanvas = $("#sahne");
const isinAt = (e) => { const r = kanvas.getBoundingClientRect(); p2.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1); isin.setFromCamera(p2, kamera); return oyuncuBul(isin); };
const bilgiYaz = (s) => { const b = s >= 0 && savunmaBilgi(s); const m = b ? `Nº ${b.no} · ${b.ad}${b.mesafe != null ? ` · hayalet farkı ${b.mesafe.toFixed(1).replace(".", ",")} m` : ""}` : ""; $("#bilgi").textContent = m; $("#bilgi").hidden = !m; };
kanvas.addEventListener("pointermove", (e) => { if (e.buttons || !hazir) return; const s = isinAt(e); savunmaUzerinde(s); kanvas.style.cursor = s >= 0 ? "pointer" : ""; if (secili < 0) bilgiYaz(s); });
kanvas.addEventListener("pointerdown", (e) => (basili = [e.clientX, e.clientY]));
kanvas.addEventListener("pointerup", (e) => {
  if (!basili || !hazir || Math.hypot(e.clientX - basili[0], e.clientY - basili[1]) > 4) return;
  const s = isinAt(e); secili = s === secili ? -1 : s; savunmaSec(secili); bilgiYaz(secili);
});
addEventListener("keydown", (e) => { if (e.key === "Escape") { secili = -1; savunmaSec(-1); bilgiYaz(-1); } });
$("#dusuk").onchange = () => { q.set("dusuk", $("#dusuk").checked ? "1" : ""); location.search = q.toString(); };
$("#dusuk").checked = !!q.get("dusuk");

function boyutla() { renderer.setSize(innerWidth, innerHeight, false); kamera.aspect = innerWidth / innerHeight; kamera.updateProjectionMatrix(); }
addEventListener("resize", boyutla); boyutla();
let onceki = performance.now();
renderer.setAnimationLoop((now) => {
  const dt = Math.min((now - onceki) / 1000, 0.1); onceki = now;
  if (hazir) {
    if (oynuyor) { kare += dt * veri.hz; if (kare >= veri.t.length - 1) kare = 0; $("#zaman").value = Math.round(kare); }
    oyuncularGuncelle(kare, oynuyor ? dt : 0.0001, { kamera });
    const t = topKonum(veri, kare, tt); // Catmull-Rom: oyuncularla aynı eğri
    top.position.set(t[0] - 52.5, t[2] + 0.11, 34 - t[1]);
    if (secili >= 0) bilgiYaz(secili);
  }
  orbit.update();
  renderer.render(sahne, kamera);
  fpsN++;
  if (now - fpsT > 1000) { $("#fps").textContent = `${Math.round((fpsN * 1000) / (now - fpsT))} fps`; fpsN = 0; fpsT = now; window.__fps = $("#fps").textContent; }
});
window.__d = { kamera, orbit, egriKontrol };

// Düzgünlük kontrolü: oyuncu konumu 60 Hz örneklenince ikinci fark (ivme, m/s²) — doğrusal ara değer vs Catmull-Rom.
// Sıçrama (komşu kareler arası >3 m) içeren oyuncular atlanır; `__d.egriKontrol()` konsoldan.
function egriKontrol() {
  const hz = veri.hz, dt = 1 / 60, n = veri.t.length, sonuc = { dogrusal: [], catmull: [] };
  const lin = (dizi, k, f) => { const a = Math.min(Math.floor(f), n - 1), b = Math.min(a + 1, n - 1), w = f - a; return [dizi[a][k] + w * (dizi[b][k] - dizi[a][k]), dizi[a][k + 1] + w * (dizi[b][k + 1] - dizi[a][k + 1])]; };
  for (let i = 0; i < 22; i++) {
    let atla = false; for (let a = 1; a < n; a++) if (veri.maske[a][i] && veri.maske[a - 1][i] && Math.hypot(veri.xy[a][2 * i] - veri.xy[a - 1][2 * i], veri.xy[a][2 * i + 1] - veri.xy[a - 1][2 * i + 1]) > 3) atla = true;
    if (atla || veri.maske.some((m) => !m[i])) continue;
    for (const [ad, fn] of [["dogrusal", (f) => lin(veri.xy, 2 * i, f)], ["catmull", (f) => egriOrnek(veri.xy, 2 * i, f, 2)]]) {
      const pts = []; for (let f = 0; f <= n - 1; f += hz * dt) pts.push(fn(f));
      const ac = []; for (let j = 1; j < pts.length - 1; j++) ac.push(Math.hypot(pts[j + 1][0] - 2 * pts[j][0] + pts[j - 1][0], pts[j + 1][1] - 2 * pts[j][1] + pts[j - 1][1]) / (dt * dt));
      sonuc[ad].push({ rms: Math.sqrt(ac.reduce((s, a) => s + a * a, 0) / ac.length), maks: Math.max(...ac) });
    }
  }
  const ort = (a, k) => +(a.reduce((s, x) => s + x[k], 0) / a.length).toFixed(2);
  return { oyuncuSayisi: sonuc.catmull.length, dogrusal: { rms: ort(sonuc.dogrusal, "rms"), maks: ort(sonuc.dogrusal, "maks") }, catmull: { rms: ort(sonuc.catmull, "rms"), maks: ort(sonuc.catmull, "maks") } };
} // deneme: konsoldan kamera ayarı
