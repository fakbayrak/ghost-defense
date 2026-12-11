import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const RENK = { hucum: 0xe0546a, savunma: 0x1fa5b8, hayalet: 0x8fd3e0 };
const GOZ_Y = 1.7;
const $ = (s) => document.querySelector(s);

// Koordinat: veri (x, y) metre, sol alt orijin → sahne (x-52.5, yükseklik, 34-y); 2D harita ile aynı yönelim.
const sx = (x) => x - 52.5, sz = (y) => 34 - y;

const tuval = $("#sahne");
const renderer = new THREE.WebGLRenderer({ canvas: tuval, antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
const sahne = new THREE.Scene();
sahne.background = new THREE.Color(0x0f1613);
sahne.fog = new THREE.Fog(0x0f1613, 120, 260);
const kamera = new THREE.PerspectiveCamera(55, 1, 0.1, 400);
kamera.position.set(0, 55, 70);
const orbit = new OrbitControls(kamera, tuval);
orbit.target.set(0, 0, 0);
orbit.maxPolarAngle = Math.PI / 2 - 0.02;
orbit.enableDamping = true;

sahne.add(new THREE.HemisphereLight(0xdfeee6, 0x1a2a22, 1.6));
const gunes = new THREE.DirectionalLight(0xffffff, 1.4);
gunes.position.set(-30, 60, 40);
sahne.add(gunes);

// --- Saha ---
const cim = new THREE.Mesh(new THREE.PlaneGeometry(125, 88), new THREE.MeshStandardMaterial({ color: 0x1f3a2d, roughness: 1 }));
cim.rotation.x = -Math.PI / 2;
cim.userData.zemin = true;
sahne.add(cim);
for (let i = 0; i < 10; i++) { // biçilmiş çim şeritleri
  const s = new THREE.Mesh(new THREE.PlaneGeometry(10.5, 68), new THREE.MeshStandardMaterial({ color: 0x24432f, roughness: 1 }));
  s.rotation.x = -Math.PI / 2; s.position.set(-52.5 + 10.5 * i + 5.25, 0.005, 0);
  if (i % 2) sahne.add(s);
}
(function cizgiler() {
  const p = [], seg = (a, b, c, d) => p.push(sx(a), 0.02, sz(b), sx(c), 0.02, sz(d));
  const dik = (x0, y0, x1, y1) => { seg(x0, y0, x1, y0); seg(x1, y0, x1, y1); seg(x1, y1, x0, y1); seg(x0, y1, x0, y0); };
  dik(0, 0, 105, 68); seg(52.5, 0, 52.5, 68);
  for (const t of [0, 1]) { // ceza sahası, kale alanı, kale
    const x = t ? 105 : 0, k = t ? -1 : 1;
    dik(x, 13.84, x + k * 16.5, 54.16); dik(x, 24.84, x + k * 5.5, 43.16); dik(x, 30.34, x - k * 2.4, 37.66);
  }
  const yay = (cx, cy, r, a0, a1) => { // 24 parçalı daire/yay
    for (let i = 0; i < 24; i++) {
      const u = a0 + (a1 - a0) * i / 24, v = a0 + (a1 - a0) * (i + 1) / 24;
      seg(cx + r * Math.cos(u), cy + r * Math.sin(u), cx + r * Math.cos(v), cy + r * Math.sin(v));
    }
  };
  yay(52.5, 34, 9.15, 0, 2 * Math.PI);
  const a = Math.acos(5.5 / 9.15);
  yay(11, 34, 9.15, -a, a); yay(94, 34, 9.15, Math.PI - a, Math.PI + a);
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(p, 3));
  sahne.add(new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color: 0xc7d5cc })));
})();

// --- Oyuncular, hayalet, top ---
const kapsul = new THREE.CapsuleGeometry(0.35, 1.1, 4, 12); // toplam boy 1,8 m
const malz = (renk, sey) => new THREE.MeshStandardMaterial({ color: renk, roughness: 0.55, transparent: sey, opacity: sey ? 0.4 : 1, depthWrite: !sey });
const mH = malz(RENK.hucum), mS = malz(RENK.savunma), mG = malz(RENK.hayalet, true);
const mSecili = new THREE.MeshStandardMaterial({ color: 0xf2c14e, emissive: 0x6a4d08, roughness: 0.5 });
const top = new THREE.Mesh(new THREE.SphereGeometry(0.3, 20, 14), new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.4 }));
sahne.add(top);
const golge = new THREE.Mesh(new THREE.CircleGeometry(0.22, 16), new THREE.MeshBasicMaterial({ color: 0x000000, transparent: true, opacity: 0.35 }));
golge.rotation.x = -Math.PI / 2; sahne.add(golge);

let veri = null, oyuncular = [], hayaletler = [], kare = 0, oynuyor = false, hiz = 1, mod = "orbit", secili = 0;
const durum = $("#durum");

function kur(j) {
  for (const m of [...oyuncular, ...hayaletler]) sahne.remove(m);
  veri = j;
  oyuncular = j.oyuncular.map((o, i) => {
    const m = new THREE.Mesh(kapsul, o.takim === "hucum" ? mH : mS);
    m.userData.i = i; sahne.add(m); return m;
  });
  hayaletler = j.hayalet ? Array.from({ length: 11 }, () => { const m = new THREE.Mesh(kapsul, mG); sahne.add(m); return m; }) : [];
  $("#hayaletAc").disabled = !j.hayalet;
  const zaman = $("#zaman"); zaman.max = j.t.length - 1; zaman.value = 0;
  const sec = $("#oyuncu");
  sec.replaceChildren(...j.oyuncular.map((o, i) => new Option(`${o.takim === "hucum" ? "Hücum" : "Savunma"} · ${o.rol} · ${o.id.slice(-4)}`, i)));
  secili = j.oyuncular.findIndex((o) => o.takim === "hucum");
  sec.value = secili;
  $("#baslik").textContent = `${j.mac} · segment ${j.segment} · ${j.t.length} kare · ${j.hz} Hz`;
  durum.textContent = "";
  const q = new URLSearchParams(location.search); // ?kare=<n>&kamera=goz: doğrudan bağlantı / ekran görüntüsü
  kare = Math.min(+q.get("kare") || 0, j.t.length - 1); oynuyor = false; oynatGuncelle();
  ilk = true; modAyarla(q.get("kamera") === "goz" ? "goz" : "orbit"); ilk = true; yerlestir(kare);
}

// Kesirli kareye göre doğrusal ara değer (10 Hz → ekran hızı), maske yoksa gizle.
function yerlestir(f) {
  const a = Math.floor(f), b = Math.min(a + 1, veri.t.length - 1), w = f - a;
  const xa = veri.xy[a], xb = veri.xy[b];
  for (let i = 0; i < 22; i++) {
    const m = oyuncular[i], var_ = veri.maske[a][i] && veri.maske[b][i];
    m.visible = !!var_ && !(mod === "goz" && i === secili);
    m.material = i === secili && mod === "orbit" ? mSecili : (veri.oyuncular[i].takim === "hucum" ? mH : mS);
    if (var_) m.position.set(sx(xa[2 * i] + w * (xb[2 * i] - xa[2 * i])), 0.9, sz(xa[2 * i + 1] + w * (xb[2 * i + 1] - xa[2 * i + 1])));
  }
  if (veri.hayalet) {
    const ga = veri.hayalet[a], gb = veri.hayalet[b], goster = $("#hayaletAc").checked;
    hayaletler.forEach((m, i) => {
      m.visible = goster && !!veri.maske[a][11 + i];
      m.position.set(sx(ga[2 * i] + w * (gb[2 * i] - ga[2 * i])), 0.9, sz(ga[2 * i + 1] + w * (gb[2 * i + 1] - ga[2 * i + 1])));
    });
  }
  const ta = veri.top[a], tb = veri.top[b], l = (k) => ta[k] + w * (tb[k] - ta[k]);
  top.position.set(sx(l(0)), l(2) + 0.3, sz(l(1)));
  golge.position.set(top.position.x, 0.03, top.position.z);
  saat(f);
}

function saat(f) {
  const hz = veri.hz, n = veri.t.length;
  $("#zaman").value = Math.round(f);
  $("#saat").textContent = `${(f / hz).toFixed(1).replace(".", ",")} / ${((n - 1) / hz).toFixed(1).replace(".", ",")} sn`;
}

// --- Kamera ---
let ilk = true;
const hedefPoz = new THREE.Vector3(), hedefBak = new THREE.Vector3(), bakis = new THREE.Vector3(0, 0, 0);
function kameraGuncelle(dt) {
  if (!veri) return;
  if (mod === "orbit") { orbit.update(); return; }
  const p = oyuncular[secili].position;
  hedefPoz.set(p.x, GOZ_Y, p.z);
  hedefBak.copy(top.position);
  if (hedefBak.distanceTo(hedefPoz) < 0.8) hedefBak.copy(bakis); // topun üstündeyken bakışı koru
  const k = ilk ? 1 : 1 - Math.exp(-dt * 6); // yumuşak geçiş / takip
  kamera.position.lerp(hedefPoz, k);
  bakis.lerp(hedefBak, ilk ? 1 : 1 - Math.exp(-dt * 8));
  kamera.lookAt(bakis);
  ilk = false;
}

function modAyarla(m) {
  mod = m; ilk = false;
  orbit.enabled = m === "orbit";
  if (m === "orbit") { // gözden çıkarken kamerayı yukarıdan bakışa geri taşı
    kamera.position.set(0, 55, 70); orbit.target.set(0, 0, 0); kamera.near = 0.1;
  } else bakis.copy(top.position);
  document.querySelectorAll("#kameralar button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.mod === m)));
  if (veri) yerlestir(kare);
}

function oyuncuDegistir(d) {
  if (!veri) return;
  secili = (secili + d + 22) % 22;
  $("#oyuncu").value = secili;
  if (veri) yerlestir(kare);
}

function oynatGuncelle() {
  const b = $("#oynat");
  b.textContent = oynuyor ? "❚❚" : "▶";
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

// --- Girdiler ---
$("#oynat").onclick = oynatDegistir;
$("#zaman").oninput = (e) => { kare = +e.target.value; if (veri) yerlestir(kare); };
$("#hizlar").onclick = (e) => e.target.dataset.hiz && hizAyarla(+e.target.dataset.hiz);
$("#kameralar").onclick = (e) => e.target.dataset.mod && modAyarla(e.target.dataset.mod);
$("#oyuncu").onchange = (e) => { secili = +e.target.value; if (veri) yerlestir(kare); };
$("#hayaletAc").onchange = () => veri && yerlestir(kare);
$("#dosya").onchange = async (e) => {
  const f = e.target.files[0];
  if (f) yukle(await f.text());
};
addEventListener("keydown", (e) => {
  if (["INPUT", "SELECT"].includes(e.target.tagName) && e.target.type !== "range" && e.target.type !== "checkbox") return;
  if (e.target.tagName === "BUTTON" && e.code === "Space") return; // düğmenin kendi davranışı
  const bas = {
    Space: oynatDegistir, KeyK: () => modAyarla(mod === "orbit" ? "goz" : "orbit"),
    Period: () => oyuncuDegistir(1), Comma: () => oyuncuDegistir(-1),
    Digit1: () => hizAyarla(0.5), Digit2: () => hizAyarla(1), Digit3: () => hizAyarla(2),
    KeyH: () => { const h = $("#hayaletAc"); if (!h.disabled) { h.checked = !h.checked; h.onchange(); } },
    ArrowRight: () => veri && (kare = Math.min(kare + veri.hz, veri.t.length - 1)),
    ArrowLeft: () => veri && (kare = Math.max(kare - veri.hz, 0)),
  }[e.code];
  if (bas && !e.ctrlKey && !e.metaKey && !e.altKey) { e.preventDefault(); bas(); if (veri) yerlestir(kare); }
});
// Sahnede oyuncuya tıklayınca seç (sürüklemeyi tıklamadan ayır).
let basXY = null;
tuval.addEventListener("pointerdown", (e) => (basXY = [e.clientX, e.clientY]));
tuval.addEventListener("pointerup", (e) => {
  if (!veri || !basXY || Math.hypot(e.clientX - basXY[0], e.clientY - basXY[1]) > 4) return;
  const r = tuval.getBoundingClientRect();
  const rc = new THREE.Raycaster();
  rc.setFromCamera(new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1), kamera);
  const v = rc.intersectObjects(oyuncular.filter((m) => m.visible))[0];
  if (v) { secili = v.object.userData.i; $("#oyuncu").value = secili; yerlestir(kare); }
});

function yukle(metin) {
  try {
    const j = JSON.parse(metin);
    if (!j.xy || !j.t || !j.oyuncular) throw new Error("beklenen alanlar yok (xy, t, oyuncular)");
    kur(j);
  } catch (err) { durum.textContent = `Dosya okunamadı: ${err.message}`; }
}

// --- Döngü ---
function boyutla() {
  const w = innerWidth, h = innerHeight;
  renderer.setSize(w, h, false); kamera.aspect = w / h; kamera.updateProjectionMatrix();
}
addEventListener("resize", boyutla); boyutla();
let onceki = performance.now();
renderer.setAnimationLoop((now) => {
  const dt = Math.min((now - onceki) / 1000, 0.1); onceki = now;
  if (veri) {
    if (oynuyor) {
      kare += dt * hiz * veri.hz;
      if (kare >= veri.t.length - 1) { kare = veri.t.length - 1; oynuyor = false; oynatGuncelle(); }
    }
    yerlestir(kare);
    kameraGuncelle(dt);
  }
  renderer.render(sahne, kamera);
});

const param = new URLSearchParams(location.search).get("veri");
if (param) {
  durum.textContent = "Yükleniyor…";
  fetch(param).then((r) => { if (!r.ok) throw new Error(`HTTP ${r.status}`); return r.text(); }).then(yukle)
    .catch((err) => (durum.textContent = `Veri yüklenemedi (${param}): ${err.message}`));
} else durum.textContent = "Bir JSON dosyası seçin veya ?veri=… ile açın.";
