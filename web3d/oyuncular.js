// Rig'li oyuncular: oyuncu.glb (scripts/mixamo_glb.py) + hıza göre animasyon karışımı + hayalet malzemesi.
// Koordinat: veri (x, y) metre → sahne (x-52.5, yükseklik, 34-y); model +Z'ye bakar, yaw = atan2(dx, dz).
// API: await oyuncularKur(sahne, veri, {kalite, glb, lod}) → true | false (daha yeni bir kurulum başladıysa)
//      oyuncularGuncelle(kare, dt, {hayalet, hayaletHucum, gizle, kamera, anlik})   (anlik: kaydırma, yumuşatmayı sıfırla)
//      oyuncuNesne(i) · hayaletAc(b) · hayaletHucumAc(b) · oyuncularYokEt()
//      baglantiAc(b) · etiketAc(b) · savunmaSec(s) / savunmaUzerinde(s)  (s = savunma yuvası 0–10, -1 = yok)
//      oyuncuBul(raycaster) → yuva | -1 · savunmaBilgi(s) → {no, rol, ad, mesafe} · oyuncuNo(i) · ROL_NO · ROL_AD · rolAd(kod) · numaralar(oyuncular)
//      egriOrnek(dizi, k, f, c, out, gecerli) / topKonum(veri, f, out): Catmull-Rom konum + türev (birim/kare)
// Hayalet i ↔ veri.oyuncular[11 + i] (sahne3d_aktar.py: ikisi de şablon yuva sırası).
// Maç modu (mac.js, P oyuncu): veri.hayaletGercek = hayalet i'nin gerçek oyuncu indeksi, veri.hayaletMaske[kare][i] = hayalet var mı,
// veri.no = forma numaraları, veri.hucumRenk = üretilen hücum figür rengi (varsayılan açık pembe), veri.hucumGercek = hayalet hücum j ↔ gerçek oyuncu, veri.segId[kare] = segment kimliği (hayalet ara değeri segment sınırını geçmez; veri.surekli = oyuncu/top ara değeri geçer, ölü top). Yoksa yukarıdaki 22 oyunculu düzen.
import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import * as SkeletonUtils from "three/addons/utils/SkeletonUtils.js";

const RENK = { hucum: 0xe0546a, savunma: 0x1fa5b8, hayalet: 0x8fd3e0, hayaletHucum: 0xf0a8b4, altin: 0xffc83d }; // main.js ile aynı palet
const KALECI = { hucum: 0xf29e2e, savunma: 0x7a5cd6 };
const BAG_H = { yakin: new THREE.Color(0xffe9a8), uzak: new THREE.Color(0xffb400) }; // hücum bağı: altın tonlu
const BAG = { yakin: new THREE.Color(0x8fd3e0), uzak: new THREE.Color(0xffa24a) }; // gerçek–hayalet farkı: yakın silik/soğuk, uzak belirgin/sıcak
// Klibin doğal hızı (m/s): jog/geri/yan Hips kök hareketinden ölçüldü (scripts/mixamo_glb.py çıktısı); walk/run/sprint
// In Place olduğundan adım döngüsü süresinden tahmin (shortcut: ±%15, ayak kayması buradan; ölçüm gerekirse klip başına ayak izi).
const HIZ = { walk: 1.4, jog: 2.4, run: 5.0, sprint: 7.5, jog_back: 2.1, strafe_l: 2.7, strafe_r: 2.2, gk_side: 2.1 };
const TS = { walk: [0.6, 1.4], jog: [0.7, 1.8], run: [0.8, 1.4], sprint: [0.8, 1.3], jog_back: [0.6, 1.6], strafe_l: [0.6, 1.6], strafe_r: [0.6, 1.6], gk_side: [0.6, 1.6] };
const BAKAR = new Set(["idle", "gk_idle", "jog_back", "strafe_l", "strafe_r", "gk_side"]); // gövde topa dönük kalan klipler
const MIN_DURUM = 0.3; // bir klipte en az bu kadar sn kal (gidip gelme titremesini keser)
const ESIK = [0.5, 2, 4.5, 6.5]; // idle | walk | jog | run | sprint
const SEYIR = ["walk", "jog", "run", "sprint", "jog_back", "strafe_l", "strafe_r"]; // adım fazı eşlenebilen klipler
const FADE = 0.25, SX = (x) => x - 52.5, SZ = (y) => 34 - y;
const A_YAN = 1.13, A_GERI = 2.0, A_MARJ = 0.2; // 65°, 115°
const V_YAVAS = 1.0; // altında yön dondurulur / topa yavaşça çevrilir (m/s)

// Mevkiye göre klasik forma numarası (DFL + PFF kodları). Takım içinde çakışırsa en yakın boş numara (eşitlikte küçük).
export const ROL_NO = {
  TW: 1, GK: 1,
  RV: 2, RB: 2, RWB: 2, LV: 3, LB: 3, LWB: 3,
  IVR: 4, IVZ: 4, RCB: 4, MCB: 4, IVL: 5, LCB: 5,
  DMZ: 6, DMR: 6, DRM: 6, ZD: 6, DM: 6, DML: 8, DLM: 8, ZM: 8, CM: 8, HR: 8,
  RM: 7, ORM: 7, RA: 7, RW: 7, LM: 11, OLM: 11, LA: 11, LW: 11,
  ZO: 10, AM: 10, HL: 10, STZ: 9, HST: 9, STR: 9, CF: 9, STL: 10,
};
export function numaralar(oyuncular) {
  const dolu = { hucum: new Set(), savunma: new Set() }, no = oyuncular.map(() => 0);
  const hedef = (o) => ROL_NO[o.rol] ?? 8; // bilinmeyen rol → orta saha
  oyuncular.forEach((o, i) => { if (!dolu[o.takim].has(hedef(o))) { dolu[o.takim].add(hedef(o)); no[i] = hedef(o); } });
  oyuncular.forEach((o, i) => { // çakışanlar: en yakın boş numara
    for (let d = 1; d < 99 && !no[i]; d++) for (const c of [hedef(o) - d, hedef(o) + d]) {
      if (!no[i] && c >= 1 && c <= 99 && !dolu[o.takim].has(c)) { dolu[o.takim].add(c); no[i] = c; }
    }
  });
  return no;
}

// Türkçe mevki adı (DFL + PFF kodları); bilinmeyen kod kendisi olarak döner.
export const ROL_AD = {
  TW: "Kaleci", GK: "Kaleci",
  RV: "Sağ bek", RB: "Sağ bek", RWB: "Sağ kanat bek", LV: "Sol bek", LB: "Sol bek", LWB: "Sol kanat bek",
  IVR: "Sağ stoper", RCB: "Sağ stoper", IVL: "Sol stoper", LCB: "Sol stoper", IVZ: "Stoper", MCB: "Stoper",
  DMZ: "Ön libero", ZD: "Ön libero", DM: "Ön libero", DMR: "Sağ ön libero", DRM: "Sağ ön libero", DML: "Sol ön libero", DLM: "Sol ön libero",
  ZM: "Merkez orta saha", CM: "Merkez orta saha", RM: "Sağ orta saha", ORM: "Sağ orta saha", LM: "Sol orta saha", OLM: "Sol orta saha",
  RA: "Sağ kanat", RW: "Sağ kanat", LA: "Sol kanat", LW: "Sol kanat",
  ZO: "On numara", HL: "On numara", HR: "On numara", AM: "On numara",
  STZ: "Santrfor", HST: "Santrfor", CF: "Santrfor", STR: "Sağ forvet", STL: "Sol forvet",
};
export const rolAd = (kod) => ROL_AD[kod] ?? kod;

const aciSar = (a) => Math.atan2(Math.sin(a), Math.cos(a));
const kenet = (x, a, b) => Math.min(Math.max(x, a), b);
const duz = (a, b, x) => { const t = kenet((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };
let S = null; // modül durumu (tek sahne)
// Segment duvarı: topKonum() çağrısı kare başına bir kez _seg'i ayarlar; ara değer komşuları başka segmentteyse geçersiz sayılır.
let _seg = -1, _segId = null;
export const segAyni = (k) => _segId === null || _segId[k] === _seg;

// GLB'ler modül düzeyinde bir kez yüklenir (kalite değişince yeniden indirme/çözme yok); klonlar geometri ve ana malzemeleri paylaşır.
const GLB = new URL("./assets/oyuncu.glb", import.meta.url).href, GLB_LOD = new URL("./assets/oyuncu_lod.glb", import.meta.url).href;
const onbellek = new Map(), KAYNAK = new Set(); // url → Promise<gltf>; KAYNAK: önbellekteki geometri/malzemeler (YokEt silmez)
function glbYukle(url) {
  if (!onbellek.has(url)) onbellek.set(url, new GLTFLoader().loadAsync(url).then((g) => {
    koksuz(g.animations, g.scene);
    g.scene.traverse((o) => { if (o.geometry) KAYNAK.add(o.geometry); for (const m of [o.material].flat()) if (m) KAYNAK.add(m); });
    return g;
  }, (e) => { onbellek.delete(url); throw e; })); // başarısız yükleme önbelleğe girmez (dosya sonradan gelirse yeniden denenir)
  return onbellek.get(url);
}
let kurNo = 0; // art arda kurulumlarda yalnız sonuncusu sahneye girer

export async function oyuncularKur(sahne, veri, { kalite = "yuksek", glb = GLB, lod = GLB_LOD } = {}) {
  const no = ++kurNo, yuksek = kalite !== "dusuk";
  const lodG = await glbYukle(lod).catch(() => null); // LOD yoksa tam model kullanılır
  const tamG = yuksek || !lodG ? await glbYukle(glb) : null;
  if (no !== kurNo) return false; // await sırasında daha yeni bir kurulum başladı
  oyuncularYokEt();
  const hayG = lodG ?? tamG, gercekG = yuksek ? tamG : hayG;
  const gercek = veri.hayaletGercek ?? Array.from({ length: 11 }, (_, i) => 11 + i); // hayalet i ↔ gerçek oyuncu indeksi
  S = {
    sahne, veri, yuksek, kok: new THREE.Group(), oy: [], hg: [], hh: [], hayalet: true, hayaletHucum: true, hucumEtiketVar: true, hucumBagVar: true, malz: kitler(),
    no: veri.no ?? numaralar(veri.oyuncular), gercek, bagVar: true, etiketVar: true, secili: -1, uzerinde: -1, odak: -1, kamera: null, dokular: [], atlas: {}, say: 0,
    fr: new THREE.Frustum(), vur: [], adaylar: [],
    mG: { n: hayaletMalz(RENK.hayalet, yuksek, 0.34), s: hayaletMalz(RENK.hayalet, yuksek, 0.1), v: hayaletMalz(RENK.hayalet, yuksek, 0.6, 0.7) },
    halka: halkaMalzemeleri(), proxyG: new THREE.CylinderGeometry(0.5, 0.5, 2.0, 8).translate(0, 1.0, 0), proxyM: new THREE.MeshBasicMaterial({ visible: false }),
  };
  S.kok.name = "oyuncular"; sahne.add(S.kok);
  const mGH = S.mGH = hayaletMalz(veri.hucumRenk ?? RENK.hayaletHucum, yuksek, 0.34);
  veri.oyuncular.forEach((o, i) => {
    const kaleci = o.rol === "TW" || o.rol === "GK", mk = (a) => veri.maske[a][i], gec = (a) => mk(a) && (veri.surekli || segAyni(a)); // surekli: sürekli izleme (ölü top dahil), segment duvarı yok
    S.oy.push(oyuncuYap(gercekG, { takim: o.takim, kaleci, no: S.no[i], kit: S.malz[(kaleci ? "gk_" : "") + o.takim], yuva: gercek.indexOf(i),
      lodG: yuksek ? lodG : null, kaynak: (f, out) => egriOrnek(veri.xy, 2 * i, f, 2, out, gec), maske: mk }));
  });
  if (veri.hayalet) for (let i = 0; i < gercek.length; i++) {
    const mk = veri.hayaletMaske ? (a) => veri.hayaletMaske[a][i] : (a) => veri.maske[a][gercek[i]], gec = (a) => mk(a) && segAyni(a);
    S.hg.push(oyuncuYap(hayG, { hayalet: S.mG.n, no: S.no[gercek[i]], yuva: i, kaynak: (f, out) => egriOrnek(veri.hayalet, 2 * i, f, 2, out, gec), maske: mk }));
  }
  // Düşük kalitede hayalet hücum kurulmaz (ek 11 rig'li figür); main.js bu durumda kutuyu devre dışı bırakır.
  // veri.hucumGercek: hayalet hücum j ↔ gerçek oyuncu indeksi (maç modu, P oyuncu; yoksa 0–10)
  S.hhGercek = veri.hucumGercek ?? Array.from({ length: 11 }, (_, i) => i);
  if (yuksek && veri.hayalet_hucum && veri.hayalet_hucum_uretilen) for (const i of S.hhGercek) {
    const uretilen = (a) => veri.maske[a][i] && veri.hayalet_hucum_uretilen[a][i]; // üretilmemiş karede komşu için en yakın geçerli kare
    S.hh.push(oyuncuYap(hayG, { hayalet: mGH, no: S.no[i], etiketRenk: RENK.altin, kaynak: (f, out) => egriOrnek(veri.hayalet_hucum, 2 * i, f, 2, out, (a) => uretilen(a) && segAyni(a)), maske: uretilen }));
  }
  for (const p of [...S.oy, ...S.hg, ...S.hh]) S.kok.add(p.grup);
  S.bag = baglantiYap(); S.kok.add(S.bag.mesh);
  odakUygula(true);
  return true;
}

export const hayaletHucumVar = () => !!S?.hh.length;

export function oyuncularYokEt() {
  kurNo++; // bekleyen kurulum varsa iptal
  if (!S) return;
  S.sahne.remove(S.kok);
  const sil = (m) => { if (m && !KAYNAK.has(m)) m.dispose(); }; // geometri/malzeme/doku: önbellekteki kaynak GLB'ninkiler hariç
  for (const p of [...S.oy, ...S.hg, ...S.hh]) { p.mixer.stopAllAction(); p.mixer.uncacheRoot(p.model); }
  S.kok.traverse((o) => {
    if (o.isSkinnedMesh) o.skeleton.dispose();
    sil(o.geometry); for (const m of [o.material].flat()) sil(m);
  });
  for (const m of [...Object.values(S.mG), S.mGH, ...Object.values(S.halka).filter((x) => x.dispose), S.proxyG, S.proxyM]) sil(m);
  for (const t of [...S.dokular, ...Object.values(S.atlas)]) t.dispose();
  S = null;
}
export const oyuncuNesne = (i) => S?.oy[i]?.grup;
export const oyuncuNo = (i) => S?.no[i];
export const hayaletAc = (b) => { if (S) S.hayalet = b; };
export const hayaletHucumAc = (b) => { if (S) S.hayaletHucum = b; };
export const baglantiAc = (b) => { if (S) S.bagVar = b; };
export const etiketAc = (b) => { if (S) { S.etiketVar = b; for (const p of S.hg) p.etiket.visible = b; } };
export const hucumEtiketAc = (b) => { if (S) { S.hucumEtiketVar = b; for (const p of S.hh) p.etiket.visible = b; } };
export const hucumBagAc = (b) => { if (S) S.hucumBagVar = b; };
export const savunmaSec =(s) => { if (S) { S.secili = s; odakUygula(); } };
export const savunmaUzerinde = (s) => { if (S && S.uzerinde !== s) { S.uzerinde = s; odakUygula(); } };

export function savunmaBilgi(s) {
  const g = S?.oy[11 + s], h = S?.hg[s];
  if (!g) return null;
  return { no: S.no[11 + s], rol: S.veri.oyuncular[11 + s].rol, ad: rolAd(S.veri.oyuncular[11 + s].rol), mesafe: h && g.grup.visible && h.grup.visible ? g.grup.position.distanceTo(h.grup.position) : null };
}

// Işın, görünür savunmacı (veya hayaleti) vuruyorsa yuvasını verir. SkinnedMesh.raycast pahalı olduğundan görünmez silindirler kullanılır.
export function oyuncuBul(raycaster) {
  if (!S) return -1;
  const ad = S.adaylar; ad.length = 0; // yeniden kullanılan dizi (pointermove'da ayırma yok); matrixWorld son çizimden gelir
  for (const p of S.oy) if (p.yuva >= 0 && p.grup.visible) ad.push(p.proxy);
  if (S.hayalet) for (const p of S.hg) if (p.grup.visible) ad.push(p.proxy);
  S.vur.length = 0;
  const [vurus] = raycaster.intersectObjects(ad, false, S.vur);
  return vurus ? vurus.object.userData.yuva : -1;
}

const _pm = new THREE.Matrix4(), _kure = new THREE.Sphere(new THREE.Vector3(), 3);
const LOD_UZAK = 30, LOD_YAKIN = 26, YARI_HIZ = 40; // m: tam mesh → LOD (histerezisli); bu mesafeden uzakta animasyon 2 karede bir
export function oyuncularGuncelle(kare, dt, { hayalet = S?.hayalet, hayaletHucum = S?.hayaletHucum, gizle = -1, kamera = S?.kamera, anlik = false } = {}) {
  if (!S) return;
  S.kamera = kamera; S.say++;
  const f = kenet(kare, 0, S.veri.t.length - 1), top = topKonum(S.veri, f, (S.topTmp ??= new Array(6)));
  if (kamera) S.fr.setFromProjectionMatrix(_pm.multiplyMatrices(kamera.projectionMatrix, kamera.matrixWorldInverse)); // son çizimin matrisleri (1 kare gecikme; küre payı 3 m)
  for (let i = 0; i < S.oy.length; i++) guncelle(S.oy[i], f, dt, top, i !== gizle, anlik);
  for (const p of S.hg) guncelle(p, f, dt, top, hayalet, anlik);
  for (const p of S.hh) guncelle(p, f, dt, top, hayaletHucum, anlik);
  baglantiGuncelle();
  if (kamera) for (const p of S.hh.length ? [...S.hg, ...S.hh] : S.hg) if (p.grup.visible) { // etiket: mesafeyle ölçek (ekranda yaklaşık sabit boyut)
    const k = kenet(p.grup.position.distanceTo(kamera.position) * 0.045, 0.45, 2.2);
    p.etiket.scale.set(k, k, 1);
  }
}

// --- ara değer ---
// Catmull-Rom (düzgün aralıklı): dizi[kare][k..k+c-1] için kesirli karede konum out[0..c-1], türev (birim/kare) out[c..2c-1].
// gecerli(kare) yanlışsa o komşu kare yerine en yakın geçerli kare kullanılır (maske dışı çöp veri eğriyi bozmasın).
export function egriOrnek(dizi, k, f, c = 2, out = new Array(2 * c), gecerli = null) {
  const n = dizi.length, a = kenet(Math.floor(f), 0, n - 1), w = kenet(f - a, 0, 1), w2 = w * w, w3 = w2 * w;
  const i0 = Math.max(a - 1, 0), i2 = Math.min(a + 1, n - 1), i3 = Math.min(a + 2, n - 1);
  const r1 = dizi[a], r2 = dizi[i2], r0 = !gecerli || gecerli(i0) ? dizi[i0] : r1, r3 = !gecerli || gecerli(i3) ? dizi[i3] : r2;
  for (let j = 0; j < c; j++) {
    const p0 = r0[k + j], p1 = r1[k + j], p2 = r2[k + j], p3 = r3[k + j];
    const b = 2 * p0 - 5 * p1 + 4 * p2 - p3, d = -p0 + 3 * p1 - 3 * p2 + p3;
    out[j] = 0.5 * (2 * p1 + (p2 - p0) * w + b * w2 + d * w3);
    out[c + j] = 0.5 * ((p2 - p0) + 2 * b * w + 3 * d * w2);
  }
  return out;
}
// Top [x, y, z] (z ≥ 0 kenetli: eğri yerin altına taşmasın), out[0..2]; türev out[3..5].
export function topKonum(veri, f, out = new Array(6)) {
  _segId = veri.segId ?? null; _seg = _segId ? _segId[kenet(Math.floor(f), 0, veri.t.length - 1)] : -1;
  egriOrnek(veri.top, 0, f, 3, out, _segId && !veri.surekli ? segAyni : null);
  out[2] = Math.max(out[2], 0);
  return out;
}

// Hips kök hareketini siler: yatay bileşenler (düğüm yerelinde x,y; dikey -z) bağ (bind) pozunun değerine sabitlenir,
// böylece figür grup orijininde durur (döngü ortalamasına sabitlemek figürü klibe göre ~0,8 m kaydırıyordu: halka/bağ/seçim kayıyordu).
function koksuz(klipler, sahne) {
  let kalca = null;
  sahne.traverse((o) => { if (o.isBone && /Hips$/.test(o.name)) kalca ??= o; });
  for (const k of klipler) for (const t of k.tracks) {
    if (!/Hips\.position$/.test(t.name)) continue;
    const v = t.values, n = v.length / 3;
    for (const c of [0, 1]) for (let j = 0; j < n; j++) v[3 * j + c] = kalca.position.getComponent(c);
  }
}

// --- malzemeler ---
function kitler() {
  const kit = (gomlek) => ({ gomlek: new THREE.Color(gomlek), sort: new THREE.Color(gomlek).multiplyScalar(0.45), corap: new THREE.Color(gomlek).lerp(new THREE.Color(0xffffff), 0.15) });
  return { hucum: kit(RENK.hucum), savunma: kit(RENK.savunma), gk_hucum: kit(KALECI.hucum), gk_savunma: kit(KALECI.savunma) };
}

function hayaletMalz(renk, yuksek, opaklik, emissive = 0.35) {
  const m = new THREE.MeshStandardMaterial({ color: renk, emissive: renk, emissiveIntensity: emissive, roughness: 0.6, transparent: true, opacity: opaklik, depthWrite: false });
  if (yuksek) { // kenarda parlayan fresnel
    m.onBeforeCompile = (sh) => {
      sh.uniforms.uRim = { value: new THREE.Color(renk).lerp(new THREE.Color(0xffffff), 0.55) };
      sh.fragmentShader = "uniform vec3 uRim;\n" + sh.fragmentShader.replace("#include <opaque_fragment>",
        `float fr = pow(1.0 - abs(dot(normalize(vNormal), normalize(vViewPosition))), 2.0);
         outgoingLight = mix(outgoingLight, uRim, fr);
         diffuseColor.a = mix(diffuseColor.a, 0.95, fr);
         #include <opaque_fragment>`);
    };
  }
  return m;
}

// Hayalet zemin halkası: tek geometri + üç paylaşımlı malzeme (normal / silik / vurgulu)
function halkaMalzemeleri() {
  const mk = (o) => new THREE.MeshBasicMaterial({ color: RENK.savunma, transparent: true, opacity: o, depthWrite: false, side: THREE.DoubleSide });
  const g = new THREE.RingGeometry(0.5, 0.64, 40).rotateX(-Math.PI / 2);
  return { g, n: mk(0.7), s: mk(0.15), v: mk(1) };
}

// Numara dokuları: tür + renk başına tek atlas (10×10 hücre, hücre = numara 0–99); kullanıcılar atlasın klonudur (GPU'ya bir kez yüklenir).
const ATLAS_G = 10, HUCRE = 100; // 10×10 hücre, 100 px (1000×1000 doku)
function atlas(tur, renk) {
  const anahtar = tur + renk;
  if (S.atlas[anahtar]) return S.atlas[anahtar];
  const c = document.createElement("canvas"); c.width = c.height = ATLAS_G * HUCRE;
  const g = c.getContext("2d"); g.textAlign = "center"; g.textBaseline = "middle"; g.scale(HUCRE / 128, HUCRE / 128); // aşağıdaki çizim 128 px hücreye göre
  for (let no = 0; no < ATLAS_G * ATLAS_G; no++) {
    const cx = (no % ATLAS_G) * 128 + 64, cy = Math.floor(no / ATLAS_G) * 128 + 64, yazi = String(no);
    if (tur === "sirt") {
      g.font = "bold 92px system-ui, sans-serif"; g.lineWidth = 8; g.strokeStyle = "rgba(0,0,0,.55)"; g.strokeText(yazi, cx, cy + 6);
      g.fillStyle = renk; g.fillText(yazi, cx, cy + 6);
    } else { // etiket: koyu zemin, takım renkli çember, beyaz numara
      g.beginPath(); g.arc(cx, cy, 54, 0, 2 * Math.PI); g.fillStyle = "rgba(10,22,26,.85)"; g.fill();
      g.lineWidth = 9; g.strokeStyle = renk; g.stroke();
      g.font = "bold 66px system-ui, sans-serif"; g.fillStyle = "#fff"; g.fillText(yazi, cx, cy + 4);
    }
  }
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 4;
  return (S.atlas[anahtar] = t);
}
function numaraDoku(tur, no, renk) {
  const t = atlas(tur, renk).clone();
  no = kenet(no | 0, 0, ATLAS_G * ATLAS_G - 1);
  t.repeat.set(1 / ATLAS_G, 1 / ATLAS_G); t.offset.set((no % ATLAS_G) / ATLAS_G, 1 - (Math.floor(no / ATLAS_G) + 1) / ATLAS_G); t.needsUpdate = true;
  S.dokular.push(t);
  return t;
}

// --- oyuncu ---
function oyuncuYap(gltf, { takim, kaleci = false, no, kit, hayalet, kaynak, maske, yuva = -1, lodG = null, etiketRenk = null }) {
  const model = SkeletonUtils.clone(gltf.scene), grup = new THREE.Group(), meshler = [], tam = [];
  grup.add(model);
  model.traverse((o) => {
    if (!o.isMesh) return;
    o.frustumCulled = false; // SkinnedMesh sınır küresi bind pozundan; animasyonda dışarı taşabilir (görünürlük: oyuncu başına küre testi)
    const ad = o.material.name;
    o.castShadow = S.yuksek && !hayalet && ad !== "Ch38_hair"; // hayaletler, saç ve kirpik gölge atmaz (alfa kesimli, gölgeye katkısı yok)
    if (hayalet) { o.material = hayalet; o.visible = !/Eyelashes/.test(o.name); o.renderOrder = 2; meshler.push(o); return; } // Body yalnız açıkta kalan deri; giysi meshleri örtüşmez
    if (ad.startsWith("kit_")) {
      const anahtar = { kit_shirt: "gomlek", kit_shorts: "sort", kit_socks: "corap" }[ad];
      const m = ((kit.m ??= {})[ad] ??= Object.assign(o.material.clone(), { color: kit[anahtar] })); // takım başına paylaşılan malzeme
      o.material = m;
    } else if (ad === "Ch38_hair") { // kirpik/saç: BLEND yerine alfa kesimi (sıralama sorunu yok); tüm oyuncular tek malzemeyi paylaşır
      o.material = S.sac ??= Object.assign(o.material.clone(), { transparent: false, alphaTest: 0.5, depthWrite: true });
    }
    if (o.isSkinnedMesh) tam.push(o);
  });
  const lodMesh = lodG && !hayalet ? lodBagla(model, tam, lodG) : null;
  if (kit && S.yuksek) sirtNumarasi(model, no, kit.gomlek);
  const mixer = new THREE.AnimationMixer(model), act = {};
  for (const k of gltf.animations) act[k.name] = mixer.clipAction(k);
  const ilk = kaleci ? "gk_idle" : "idle";
  act[ilk].play(); act[ilk].time = Math.random() * act[ilk].getClip().duration;
  const p = { grup, model, mixer, act, simdi: ilk, kaleci, kaynak, maske, hayalet: !!hayalet, takim, hiz: 0, vx: 0, vz: 0, yaw: 0, gidis: 0, yavas: true, yonSinif: "ileri", durumT: 1, sonKare: -1, ilk: true, tmp: new Array(4), yuva, meshler, tam, lodMesh, lod: false, ekranda: true, bekleyen: 0, kaydir: Math.floor(Math.random() * 2) };
  if (yuva >= 0) { // savunma yuvası: ışın vuruşu için görünmez silindir; halka (hayalette hep, gerçekte yalnız seçiliyken)
    p.proxy = new THREE.Mesh(S.proxyG, S.proxyM); p.proxy.userData.yuva = yuva; grup.add(p.proxy);
    p.halka = new THREE.Mesh(S.halka.g, S.halka.n); p.halka.position.y = 0.04; p.halka.renderOrder = 1; p.halka.visible = !!hayalet; grup.add(p.halka);
  }
  if (hayalet && (yuva >= 0 || etiketRenk)) { // hayalet etiketi: baş üstü numara (sprite, kameraya bakar); etiketRenk: üretilen hücum (altın çerçeve)
    p.etiket = new THREE.Sprite(new THREE.SpriteMaterial({ map: numaraDoku("etiket", no, "#" + new THREE.Color(etiketRenk ?? RENK.savunma).getHexString()), transparent: true, depthTest: false, depthWrite: false }));
    p.etiket.center.set(0.5, 0); p.etiket.position.y = 2.15; p.etiket.scale.set(0.8, 0.8, 1); p.etiket.renderOrder = 6; grup.add(p.etiket);
  }
  return p;
}

// LOD meshleri gerçek oyuncunun iskeletine bağlanır (aynı armatür: kemik adları ve sırası eşit olmalı); tek mixer, mesafeye göre görünürlük.
// Uyuşmazlıkta null (mesafe LOD'u kapalı, tam mesh kalır).
function lodBagla(model, tam, lodG) {
  const lm = SkeletonUtils.clone(lodG.scene), lodlar = [];
  lm.traverse((o) => { if (o.isSkinnedMesh) lodlar.push(o); });
  const ad = (sk) => sk.bones.map((b) => b.name).join("|");
  const cift = lodlar.map((l) => [l, tam.find((t) => t.name === l.name)]);
  if (!cift.length || cift.some(([l, t]) => !t || ad(l.skeleton) !== ad(t.skeleton))) return null;
  for (const [l, t] of cift) {
    t.parent.add(l); l.position.copy(t.position); l.quaternion.copy(t.quaternion); l.scale.copy(t.scale);
    l.bind(t.skeleton, t.bindMatrix); l.material = t.material;
    l.frustumCulled = false; l.castShadow = t.castShadow; l.visible = false;
  }
  return cift.map(([l]) => l);
}

function sirtNumarasi(model, no, renk) {
  let omur = null;
  model.traverse((o) => { if (o.isBone && /Spine2$/.test(o.name)) omur = o; });
  if (!omur) return;
  model.updateMatrixWorld(true); // bind pozu (T-pose; animasyon henüz çalışmadı)
  const p = new THREE.Vector3(), q = new THREE.Quaternion(), s = new THREE.Vector3();
  omur.matrixWorld.decompose(p, q, s);
  const hedef = p.clone(); hedef.z -= 0.13; hedef.y += 0.02; // sırt: model arkası (-Z), göğüs derinliğinin yarısı
  const lok = omur.worldToLocal(hedef.clone());
  const dk = new THREE.Mesh(new THREE.PlaneGeometry(0.3, 0.3), new THREE.MeshBasicMaterial({
    map: numaraDoku("sirt", no, luminans(renk) > 0.55 ? "#1a1a1a" : "#ffffff"), transparent: true, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -2,
  }));
  dk.position.copy(lok);
  dk.quaternion.copy(q.clone().invert().multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), Math.PI))); // -Z'ye baksın
  dk.scale.set(1 / s.x, 1 / s.y, 1 / s.z);
  omur.add(dk);
}
const luminans = (c) => 0.2126 * c.r + 0.7152 * c.g + 0.0722 * c.b;

// --- gerçek → hayalet bağı: zeminde 11 şerit, tek geometri, köşe renk/alfa ---
function baglantiYap() {
  const n = S.gercek.length + S.hh.length; // savunma şeritleri + (varsa) üretilen hücum şeritleri
  const geo = new THREE.BufferGeometry(), poz = new Float32Array(n * 4 * 3), renk = new Float32Array(n * 4 * 4), idx = [];
  for (let i = 0; i < n; i++) { const b = 4 * i; idx.push(b, b + 1, b + 2, b + 1, b + 3, b + 2); }
  geo.setAttribute("position", new THREE.BufferAttribute(poz, 3).setUsage(THREE.DynamicDrawUsage));
  geo.setAttribute("color", new THREE.BufferAttribute(renk, 4).setUsage(THREE.DynamicDrawUsage)); // itemSize 4 → köşe alfası
  geo.setIndex(idx);
  const mesh = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({ vertexColors: true, transparent: true, depthWrite: false, side: THREE.DoubleSide }));
  mesh.frustumCulled = false; mesh.renderOrder = 1; mesh.name = "baglar";
  return { mesh, poz, renk };
}

const _c = new THREE.Color();
function baglantiGuncelle() {
  const { poz, renk, mesh } = S.bag;
  let var_ = false;
  for (let i = 0; i < poz.length / 12; i++) {
    const ns = S.gercek.length, hc = i >= ns, s = hc ? i - ns : i; // hc: üretilen hücum şeridi (gerçek hücumcu oy[s] ↔ hh[s])
    const g = S.oy[hc ? S.hhGercek[s] : S.gercek[s]], h = hc ? S.hh[s] : S.hg[s], b = 12 * i, rb = 16 * i;
    if (!h) { renk.fill(0, rb, rb + 16); continue; }
    const gp = g.grup.position, hp = h.grup.position, dx = hp.x - gp.x, dz = hp.z - gp.z, L = Math.hypot(dx, dz);
    // h.grup.visible: üretilmemiş / topa sahip karede hücum hayaleti gizli (maske) → bağ da yok
    if (!((hc ? S.hucumBagVar && S.hayaletHucum : S.bagVar && S.hayalet) && g.grup.visible && h.grup.visible && L > 0.3)) { renk.fill(0, rb, rb + 16); continue; }
    var_ = true;
    const t = duz(1.5, 9, L), vur = !hc && S.odak === s, silik = !hc && S.odak >= 0 && !vur;
    const w = (vur ? 0.22 : 0.1) / 2, nx = (-dz / L) * w, nz = (dx / L) * w;
    // köşeler: gerçek uç ±n, hayalet ucu ±n (diziler ayrılmaz)
    poz[b] = gp.x + nx; poz[b + 2] = gp.z + nz; poz[b + 3] = gp.x - nx; poz[b + 5] = gp.z - nz;
    poz[b + 6] = hp.x + nx; poz[b + 8] = hp.z + nz; poz[b + 9] = hp.x - nx; poz[b + 11] = hp.z - nz;
    poz[b + 1] = poz[b + 4] = poz[b + 7] = poz[b + 10] = 0.045;
    _c.copy(hc ? BAG_H.yakin : BAG.yakin).lerp(hc ? BAG_H.uzak : BAG.uzak, t);
    const a = vur ? 0.95 : (0.12 + 0.7 * t) * (silik ? 0.18 : 1);
    for (let j = 0; j < 4; j++) { renk[rb + 4 * j] = _c.r; renk[rb + 4 * j + 1] = _c.g; renk[rb + 4 * j + 2] = _c.b; renk[rb + 4 * j + 3] = j < 2 ? a * 0.45 : a; } // gerçek uç soluk, hayalet ucu belirgin
  }
  mesh.visible = var_;
  mesh.geometry.attributes.position.needsUpdate = mesh.geometry.attributes.color.needsUpdate = true;
}

// --- odak (seçili / üzerinde): bağ, hayalet gövdesi, halka, etiket ---
function odakUygula(zorla = false) {
  const yeni = S.secili >= 0 ? S.secili : S.uzerinde;
  if (yeni === S.odak && !zorla) return;
  S.odak = yeni;
  S.hg.forEach((p, i) => {
    const d = yeni < 0 ? "n" : yeni === i ? "v" : "s";
    for (const m of p.meshler) m.material = S.mG[d];
    p.halka.material = S.halka[d];
    p.etiket.material.opacity = d === "s" ? 0.3 : 1;
    p.etiket.renderOrder = d === "v" ? 7 : 6;
  });
  for (const p of S.oy) if (p.yuva >= 0) { p.halka.visible = yeni === p.yuva; p.halka.material = S.halka.v; }
}

// Hız → seviye (histerezisli): 0 idle, 1 walk, 2 jog, 3 run, 4 sprint
function seviye(p, s) {
  const onceki = { idle: 0, gk_idle: 0, walk: 1, jog: 2, jog_back: 2, strafe_l: 2, strafe_r: 2, gk_side: 2, run: 3, sprint: 4 }[p.simdi];
  let l = 0;
  ESIK.forEach((e, i) => { if (s > e + (onceki > i ? -0.3 : 0.3)) l = i + 1; });
  return l;
}

function guncelle(p, f, dt, top, goster, anlik = false) {
  const n = S.veri.t.length, a = Math.floor(f), b = Math.min(a + 1, n - 1);
  const var_ = goster && !!p.maske(a) && !!p.maske(b);
  p.grup.visible = var_;
  if (!var_) { p.ilk = true; return; }
  const hz = S.veri.hz, e = p.kaynak(f, p.tmp);
  // kaydırma / döngü başa sarma (son→0) / ilk görünme: yumuşatmayı sıfırla. Veri sıçramalarını (>3 kare) gizlemeye çalışmaz.
  const sicrama = p.ilk || anlik || Math.abs(f - p.sonKare) > 3 || dt <= 0;
  p.sonKare = f;
  p.grup.position.set(SX(e[0]), 0, SZ(e[1]));
  // hız vektörü: eğrinin türevi (m/s; sahne z = -y) + üstel yumuşatma
  const vx = e[2] * hz, vz = -e[3] * hz, k = 1 - Math.exp(-dt / 0.12);
  if (sicrama) { p.vx = vx; p.vz = vz; } else { p.vx += (vx - p.vx) * k; p.vz += (vz - p.vz) * k; }
  p.hiz = Math.hypot(p.vx, p.vz);
  p.durumT += dt;

  const Lx = SX(top[0]) - p.grup.position.x, Lz = SZ(top[1]) - p.grup.position.z;
  const bakis = Math.hypot(Lx, Lz) > 0.5 ? Math.atan2(Lx, Lz) : p.yaw; // topa bakış yönü
  p.yavas = p.hiz < V_YAVAS + (sicrama ? 0 : p.yavas ? 0.15 : -0.15); // histerezis
  if (!p.yavas) p.gidis = Math.atan2(p.vx, p.vz); // yavaşken gidiş yönü donuk (gürültüden yön dönmesin)
  const th = aciSar(p.gidis - bakis), ath = Math.abs(th);
  const lv = seviye(p, p.hiz);

  let klip;
  if (lv === 0) klip = p.kaleci ? "gk_idle" : "idle";
  else if (lv === 1) klip = "walk";
  else if (lv === 2) { // jog: yön topa göre ileri / yan / geri
    if (ath > A_GERI - (p.yonSinif === "geri" ? A_MARJ : 0)) { klip = "jog_back"; p.yonSinif = "geri"; }
    else if (ath > A_YAN - (p.yonSinif === "yan" ? A_MARJ : 0)) { klip = p.kaleci ? "gk_side" : th > 0 ? "strafe_l" : "strafe_r"; p.yonSinif = "yan"; }
    else { klip = "jog"; p.yonSinif = "ileri"; }
  } else klip = lv === 3 ? "run" : "sprint";
  if (lv !== 2 && lv !== 0) p.yonSinif = "ileri";
  if (p.kaleci && lv === 1 && ath > A_YAN) klip = "gk_side"; // kaleci yürürken de yana kayar

  if (klip !== p.simdi && !sicrama && p.durumT < MIN_DURUM) klip = p.simdi; // minimum durum süresi
  if (klip !== p.simdi) gecis(p, klip, sicrama);
  const ac = p.act[klip], nat = HIZ[klip];
  ac.setEffectiveTimeScale(nat ? kenet(p.hiz / nat, TS[klip][0], TS[klip][1]) : 1);

  // gövde yönü: topa dönük klipler ve yavaş hızda topa (yavaşça), aksi halde gidiş yönüne; hız sınırı rad/s
  const hedefYaw = BAKAR.has(klip) || p.yavas ? bakis : p.gidis, sinir = p.yavas ? 2.5 : 9;
  const dy = aciSar(hedefYaw - p.yaw);
  p.yaw = sicrama ? hedefYaw : p.yaw + kenet(dy * (1 - Math.exp(-dt / 0.13)), -sinir * dt, sinir * dt);
  p.grup.rotation.y = p.yaw;
  p.ilk = false;
  // Görünürlük + LOD + animasyon hızı: kamera varsa küre testi (ekran dışı: model gizli, mixer durur), uzakta LOD ve 2 karede bir mixer
  let dtM = dt;
  if (S.kamera) {
    const gp = p.grup.position;
    _kure.center.set(gp.x, 1, gp.z);
    p.ekranda = S.fr.intersectsSphere(_kure);
    if (p.model.visible !== p.ekranda) p.model.visible = p.ekranda;
    const d = gp.distanceTo(S.kamera.position);
    if (p.lodMesh && p.lod !== (d > (p.lod ? LOD_YAKIN : LOD_UZAK))) lodDegis(p, !p.lod);
    if (d > YARI_HIZ && !anlik && dt > 0.001) { // 2 karede bir (yuvaya göre kaydırılmış), birikmiş dt ile
      p.bekleyen += dt;
      if ((S.say + p.kaydir) & 1) return;
      dtM = p.bekleyen;
    }
    p.bekleyen = 0;
    if (!p.ekranda) return;
  }
  p.mixer.update(dtM);
}

function lodDegis(p, lod) {
  p.lod = lod;
  for (const m of p.tam) m.visible = !lod; // LOD'da karşılığı olmayan kirpik de gizlenir
  for (const m of p.lodMesh) m.visible = lod;
}

function gecis(p, klip, hemen = false) {
  const eski = p.act[p.simdi], yeni = p.act[klip];
  yeni.reset();
  if (SEYIR.includes(p.simdi) && SEYIR.includes(klip)) yeni.time = (eski.time / eski.getClip().duration % 1) * yeni.getClip().duration; // adım fazını koru
  else if (klip === "idle" || klip === "gk_idle") yeni.time = Math.random() * yeni.getClip().duration;
  if (hemen) { eski.stop(); yeni.setEffectiveWeight(1).play(); } // kaydırma/sıçrama: karışım için süre geçmez, anında geç
  else yeni.crossFadeFrom(eski, FADE, false).play();
  p.simdi = klip; p.durumT = 0;
}
