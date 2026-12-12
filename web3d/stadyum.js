// Gerçekçi 3D stadyum: Poly Haven stadium_01 HDRI, gökyüzü kubbesi, güneş/gölge, 4 taraflı iki katlı tribün + çatı,
// InstancedMesh kalabalık (gövde + baş) ve 4 köşe ışık direği.
// Koordinat sistemi: X ∈ [-52.5, +52.5], Z ∈ [-34, +34], Y = 0 zemin (saha apronu |x|<62, |z|<44 içine taşmaz).
// API: stadyumKur(sahne, { kalite, renderer, hdriYolu }) → { grup, gunes, hazir, kaliteAyarla(yeniKalite), yokEt() }
import * as THREE from "three";
import { RGBELoader } from "three/addons/loaders/RGBELoader.js";
import { kaliteNormalize } from "./saha.js";

const HX = 58.5;
const HZ = 40.5;
const R0 = 6.0; // Köşe iç yarıçapı → düz kenarlar |x|=64.5 ve |z|=46.5, köşe ortası (62.74, 44.74)

function hdriUrlCoz(hdriYolu) {
  if (!hdriYolu) return new URL("./assets/doku/stadium_01_2k.hdr", import.meta.url).href;
  const s = String(hdriYolu);
  return s.endsWith("/") ? `${s}stadium_01_2k.hdr` : s;
}

export function stadyumKur(sahne, { kalite = "yuksek", renderer, hdriYolu } = {}) {
  let aktifKalite = kaliteNormalize(kalite);
  let yuksek = aktifKalite === "yuksek";
  let yokEdildi = false;

  const grup = new THREE.Group();
  grup.name = "stadyum";
  sahne.add(grup);

  const geometriler = [];
  const malzemeler = [];
  const dokular = [];
  const golgeAlanlar = [];
  let envRT = null;

  const izleGeo = (g) => { geometriler.push(g); return g; };
  const izleMat = (m) => { malzemeler.push(m); return m; };
  const izleTex = (t) => { dokular.push(t); return t; };

  // --- Renderer ayarları ---
  if (renderer) {
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.05;
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.shadowMap.enabled = yuksek;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  }

  // --- Gökyüzü kubbesi ve mesafe sisi (HDRI alt yarısını gizler) ---
  const gunesYonu = new THREE.Vector3(-45, 72, 52).normalize();
  const gok = gokyuzuKur(gunesYonu, izleGeo, izleMat);
  grup.add(gok);

  const eskiFog = sahne.fog;
  sahne.fog = new THREE.Fog(0x526474, 150, 350);

  // --- Işıklar: Hemisphere + tek gölge atan ana yönlü ışık + karşı dolgu ---
  const hemi = new THREE.HemisphereLight(0xdce9f5, 0x263829, 0.95);
  grup.add(hemi);

  const gunes = new THREE.DirectionalLight(0xfff1da, 2.15);
  gunes.position.set(-45, 72, 52);
  gunes.castShadow = yuksek;
  gunes.shadow.mapSize.set(2048, 2048);
  Object.assign(gunes.shadow.camera, {
    left: -62,
    right: 62,
    top: 44,
    bottom: -44,
    near: 10,
    far: 220,
  });
  gunes.shadow.bias = -0.0005;
  gunes.shadow.normalBias = 0.04;
  gunes.shadow.camera.updateProjectionMatrix();
  grup.add(gunes);

  const dolgu = new THREE.DirectionalLight(0x9fc0e6, 0.62);
  dolgu.position.set(55, 42, -48);
  grup.add(dolgu);

  // --- Çevre yolu + 4 taraflı iki katlı tribün + çatı + merdivenler ---
  const cevreNoktalari = cevreYoluOlustur();
  const merdivenAcilari = merdivenIndeksleriHesapla(cevreNoktalari);
  tribunKur(grup, cevreNoktalari, merdivenAcilari, izleGeo, izleMat, golgeAlanlar, yuksek);

  // --- Kalabalık (en fazla 2 InstancedMesh: gövde + baş) ---
  const kalabalik = kalabalikKur(grup, cevreNoktalari, merdivenAcilari, izleGeo, izleMat, yuksek);

  // --- 4 Köşe ışık direği ---
  const haleDoku = izleTex(haleDokusuOlustur());
  isikDirekleriKur(grup, haleDoku, izleGeo, izleMat);

  // --- HDRI asenkron yükleme (PMREMGenerator → sahne.environment) ---
  const eskiEnv = sahne.environment;
  const hazir = new RGBELoader()
    .loadAsync(hdriUrlCoz(hdriYolu))
    .then((tex) => {
      if (yokEdildi) { tex.dispose(); return; }
      tex.mapping = THREE.EquirectangularReflectionMapping;
      if (renderer) {
        const pmrem = new THREE.PMREMGenerator(renderer);
        pmrem.compileEquirectangularShader();
        envRT = pmrem.fromEquirectangular(tex);
        sahne.environment = envRT.texture;
        pmrem.dispose();
        tex.dispose();
      } else {
        izleTex(tex);
        sahne.environment = tex;
      }
    })
    .catch((err) => {
      // Fallback: HDRI yüklenemezse sahne ışıklarla çalışmaya devam eder
      console.warn("HDRI yüklenemedi, temel ışıkla devam ediliyor:", err);
    });

  function kaliteAyarla(yeniKalite) {
    aktifKalite = kaliteNormalize(yeniKalite);
    yuksek = aktifKalite === "yuksek";
    gunes.castShadow = yuksek;
    if (renderer) renderer.shadowMap.enabled = yuksek;
    for (const m of golgeAlanlar) m.receiveShadow = yuksek;
    if (kalabalik) {
      const sayi = yuksek ? kalabalik.yuksekSayi : kalabalik.dusukSayi;
      kalabalik.govde.count = sayi;
      kalabalik.bas.count = sayi;
    }
  }

  function yokEt() {
    if (yokEdildi) return;
    yokEdildi = true;
    sahne.remove(grup);
    sahne.fog = eskiFog;
    sahne.environment = eskiEnv;
    if (envRT) { envRT.dispose(); envRT = null; }
    for (const g of geometriler) g.dispose();
    for (const m of malzemeler) m.dispose();
    for (const t of dokular) t.dispose();
  }

  return { grup, gunes, hazir, kaliteAyarla, yokEt };
}

// --- Geç öğleden sonra / akşamüstü gökyüzü kubbesi ---
function gokyuzuKur(sunDir, izleGeo, izleMat) {
  const geo = izleGeo(new THREE.SphereGeometry(320, 32, 20));
  const mat = izleMat(new THREE.ShaderMaterial({
    side: THREE.BackSide,
    depthWrite: false,
    fog: false,
    uniforms: {
      uSunDir: { value: sunDir.clone() },
      uZenith: { value: new THREE.Color(0x1b304d) },
      uMid: { value: new THREE.Color(0x41607d) },
      uHorizon: { value: new THREE.Color(0x6e7b86) },
      uSunGlow: { value: new THREE.Color(0xf6c98e) },
    },
    vertexShader: `
      varying vec3 vDir;
      void main() {
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vDir = normalize(position);
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: `
      uniform vec3 uSunDir;
      uniform vec3 uZenith;
      uniform vec3 uMid;
      uniform vec3 uHorizon;
      uniform vec3 uSunGlow;
      varying vec3 vDir;
      void main() {
        vec3 d = normalize(vDir);
        float h = clamp(d.y, 0.0, 1.0);
        vec3 col = mix(uHorizon, uMid, smoothstep(0.0, 0.28, h));
        col = mix(col, uZenith, smoothstep(0.24, 0.85, h));
        float sunAmt = max(dot(d, normalize(uSunDir)), 0.0);
        col += uSunGlow * pow(sunAmt, 14.0) * 0.28;
        col += uSunGlow * pow(sunAmt, 180.0) * 0.55;
        gl_FragColor = vec4(col, 1.0);
      }
    `,
  }));
  const mesh = new THREE.Mesh(geo, mat);
  mesh.name = "gokyuzu";
  return mesh;
}

// --- Saat yönünde kapalı tribün iç sınırı (4 düz kenar + 4 C1 köşe yayı) ---
function cevreYoluOlustur() {
  const pts = [];
  const ekleDuz = (x0, z0, x1, z1, nx, nz, adimSay) => {
    for (let i = 0; i < adimSay; i++) {
      const t = i / adimSay;
      pts.push({
        x: x0 + (x1 - x0) * t,
        z: z0 + (z1 - z0) * t,
        nx,
        nz,
      });
    }
  };
  const ekleKose = (cx, cz, a0, a1, adimSay) => {
    for (let i = 0; i < adimSay; i++) {
      const a = a0 + ((a1 - a0) * i) / adimSay;
      const ca = Math.cos(a);
      const sa = Math.sin(a);
      pts.push({
        x: cx + R0 * ca,
        z: cz + R0 * sa,
        nx: ca,
        nz: sa,
      });
    }
  };

  // Saat yönü (+Y'den bakınca): Doğu(+X) → Güneydoğu → Güney(+Z) → Güneybatı → Batı(-X) → Kuzeybatı → Kuzey(-Z) → Kuzeydoğu
  ekleDuz(HX + R0, -HZ, HX + R0, HZ, 1, 0, 22);
  ekleKose(HX, HZ, 0, Math.PI / 2, 10);
  ekleDuz(HX, HZ + R0, -HX, HZ + R0, 0, 1, 30);
  ekleKose(-HX, HZ, Math.PI / 2, Math.PI, 10);
  ekleDuz(-HX - R0, HZ, -HX - R0, -HZ, -1, 0, 22);
  ekleKose(-HX, -HZ, Math.PI, Math.PI * 1.5, 10);
  ekleDuz(-HX, -HZ - R0, HX, -HZ - R0, 0, -1, 30);
  ekleKose(HX, -HZ, Math.PI * 1.5, Math.PI * 2, 10);

  // Kümülatif yay uzunluğu
  let s = 0;
  for (let i = 0; i < pts.length; i++) {
    pts[i].s = s;
    const nxt = pts[(i + 1) % pts.length];
    s += Math.hypot(nxt.x - pts[i].x, nxt.z - pts[i].z);
  }
  pts.toplamUzunluk = s;
  return pts;
}

function merdivenIndeksleriHesapla(pts) {
  // Her ~14 m'de bir 1.25 m merdiven boşluğu
  const merdivenMerkezleri = [];
  const aralik = pts.toplamUzunluk / Math.round(pts.toplamUzunluk / 14);
  for (let s = aralik * 0.5; s < pts.toplamUzunluk; s += aralik) {
    merdivenMerkezleri.push(s);
  }
  return merdivenMerkezleri;
}

function merdivenMi(s, merdivenMerkezleri, yariGen = 0.62) {
  for (const m of merdivenMerkezleri) {
    if (Math.abs(s - m) < yariGen) return true;
  }
  return false;
}

// --- Profil ekstrüzyonuyla iki katlı tribün, çatı, kafes kirişler ve merdivenler ---
function tribunKur(grup, pts, merdivenMerkezleri, izleGeo, izleMat, golgeAlanlar, yuksek) {
  const betonMat = izleMat(new THREE.MeshStandardMaterial({
    color: 0x4b535b, roughness: 0.9, metalness: 0.04, envMapIntensity: 0.45,
  }));
  const koltukMat = izleMat(new THREE.MeshStandardMaterial({
    color: 0x203549, roughness: 0.78, metalness: 0.05, envMapIntensity: 0.48,
  }));
  const fasyaMat = izleMat(new THREE.MeshStandardMaterial({
    color: 0x1d232a, roughness: 0.7, metalness: 0.2, envMapIntensity: 0.5,
  }));
  const catiMat = izleMat(new THREE.MeshStandardMaterial({
    color: 0x353d45, roughness: 0.65, metalness: 0.22, envMapIntensity: 0.35, side: THREE.DoubleSide,
  }));
  const catiSacMat = izleMat(new THREE.MeshStandardMaterial({
    color: 0x89a9be, roughness: 0.3, metalness: 0.1, transparent: true, opacity: 0.48, envMapIntensity: 0.35, side: THREE.DoubleSide,
  }));
  const kafesMat = izleMat(new THREE.MeshStandardMaterial({
    color: 0x626c76, roughness: 0.45, metalness: 0.6, envMapIntensity: 0.65,
  }));
  const merdivenMat = izleMat(new THREE.MeshStandardMaterial({
    color: 0x747c85, roughness: 0.92, metalness: 0.02, envMapIntensity: 0.35,
  }));

  // Profil yardımcısı: ardışık (d, y) segmentleri
  const profilRingGeo = (segmentList) => {
    const pos = [];
    const idx = [];
    const n = pts.length;
    for (const [d0, y0, d1, y1] of segmentList) {
      for (let i = 0; i < n; i++) {
        const p0 = pts[i];
        const p1 = pts[(i + 1) % n];
        const b = pos.length / 3;
        pos.push(
          p0.x + p0.nx * d0, y0, p0.z + p0.nz * d0,
          p1.x + p1.nx * d0, y0, p1.z + p1.nz * d0,
          p1.x + p1.nx * d1, y1, p1.z + p1.nz * d1,
          p0.x + p0.nx * d1, y1, p0.z + p0.nz * d1
        );
        idx.push(b, b + 1, b + 2, b, b + 2, b + 3);
      }
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
    geo.setIndex(idx);
    geo.computeVertexNormals();
    return izleGeo(geo);
  };

  // 1) Ön parapet + arka duvar + ara geçiş betonları
  const betonSeg = [
    [0.0, 0.0, 0.0, 1.15],     // ön iç parapet
    [0.0, 1.15, 0.42, 1.15],   // parapet üstü
    [0.42, 1.15, 0.42, 0.95],  // iç iniş
    [4.74, 3.65, 6.0, 3.65],   // orta yürüyüş yolu tabanı
    [6.0, 3.65, 6.0, 5.4],     // üst kat ön duvar
    [9.6, 8.4, 10.2, 8.4],     // arka üst yürüme
    [10.2, 8.4, 10.2, 10.4],   // arka duvar üst iç
    [10.2, 10.4, 10.7, 10.4],  // arka duvar tacı
    [10.7, 10.4, 10.7, 0.0],   // dış cephe duvarı (ışık sızmasını keser)
  ];
  // Basamak dikmeleri (beton)
  for (let r = 0; r < 6; r++) {
    const d = 0.42 + r * 0.72;
    const y = 0.95 + r * 0.45;
    betonSeg.push([d, y, d, y + 0.45]);
  }
  for (let r = 0; r < 5; r++) {
    const d = 6.0 + r * 0.72;
    const y = 5.4 + r * 0.6;
    betonSeg.push([d, y, d, y + 0.6]);
  }
  const betonMesh = new THREE.Mesh(profilRingGeo(betonSeg), betonMat);
  betonMesh.receiveShadow = yuksek;
  golgeAlanlar.push(betonMesh);
  grup.add(betonMesh);

  // 2) Basamak üst yüzeyleri (koyu lacivert koltuk rengi)
  const koltukSeg = [];
  for (let r = 0; r < 6; r++) {
    const d = 0.42 + r * 0.72;
    const y = 1.4 + r * 0.45;
    koltukSeg.push([d, y, d + 0.72, y]);
  }
  for (let r = 0; r < 5; r++) {
    const d = 6.0 + r * 0.72;
    const y = 6.0 + r * 0.6;
    koltukSeg.push([d, y, d + 0.72, y]);
  }
  const koltukMesh = new THREE.Mesh(profilRingGeo(koltukSeg), koltukMat);
  koltukMesh.receiveShadow = yuksek;
  golgeAlanlar.push(koltukMesh);
  grup.add(koltukMesh);

  // 3) Orta kat ve ön parapet koyu mimari fasya bandı
  const fasyaMesh = new THREE.Mesh(profilRingGeo([
    [-0.02, 1.06, -0.02, 1.18],
    [-0.02, 1.18, 0.44, 1.18],
    [5.95, 3.67, 5.95, 5.38],
  ]), fasyaMat);
  grup.add(fasyaMesh);

  // 4) Stadyum çatısı (arka saçak + ön yarı saydam kenar)
  const catiMesh = new THREE.Mesh(profilRingGeo([
    [3.8, 12.5, 11.1, 11.4],
    [11.1, 11.4, 11.1, 10.4],
  ]), catiMat);
  grup.add(catiMesh);

  const onCatiMesh = new THREE.Mesh(profilRingGeo([[2.2, 12.74, 3.8, 12.5]]), catiSacMat);
  grup.add(onCatiMesh);

  // 5) Çatı kafes kirişleri + arka taşıyıcı kolonlar (InstancedMesh, YXZ sırası ile doğru yöne eğimli)
  const kirisAdim = 4; // ~156 nokta / 4 = 39 kiriş
  const kirisSay = Math.floor(pts.length / kirisAdim);
  const kolonGeo = izleGeo(new THREE.BoxGeometry(0.42, 4.0, 0.42));
  const kiriGeo = izleGeo(new THREE.BoxGeometry(0.32, 0.42, 7.6));

  const kolonInst = new THREE.InstancedMesh(kolonGeo, kafesMat, kirisSay);
  const kiriInst = new THREE.InstancedMesh(kiriGeo, kafesMat, kirisSay);
  const dummy = new THREE.Object3D();
  dummy.rotation.order = "YXZ";

  for (let k = 0; k < kirisSay; k++) {
    const p = pts[k * kirisAdim];
    const aci = Math.atan2(p.nx, p.nz);

    dummy.position.set(p.x + p.nx * 10.45, 9.4, p.z + p.nz * 10.45);
    dummy.rotation.set(0, aci, 0);
    dummy.scale.set(1, 1, 1);
    dummy.updateMatrix();
    kolonInst.setMatrixAt(k, dummy.matrix);

    dummy.position.set(p.x + p.nx * 7.2, 11.74, p.z + p.nz * 7.2);
    dummy.rotation.set(0.15, aci, 0);
    dummy.updateMatrix();
    kiriInst.setMatrixAt(k, dummy.matrix);
  }
  grup.add(kolonInst, kiriInst);

  // 6) Yürüyüş merdiven basamakları (merdiven boşluklarında açık gri basamaklar)
  const merdivenAdimlar = [];
  for (const mS of merdivenMerkezleri) {
    // mS değerine en yakın çevre noktasını bul
    let enYakin = pts[0];
    let enFark = Infinity;
    for (const p of pts) {
      const f = Math.abs(p.s - mS);
      if (f < enFark) { enFark = f; enYakin = p; }
    }
    merdivenAdimlar.push(enYakin);
  }
  const basamakSay = merdivenAdimlar.length * 11;
  const basGeo = izleGeo(new THREE.BoxGeometry(1.15, 0.14, 0.7));
  const basInst = new THREE.InstancedMesh(basGeo, merdivenMat, basamakSay);
  let bi = 0;
  for (const p of merdivenAdimlar) {
    const aci = Math.atan2(p.nx, p.nz);
    for (let r = 0; r < 6; r++) {
      const d = 0.78 + r * 0.72;
      const y = 1.23 + r * 0.45;
      dummy.position.set(p.x + p.nx * d, y, p.z + p.nz * d);
      dummy.rotation.set(0, aci, 0);
      dummy.updateMatrix();
      basInst.setMatrixAt(bi++, dummy.matrix);
    }
    for (let r = 0; r < 5; r++) {
      const d = 6.36 + r * 0.72;
      const y = 5.78 + r * 0.6;
      dummy.position.set(p.x + p.nx * d, y, p.z + p.nz * d);
      dummy.rotation.set(0, aci, 0);
      dummy.updateMatrix();
      basInst.setMatrixAt(bi++, dummy.matrix);
    }
  }
  grup.add(basInst);
}

// --- InstancedMesh kalabalık (gövde + baş, merdiven boşlukları korunmuş, %75-85 doluluk) ---
function kalabalikKur(grup, pts, merdivenMerkezleri, izleGeo, izleMat, yuksek) {
  const rng = mulberry32(20261211);
  const koltuklar = [];
  const n = pts.length;

  const satirlar = [];
  for (let r = 0; r < 6; r++) satirlar.push({ d: 0.78 + r * 0.72, y: 1.4 + r * 0.45 });
  for (let r = 0; r < 5; r++) satirlar.push({ d: 6.36 + r * 0.72, y: 6.0 + r * 0.6 });

  const kiyafetPaleti = [
    0xe0546a, 0xc83e54, 0x9b2c3d, // hücum / ev sahibi tonları
    0x1fa5b8, 0x1a7f91, 0x1a4d66, // savunma / deplasman tonları
    0x272d34, 0x353d47, 0x4a525c, 0x202833, 0x5d646b, 0x7b8287, 0xc9ced1, 0x8b6f47, 0x38493c,
  ];
  const tenPaleti = [0xf0c9a8, 0xe2b28d, 0xc9926c, 0x9e6a47, 0x6f472f];

  for (const satir of satirlar) {
    for (let i = 0; i < n; i++) {
      const p0 = pts[i];
      const p1 = pts[(i + 1) % n];
      const x0 = p0.x + p0.nx * satir.d;
      const z0 = p0.z + p0.nz * satir.d;
      const x1 = p1.x + p1.nx * satir.d;
      const z1 = p1.z + p1.nz * satir.d;
      const segLen = Math.hypot(x1 - x0, z1 - z0);
      const adet = Math.max(1, Math.floor(segLen / 0.60));

      for (let j = 0; j < adet; j++) {
        const t = (j + 0.5) / adet;
        const sApprox = p0.s + t * ((p1.s > p0.s ? p1.s : pts.toplamUzunluk) - p0.s);
        if (merdivenMi(sApprox, merdivenMerkezleri, 0.65)) continue;
        // ~%83 doğal doluluk (~5600 seyirci)
        if (rng() > 0.83) continue;

        const x = x0 + (x1 - x0) * t + (rng() - 0.5) * 0.14;
        const z = z0 + (z1 - z0) * t + (rng() - 0.5) * 0.14;
        const nx = p0.nx + (p1.nx - p0.nx) * t;
        const nz = p0.nz + (p1.nz - p0.nz) * t;

        koltuklar.push({
          x: x + nx * (rng() - 0.5) * 0.08,
          y: satir.y,
          z: z + nz * (rng() - 0.5) * 0.08,
          boy: 0.9 + rng() * 0.2,
          yawSapma: (rng() - 0.5) * 0.28,
          kiyafet: kiyafetPaleti[Math.floor(rng() * kiyafetPaleti.length)],
          ten: tenPaleti[Math.floor(rng() * tenPaleti.length)],
        });
      }
    }
  }

  // Deterministik karıştırma: düşük kalite (1500) tüm stadyuma eşit dağılsın
  for (let i = koltuklar.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const tmp = koltuklar[i];
    koltuklar[i] = koltuklar[j];
    koltuklar[j] = tmp;
  }

  const maxSayi = Math.min(koltuklar.length, 6400);
  const dusukSayi = Math.min(1500, maxSayi);

  const govdeGeo = izleGeo(new THREE.CylinderGeometry(0.19, 0.23, 0.64, 6));
  const basGeo = izleGeo(new THREE.IcosahedronGeometry(0.135, 0));

  const govdeMat = izleMat(new THREE.MeshStandardMaterial({
    color: 0xffffff, roughness: 0.88, metalness: 0.0, envMapIntensity: 0.4,
  }));
  const basMat = izleMat(new THREE.MeshStandardMaterial({
    color: 0xffffff, roughness: 0.8, metalness: 0.0, envMapIntensity: 0.4,
  }));

  const govde = new THREE.InstancedMesh(govdeGeo, govdeMat, maxSayi);
  const bas = new THREE.InstancedMesh(basGeo, basMat, maxSayi);
  govde.frustumCulled = false;
  bas.frustumCulled = false;
  govde.name = "kalabalik-govde";
  bas.name = "kalabalik-bas";

  const dummy = new THREE.Object3D();
  const renk = new THREE.Color();

  for (let i = 0; i < maxSayi; i++) {
    const k = koltuklar[i];
    const yaw = Math.atan2(-k.x, -k.z) + k.yawSapma; // sahaya (0,0,0) bakar

    dummy.position.set(k.x, k.y + 0.32 * k.boy, k.z);
    dummy.rotation.set(0, yaw, 0);
    dummy.scale.set(1, k.boy, 1);
    dummy.updateMatrix();
    govde.setMatrixAt(i, dummy.matrix);
    renk.setHex(k.kiyafet);
    govde.setColorAt(i, renk);

    dummy.position.set(k.x, k.y + 0.74 * k.boy, k.z);
    dummy.rotation.set(0, yaw, 0);
    dummy.scale.set(1, 1, 1);
    dummy.updateMatrix();
    bas.setMatrixAt(i, dummy.matrix);
    renk.setHex(k.ten);
    bas.setColorAt(i, renk);
  }

  govde.instanceMatrix.needsUpdate = true;
  bas.instanceMatrix.needsUpdate = true;
  if (govde.instanceColor) govde.instanceColor.needsUpdate = true;
  if (bas.instanceColor) bas.instanceColor.needsUpdate = true;

  const baslangic = yuksek ? maxSayi : dusukSayi;
  govde.count = baslangic;
  bas.count = baslangic;

  grup.add(govde, bas);
  return { govde, bas, yuksekSayi: maxSayi, dusukSayi };
}

// --- 4 Köşe projektör ışık direği (ek gölge/SpotLight yok) ---
function isikDirekleriKur(grup, haleDoku, izleGeo, izleMat) {
  const direkler = new THREE.Group();
  direkler.name = "isik-direkleri";

  const celikMat = izleMat(new THREE.MeshStandardMaterial({
    color: 0x4f5862, roughness: 0.42, metalness: 0.65, envMapIntensity: 0.7,
  }));
  const kasaMat = izleMat(new THREE.MeshStandardMaterial({
    color: 0x252b31, roughness: 0.5, metalness: 0.5,
  }));
  const lambaMat = izleMat(new THREE.MeshStandardMaterial({
    color: 0xfff8e6,
    emissive: 0xfff0cc,
    emissiveIntensity: 3.0,
    roughness: 0.2,
  }));
  const haleMat = izleMat(new THREE.SpriteMaterial({
    map: haleDoku,
    color: 0xffe8b8,
    blending: THREE.AdditiveBlending,
    transparent: true,
    opacity: 0.42,
    depthWrite: false,
  }));

  const altDirekGeo = izleGeo(new THREE.CylinderGeometry(0.4, 0.58, 22, 10));
  const ustDirekGeo = izleGeo(new THREE.CylinderGeometry(0.24, 0.4, 18.5, 10));
  const yakaGeo = izleGeo(new THREE.CylinderGeometry(0.55, 0.55, 0.45, 10));
  const panelGeo = izleGeo(new THREE.BoxGeometry(5.6, 3.2, 0.35));
  const lambaGeo = izleGeo(new THREE.PlaneGeometry(4.9, 2.5));

  const koseler = [
    [-73.5, -53.5],
    [73.5, -53.5],
    [73.5, 53.5],
    [-73.5, 53.5],
  ];

  for (const [x, z] of koseler) {
    const kule = new THREE.Group();
    kule.position.set(x, 0, z);

    const alt = new THREE.Mesh(altDirekGeo, celikMat);
    alt.position.y = 11;
    const ust = new THREE.Mesh(ustDirekGeo, celikMat);
    ust.position.y = 31.25;
    const yaka = new THREE.Mesh(yakaGeo, celikMat);
    yaka.position.y = 22;
    kule.add(alt, ust, yaka);

    // Projektör kafası: saha merkezine (0, 0, 0) eğimli
    const kafa = new THREE.Group();
    kafa.position.set(0, 40.5, 0);
    kule.add(kafa); // lookAt dünya konumunu kullanır: önce kuleye ekle (kule konumu yukarıda ayarlı)
    kafa.lookAt(0, 0, 0);

    const panel = new THREE.Mesh(panelGeo, kasaMat);
    const lamba = new THREE.Mesh(lambaGeo, lambaMat);
    lamba.position.z = 0.19;
    kafa.add(panel, lamba);

    // Yumuşak eklemeli (AdditiveBlending) hale sprite'ı
    const hale = new THREE.Sprite(haleMat);
    hale.position.set(0, 40.5, 0);
    hale.scale.set(18, 18, 1);
    kule.add(hale);

    direkler.add(kule);
  }
  grup.add(direkler);
}

function haleDokusuOlustur() {
  const c = document.createElement("canvas");
  c.width = 128;
  c.height = 128;
  const ctx = c.getContext("2d");
  const g = ctx.createRadialGradient(64, 64, 2, 64, 64, 64);
  g.addColorStop(0.0, "rgba(255, 250, 235, 1.0)");
  g.addColorStop(0.25, "rgba(255, 236, 195, 0.55)");
  g.addColorStop(0.6, "rgba(255, 220, 160, 0.15)");
  g.addColorStop(1.0, "rgba(255, 210, 140, 0.0)");
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 128, 128);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function mulberry32(tohum) {
  let a = tohum >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
