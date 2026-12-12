// Gerçekçi 3D futbol sahası: PBR çim + biçim şeritleri, FIFA çizgileri, file'li kaleler, alçak bariyerler ve yedek kulübeleri.
// Koordinat sistemi: X ∈ [-52.5, +52.5] (105 m), Z ∈ [-34, +34] (68 m), Y = 0 zemin (oyuncular.js ve main.js ile birebir).
// API: sahaKur(sahne, { kalite, dokuYolu }) → { grup, zemin, hazir, kaliteAyarla(yeniKalite), yokEt() }
import * as THREE from "three";

const SAHA_U = 105;
const SAHA_G = 68;
const YARI_U = SAHA_U / 2; // 52.5
const YARI_G = SAHA_G / 2; // 34.0
const APRON_U = 130;
const APRON_G = 92;
const CIZGI_G = 0.12;
const CIZGI_Y = 0.012;

export function kaliteNormalize(k) {
  const s = String(k ?? "").trim().toLowerCase();
  return s === "dusuk" || s === "düşük" || s === "low" ? "dusuk" : "yuksek";
}

function dokuUrlCoz(base, dosya) {
  if (!base) return new URL(`./assets/doku/${dosya}`, import.meta.url).href;
  const temiz = String(base).endsWith("/") ? base : `${base}/`;
  return `${temiz}${dosya}`;
}

export function sahaKur(sahne, { kalite = "yuksek", dokuYolu } = {}) {
  let aktifKalite = kaliteNormalize(kalite);
  let yokEdildi = false;
  const grup = new THREE.Group();
  grup.name = "saha";
  sahne.add(grup);

  const dokular = [];
  const geometriler = [];
  const malzemeler = [];
  const golgeVerenler = [];

  const izleGeo = (g) => { geometriler.push(g); return g; };
  const izleMat = (m) => { malzemeler.push(m); return m; };
  const izleTex = (t) => { dokular.push(t); return t; };

  // --- Zemin malzemesi (hemen görünen fallback + onBeforeCompile biçim şeritleri & aşınma) ---
  const zeminMat = izleMat(new THREE.MeshStandardMaterial({
    color: 0x3b6e39,
    roughness: 0.88,
    metalness: 0.0,
    envMapIntensity: 0.42,
  }));
  zeminMat.userData.dokulu = false;
  cimShaderEkle(zeminMat);

  const zeminGeo = izleGeo(new THREE.PlaneGeometry(APRON_U, APRON_G, 1, 1));
  const zemin = new THREE.Mesh(zeminGeo, zeminMat);
  zemin.rotation.x = -Math.PI / 2;
  zemin.receiveShadow = true;
  zemin.userData.zemin = true;
  zemin.name = "saha-zemin";
  grup.add(zemin);

  // --- FIFA saha çizgileri ---
  const cizgiGeo = izleGeo(fifaCizgileriOlustur());
  const cizgiMat = izleMat(new THREE.MeshStandardMaterial({
    color: 0xf3f6f2,
    roughness: 0.85,
    metalness: 0.0,
    envMapIntensity: 0.35,
    polygonOffset: true,
    polygonOffsetFactor: -2,
    polygonOffsetUnits: -2,
  }));
  const cizgiler = new THREE.Mesh(cizgiGeo, cizgiMat);
  cizgiler.receiveShadow = true;
  cizgiler.name = "saha-cizgiler";
  grup.add(cizgiler);

  // --- 4 Köşe bayrağı ---
  const bayraklar = koseBayraklariKur(izleGeo, izleMat, golgeVerenler, aktifKalite === "yuksek");
  grup.add(bayraklar);

  // --- Kaleler ve fileler ---
  const fileDoku = izleTex(fileDokusuOlustur());
  const kaleler = kalelerKur(fileDoku, izleGeo, izleMat, golgeVerenler, aktifKalite === "yuksek");
  grup.add(kaleler);

  // --- Saha kenarı nötr alçak panolar ve iki yedek kulübesi (logo/yazı yok) ---
  const cevre = cevreVeKulubelerKur(izleGeo, izleMat, golgeVerenler, aktifKalite === "yuksek");
  grup.add(cevre);

  // --- PBR çim dokularını asenkron yükle ---
  const cimDokular = [];
  const yukleyici = new THREE.TextureLoader();
  const haritaYukle = (dosya, srgb = false) =>
    yukleyici.loadAsync(dokuUrlCoz(dokuYolu, dosya)).then((t) => {
      if (yokEdildi) { t.dispose(); return null; }
      t.wrapS = THREE.RepeatWrapping;
      t.wrapT = THREE.RepeatWrapping;
      // 105×68 m alanda ~36×24 tekrar yoğunluğunu 130×92 m aprona ölçekle
      t.repeat.set((APRON_U / SAHA_U) * 36, (APRON_G / SAHA_G) * 24);
      t.anisotropy = aktifKalite === "yuksek" ? 8 : 2;
      if (srgb) t.colorSpace = THREE.SRGBColorSpace;
      cimDokular.push(t);
      izleTex(t);
      return t;
    });

  const hazir = Promise.allSettled([
    haritaYukle("grass_color.jpg", true),
    haritaYukle("grass_normalgl.jpg", false),
    haritaYukle("grass_roughness.jpg", false),
    haritaYukle("grass_ambientocclusion.jpg", false),
  ]).then((sonuclar) => {
    if (yokEdildi) return;
    const [col, norm, rough, ao] = sonuclar.map((r) => (r.status === "fulfilled" ? r.value : null));
    if (col) {
      zeminMat.map = col;
      // Grass004 ham dokusunun sarımsı zeytin tonunu doğal stadyum çimi yeşiline dengeler
      zeminMat.color.setHex(0x88c486);
      zeminMat.userData.dokulu = true;
    }
    if (norm) {
      zeminMat.normalMap = norm;
      zeminMat.normalScale.set(0.65, 0.65);
    }
    if (rough) {
      zeminMat.roughnessMap = rough;
      zeminMat.roughness = 1.0; // gerçek aralık shader içinde [0.72, 0.96] olarak ölçeklenir
    }
    if (ao) {
      zeminMat.aoMap = ao;
      zeminMat.aoMapIntensity = 0.45;
    }
    zeminMat.needsUpdate = true;
  });

  function kaliteAyarla(yeniKalite) {
    aktifKalite = kaliteNormalize(yeniKalite);
    const yuksek = aktifKalite === "yuksek";
    for (const t of cimDokular) {
      t.anisotropy = yuksek ? 8 : 2;
      t.needsUpdate = true;
    }
    fileDoku.anisotropy = yuksek ? 4 : 1;
    fileDoku.needsUpdate = true;
    for (const m of golgeVerenler) m.castShadow = yuksek;
  }

  function yokEt() {
    if (yokEdildi) return;
    yokEdildi = true;
    sahne.remove(grup);
    for (const g of geometriler) g.dispose();
    for (const m of malzemeler) m.dispose();
    for (const t of dokular) t.dispose();
  }

  return { grup, zemin, hazir, kaliteAyarla, yokEt };
}

// --- Çim shader modülasyonu: dünya-X biçim şeritleri, saha dışı koyulaşma, kale önü/orta aşınma, anti-tiling ---
function cimShaderEkle(mat) {
  mat.customProgramCacheKey = () => "saha-cim-v1";
  mat.onBeforeCompile = (sh) => {
    sh.vertexShader = sh.vertexShader
      .replace("#include <common>", "#include <common>\nvarying vec3 vSahaPos;")
      .replace(
        "#include <begin_vertex>",
        "#include <begin_vertex>\nvSahaPos = (modelMatrix * vec4(transformed, 1.0)).xyz;"
      );

    sh.fragmentShader = sh.fragmentShader
      .replace("#include <common>", "#include <common>\nvarying vec3 vSahaPos;")
      .replace(
        "#include <color_fragment>",
        `#include <color_fragment>
        vec2 p = vSahaPos.xz;
        float icX = step(abs(p.x), 52.5);
        float icZ = step(abs(p.y), 34.0);
        float oyunAlani = icX * icZ;

        // 18 adet dünya-X biçim şeridi (yumuşak kenarlı, z-fighting yok)
        float seritGen = 105.0 / 18.0;
        float u = (p.x + 52.5) / seritGen;
        float idx = floor(u);
        float f = fract(u);
        float kenar = smoothstep(0.0, 0.025, f) * (1.0 - smoothstep(0.975, 1.0, f));
        float parite = mod(idx, 2.0);
        float seritTon = mix(0.89, 1.11, mix(0.5, parite, kenar));

        // Çok hafif makro çim varyasyonu (tekrar izini kırar)
        float makro = 0.96 + 0.08 * (0.5 + 0.5 * sin(p.x * 0.27 + cos(p.y * 0.31) * 1.4));
        diffuseColor.rgb *= mix(0.84, seritTon, oyunAlani) * makro;

        // Kale önü, penaltı ve başlama noktası aşınması (lineer uzayda doğal koyu-toprak tonu)
        float dKale = length(vec2(max(0.0, 48.8 - abs(p.x)), max(0.0, abs(p.y) - 3.0)));
        float kaleAsinma = (1.0 - smoothstep(0.0, 2.2, dKale)) * step(abs(p.x), 52.55);
        float ortaAsinma = 1.0 - smoothstep(0.3, 1.9, length(p));
        float penaltiAsinma = 1.0 - smoothstep(0.2, 0.9, length(vec2(abs(p.x) - 41.5, p.y)));
        float asinma = clamp(kaleAsinma * 0.42 + ortaAsinma * 0.25 + penaltiAsinma * 0.22, 0.0, 0.45);
        diffuseColor.rgb = mix(diffuseColor.rgb, diffuseColor.rgb * vec3(1.18, 0.92, 0.62) * 0.86, asinma);

        // Saha çevresi bariyer dışı koyu stadyum apronu
        float disApron = max(smoothstep(56.4, 57.0, abs(p.x)), smoothstep(37.9, 38.5, abs(p.y)));
        diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.085, 0.105, 0.10), disApron);`
      )
      .replace(
        "#include <roughnessmap_fragment>",
        `#include <roughnessmap_fragment>
        // Ham roughnessMap (~0.27 ort.) gerçekçi çim aralığına [0.74, 0.96] çekilir
        roughnessFactor = clamp(0.70 + roughnessFactor * 0.32, 0.72, 0.96);
        float sGen = 105.0 / 18.0;
        float sParite = mod(floor((vSahaPos.x + 52.5) / sGen), 2.0);
        float icAlan = step(abs(vSahaPos.x), 52.5) * step(abs(vSahaPos.z), 34.0);
        roughnessFactor = clamp(roughnessFactor + mix(-0.045, 0.045, sParite) * icAlan, 0.68, 0.98);
        float aMask = max(smoothstep(56.4, 57.0, abs(vSahaPos.x)), smoothstep(37.9, 38.5, abs(vSahaPos.z)));
        roughnessFactor = mix(roughnessFactor, 0.92, aMask);`
      );
  };
}

// --- Tek birleştirilmiş BufferGeometry ile FIFA ölçülü saha çizgileri ---
function fifaCizgileriOlustur() {
  const pos = [];
  const nrm = [];
  const idx = [];

  const quad = (x0, z0, x1, z1, x2, z2, x3, z3) => {
    const b = pos.length / 3;
    pos.push(
      x0, CIZGI_Y, z0,
      x1, CIZGI_Y, z1,
      x2, CIZGI_Y, z2,
      x3, CIZGI_Y, z3
    );
    for (let i = 0; i < 4; i++) nrm.push(0, 1, 0);
    idx.push(b, b + 1, b + 2, b, b + 2, b + 3);
  };

  const cizgi = (x0, z0, x1, z1, w = CIZGI_G) => {
    const dx = x1 - x0;
    const dz = z1 - z0;
    const len = Math.hypot(dx, dz);
    if (len < 1e-6) return;
    const nx = (dz / len) * (w * 0.5);
    const nz = (-dx / len) * (w * 0.5);
    quad(
      x0 + nx, z0 + nz,
      x0 - nx, z0 - nz,
      x1 - nx, z1 - nz,
      x1 + nx, z1 + nz
    );
  };

  const dikdortgen = (x0, z0, x1, z1) => {
    const h = CIZGI_G * 0.5;
    const minX = Math.min(x0, x1), maxX = Math.max(x0, x1);
    const minZ = Math.min(z0, z1), maxZ = Math.max(z0, z1);
    cizgi(minX - h, minZ, maxX + h, minZ);
    cizgi(minX - h, maxZ, maxX + h, maxZ);
    cizgi(minX, minZ - h, minX, maxZ + h);
    cizgi(maxX, minZ - h, maxX, maxZ + h);
  };

  const yay = (cx, cz, r, a0, a1, seg = 48, w = CIZGI_G) => {
    const hw = w * 0.5;
    const rIn = r - hw;
    const rOut = r + hw;
    for (let i = 0; i < seg; i++) {
      const t0 = a0 + ((a1 - a0) * i) / seg;
      const t1 = a0 + ((a1 - a0) * (i + 1)) / seg;
      const c0 = Math.cos(t0), s0 = Math.sin(t0);
      const c1 = Math.cos(t1), s1 = Math.sin(t1);
      quad(
        cx + rOut * c0, cz + rOut * s0,
        cx + rIn * c0, cz + rIn * s0,
        cx + rIn * c1, cz + rIn * s1,
        cx + rOut * c1, cz + rOut * s1
      );
    }
  };

  const disk = (cx, cz, r, seg = 20) => {
    const cIdx = pos.length / 3;
    pos.push(cx, CIZGI_Y, cz);
    nrm.push(0, 1, 0);
    for (let i = 0; i <= seg; i++) {
      const a = (2 * Math.PI * i) / seg;
      pos.push(cx + r * Math.cos(a), CIZGI_Y, cz + r * Math.sin(a));
      nrm.push(0, 1, 0);
    }
    for (let i = 1; i <= seg; i++) idx.push(cIdx, cIdx + i + 1, cIdx + i);
  };

  // Dış sınırlar ve orta çizgi
  dikdortgen(-YARI_U, -YARI_G, YARI_U, YARI_G);
  cizgi(0, -YARI_G, 0, YARI_G);

  // Orta daire ve başlama noktası
  yay(0, 0, 9.15, 0, Math.PI * 2, 64);
  disk(0, 0, 0.22, 20);

  // Ceza sahaları (16.5 × 40.32), kale alanları (5.5 × 18.32), penaltı noktaları (±41.5)
  for (const s of [-1, 1]) {
    const kaleX = s * YARI_U;
    const ic = -s;
    dikdortgen(kaleX, -20.16, kaleX + ic * 16.5, 20.16);
    dikdortgen(kaleX, -9.16, kaleX + ic * 5.5, 9.16);
    disk(s * 41.5, 0, 0.2, 18);
  }

  // Ceza yayları (ceza sahası dışındaki bölüm)
  const alpha = Math.acos(5.5 / 9.15);
  yay(-41.5, 0, 9.15, -alpha, alpha, 32);
  yay(41.5, 0, 9.15, Math.PI - alpha, Math.PI + alpha, 32);

  // 4 Köşe yayı (r = 1.0 m)
  yay(-YARI_U, -YARI_G, 1.0, 0, Math.PI / 2, 16);
  yay(YARI_U, -YARI_G, 1.0, Math.PI / 2, Math.PI, 16);
  yay(YARI_U, YARI_G, 1.0, Math.PI, Math.PI * 1.5, 16);
  yay(-YARI_U, YARI_G, 1.0, Math.PI * 1.5, Math.PI * 2, 16);

  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
  geo.setAttribute("normal", new THREE.Float32BufferAttribute(nrm, 3));
  geo.setIndex(idx);
  return geo;
}

// --- 4 Köşe bayrağı ---
function koseBayraklariKur(izleGeo, izleMat, golgeVerenler, golgeAcik) {
  const g = new THREE.Group();
  g.name = "kose-bayraklari";

  const direkGeo = izleGeo(new THREE.CylinderGeometry(0.025, 0.028, 1.5, 10));
  const direkMat = izleMat(new THREE.MeshStandardMaterial({ color: 0xf1f3ef, roughness: 0.45, metalness: 0.1 }));

  const flamaGeo = izleGeo(new THREE.BufferGeometry());
  flamaGeo.setAttribute("position", new THREE.Float32BufferAttribute([
    0, 0.0, 0,
    0.38, -0.1, 0.04,
    0, -0.24, 0,
  ], 3));
  flamaGeo.computeVertexNormals();

  const kirmiziMat = izleMat(new THREE.MeshStandardMaterial({
    color: 0xd9383a, roughness: 0.65, side: THREE.DoubleSide,
  }));
  const sariMat = izleMat(new THREE.MeshStandardMaterial({
    color: 0xe6b82e, roughness: 0.65, side: THREE.DoubleSide,
  }));

  const koseler = [
    [-YARI_U, -YARI_G, 0.4, kirmiziMat],
    [YARI_U, -YARI_G, 2.7, sariMat],
    [YARI_U, YARI_G, -2.5, kirmiziMat],
    [-YARI_U, YARI_G, -0.5, sariMat],
  ];

  for (const [x, z, rot, fMat] of koseler) {
    const direk = new THREE.Mesh(direkGeo, direkMat);
    direk.position.set(x, 0.75, z);
    direk.castShadow = golgeAcik;
    golgeVerenler.push(direk);

    const flama = new THREE.Mesh(flamaGeo, fMat);
    flama.position.set(x, 1.48, z);
    flama.rotation.y = rot;
    g.add(direk, flama);
  }
  return g;
}

// --- Prosedürel kare/elmas kale ağı dokusu ---
function fileDokusuOlustur() {
  const c = document.createElement("canvas");
  c.width = 128;
  c.height = 128;
  const ctx = c.getContext("2d");
  ctx.clearRect(0, 0, 128, 128);
  ctx.strokeStyle = "rgba(245, 248, 245, 0.92)";
  ctx.lineWidth = 4;

  // Hafif elmas/kare ağ örgüsü (dikişsiz tekrar eder)
  for (let i = -128; i <= 256; i += 32) {
    ctx.beginPath();
    ctx.moveTo(i, 0);
    ctx.lineTo(i + 128, 128);
    ctx.stroke();

    ctx.beginPath();
    ctx.moveTo(i, 128);
    ctx.lineTo(i + 128, 0);
    ctx.stroke();
  }
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 4;
  return tex;
}

// --- Kaleler (direkler, destek boruları, doğal sarkmalı fileler) ---
function kalelerKur(fileDoku, izleGeo, izleMat, golgeVerenler, golgeAcik) {
  const g = new THREE.Group();
  g.name = "kaleler";

  const direkMat = izleMat(new THREE.MeshStandardMaterial({
    color: 0xf4f6f4, roughness: 0.32, metalness: 0.15, envMapIntensity: 0.65,
  }));
  const destekMat = izleMat(new THREE.MeshStandardMaterial({
    color: 0x8f98a0, roughness: 0.42, metalness: 0.55, envMapIntensity: 0.65,
  }));
  const fileMat = izleMat(new THREE.MeshStandardMaterial({
    map: fileDoku,
    transparent: true,
    opacity: 0.78,
    alphaTest: 0.08,
    depthWrite: false,
    roughness: 0.8,
    side: THREE.DoubleSide,
  }));

  const direkR = 0.06;
  const yuk = 2.44;
  const yariGen = 3.66;
  const derin = 2.4;

  const dikGeo = izleGeo(new THREE.CylinderGeometry(direkR, direkR, yuk, 16));
  const ustGeo = izleGeo(new THREE.CylinderGeometry(direkR, direkR, yariGen * 2 + direkR * 2, 16));
  const arkaTabanGeo = izleGeo(new THREE.CylinderGeometry(0.032, 0.032, yariGen * 2, 10));
  const yanTabanGeo = izleGeo(new THREE.CylinderGeometry(0.032, 0.032, derin, 10));
  const arkaDirekGeo = izleGeo(new THREE.CylinderGeometry(0.032, 0.032, yuk - 0.15, 10));

  for (const s of [-1, 1]) {
    const kale = new THREE.Group();
    const xOn = s * YARI_U;
    const xArka = s * (YARI_U + derin);

    // Ön iki direk
    for (const zSign of [-1, 1]) {
      const direk = new THREE.Mesh(dikGeo, direkMat);
      direk.position.set(xOn, yuk / 2, zSign * yariGen);
      direk.castShadow = golgeAcik;
      golgeVerenler.push(direk);
      kale.add(direk);
    }

    // Üst direk (crossbar)
    const ust = new THREE.Mesh(ustGeo, direkMat);
    ust.position.set(xOn, yuk, 0);
    ust.rotation.x = Math.PI / 2;
    ust.castShadow = golgeAcik;
    golgeVerenler.push(ust);
    kale.add(ust);

    // Arka ve yan taban çerçevesi
    const arkaTaban = new THREE.Mesh(arkaTabanGeo, destekMat);
    arkaTaban.position.set(xArka, 0.032, 0);
    arkaTaban.rotation.x = Math.PI / 2;
    kale.add(arkaTaban);

    for (const zSign of [-1, 1]) {
      const yanTaban = new THREE.Mesh(yanTabanGeo, destekMat);
      yanTaban.position.set((xOn + xArka) / 2, 0.032, zSign * yariGen);
      yanTaban.rotation.z = Math.PI / 2;
      kale.add(yanTaban);

      // Arka dikey destek ve üst kol
      const arkaDik = new THREE.Mesh(arkaDirekGeo, destekMat);
      arkaDik.position.set(xArka, (yuk - 0.15) / 2, zSign * yariGen);
      kale.add(arkaDik);

      const kol = boruKur(
        new THREE.Vector3(xOn, yuk, zSign * yariGen),
        new THREE.Vector3(xArka, yuk - 0.15, zSign * yariGen),
        0.03,
        destekMat,
        izleGeo
      );
      kale.add(kol);
    }

    // Sarkmalı file panelleri (üst + arka + 2 yan)
    const fileGeo = izleGeo(fileAgGeometrisi(xOn, xArka, yuk, yariGen, s));
    const file = new THREE.Mesh(fileGeo, fileMat);
    file.renderOrder = 1;
    kale.add(file);

    g.add(kale);
  }
  return g;
}

function boruKur(p0, p1, r, mat, izleGeo) {
  const dir = new THREE.Vector3().subVectors(p1, p0);
  const len = dir.length();
  const mesh = new THREE.Mesh(izleGeo(new THREE.CylinderGeometry(r, r, len, 8)), mat);
  mesh.position.copy(p0).addScaledVector(dir, 0.5);
  mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir.normalize());
  return mesh;
}

function fileAgGeometrisi(xOn, xArka, yuk, yariGen, yon) {
  const pos = [];
  const uv = [];
  const idx = [];

  // Parametrik ızgara paneli ekler; sU, sV dokunun ağ tekrar sıklığını belirler
  const panelEkle = (nu, nv, sU, sV, fn) => {
    const base = pos.length / 3;
    for (let j = 0; j <= nv; j++) {
      const v = j / nv;
      for (let i = 0; i <= nu; i++) {
        const u = i / nu;
        const [x, y, z] = fn(u, v);
        pos.push(x, y, z);
        uv.push(u * sU, v * sV);
      }
    }
    for (let j = 0; j < nv; j++) {
      for (let i = 0; i < nu; i++) {
        const a = base + j * (nu + 1) + i;
        const b = a + 1;
        const c = a + (nu + 1);
        const d = c + 1;
        idx.push(a, b, d, a, d, c);
      }
    }
  };

  const xTop = (u) => xOn + (xArka - xOn) * u;
  const derin = Math.abs(xArka - xOn);

  // Üst panel (doğal orta sarkma)
  panelEkle(14, 6, 18, 6, (u, v) => {
    const z = -yariGen + 2 * yariGen * u;
    const x = xTop(v);
    const y = yuk - 0.15 * v - 0.11 * Math.sin(Math.PI * u) * Math.sin(Math.PI * v);
    return [x, y, z];
  });

  // Arka panel (hafif içe doğru gerilim)
  panelEkle(14, 6, 18, 6, (u, v) => {
    const z = -yariGen + 2 * yariGen * u;
    const y = 0.03 + (yuk - 0.18) * v;
    const x = xArka - yon * 0.09 * Math.sin(Math.PI * u) * Math.sin(Math.PI * v);
    return [x, y, z];
  });

  // İki yan panel
  for (const zSign of [-1, 1]) {
    const z = zSign * yariGen;
    panelEkle(6, 6, derin * 2.5, 6, (u, v) => {
      const x = xTop(u);
      const y = 0.03 + (yuk - 0.15 * u - 0.03) * v;
      const ic = -zSign * 0.05 * Math.sin(Math.PI * u) * Math.sin(Math.PI * v);
      return [x, y, z + ic];
    });
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
  geo.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2));
  geo.setIndex(idx);
  geo.computeVertexNormals();
  return geo;
}

// --- Sade nötr çevresel bariyerler + iki cam çatılı yedek kulübesi (logo/yazı yok) ---
function cevreVeKulubelerKur(izleGeo, izleMat, golgeVerenler, golgeAcik) {
  const g = new THREE.Group();
  g.name = "saha-cevre";

  const panoMat = izleMat(new THREE.MeshStandardMaterial({
    color: 0x22292f, roughness: 0.86, metalness: 0.08, envMapIntensity: 0.35,
  }));
  const ustRayMat = izleMat(new THREE.MeshStandardMaterial({
    color: 0x3a434b, roughness: 0.65, metalness: 0.25, envMapIntensity: 0.45,
  }));

  const panoEkle = (uzunluk, x, z, dikeyZ = false) => {
    const mesh = new THREE.Mesh(izleGeo(new THREE.BoxGeometry(uzunluk, 0.92, 0.24)), panoMat);
    mesh.position.set(x, 0.46, z);
    mesh.receiveShadow = true;

    const ray = new THREE.Mesh(izleGeo(new THREE.BoxGeometry(uzunluk + 0.04, 0.05, 0.28)), ustRayMat);
    ray.position.set(x, 0.945, z);

    if (dikeyZ) {
      mesh.rotation.y = Math.PI / 2;
      ray.rotation.y = Math.PI / 2;
    }
    g.add(mesh, ray);
  };

  // Kale arkaları (x = ±56.5)
  panoEkle(72, -56.5, 0, true);
  panoEkle(72, 56.5, 0, true);

  // Kamera tarafı taç çizgisi (z = +38.0)
  panoEkle(110, 0, 38.0, false);

  // Karşı taç çizgisi (z = -38.0): ortada yedek kulübeleri için boşluk bırak, kalan bölümlere pano koy
  panoEkle(34, -39.0, -38.0, false);
  panoEkle(14, 0, -38.0, false);
  panoEkle(34, 39.0, -38.0, false);

  // İki küçük cam çatılı yedek kulübesi (z = -37.2, sahaya +Z yönüne bakar)
  const cerceveMat = izleMat(new THREE.MeshStandardMaterial({
    color: 0x2a3138, roughness: 0.45, metalness: 0.6, envMapIntensity: 0.6,
  }));
  const camMat = izleMat(new THREE.MeshStandardMaterial({
    color: 0x9ec0d1,
    roughness: 0.14,
    metalness: 0.1,
    transparent: true,
    opacity: 0.36,
    envMapIntensity: 0.9,
    side: THREE.DoubleSide,
  }));
  const solKoltukMat = izleMat(new THREE.MeshStandardMaterial({ color: 0x5c2630, roughness: 0.65 }));
  const sagKoltukMat = izleMat(new THREE.MeshStandardMaterial({ color: 0x1b4e57, roughness: 0.65 }));

  for (const [xMerkez, koltukMat] of [[-13.5, solKoltukMat], [13.5, sagKoltukMat]]) {
    const kulube = yedekKulubesiYap(cerceveMat, camMat, koltukMat, izleGeo, golgeVerenler, golgeAcik);
    kulube.position.set(xMerkez, 0, -37.4);
    g.add(kulube);
  }

  return g;
}

function yedekKulubesiYap(cerceveMat, camMat, koltukMat, izleGeo, golgeVerenler, golgeAcik) {
  const k = new THREE.Group();
  const gen = 8.4;
  const derin = 1.65;
  const yuk = 2.05;

  // Taban platformu
  const taban = new THREE.Mesh(izleGeo(new THREE.BoxGeometry(gen, 0.08, derin)), cerceveMat);
  taban.position.set(0, 0.04, 0);
  taban.receiveShadow = true;
  k.add(taban);

  // Çelik dikmeler
  const direkGeo = izleGeo(new THREE.BoxGeometry(0.07, yuk, 0.07));
  for (const x of [-gen / 2 + 0.05, 0, gen / 2 - 0.05]) {
    const d = new THREE.Mesh(direkGeo, cerceveMat);
    d.position.set(x, yuk / 2, -derin / 2 + 0.05);
    d.castShadow = golgeAcik;
    golgeVerenler.push(d);
    k.add(d);
  }

  // Eğimli çatı kirişleri + cam çatı + arka cam duvar
  const arkaCam = new THREE.Mesh(izleGeo(new THREE.PlaneGeometry(gen - 0.14, yuk - 0.16)), camMat);
  arkaCam.position.set(0, yuk / 2, -derin / 2 + 0.06);
  k.add(arkaCam);

  const cati = new THREE.Mesh(izleGeo(new THREE.BoxGeometry(gen, 0.05, derin + 0.25)), camMat);
  cati.position.set(0, yuk + 0.06, 0.05);
  cati.rotation.x = 0.14;
  k.add(cati);

  for (const x of [-gen / 2 + 0.04, gen / 2 - 0.04]) {
    const yanCam = new THREE.Mesh(izleGeo(new THREE.BoxGeometry(0.04, yuk - 0.1, derin)), camMat);
    yanCam.position.set(x, yuk / 2, 0);
    k.add(yanCam);
  }

  // Sıralı basit koltuklar (8 adet)
  const kolGeo = izleGeo(new THREE.BoxGeometry(0.46, 0.56, 0.42));
  for (let i = 0; i < 8; i++) {
    const kol = new THREE.Mesh(kolGeo, koltukMat);
    kol.position.set(-3.15 + i * 0.9, 0.48, -0.22);
    k.add(kol);
  }
  return k;
}
