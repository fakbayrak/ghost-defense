// Kamera denetimi (yayın / oyuncu gözü / serbest): main.js (segment sahnesi) ve mac.js (maç modu) ortak kullanır.
// Koordinat: veri (x, y) metre → sahne (x-52.5, yükseklik, 34-y). Top t = topKonum() çıktısı [x, y, z, vx, vy, vz] (birim/kare).
// Kullanım: const kd = kameraKur(kamera, orbit); her çizimde kd.guncelle(dt, t, hz, oyuncuKonum); kd.mod; kd.modAyarla(m, ilkKur, topT)
// oyuncuKonum: göz modunda seçili oyuncunun {x, z} sahne konumu (ya da null → kamera değişmez).
import * as THREE from "three";

const SX = (x) => x - 52.5, SZ = (y) => 34 - y;
const kenet = (x, a, b) => Math.min(Math.max(x, a), b);
const aciSar = (a) => Math.atan2(Math.sin(a), Math.cos(a));
const duz = (t) => t * t * (3 - 2 * t);
const AZALT = matchMedia("(prefers-reduced-motion: reduce)").matches;
const _q = new URLSearchParams(location.search); // ?yayinY=&yayinZ=&yayinBak= : yayın kamerası ayarı (deneme)
const GOZ_Y = 1.7, YAYIN_Y = +_q.get("yayinY") || 9, YAYIN_Z = +_q.get("yayinZ") || 48, YAYIN_BAK = +_q.get("yayinBak") || 0.85;
const GECIS_S = AZALT ? 0.001 : 0.9, BAKIS_SINIR = 1.75; // 100° baş dönüşü
export const KAMERA_AD = { yayin: "yayın", goz: "oyuncu gözü", serbest: "serbest" };

export function kameraKur(kamera, orbit) {
  const ref = { pos: new THREE.Vector3(), quat: new THREE.Quaternion(), fov: 32, near: 0.3 };
  const gecis = { t: 1, pos: new THREE.Vector3(), quat: new THREE.Quaternion(), fov: 32 };
  const yy = { ilk: true, x: 0, z: 0, fov: 30 };
  const gz = { ilk: true, prev: new THREE.Vector3(), vx: 0, vz: 0, heading: 0, yaw: 0, pitch: 0 };
  const _m = new THREE.Matrix4(), _up = new THREE.Vector3(0, 1, 0), _t = new THREE.Vector3(), _p = new THREE.Vector3();
  let sonFov = 0;
  const lookQuat = (pos, hedef, out) => { _m.lookAt(pos, hedef, _up); return out.setFromRotationMatrix(_m); };

  // Yayın: ana tribün yüksekliğinden, topu (hız önceden okunarak) yumuşak izleyen pan + hafif zoom.
  function yayinPozu(dt, t, hz) {
    const bx = SX(t[0]), bz = SZ(t[1]), vx = t[3] * hz, vz = -t[4] * hz;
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
  function gozPozu(dt, t, konum) {
    if (!konum) return false;
    const p = _p.set(konum.x, 0, konum.z);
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

  const d = {
    mod: "yayin",
    sifirla() { yy.ilk = true; gz.ilk = true; },
    gozSifirla() { gz.ilk = true; },
    gecisYok() { gecis.t = 1; },
    guncelle(dt, t, hz, konum) {
      if (d.mod === "serbest") { orbit.update(); return; }
      if (!(d.mod === "yayin" ? yayinPozu(dt, t, hz) : gozPozu(dt, t, konum))) return;
      if (gecis.t < 1) { // yumuşak kamera geçişi
        gecis.t = Math.min(1, gecis.t + dt / GECIS_S);
        const k = duz(gecis.t);
        kamera.position.lerpVectors(gecis.pos, ref.pos, k); kamera.quaternion.slerpQuaternions(gecis.quat, ref.quat, k);
        kamera.fov = gecis.fov + (ref.fov - gecis.fov) * k;
      } else { kamera.position.copy(ref.pos); kamera.quaternion.copy(ref.quat); kamera.fov = ref.fov; }
      if (kamera.near !== ref.near || kamera.fov !== sonFov) { kamera.near = ref.near; kamera.updateProjectionMatrix(); }
      sonFov = kamera.fov;
    },
    // topT: serbest kameranın bakacağı top konumu [x, y, ...] (yoksa orta nokta)
    modAyarla(m, ilkKur = false, topT = null) {
      const onceki = d.mod; d.mod = m;
      orbit.enabled = m === "serbest";
      if (m === "serbest") {
        if (ilkKur || onceki === "serbest") { kamera.position.set(0, 42, 78); kamera.lookAt(0, 0, 0); }
        kamera.fov = 45; kamera.near = 0.3; kamera.updateProjectionMatrix(); // yayın/göz kamerasından gelen fov (78°) ve near kalmasın
        const t = topT ?? [52.5, 34, 0];
        orbit.target.set(SX(t[0]), 0, SZ(t[1])); orbit.update();
      } else {
        gecis.pos.copy(kamera.position); gecis.quat.copy(kamera.quaternion); gecis.fov = kamera.fov;
        gecis.t = ilkKur ? 1 : 0; // ilk kurulumda geçiş yok
        if (m === "goz") gz.ilk = true;
      }
    },
  };
  return d;
}
