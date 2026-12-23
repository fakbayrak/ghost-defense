// Top: ekose desen (12 beşgen) + yuvarlanma + yer gölgesi. main.js ve mac.js ortak kullanır.
// topKur(sahne) → { mesh, guncelle(t, hz, dt, yuvarla) }; t = topKonum() çıktısı, dt = oynatma süresi (hız çarpılmış), yuvarla: oynarken true.
import * as THREE from "three";

const SX = (x) => x - 52.5, SZ = (y) => 34 - y;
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

export function topKur(sahne) {
  const top = new THREE.Mesh(new THREE.SphereGeometry(0.11, 24, 16), new THREE.MeshStandardMaterial({ map: topDokusu(), roughness: 0.5, envMapIntensity: 0.6 }));
  top.castShadow = true; sahne.add(top);
  const golge = new THREE.Mesh(new THREE.CircleGeometry(0.2, 20), new THREE.MeshBasicMaterial({ color: 0x000000, transparent: true, opacity: 0.4, depthWrite: false }));
  golge.rotation.x = -Math.PI / 2; golge.renderOrder = 1; sahne.add(golge);
  const eks = new THREE.Vector3();
  return {
    mesh: top,
    guncelle(t, hz, dt, yuvarla) {
      const y = Math.max(t[2], 0.11);
      top.position.set(SX(t[0]), y, SZ(t[1]));
      golge.position.set(top.position.x, 0.03, top.position.z);
      golge.scale.setScalar(1 + Math.min(y, 6) * 0.15); golge.material.opacity = 0.4 / (1 + y * 0.5);
      if (yuvarla) { // yuvarlanma: dönüş ekseni = yukarı × hız
        const hx = t[3] * hz, hzz = -t[4] * hz, v = Math.hypot(hx, hzz);
        if (v > 0.05) top.rotateOnWorldAxis(eks.set(hzz, 0, -hx).normalize(), (v * dt) / 0.11);
      }
    },
  };
}
