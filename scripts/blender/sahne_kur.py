"""Sahne JSON'undan (outputs/sahne3d/*.json) sinematik Blender sahnesi kurar (başsız).

Çağrı (proje kökünden):
  "C:/Program Files/Blender Foundation/Blender 5.3/blender.exe" --background --python scripts/blender/sahne_kur.py -- \
      --sahne outputs/sahne3d/J03WOH_seg101.json --cikis outputs/render/J03WOH_seg101.blend [--kare N --kontrol-png yol]
Seçenekler: --fps 50 · --goz <oyuncu 0-21> (oyuncu gözü kamerası bu oyuncuda) · --aydinlatma gece|gunduz · --cozunurluk 960x540
  · --ornek 24 (yalnız kontrol karesi) · --kare ile kontrol karesi (sahne kare no, 1'den) render edilir, süre basılır.

Koordinat: JSON (x [0,105], y [0,68], hücum soldan sağa) -> Blender (x-52.5, y-34, z yukarı), saha merkezi orijin. Birim m.
Düzen: Koleksiyonlar Saha / Tribun / Oyuncular / Hayalet / Kamera. Görüntü katmanları: Ana (hepsi), Gercek (hayalet yok),
  Hayalet (yalnız hayalet; gerçek sahne holdout). Varsayılan yalnız Ana render edilir (render.py --katmanlar ile açılır).
Varlıklar (git dışı): web3d/assets/oyuncu.glb (Mixamo Shannon + 10 klip, scripts/mixamo_glb.py çıktısı), web3d/assets/doku/*.
Hayalet = modelin ürettiği TİPİK savunma (ideal değil); gerçek savunmacıya turuncu-camgöbeği bağ şeridiyle bağlanır.
"""
import argparse
import json
import math
import os
import sys
import time

import bpy
import bmesh
import numpy as np
from mathutils import Euler, Matrix, Quaternion, Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import klip_ekle  # noqa: E402  (A10: ek Mixamo klipleri)

KOK = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
VARLIK = os.path.join(KOK, "web3d", "assets")
GLB = os.path.join(VARLIK, "oyuncu.glb")
HDRI = os.path.join(VARLIK, "doku", "stadium_01_2k.hdr")
DOKU = os.path.join(VARLIK, "doku", "grass_")
SX, SY = 52.5, 34.0  # JSON -> Blender kaydırma
FADE_SN, PARCA_SN, FADE_OLAY_SN = 0.24, 0.25, 0.08  # klip geçiş karışımı ve oynatma hızı güncelleme parçası (saniye; kareye fps ile çevrilir)

# --- Oyuncu mantığı: web3d/oyuncular.js ile aynı eşikler (fikir portu) ---
# DOĞAL klip hızları: klip_hiz_olc.py ile ölçüldü (basan ayağın gövdeye göre geri hızı; köksüz klip). web3d/oyuncular.js tablosu run/sprint'te 5,0/7,5 idi
# -> Blender'da ayak ~%40 kayıyordu. Oynatma hızı = yer hızı / doğal hız (TS sınırı içinde).
HIZ = {"walk": 1.25, "jog": 1.9, "run": 2.9, "sprint": 4.7, "jog_back": 1.8, "strafe_l": 2.6, "strafe_r": 1.9, "gk_side": 1.9,
       "jog_fd_a": 2.0, "jog_fd_b": 1.9, "jog_bd_a": 1.7, "jog_bd_b": 2.0}  # klip_hiz_olc ile (24 fps sahne); çapraz klipler A10
TS = {"walk": (0.6, 1.4), "jog": (0.7, 1.5), "run": (0.8, 1.45), "sprint": (0.8, 1.5), "jog_back": (0.6, 1.5),
      "strafe_l": (0.6, 1.5), "strafe_r": (0.6, 1.5), "gk_side": (0.6, 1.5),
      "jog_fd_a": (0.6, 1.5), "jog_fd_b": (0.6, 1.5), "jog_bd_a": (0.6, 1.5), "jog_bd_b": (0.6, 1.5)}
DIAG = {"jog_fd_a", "jog_fd_b", "jog_bd_a", "jog_bd_b"}
OLAY = klip_ekle.OLAY  # vuruş/karşılama klipleri: {ad: (temas sn, kırpma sn|None)}
BAKAR = {"idle", "gk_idle", "jog_back", "strafe_l", "strafe_r", "gk_side"} | DIAG | set(OLAY)
ESIK = [0.5, 1.6, 2.4, 3.8]  # idle|walk|jog|run|sprint sınırları (m/s), doğal hızlara göre
SEVIYE = {"idle": 0, "gk_idle": 0, "walk": 1, "jog": 2, "jog_back": 2, "strafe_l": 2, "strafe_r": 2, "gk_side": 2, "run": 3, "sprint": 4,
          "jog_fd_a": 2, "jog_fd_b": 2, "jog_bd_a": 2, "jog_bd_b": 2, **{k: 1 for k in OLAY}}
SEYIR = {"walk", "jog", "run", "sprint", "jog_back", "strafe_l", "strafe_r"} | DIAG  # adım fazı eşlenebilen klipler
MIN_DURUM = 0.3
RENK = {"hucum": (0.80, 0.07, 0.10), "savunma": (0.05, 0.16, 0.55), "gk_hucum": (0.95, 0.62, 0.05), "gk_savunma": (0.10, 0.55, 0.20)}
HAYALET_RENK = (0.25, 0.85, 1.0)


# ------------------------------------------------------------------ veri
def veri_oku(yol, aralik=None):
    """Sahne JSON -> dict. Maç modunda (zaman aralığı) yalnız bu fonksiyon değişir: aynı alanları döndürmeli."""
    d = json.load(open(yol, encoding="utf-8"))
    n = len(d["t"])
    a, b = aralik or (0, n)
    xy = np.array(d["xy"], float).reshape(n, 22, 2)[a:b]
    out = dict(hz=float(d["hz"]), oyuncular=d["oyuncular"], xy=xy, maske=np.array(d["maske"], bool)[a:b],
               top=np.array(d["top"], float)[a:b], ad=f'{d.get("mac", "mac")}_seg{d.get("segment", 0)}',
               hayalet=np.array(d["hayalet"], float).reshape(n, 11, 2)[a:b] if d.get("hayalet") else None)
    assert xy.shape[1] == 22 and len(d["oyuncular"]) == 22
    return out


def catmull(dizi, f):
    """Düzgün aralıklı Catmull-Rom; dizi [n,c], f kesirli indeks [m] -> [m,c]."""
    n = len(dizi)
    a = np.clip(np.floor(f).astype(int), 0, n - 1)
    w = np.clip(f - a, 0, 1)[:, None]
    p1, p2 = dizi[a], dizi[np.minimum(a + 1, n - 1)]
    p0, p3 = dizi[np.maximum(a - 1, 0)], dizi[np.minimum(a + 2, n - 1)]
    return 0.5 * (2 * p1 + (p2 - p0) * w + (2 * p0 - 5 * p1 + 4 * p2 - p3) * w**2 + (-p0 + 3 * p1 - 3 * p2 + p3) * w**3)


def doldur(dizi, maske):
    """Maske dışı kareleri geçerli komşular arasında doğrusal doldur (eğriyi çöp veri bozmasın)."""
    if maske.all() or not maske.any():
        return dizi
    i = np.arange(len(dizi))
    return np.stack([np.interp(i, i[maske], dizi[maske, k]) for k in range(dizi.shape[1])], 1)


def us(a):
    return np.unwrap(a)


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def bant(ath, onceki):
    """Hareket yönü ile bakış yönü arasındaki |açı| (rad) -> yön bandı; ±0,1 rad histerezis. Bantlar doğal klip yönlerine (0/43/93/137/180°) göre."""
    adlar = ["ileri", "fd", "yan", "bd", "geri"]; k = adlar.index(onceki) if onceki in adlar else 0
    b = 0
    for j, e in enumerate((0.5, 1.2, 1.95, 2.75)):
        if ath > e + (-0.1 if k > j else 0.1):
            b = j + 1
    return adlar[b]


def top_olaylari(poz_hepsi, top, fps):
    """Top hızındaki ani değişimden (vuruş/karşılama) oyuncu başına olaylar: {oyuncu: [(kare, 'vur'|'al')]}.
    Kural pencere.top_sahibi ile aynı ruhta (oyuncu topa <1,3 m, top yerde z<1 m); vuruş: sonra ≥10 m/s ve ≥5 m/s artış, karşılama: önce ≥5, ≥2,5 m/s düşüş.
    shortcut: dripling dokunuşları (küçük Δv) elenir, kafa vuruşu yok; gerekirse eşikler ve kafa klibi eklenir."""
    dt = 1.0 / fps
    v = np.gradient(top, dt, axis=0)
    k = max(1, int(0.1 * fps)); ker = np.ones(k) / k
    v = np.stack([np.convolve(v[:, c], ker, mode="same") for c in range(3)], 1)
    w = max(1, int(0.12 * fps)); N = len(top)
    dv = np.zeros(N)
    dv[w:N - w] = np.linalg.norm(v[2 * w:] - v[:N - 2 * w], axis=1)
    out = {}
    for i in range(w, N - w):
        if dv[i] < 4.0 or dv[i] < dv[max(0, i - int(0.3 * fps)):i + int(0.3 * fps)].max() or top[i, 2] > 1.0:
            continue
        d = np.hypot(*(poz_hepsi[i] - top[i, :2]).T); j = int(d.argmin())
        if d[j] > 1.3:
            continue
        sb, sa = np.linalg.norm(v[i - w]), np.linalg.norm(v[i + w])
        tip = "vur" if (sa >= 10 and sa - sb >= 5) else "al" if (sb >= 5 and sb - sa >= 2.5) else None
        if tip:
            out.setdefault(j, []).append((i, tip))
    return out


def hareket_olaylari(vs, fps):
    """Hız vektörü [N,2] -> [(kare, tip)]: tip donus_sol/donus_sag/donus_sprint/donus_180/donus_180b, durma, kalkis. Yalnız kaynak verideki gerçek olaylar:
    dönüş: ±0,4 sn'de yön değişimi ≥57° ve her iki ucta hız ≥ jog (1,8 m/s); durma: ≥3 m/s'den 0,6 sn içinde <1 m/s'ye; kalkış: <0,6 m/s'den 0,8 sn içinde ≥3 m/s'ye."""
    N = len(vs); sp = np.hypot(vs[:, 0], vs[:, 1]); h = np.unwrap(np.arctan2(vs[:, 1], vs[:, 0]))
    w = int(0.4 * fps); out = []; son = {}
    def uygun(i, tur):
        return i - son.get(tur, -10**9) > 1.5 * fps
    for i in range(w, N - w):
        if min(sp[i - w], sp[i + w]) >= 1.8 and sp[i - w:i + w + 1].min() >= 1.2:
            d = h[i + w] - h[i - w]
            if abs(d) >= 1.0 and uygun(i, "d"):
                # yerel tepe: ±0,3 sn içinde daha büyük |Δ| yok
                if all(abs(h[min(N - 1, j + w)] - h[max(0, j - w)]) <= abs(d) + 1e-9 for j in range(max(w, i - w), min(N - w, i + w))):
                    ort = float(sp[i - w:i + w + 1].mean())
                    if abs(d) >= 2.4:
                        tip = "donus_180" if d < 0 else "donus_180b"
                    elif ort >= 4.2 and d < 0:
                        tip = "donus_sprint"
                    else:
                        tip = "donus_sol" if d > 0 else "donus_sag"
                    out.append((i, tip)); son["d"] = i
        j = int(0.6 * fps); k = int(0.8 * fps)
        if i + j < N and i >= 1 and sp[i - 1] >= 1.0 > sp[i] and sp[max(0, i - j):i].max() >= 3.0 and uygun(i, "s"):
            out.append((i, "durma")); son["s"] = i
        if i + k < N and sp[i - 1] < 1.0 <= sp[i] and sp[max(0, i - w):i].max() < 0.6 and sp[i:i + k].max() >= 3.0 and uygun(i, "k"):
            out.append((i, "kalkis")); son["k"] = i
    return out


def olay_klibi(tip, hiz):
    """Olay türü + oyuncu hızı -> klip adı (yoksa None). Klip yoksa (FBX bulunamadı) olay atlanır."""
    ad = None
    if tip.startswith("donus") or tip in ("durma", "kalkis"):
        ad = {"durma": "durma_a"}.get(tip, tip)
    elif tip == "vur":
        ad = "vur" if hiz < 0.8 else "vur_kos" if hiz < 5.5 else None
    elif hiz < 1.5:
        ad = "karsila"
    return ad if ad and ad in bpy.data.actions else None


def klip_hareketi(poz, top, kaleci, fps, olaylar=None, hayalet=False):
    """poz [N,2] m (Blender), top [N,3] -> yaw [N] (rad, dünya), klip [N] ad, hiz [N], oran [N] (oynatma hızı).
    olaylar: [(kare, 'vur'|'al')] -> temas karesine hizalı vuruş/karşılama klibi (A10)."""
    dt = 1.0 / fps
    v = np.gradient(poz, dt, axis=0)
    N = len(poz)
    k = 1 - math.exp(-dt / 0.12)
    vs = np.empty_like(v); vs[0] = v[0]
    for i in range(1, N):
        vs[i] = vs[i - 1] + (v[i] - vs[i - 1]) * k
    hiz = np.hypot(vs[:, 0], vs[:, 1])
    yaw = 0.0; gidis = 0.0; yavas = True; simdi = "gk_idle" if kaleci else "idle"; yon = "ileri"; durum_t = 1.0
    diag_var = DIAG <= set(bpy.data.actions.keys())
    evk = [None] * N  # olay klibi: temas karesi klibin temas anına oturur
    ek_var = "donus_sag" in bpy.data.actions
    for c, tip in (olaylar or []) + (hareket_olaylari(vs, fps) if (ek_var and not kaleci and not hayalet) else []):
        ad = olay_klibi(tip, hiz[c])
        if ad is None:
            continue
        T, kes = klip_ekle.olay_zaman(ad); a0, a1 = bpy.data.actions[ad].frame_range
        L = (a1 - a0) if kes is None else min(a1 - a0, kes * fps)
        s0 = c - round(T * fps); e0 = s0 + round(L - FADE_OLAY_SN * fps)
        if s0 < 0 or e0 > N or any(evk[s0:e0]):
            continue
        evk[s0:e0] = [ad] * (e0 - s0)
        if not hayalet:
            print(f"OLAY_YERLESTI {ad} t={c / fps:.2f}s hiz={hiz[c]:.1f}")
    yaws, klipler = np.zeros(N), []
    for i in range(N):
        durum_t += dt
        L = top[i, :2] - poz[i]
        bakis = math.atan2(L[1], L[0]) if np.hypot(*L) > 0.5 else yaw
        yavas = hiz[i] < 1.0 + (0.15 if yavas else -0.15)
        if i == 0:
            yaw = bakis if yavas else math.atan2(vs[i, 1], vs[i, 0])
        if not yavas:
            gidis = math.atan2(vs[i, 1], vs[i, 0])
        th = wrap(gidis - bakis); ath = abs(th)
        onceki, lv = SEVIYE[simdi], 0
        for j, e in enumerate(ESIK):
            if hiz[i] > e + (-0.3 if onceki > j else 0.3):
                lv = j + 1
        if lv == 0:
            klip = "gk_idle" if kaleci else "idle"
        elif lv == 1:
            klip = "walk"
        elif lv == 2 and not kaleci and diag_var:
            yon = bant(ath, yon)  # ileri / çapraz / yan / çapraz-geri / geri
            sol = th > 0
            klip = {"ileri": "jog", "fd": "jog_fd_b" if sol else "jog_fd_a", "yan": "strafe_l" if sol else "strafe_r",
                    "bd": "jog_bd_b" if sol else "jog_bd_a", "geri": "jog_back"}[yon]
        elif lv == 2:
            if ath > 2.0 - (0.2 if yon == "geri" else 0):
                klip, yon = "jog_back", "geri"
            elif ath > 1.13 - (0.2 if yon == "yan" else 0):
                klip, yon = ("gk_side" if kaleci else "strafe_l" if th > 0 else "strafe_r"), "yan"
            else:
                klip, yon = "jog", "ileri"
        else:
            klip = "run" if lv == 3 else "sprint"
        if lv not in (0, 2):
            yon = "ileri"
        if kaleci and lv == 1 and ath > 1.13:
            klip = "gk_side"
        if simdi in OLAY and not evk[i]:
            durum_t = 9.0  # olay bitti: bekleme kilidi olay klibini uzatmasın
        if klip != simdi and i > 0 and durum_t < MIN_DURUM:
            klip = simdi
        if evk[i]:
            klip = evk[i]
        if klip != simdi:
            simdi, durum_t = klip, 0.0
        klipler.append(simdi)
        hedef = bakis if (simdi in BAKAR or yavas) else gidis
        sinir = (2.5 if yavas else 9.0) * dt
        if i > 0:
            yaw += max(-sinir, min(sinir, wrap(hedef - yaw) * (1 - math.exp(-dt / 0.13))))
        yaws[i] = yaw
    oran = np.array([float(np.clip(h / HIZ[c], *TS[c])) if c in HIZ else 1.0 for h, c in zip(hiz, klipler)])
    return us(yaws), klipler, hiz, oran


# ------------------------------------------------------------------ animasyon yardımcıları
_cb = {}


def kanal(nesne, yol, idx, kareler, degerler, sabit=False):
    """nesne.<yol>[idx] için her karede anahtar (Blender 5 dilimli eylem). kareler/degerler numpy."""
    ad = nesne.animation_data or nesne.animation_data_create()
    if nesne not in _cb:
        act = bpy.data.actions.new(nesne.name + "_ac")
        slot = act.slots.new("OBJECT", nesne.name)
        ad.action = act; ad.action_slot = slot
        _cb[nesne] = act.layers.new("K").strips.new(type="KEYFRAME").channelbag(slot, ensure=True)
    fc = _cb[nesne].fcurves.new(yol, index=idx)
    n = len(kareler)
    fc.keyframe_points.add(n)
    fc.keyframe_points.foreach_set("co", np.stack([kareler, degerler], 1).astype(np.float32).ravel())
    if sabit:
        for kp in fc.keyframe_points:
            kp.interpolation = "CONSTANT"
    else:
        for kp in fc.keyframe_points:
            kp.interpolation = "LINEAR"
    fc.update()


def koleksiyon(ad, ust=None):
    c = bpy.data.collections.new(ad)
    (ust or bpy.context.scene.collection).children.link(c)
    return c


def baglan(o, c):
    for k in list(o.users_collection):
        k.objects.unlink(o)
    c.objects.link(o)
    return o


def malzeme(ad, renk=(0.5, 0.5, 0.5), rough=0.6, metal=0.0, emis=None, emis_guc=0.0):
    m = bpy.data.materials.new(ad)
    pb = m.node_tree.nodes["Principled BSDF"]
    pb.inputs["Base Color"].default_value = (*renk, 1)
    pb.inputs["Roughness"].default_value = rough
    pb.inputs["Metallic"].default_value = metal
    if emis:
        pb.inputs["Emission Color"].default_value = (*emis, 1)
        pb.inputs["Emission Strength"].default_value = emis_guc
    return m


def mesh_nesne(ad, bm, mat, c):
    me = bpy.data.meshes.new(ad)
    bm.to_mesh(me); bm.free()
    o = bpy.data.objects.new(ad, me)
    c.objects.link(o)
    if mat:
        me.materials.append(mat)
    return o


# ------------------------------------------------------------------ saha
def seritler(bm, p0, p1, w, z=0.005):
    d = Vector((p1[0] - p0[0], p1[1] - p0[1], 0)); d.normalize()
    n = Vector((-d.y, d.x, 0)) * (w / 2)
    v = [bm.verts.new((p0[0] + s * n.x, p0[1] + s * n.y, z)) for s in (1, -1)] + \
        [bm.verts.new((p1[0] + s * n.x, p1[1] + s * n.y, z)) for s in (-1, 1)]
    bm.faces.new(v)


def yay(bm, c, r, a0, a1, w=0.12, z=0.005, adim=48):
    pts = [(c[0] + r * math.cos(a0 + (a1 - a0) * i / adim), c[1] + r * math.sin(a0 + (a1 - a0) * i / adim)) for i in range(adim + 1)]
    for p, q in zip(pts[:-1], pts[1:]):
        seritler(bm, p, q, w, z)


def cizgiler():
    """IFAB ölçüleri (m): 105x68, ceza sahası 40,32x16,5, kale alanı 18,32x5,5, penaltı noktası 11, merkez/penaltı yayı 9,15."""
    bm = bmesh.new(); w = 0.12; X, Y = 52.5, 34.0
    for (a, b) in [((-X, -Y), (X, -Y)), ((-X, Y), (X, Y)), ((-X, -Y), (-X, Y)), ((X, -Y), (X, Y)), ((0, -Y), (0, Y))]:
        seritler(bm, a, b, w)
    yay(bm, (0, 0), 9.15, 0, 2 * math.pi, w, adim=96)
    for s in (-1, 1):  # s=-1 sol kale
        gx = s * X
        for (dy, dd) in ((20.16, 16.5), (9.16, 5.5)):  # (yarı genişlik, derinlik)
            ix = gx - s * dd
            seritler(bm, (ix, -dy), (ix, dy), w); seritler(bm, (gx, -dy), (ix, -dy), w); seritler(bm, (gx, dy), (ix, dy), w)
        sp = gx - s * 11
        yay(bm, (sp, 0), 0.22, 0, 2 * math.pi, 0.4, adim=16)  # nokta (dolgu için kalın halka)
        a = math.acos((16.5 - 11) / 9.15)  # penaltı yayı sahaya taşan kısım
        base = 0 if s == -1 else math.pi
        yay(bm, (sp, 0), 9.15, base - a, base + a, w)
    yay(bm, (0, 0), 0.22, 0, 2 * math.pi, 0.4, adim=16)
    for sx in (-1, 1):  # köşe yayları r=1
        for sy in (-1, 1):
            a0 = {(1, 1): math.pi, (-1, 1): 1.5 * math.pi, (-1, -1): 0, (1, -1): 0.5 * math.pi}[(sx, sy)]
            yay(bm, (sx * X, sy * Y), 1.0, a0, a0 + math.pi / 2, w, adim=12)
    return bm


def cim_ton(N, L, pos):
    """Ortak çim tonu (RGBA soketi): iki yeşil arası büyük ölçekli gürültü x biçme şeridi (x / 5,25 m) x parlaklık gürültüleri.
    Zemin ve yaprak malzemesi AYNI fonksiyonu kullanır: yakın çim diski ile uzak saha arasında ton farkı olmasın."""
    sep = N.new("ShaderNodeSeparateXYZ"); L.new(pos, sep.inputs[0])
    dv = N.new("ShaderNodeMath"); dv.operation = "DIVIDE"; dv.inputs[1].default_value = 5.25; L.new(sep.outputs["X"], dv.inputs[0])
    fl = N.new("ShaderNodeMath"); fl.operation = "FLOOR"; L.new(dv.outputs[0], fl.inputs[0])
    md = N.new("ShaderNodeMath"); md.operation = "MODULO"; md.inputs[1].default_value = 2.0; L.new(fl.outputs[0], md.inputs[0])
    ton = N.new("ShaderNodeMapRange"); ton.inputs["To Min"].default_value = 0.72; ton.inputs["To Max"].default_value = 1.0; L.new(md.outputs[0], ton.inputs["Value"])

    def gurultu(olcek, ayrinti, lo, hi):
        g = N.new("ShaderNodeTexNoise"); g.inputs["Scale"].default_value = olcek; g.inputs["Detail"].default_value = ayrinti
        L.new(pos, g.inputs["Vector"])
        r = N.new("ShaderNodeMapRange"); r.inputs["From Min"].default_value = 0.3; r.inputs["From Max"].default_value = 0.7
        r.inputs["To Min"].default_value = lo; r.inputs["To Max"].default_value = hi; L.new(g.outputs["Fac"], r.inputs["Value"])
        return r.outputs["Result"]
    renk_f = gurultu(0.06, 3.0, 0.0, 1.0); par_a = gurultu(0.08, 3.0, 0.82, 1.18); par_b = gurultu(1.4, 2.0, 0.9, 1.1)
    yesil = N.new("ShaderNodeMix"); yesil.data_type = "RGBA"
    yesil.inputs["A"].default_value = (0.065, 0.24, 0.028, 1); yesil.inputs["B"].default_value = (0.10, 0.21, 0.02, 1)
    L.new(renk_f, yesil.inputs["Factor"])
    c = yesil.outputs["Result"]
    for f in (ton.outputs["Result"], par_a, par_b):
        m = N.new("ShaderNodeMix"); m.data_type = "RGBA"; m.blend_type = "MULTIPLY"; m.inputs[0].default_value = 1.0
        L.new(c, m.inputs["A"]); L.new(f, m.inputs["B"]); c = m.outputs["Result"]
    return c


def cim_malzemesi():
    m = bpy.data.materials.new("Cim")
    nt = m.node_tree; N = nt.nodes; L = nt.links
    pb = N["Principled BSDF"]
    tc = N.new("ShaderNodeNewGeometry")  # dünya konumu (nesne ölçeğinden bağımsız)
    mp1 = N.new("ShaderNodeMapping"); mp1.inputs["Scale"].default_value = (0.5, 0.5, 0.5)  # ~2 m doku
    mp2 = N.new("ShaderNodeMapping"); mp2.inputs["Scale"].default_value = (0.11, 0.11, 0.11)  # tekrarı kıran büyük ölçek
    L.new(tc.outputs["Position"], mp1.inputs["Vector"]); L.new(tc.outputs["Position"], mp2.inputs["Vector"])

    def img(ad, renk_uzayi, mp):
        t = N.new("ShaderNodeTexImage")
        t.image = bpy.data.images.load(DOKU + ad + ".jpg"); t.image.colorspace_settings.name = renk_uzayi
        t.image.pack()
        L.new(mp.outputs["Vector"], t.inputs["Vector"])
        return t
    c1, c2 = img("color", "sRGB", mp1), img("color", "sRGB", mp2)
    mix = N.new("ShaderNodeMix"); mix.data_type = "RGBA"; mix.blend_type = "MULTIPLY"; mix.inputs[0].default_value = 1.0
    L.new(c1.outputs["Color"], mix.inputs["A"]); L.new(c2.outputs["Color"], mix.inputs["B"])
    bw = N.new("ShaderNodeRGBToBW"); L.new(mix.outputs["Result"], bw.inputs["Color"])
    dk = N.new("ShaderNodeMapRange"); dk.inputs["From Min"].default_value = 0.04; dk.inputs["From Max"].default_value = 0.4
    dk.inputs["To Min"].default_value = 0.6; dk.inputs["To Max"].default_value = 1.3; L.new(bw.outputs["Val"], dk.inputs["Value"])
    cm = N.new("ShaderNodeMix"); cm.data_type = "RGBA"; cm.blend_type = "MULTIPLY"; cm.inputs[0].default_value = 1.0
    L.new(cim_ton(N, L, tc.outputs["Position"]), cm.inputs["A"])  # doku yalnız parlaklık/detay verir
    L.new(dk.outputs["Result"], cm.inputs["B"]); L.new(cm.outputs["Result"], pb.inputs["Base Color"])
    pb.inputs["Roughness"].default_value = 0.9
    pb.inputs["Specular IOR Level"].default_value = 0.15  # sıyırma açısında gri parlama (uzak saha açık/gri görünüyordu)
    nm = img("normalgl", "Non-Color", mp1)
    nn = N.new("ShaderNodeNormalMap"); nn.inputs["Strength"].default_value = 0.5
    L.new(nm.outputs["Color"], nn.inputs["Color"]); L.new(nn.outputs["Normal"], pb.inputs["Normal"])
    return m


def yaprak_gn(cim_mat, yaprak_nesne, odak):
    """Odak (top izleyen boş) yakınında yaprak örnekleri: puan dağıt -> uzaktakileri sil -> yaprak instance."""
    ng = bpy.data.node_groups.new("CimYaprak", "GeometryNodeTree")
    I = ng.interface
    I.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    I.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N = ng.nodes; L = ng.links
    gi = N.new("NodeGroupInput"); go = N.new("NodeGroupOutput")
    oi = N.new("GeometryNodeObjectInfo"); oi.inputs["Object"].default_value = odak
    pos = N.new("GeometryNodeInputPosition")
    dist = N.new("ShaderNodeVectorMath"); dist.operation = "DISTANCE"
    L.new(pos.outputs[0], dist.inputs[0]); L.new(oi.outputs["Location"], dist.inputs[1])
    # yüz seçimi: yüz merkezi odağa YARICAP+2 içinde; nokta silme: tam yarıçap dışı
    yaricap = 15.0
    sel = N.new("FunctionNodeCompare"); sel.data_type = "FLOAT"; sel.operation = "LESS_THAN"; sel.inputs[1].default_value = yaricap + 2.0
    L.new(dist.outputs["Value"], sel.inputs[0])
    dag = N.new("GeometryNodeDistributePointsOnFaces"); dag.distribute_method = "RANDOM"; dag.inputs["Density"].default_value = 450.0
    L.new(gi.outputs[0], dag.inputs["Mesh"]); L.new(sel.outputs["Result"], dag.inputs["Selection"])
    d2 = N.new("ShaderNodeVectorMath"); d2.operation = "DISTANCE"
    L.new(pos.outputs[0], d2.inputs[0]); L.new(oi.outputs["Location"], d2.inputs[1])
    uzak = N.new("FunctionNodeCompare"); uzak.data_type = "FLOAT"; uzak.operation = "GREATER_THAN"; uzak.inputs[1].default_value = yaricap
    L.new(d2.outputs["Value"], uzak.inputs[0])
    dl = N.new("GeometryNodeDeleteGeometry"); dl.domain = "POINT"
    L.new(dag.outputs["Points"], dl.inputs["Geometry"]); L.new(uzak.outputs["Result"], dl.inputs["Selection"])
    yo = N.new("GeometryNodeObjectInfo"); yo.inputs["Object"].default_value = yaprak_nesne; yo.transform_space = "ORIGINAL"
    rnd = N.new("FunctionNodeRandomValue"); rnd.data_type = "FLOAT_VECTOR"
    rnd.inputs["Min"].default_value = (0, 0, 0); rnd.inputs["Max"].default_value = (0.0, 0.0, 6.2832)
    ol = N.new("GeometryNodeInstanceOnPoints")
    L.new(dl.outputs["Geometry"], ol.inputs["Points"]); L.new(yo.outputs["Geometry"], ol.inputs["Instance"])
    L.new(rnd.outputs[0], ol.inputs["Rotation"])
    rs = N.new("FunctionNodeRandomValue"); rs.data_type = "FLOAT"; rs.inputs["Min"].default_value = 0.6; rs.inputs["Max"].default_value = 1.3
    sol = N.new("ShaderNodeMapRange"); sol.inputs["From Min"].default_value = yaricap - 6.0; sol.inputs["From Max"].default_value = yaricap
    sol.inputs["To Min"].default_value = 1.0; sol.inputs["To Max"].default_value = 0.0  # kenara doğru yaprak küçülür (disk kenarı belli olmasın)
    L.new(d2.outputs["Value"], sol.inputs["Value"])
    cp = N.new("ShaderNodeMath"); cp.operation = "MULTIPLY"; L.new(rs.outputs[0], cp.inputs[0]); L.new(sol.outputs["Result"], cp.inputs[1])
    L.new(cp.outputs[0], ol.inputs["Scale"])
    L.new(ol.outputs["Instances"], go.inputs[0])
    return ng


def yaprak_nesnesi(c):
    bm = bmesh.new()  # eğri bir yaprak: 3 dilimli ince üçgen şerit (~4 üçgen), 12 cm
    pts = [(-0.004, 0, 0), (0.004, 0, 0), (-0.003, 0.01, 0.05), (0.003, 0.01, 0.05), (-0.0015, 0.03, 0.095), (0.0015, 0.03, 0.095), (0, 0.06, 0.12)]
    v = [bm.verts.new(p) for p in pts]
    for a in (0, 2, 4):
        bm.faces.new((v[a], v[a + 1], v[a + 3], v[a + 2])) if a < 4 else bm.faces.new((v[4], v[5], v[6]))
    m = bpy.data.materials.new("Yaprak"); nt = m.node_tree; N = nt.nodes; L = nt.links
    g = N.new("ShaderNodeNewGeometry")
    ac = N.new("ShaderNodeMix"); ac.data_type = "RGBA"; ac.blend_type = "MULTIPLY"; ac.inputs[0].default_value = 1.0
    ac.inputs["B"].default_value = (1.12, 1.12, 1.12, 1)  # yaprak diski çıplak zeminden koyu kalıyordu (disk kenarında ton farkı)
    L.new(cim_ton(N, L, g.outputs["Position"]), ac.inputs["A"]); L.new(ac.outputs["Result"], N["Principled BSDF"].inputs["Base Color"])
    N["Principled BSDF"].inputs["Roughness"].default_value = 0.7
    o = mesh_nesne("YaprakKaynak", bm, m, c)
    o.hide_render = True; o.hide_viewport = True
    return o


def kale(c, s):
    """s=-1 sol kale. Direkler 12 cm, çıta, ağ: ızgara + Wireframe (basit ağ görünümü)."""
    X = s * 52.5; mat = malzeme("Direk", (0.95, 0.95, 0.95), 0.35)
    bm = bmesh.new()
    for y in (-3.66, 3.66):
        bmesh.ops.create_cone(bm, cap_ends=True, segments=10, radius1=0.06, radius2=0.06, depth=2.44,
                              matrix=Matrix.Translation((X, y, 1.22)))
    bmesh.ops.create_cone(bm, cap_ends=True, segments=10, radius1=0.06, radius2=0.06, depth=7.44,
                          matrix=Matrix.Translation((X, 0, 2.44)) @ Euler((math.pi / 2, 0, 0)).to_matrix().to_4x4())
    mesh_nesne(f"Kale{s}_direk", bm, mat, c)
    # ağ: 4 yüz (arka, 2 yan, üst); derinlik arkada 2,2 m (üstte 2,0), ızgara 0,25 m
    bn = bmesh.new()
    dx = s * 2.2
    def panel(p0, p1, p2, p3, nu, nv):
        vs = [[bn.verts.new(Vector(p0).lerp(p1, i / nu).lerp(Vector(p3).lerp(p2, i / nu), j / nv)) for j in range(nv + 1)] for i in range(nu + 1)]
        for i in range(nu):
            for j in range(nv):
                bn.faces.new((vs[i][j], vs[i + 1][j], vs[i + 1][j + 1], vs[i][j + 1]))
    panel((X + dx, -3.66, 0), (X + dx, 3.66, 0), (X + dx, 3.66, 1.9), (X + dx, -3.66, 1.9), 30, 8)  # arka
    for y in (-3.66, 3.66):
        panel((X, y, 0), (X + dx, y, 0), (X + dx, y, 1.9), (X, y, 2.44), 9, 8)  # yan (üst kenar eğimli)
    panel((X, -3.66, 2.44), (X, 3.66, 2.44), (X + dx, 3.66, 1.9), (X + dx, -3.66, 1.9), 30, 9)  # üst
    o = mesh_nesne(f"Kale{s}_ag", bn, malzeme("Ag", (0.9, 0.9, 0.9), 0.8), c)
    w = o.modifiers.new("Tel", "WIREFRAME"); w.thickness = 0.012; w.use_replace = True
    return o


def kal_malzeme(ad, renkler, k):
    """Seyirci malzemesi: Object Info 'Random' x k -> kesir -> sabit renk rampası (örnek başına rastgele renk; k kanalları ilişkisizleştirir)."""
    m = bpy.data.materials.new(ad); nt = m.node_tree; N = nt.nodes; L = nt.links
    oi = N.new("ShaderNodeObjectInfo"); mu = N.new("ShaderNodeMath"); mu.operation = "MULTIPLY"; mu.inputs[1].default_value = k
    fr = N.new("ShaderNodeMath"); fr.operation = "FRACT"; kr = N.new("ShaderNodeValToRGB"); kr.color_ramp.interpolation = "CONSTANT"
    n = len(renkler)
    kr.color_ramp.elements[0].color = (*renkler[0], 1); kr.color_ramp.elements[1].position = 1 / n; kr.color_ramp.elements[1].color = (*renkler[1], 1)
    for i in range(2, n):
        e = kr.color_ramp.elements.new(i / n); e.color = (*renkler[i], 1)
    L.new(oi.outputs["Random"], mu.inputs[0]); L.new(mu.outputs[0], fr.inputs[0]); L.new(fr.outputs[0], kr.inputs["Fac"])
    L.new(kr.outputs["Color"], N["Principled BSDF"].inputs["Base Color"]); N["Principled BSDF"].inputs["Roughness"].default_value = 0.9
    return m


KAL_MAT = None


def kal_malzemeleri():
    global KAL_MAT
    if KAL_MAT is None:
        KAL_MAT = [  # indeks: 0 gömlek, 1 bacak/ayakkabı, 2 cilt, 3 saç (linear RGB, mat/gerçekçi tonlar)
            kal_malzeme("KalGomlek", [(0.14, 0.02, 0.02), (0.015, 0.02, 0.07), (0.3, 0.3, 0.3), (0.015, 0.015, 0.015), (0.1, 0.1, 0.1), (0.03, 0.07, 0.2),
                                      (0.22, 0.07, 0.02), (0.03, 0.1, 0.04), (0.2, 0.17, 0.04), (0.08, 0.14, 0.25), (0.45, 0.45, 0.42), (0.06, 0.03, 0.1)], 7.31),
            kal_malzeme("KalBacak", [(0.015, 0.015, 0.02), (0.02, 0.04, 0.12), (0.15, 0.15, 0.15), (0.18, 0.14, 0.07), (0.03, 0.03, 0.03)], 13.7),
            kal_malzeme("KalCilt", [(0.55, 0.33, 0.24), (0.4, 0.22, 0.15), (0.25, 0.13, 0.09), (0.7, 0.5, 0.4), (0.15, 0.08, 0.05)], 3.9),
            kal_malzeme("KalSac", [(0.01, 0.01, 0.01), (0.03, 0.02, 0.01), (0.08, 0.04, 0.02), (0.4, 0.28, 0.1), (0.3, 0.3, 0.3)], 17.3)]
    return KAL_MAT


def _bone(arm, son):
    return next(b for b in arm.pose.bones if b.name.endswith(son))


def _bone_dondur(arm, son, eksen, aci):
    """Kemiği başı çevresinde DÜNYA ekseninde döndür (poz üstüne)."""
    bpy.context.view_layer.update()
    pb = _bone(arm, son)
    W = arm.matrix_world; m = W @ pb.matrix; h = m.translation.copy()
    pb.matrix = W.inverted() @ (Matrix.Translation(h) @ Matrix.Rotation(aci, 4, eksen) @ Matrix.Translation(-h) @ m)
    bpy.context.view_layer.update()


def kalabalik_kaynaklari(arm, meshler, col):
    """Mixamo şablonundan düşük poligonlu (~500 üçgen) statik seyirci figürleri: poz -> değerlendirilmiş mesh -> seyrelt -> birleştir.
    Dönüş: 10 nesneli koleksiyon (5 oturan, 1 oturan alkışlayan, 2 ayakta, 1 yürüyen, 1 ayakta kol kaldıran; Pick Instance ile ağırlıklı seçilir).
    Figür -y'ye bakar, kalça (x,y)=0, ayak z=0. Yeni varlık yok: oyuncu.glb'den üretilir."""
    mats = kal_malzemeleri()
    parcalar = {"Shirt": (0.02, 0), "Body": (0.012, None), "Hair": (0.007, 3)}  # (seyreltme oranı, malzeme; Body: bacak/ayak ağırlığına göre cilt/pantolon)
    onceki_ad = arm.animation_data.action if arm.animation_data else None
    gecici = []

    def poz_ayarla(eylem, kare, otur, kol_yukari):
        arm.animation_data_clear(); ad = arm.animation_data_create()
        act = bpy.data.actions[eylem]; ad.action = act; ad.action_slot = act.slots[0]
        bpy.context.scene.frame_set(kare); bpy.context.view_layer.update()
        kayit = {pb.name: (pb.location.copy(), pb.rotation_quaternion.copy()) for pb in arm.pose.bones}
        arm.animation_data_clear()
        for pb in arm.pose.bones:
            pb.rotation_mode = "QUATERNION"; pb.location, pb.rotation_quaternion = kayit[pb.name]
        bpy.context.view_layer.update()
        if otur:
            for t in ("LeftUpLeg", "RightUpLeg"):
                _bone_dondur(arm, t, (1, 0, 0), -math.radians(88))
            for t in ("LeftLeg", "RightLeg"):
                _bone_dondur(arm, t, (1, 0, 0), math.radians(88))
        if kol_yukari:
            for t in ("LeftArm", "RightArm"):
                _bone_dondur(arm, t, (1, 0, 0), -math.radians(150))

    def bake(ad, eylem, kare, otur, kol_yukari):
        poz_ayarla(eylem, kare, otur, kol_yukari)
        bm = bmesh.new()
        for o in meshler:
            for anahtar, (oran, mi) in parcalar.items():
                if not o.name.endswith(anahtar):
                    continue
                t = o.copy(); col.objects.link(t); gecici.append(t)
                d = t.modifiers.new("D", "DECIMATE"); d.ratio = oran
                ev = t.evaluated_get(bpy.context.evaluated_depsgraph_get())
                me = bpy.data.meshes.new_from_object(ev); me.transform(ev.matrix_world)
                gn = {g.index: g.name for g in t.vertex_groups}
                for pl in me.polygons:
                    if mi is not None:
                        pl.material_index = mi
                    else:  # Body: bacak/ayak/ayak ucu kemiklerine ağırlıklı yüz = pantolon/ayakkabı, kalanı cilt
                        w = np.mean([sum(g.weight for g in me.vertices[v].groups if any(k in gn.get(g.group, "") for k in ("Leg", "Foot", "Toe"))) for v in pl.vertices])
                        pl.material_index = 1 if w > 0.5 else 2
                n0 = len(bm.faces); bm.from_mesh(me); bpy.data.meshes.remove(me)
                bm.faces.ensure_lookup_table()
        hips = arm.matrix_world @ _bone(arm, "Hips").head
        zmin = min(v.co.z for v in bm.verts)
        for v in bm.verts:
            v.co.x -= hips.x; v.co.y -= hips.y; v.co.z -= zmin
        me = bpy.data.meshes.new(ad); bm.to_mesh(me); bm.free()
        for m in mats:
            me.materials.append(m)
        return me

    varyant = [("idle", 1, True, False), ("idle", 1, True, True), ("idle", 1, False, False), ("walk", 8, False, False), ("idle", 1, False, True)]
    mesh_list = [bake(f"Kal{i}", *v) for i, v in enumerate(varyant)]
    for t in gecici:
        bpy.data.objects.remove(t, do_unlink=True)
    arm.animation_data_clear()
    for pb in arm.pose.bones:
        pb.location = (0, 0, 0); pb.rotation_quaternion = (1, 0, 0, 0)
    sira = [0, 0, 0, 0, 0, 1, 2, 2, 3, 4]  # ağırlıklı karışım
    for i, k in enumerate(sira):
        o = bpy.data.objects.new(f"Kal{i}", mesh_list[k]); col.objects.link(o); o.hide_render = True; o.hide_viewport = True
    return col


def ornek_gn(ad, kaynak, koleksiyon_mu, olcek=False):
    """Nokta nesnesi -> örnek: özellikler 'rot' (vektör), koleksiyonda 'idx' (int), isteğe 'olc' (float); dünya koordinatlı noktalar."""
    ng = bpy.data.node_groups.new(ad, "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N = ng.nodes; L = ng.links
    gi = N.new("NodeGroupInput"); go = N.new("NodeGroupOutput")
    ol = N.new("GeometryNodeInstanceOnPoints"); L.new(gi.outputs[0], ol.inputs["Points"]); L.new(ol.outputs["Instances"], go.inputs[0])

    def oz(tur, ad_, hedef):
        na = N.new("GeometryNodeInputNamedAttribute"); na.data_type = tur; na.inputs["Name"].default_value = ad_
        L.new(na.outputs["Attribute"], ol.inputs[hedef])
    oz("FLOAT_VECTOR", "rot", "Rotation")
    if koleksiyon_mu:
        ci = N.new("GeometryNodeCollectionInfo"); ci.transform_space = "ORIGINAL"
        ci.inputs["Collection"].default_value = kaynak; ci.inputs["Separate Children"].default_value = True; ci.inputs["Reset Children"].default_value = True
        L.new(ci.outputs["Instances"], ol.inputs["Instance"]); ol.inputs["Pick Instance"].default_value = True
        oz("INT", "idx", "Instance Index")
    else:
        oi = N.new("GeometryNodeObjectInfo"); oi.transform_space = "ORIGINAL"
        oi.inputs["Object"].default_value = kaynak; oi.inputs["As Instance"].default_value = True
        L.new(oi.outputs["Geometry"], ol.inputs["Instance"])
    if olcek:
        oz("FLOAT", "olc", "Scale")
    return ng


# ------------------------------------------------------------------ stadyum (A9)
# Kase: yuvarlatılmış dikdörtgen halkalar (yarı en A0+d, B0+d, köşe R0+d); tribün, çatı ve cephe aynı halkalardan süpürülür -> kapalı köşeler.
# d = sahadan dışa uzaklık. Düz parça uzunlukları d'den bağımsızdır (a-r sabit) -> halkalar arası radyal eşleşme (merdiven, kiriş).
A0, B0, R0 = 63.0, 43.0, 10.0
TR = 0.8                                  # sıra derinliği (m)
ALT = (12, 1.0, 0.45, 0.0)                # sıra sayısı, ilk tabla z, sıra yüksekliği, başlangıç d
UST = (16, 10.6, 0.55, 10.7)
D_LOCA, Z_LOCA = 12 * TR, 9.4             # alt katın arkası (d), loca bandı üstü (z)
D_ARKA = 10.7 + 16 * TR                   # üst katın arkası = cephe
D_CATI, Z_CATI = 8.0, 27.0                # çatı ön kenarı (d, alt çizgi z); arkada +4 m
SIRALAR = [(kat, k, t[3] + TR * k, t[1] + t[2] * k) for kat, t in enumerate((ALT, UST)) for k in range(t[0])]  # (kat, sıra, d, z)
SEYIRCI_OKUPANS = (0.9, 0.62)             # alt / üst kat doluluk
SEYIRCI_OTURAN = (0.7, 0.75)


def kase_parcalar(a, b, r):
    """Saat yönünün tersine 4 düz + 4 yay (güney kenar başından): (uzunluk, f(t)->(x, y, dışa bakan normal açısı), yay_mı)."""
    lx, ly, q, P = 2 * (a - r), 2 * (b - r), math.pi * r / 2, math.pi / 2

    def duz(s, phi, n):
        return (n, lambda t: (s[0] + t * n * math.cos(phi), s[1] + t * n * math.sin(phi), phi - P), False)

    def yay_(c, th0):
        return (q, lambda t: (c[0] + r * math.cos(th0 + t * P), c[1] + r * math.sin(th0 + t * P), th0 + t * P), True)
    return [duz((-(a - r), -b), 0, lx), yay_((a - r, -(b - r)), -P), duz((a, -(b - r)), P, ly), yay_((a - r, b - r), 0),
            duz((a - r, b), math.pi, lx), yay_((-(a - r), b - r), P), duz((-a, b - r), -P, ly), yay_((-(a - r), -(b - r)), math.pi)]


def parcalar(d):
    return kase_parcalar(A0 + d, B0 + d, R0 + d)


def halka(d, aralik=30.0, n_yay=8):
    """d'deki halka noktaları [(x, y, açı)]; düz parça ceil(L/aralik), yay n_yay nokta (sayılar d'den bağımsız)."""
    out = []
    for n_, f, yay_mi in parcalar(d):
        n = n_yay if yay_mi else math.ceil(n_ / aralik)
        out += [f(i / n) for i in range(n)]
    return out


def yuzey(bm, kenarlar, aralik=30.0, n_yay=8, ters=False):
    """kenarlar [(d0, z0, d1, z1, malzeme_indisi)] halka boyunca süpürülür; kenar dışa/yukarı giderken yüz normali yukarı/içe bakar."""
    onbellek = {}

    def sat(d, z):
        if (d, z) not in onbellek:
            onbellek[(d, z)] = [bm.verts.new((x, y, z)) for x, y, _ in halka(d, aralik, n_yay)]
        return onbellek[(d, z)]
    for d0, z0, d1, z1, mi in kenarlar:
        a, b = sat(d0, z0), sat(d1, z1)
        for i in range(len(a)):
            k = (i + 1) % len(a); q = (a[i], b[i], b[k], a[k])
            bm.faces.new(q[::-1] if ters else q).material_index = mi


def kiris(bm, p, q, w=0.18):
    p, q = Vector(p), Vector(q); d = q - p; L = d.length
    M = Matrix.Translation((p + q) / 2) @ d.to_track_quat("X", "Y" if abs(d.z) > 0.9 * L else "Z").to_matrix().to_4x4() @ Matrix.Diagonal((L, w, w, 1))
    bmesh.ops.create_cube(bm, size=1.0, matrix=M)


def kutu(bm, merkez, boyut, z_donus=0.0):
    bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.LocRotScale(merkez, Euler((0, 0, z_donus)), boyut))


def leke(m, olcek=0.8, genlik=0.3):
    """Principled taban rengini dünya konumlu gürültüyle çarpar (düz boyalı görünümü kırar)."""
    N, L = m.node_tree.nodes, m.node_tree.links; pb = N["Principled BSDF"]
    g = N.new("ShaderNodeNewGeometry"); nz = N.new("ShaderNodeTexNoise"); nz.inputs["Scale"].default_value = olcek; nz.inputs["Detail"].default_value = 6
    L.new(g.outputs["Position"], nz.inputs["Vector"])
    mr = N.new("ShaderNodeMapRange"); mr.inputs["To Min"].default_value = 1 - genlik; mr.inputs["To Max"].default_value = 1 + genlik
    L.new(nz.outputs["Fac"], mr.inputs["Value"])
    mx = N.new("ShaderNodeMix"); mx.data_type = "RGBA"; mx.blend_type = "MULTIPLY"; mx.inputs["Factor"].default_value = 1.0
    mx.inputs["A"].default_value = pb.inputs["Base Color"].default_value
    L.new(mr.outputs["Result"], mx.inputs["B"]); L.new(mx.outputs["Result"], pb.inputs["Base Color"])
    return m


def led_malzeme(ad, mod, guc, fps):
    """Animasyonlu LED (logosuz, soyut): 'pano' = kayan renk geçişi + panel panel değişen parlaklık; 'serit' = kayan ışık çizgisi.
    Zaman = frame/fps (sürücü); desen dünya konumundan (x+y) hesaplanır."""
    m = bpy.data.materials.new(ad); N, L = m.node_tree.nodes, m.node_tree.links; N.clear()
    sp = N.new("ShaderNodeSeparateXYZ"); L.new(N.new("ShaderNodeNewGeometry").outputs["Position"], sp.inputs[0])
    tv = N.new("ShaderNodeValue"); dr = tv.outputs[0].driver_add("default_value").driver; dr.type = "SCRIPTED"; dr.expression = f"frame/{fps}"

    def mh(op, *g):
        n = N.new("ShaderNodeMath"); n.operation = op
        for i, v in enumerate(g):
            if isinstance(v, (int, float)):
                n.inputs[i].default_value = v
            else:
                L.new(v, n.inputs[i])
        return n.outputs[0]
    sx, sy, t = sp.outputs["X"], sp.outputs["Y"], tv.outputs[0]
    rmp = N.new("ShaderNodeValToRGB"); em = N.new("ShaderNodeEmission"); em.inputs["Strength"].default_value = guc
    if mod == "pano":
        u = mh("SUBTRACT", mh("MULTIPLY", mh("ADD", sx, sy), 0.09), mh("MULTIPLY", t, 0.4))
        L.new(mh("FRACT", u), rmp.inputs["Fac"])
        e = rmp.color_ramp.elements
        e[0].position = 0.0; e[0].color = (0.0, 0.25, 1.0, 1); e[1].position = 1.0; e[1].color = (0.0, 0.25, 1.0, 1)
        for p_, c_ in ((0.25, (0.0, 0.9, 0.9, 1)), (0.5, (0.9, 0.1, 0.8, 1)), (0.75, (1.0, 0.45, 0.05, 1))):
            e.new(p_).color = c_
        cb = N.new("ShaderNodeCombineXYZ")  # panel (5,5 m) + 1,7 s adımı -> beyaz gürültü -> panel parlaklığı
        L.new(mh("FLOOR", mh("DIVIDE", sx, 5.5)), cb.inputs["X"]); L.new(mh("FLOOR", mh("DIVIDE", sy, 5.5)), cb.inputs["Y"])
        L.new(mh("FLOOR", mh("MULTIPLY", t, 0.6)), cb.inputs["Z"])
        wn = N.new("ShaderNodeTexWhiteNoise"); wn.noise_dimensions = "3D"; L.new(cb.outputs[0], wn.inputs["Vector"])
        vs = N.new("ShaderNodeVectorMath"); vs.operation = "SCALE"; L.new(rmp.outputs["Color"], vs.inputs[0])
        L.new(mh("ADD", mh("MULTIPLY", wn.outputs["Value"], 0.9), 0.45), vs.inputs["Scale"])
        L.new(vs.outputs[0], em.inputs["Color"])
    else:
        L.new(mh("FRACT", mh("SUBTRACT", mh("MULTIPLY", mh("ADD", sx, sy), 0.2), mh("MULTIPLY", t, 1.2))), rmp.inputs["Fac"])
        rmp.color_ramp.interpolation = "CONSTANT"
        e = rmp.color_ramp.elements; e[0].color = (0.02, 0.12, 0.35, 1); e[1].position = 0.45; e[1].color = (0.7, 0.95, 1.0, 1)
        L.new(rmp.outputs["Color"], em.inputs["Color"])
    cikis = N.new("ShaderNodeOutputMaterial"); L.new(em.outputs[0], cikis.inputs["Surface"])
    return m


def loca_cami(ad):
    """Koyu cam bandı; 3,2 m'de bir ince denk (mullion) arası sıcak iç ışık (emisyon)."""
    m = malzeme(ad, (0.01, 0.015, 0.03), 0.5)
    N, L = m.node_tree.nodes, m.node_tree.links; pb = N["Principled BSDF"]; pb.inputs["Specular IOR Level"].default_value = 0.1
    sp = N.new("ShaderNodeSeparateXYZ"); L.new(N.new("ShaderNodeNewGeometry").outputs["Position"], sp.inputs[0])
    s = N.new("ShaderNodeMath"); s.operation = "ADD"; L.new(sp.outputs["X"], s.inputs[0]); L.new(sp.outputs["Y"], s.inputs[1])
    d = N.new("ShaderNodeMath"); d.operation = "DIVIDE"; d.inputs[1].default_value = 3.2; L.new(s.outputs[0], d.inputs[0])
    f = N.new("ShaderNodeMath"); f.operation = "FRACT"; L.new(d.outputs[0], f.inputs[0])
    lt = N.new("ShaderNodeMath"); lt.operation = "LESS_THAN"; lt.inputs[1].default_value = 0.9; L.new(f.outputs[0], lt.inputs[0])
    pb.inputs["Emission Color"].default_value = (1.0, 0.6, 0.3, 1)
    lt2 = N.new("ShaderNodeMath"); lt2.operation = "MULTIPLY"; lt2.inputs[1].default_value = 0.02; L.new(lt.outputs[0], lt2.inputs[0]); L.new(lt2.outputs[0], pb.inputs["Emission Strength"])
    return m


def tribun_govde(c):
    """Beton kase: ön duvar, 12 + 16 sıra basamak, loca bandı, üst kat fascia'sı, arka duvar/cephe. Malzeme: 0 tabla 1 yükselti 2 fascia 3 cam 4 duvar."""
    E = [(0, 0, 0, 1.0, 2)]
    for n, z0, rs, d0 in (ALT, UST):
        for k in range(n):
            d, z = d0 + TR * k, z0 + rs * k
            E.append((d, z, d + TR, z, 0))
            if k < n - 1:
                E.append((d + TR, z, d + TR, z + rs, 1))
        if n == ALT[0]:  # alt kat -> loca bandı -> üst kat fascia'sı
            zs = z0 + rs * (n - 1)
            E += [(D_LOCA, zs, D_LOCA, zs + 0.35, 4), (D_LOCA, zs + 0.35, D_LOCA, Z_LOCA - 0.5, 3), (D_LOCA, Z_LOCA - 0.5, D_LOCA, Z_LOCA, 4),
                  (D_LOCA, Z_LOCA, UST[3], Z_LOCA, 0), (UST[3], Z_LOCA, UST[3], UST[1], 2)]
    zu = UST[1] + UST[2] * (UST[0] - 1)
    E += [(D_ARKA, 0, D_ARKA, 6.0, 4), (D_ARKA, 6.0, D_ARKA, Z_LOCA + 0.1, 3), (D_ARKA, Z_LOCA + 0.1, D_ARKA, zu, 4), (D_ARKA, zu, D_ARKA, Z_CATI + 4.0, 4)]
    bm = bmesh.new(); yuzey(bm, E)
    mats = [leke(malzeme("BetonTabla", (0.36, 0.36, 0.38), 0.9), 0.9), leke(malzeme("BetonYukselti", (0.22, 0.22, 0.24), 0.9), 0.9),
            malzeme("Fascia", (0.07, 0.08, 0.11), 0.4), loca_cami("LocaCam"), leke(malzeme("Cephe", (0.08, 0.085, 0.10), 0.7), 0.35, 0.25)]
    o = mesh_nesne("TribunKase", bm, None, c)
    for m in mats:
        o.data.materials.append(m)
    return o


def aci_yer(d, seg, t):
    x, y, a = parcalar(d)[seg][1](t)
    return Vector((x, y, 0)), Vector((-math.sin(a), math.cos(a), 0))  # konum, teğet (a: dışa normal)


def gecitler():
    """Geçit konumları [(parça, t, vomitoryum_var_mı)]: düz parçada 8 m'de bir (1 m geniş), yayda ortada; vomitoryum her 3. düzde + yay ortasında."""
    out = []
    for si, (L, f, yay_mi) in enumerate(parcalar(0)):
        out += [(si, 0.5, True)] if yay_mi else [(si, (8 * j + 0.5) / L, j % 3 == 1) for j in range(int(L // 8))]
    return out


def merdiven_ve_vomitorya(c):
    """Geçit basamakları (tabla/yükselti) ve alt kat arka duvarında vomitoryum (tünel girişi: çerçeve + koyu sıcak açıklık)."""
    bm = bmesh.new(); bv = bmesh.new(); w = 0.45
    for si, t, vom in gecitler():
        for kat, k, d, z in SIRALAR:
            n, _, rs, _ = ALT if kat == 0 else UST
            (a, tg), (b, _) = aci_yer(d, si, t), aci_yer(d + TR, si, t)
            bm.faces.new([bm.verts.new((*(a + s * tg * w)[:2], z + 0.01)) for s in (-1, 1)] + [bm.verts.new((*(b + s * tg * w)[:2], z + 0.01)) for s in (1, -1)])
            if k < n - 1:
                bm.faces.new([bm.verts.new((*(b + s * tg * w)[:2], zz)) for s, zz in ((-1, z), (1, z), (1, z + rs), (-1, z + rs))]).material_index = 1
        if vom:
            for dd, ww, z0, z1, mi in ((D_LOCA - 0.02, 1.9, 5.95, 8.95, 0), (D_LOCA - 0.04, 1.6, 5.95, 8.5, 1)):
                p, tg = aci_yer(dd, si, t)
                bv.faces.new([bv.verts.new((*(p + s * tg * ww)[:2], z)) for s, z in ((1, z0), (-1, z0), (-1, z1), (1, z1))]).material_index = mi
    o = mesh_nesne("Merdiven", bm, malzeme("Merdiven", (0.5, 0.5, 0.52), 0.8), c)
    o.data.materials.append(malzeme("MerdivenYukselti", (0.3, 0.3, 0.32), 0.8))
    ov = mesh_nesne("Vomitoryum", bv, malzeme("VomitoryumCerceve", (0.14, 0.14, 0.16), 0.6), c)
    ov.data.materials.append(malzeme("VomitoryumIc", (0.0, 0.0, 0.0), 1.0, emis=(1.0, 0.6, 0.3), emis_guc=0.08))


def koltuk_mesh(mat):
    """Tek koltuk (yerel -y'ye bakar; oturak + arkalık + ayak), ~36 üçgen."""
    bm = bmesh.new()
    kutu(bm, (0, -0.02, 0.43), (0.46, 0.40, 0.07)); kutu(bm, (0, 0.22, 0.68), (0.46, 0.06, 0.45)); kutu(bm, (0, 0.14, 0.2), (0.06, 0.06, 0.4))
    me = bpy.data.meshes.new("Koltuk"); bm.to_mesh(me); bm.free(); me.materials.append(mat)
    return me


def koltuklar():
    """Her sıradaki koltuk noktaları: dict(x,y,z,aci,renk,kat,sira); geçit aralıkları atlanır. Renk: alt kat bordo/antrasit blok damalı, üst kat lacivert/gri şerit."""
    S = []
    for kat, k, d, z in SIRALAR:
        for si, (L, f, yay_mi) in enumerate(parcalar(d + 0.3)):
            n = int(L / 0.55); nb = max(1, round((parcalar(12)[si][0]) / 4.4))
            for i in range(n):
                t = (i + 0.5) / n
                if (yay_mi and abs(t - 0.5) * L < 0.6) or (not yay_mi and (t * L) % 8 < 1.0):
                    continue
                x, y, a = f(t); blok = int(t * nb)
                S.append((x, y, z, a, (blok + k // 3) % 2 if kat == 0 else 2 + (k // 2) % 2, kat, k))
    return np.array(S)


def nokta_nesne(ad, konum, c, **oz):
    """Köşe noktalı nesne; oz: ad=(tür, dizi) -> nokta özelliği (GN okur)."""
    me = bpy.data.meshes.new(ad); me.from_pydata(np.asarray(konum, float).tolist(), [], [])
    for k, (tur, v) in oz.items():
        at = me.attributes.new(k, tur, "POINT")
        at.data.foreach_set("vector" if tur == "FLOAT_VECTOR" else "value", np.ravel(v).astype(np.int32 if tur == "INT" else np.float32))
    o = bpy.data.objects.new(ad, me); c.objects.link(o)
    return o


def seyirci_kur(c, kal_col, kaynak_col, S, rng):
    """Koltuk nesneleri (4 renk) + seyirci (oturan / ayakta) örnekleri. Dönüş: bayrak/atkı için kollar-kalkık seyirciler [(x,y,z,aci,oturan_mı)]."""
    renkler = [(0.2, 0.02, 0.025), (0.03, 0.03, 0.035), (0.01, 0.03, 0.12), (0.2, 0.2, 0.21)]
    for r_, rn in enumerate(renkler):
        ks = bpy.data.objects.new(f"KoltukKaynak{r_}", koltuk_mesh(malzeme(f"Koltuk{r_}", rn, 0.5))); kaynak_col.objects.link(ks)
        m = S[:, 4] == r_
        o = nokta_nesne(f"Koltuk{r_}", np.c_[S[m, 0], S[m, 1], S[m, 2]], c, rot=("FLOAT_VECTOR", np.c_[np.zeros(m.sum()), np.zeros(m.sum()), S[m, 3] - math.pi / 2]))
        o.modifiers.new("Koltuk", "NODES").node_group = ornek_gn(f"Koltuk{r_}", ks, False)
    dolu = rng.random(len(S)) < np.array(SEYIRCI_OKUPANS)[S[:, 5].astype(int)]
    oturan = rng.random(len(S)) < np.array(SEYIRCI_OTURAN)[S[:, 5].astype(int)]
    oturan |= S[:, 6] == np.array([ALT[0] - 1, UST[0] - 1])[S[:, 5].astype(int)]  # son sıra: ayakta duran arka duvara girer
    kalkik = []
    for ad, sel, idx, p in (("Oturan", dolu & oturan, np.arange(6), [.19, .19, .19, .19, .19, .05]), ("Ayakta", dolu & ~oturan, np.arange(6, 10), [.4, .3, .15, .15])):
        s = S[sel]; n = len(s); ix = rng.choice(idx, n, p=p)
        gen = 0.3 if ad == "Ayakta" else 0.0  # ayakta olan koltuğun arkasında durur
        xy = s[:, :2] + gen * np.c_[np.cos(s[:, 3]), np.sin(s[:, 3])]
        rot = np.c_[np.zeros(n), np.zeros(n), s[:, 3] - math.pi / 2 + rng.uniform(-0.4, 0.4, n)]
        o = nokta_nesne("Seyirci" + ad, np.c_[xy, s[:, 2]], c, rot=("FLOAT_VECTOR", rot), idx=("INT", ix), olc=("FLOAT", rng.uniform(0.92, 1.1, n)))
        o.modifiers.new("Kalabalik", "NODES").node_group = ornek_gn("Kalabalik" + ad, kal_col, True, olcek=True)
        up = np.isin(ix, (5, 9))
        kalkik += [(*xy[i], s[i, 2], s[i, 3], ad == "Oturan") for i in np.flatnonzero(up)]
    return kalkik


ATKI_RENK = [(0.6, 0.02, 0.03), (0.8, 0.8, 0.8), (0.02, 0.05, 0.4), (0.8, 0.6, 0.03), (0.02, 0.3, 0.06), (0.7, 0.2, 0.02)]


def atki_bayrak(c, kalkik, rng):
    """Kolu kalkık seyircilerin bir kısmına düz renkli atkı (sarkık şerit) ve bayrak (sırık + dalgalı bez)."""
    bms = [bmesh.new() for _ in ATKI_RENK]
    for (x, y, z, a, oturan) in kalkik:
        r = rng.random()
        if r > 0.3:
            continue
        bm = bms[rng.integers(len(ATKI_RENK))]; tg = Vector((-math.sin(a), math.cos(a), 0)); n_ = Vector((math.cos(a), math.sin(a), 0))
        h = z + (1.95 if oturan else 2.2); o = Vector((x, y, h))
        if r < 0.08:  # bayrak
            kiris(bm, o - Vector((0, 0, 0.3)), o + Vector((0, 0, 1.3)), 0.03)
            vs = [[bm.verts.new(o + Vector((0, 0, 1.3 - 0.7 * j / 3)) + tg * (1.1 * i / 8) + n_ * 0.12 * math.sin(i * 0.9 + j * 0.4 + x)) for j in range(4)] for i in range(9)]
            for i in range(8):
                for j in range(3):
                    bm.faces.new((vs[i][j], vs[i + 1][j], vs[i + 1][j + 1], vs[i][j + 1]))
        else:  # atkı
            vs = [[bm.verts.new(o + tg * (1.3 * (i / 9 - 0.5)) + Vector((0, 0, -0.3 * (1 - (2 * i / 9 - 1) ** 2) + 0.07 * s))) for s in (0, 1)] for i in range(10)]
            for i in range(9):
                bm.faces.new((vs[i][0], vs[i + 1][0], vs[i + 1][1], vs[i][1]))
    for i, (bm, rn) in enumerate(zip(bms, ATKI_RENK)):
        mesh_nesne(f"AtkiBayrak{i}", bm, malzeme(f"Atki{i}", rn, 0.85), c)


def panolar(c, fps):
    """Saha çevresi LED panoları (0,9 m; kuzeyde iki teknik alan boşluğu) + tribün ön duvarı ve üst kat fascia'sında şerit LED."""
    bm = bmesh.new(); X, Y = 57.0, 38.5
    for (x0, x1, y) in [(-X, X, -Y)] + [(a_, b_, Y) for a_, b_ in ((-X, -KULUBE_X - 5.3), (-KULUBE_X + 5.3, KULUBE_X - 5.3), (KULUBE_X + 5.3, X))]:
        kutu(bm, ((x0 + x1) / 2, y, 0.45), (x1 - x0, 0.12, 0.9))
    for x in (-X, X):
        kutu(bm, (x, 0, 0.45), (0.12, 2 * Y, 0.9))
    mesh_nesne("Panolar", bm, led_malzeme("LedPano", "pano", 0.22, fps), c)
    bm = bmesh.new()
    yuzey(bm, [(-0.03, 0.35, -0.03, 0.75, 0), (UST[3] - 0.03, 9.75, UST[3] - 0.03, 10.25, 0)])
    mesh_nesne("SeritLed", bm, led_malzeme("LedSerit", "serit", 3.0, fps), c)


KULUBE_X = 15.0


def kulubeler(c):
    """Kuzey kenarında iki yedek kulübesi (saydam tavan/yan, bank, arka panel) + teknik alan çizgisi."""
    bm = bmesh.new(); bc = bmesh.new(); bs = bmesh.new()
    for xc in (-KULUBE_X, KULUBE_X):
        y0, y1 = 38.8, 41.2
        kutu(bm, (xc, y1, 1.1), (8.0, 0.08, 2.2))                      # arka panel
        for s in (-1, 1):
            kutu(bc, (xc + s * 4.0, (y0 + y1) / 2, 1.1), (0.06, y1 - y0, 2.2)); kiris(bs, (xc + s * 3.95, y0 + 0.05, 0), (xc + s * 3.95, y0 + 0.05, 2.25), 0.07)
        kutu(bc, (xc, (y0 + y1) / 2, 2.25), (8.0, y1 - y0 + 0.3, 0.05), 0.0)  # şeffaf tavan
        kutu(bs, (xc, y1 - 0.45, 0.45), (7.2, 0.45, 0.08)); kutu(bs, (xc, y1 - 0.2, 0.75), (7.2, 0.08, 0.5))  # bank + sırtlık
    sm = bpy.data.materials.new("KulubeCam"); pb = sm.node_tree.nodes["Principled BSDF"]
    pb.inputs["Base Color"].default_value = (0.5, 0.6, 0.65, 1); pb.inputs["Alpha"].default_value = 0.18; pb.inputs["Roughness"].default_value = 0.1
    mesh_nesne("KulubePanel", bm, sm, c)
    mesh_nesne("KulubeCam", bc, sm, c)
    mesh_nesne("KulubeIskelet", bs, malzeme("KulubeIskelet", (0.12, 0.12, 0.13), 0.5), c)
    bl = bmesh.new()
    for xc in (-KULUBE_X, KULUBE_X):
        for (p0, p1) in (((xc - 5.0, 35.0), (xc + 5.0, 35.0)), ((xc + 5.0, 35.0), (xc + 5.0, 38.4)), ((xc - 5.0, 35.0), (xc - 5.0, 38.4))):
            seritler(bl, p0, p1, 0.12)
    mesh_nesne("TeknikAlan", bl, malzeme("Cizgi2", (0.9, 0.9, 0.9), 0.7), c)


def kamera_platformlari(c):
    """4 çelik iskele platformu (yayın kamerası altındaki dahil): güverte z 20,5 (kamera z 24; korkuluk kadraja girmesin) + korkuluk + 4 ayak + çapraz."""
    bm = bmesh.new(); zg = 20.5
    for (px, py) in ((0, -(B0 + 9.0)), (0, B0 + 9.0), (A0 + 9.0, 0), (-(A0 + 9.0), 0)):
        r = 0.0 if px == 0 else math.pi / 2
        kutu(bm, (px, py, zg), (3.2, 2.6, 0.15), r)
        R = Matrix.Rotation(r, 3, "Z"); P = lambda u, v, z: tuple(Vector((px, py, 0)) + R @ Vector((u, v, 0)) + Vector((0, 0, z)))
        for su in (-1.45, 1.45):
            for sv in (-1.15, 1.15):
                kiris(bm, P(su, sv, 5.0), P(su, sv, zg), 0.25)
        for z0, z1 in ((5.0, 13.0), (13.0, zg)):
            for (a_, b_) in (((-1.45, -1.15), (1.45, -1.15)), ((-1.45, 1.15), (1.45, 1.15)), ((-1.45, -1.15), (-1.45, 1.15)), ((1.45, -1.15), (1.45, 1.15))):
                kiris(bm, P(*a_, z0), P(*b_, z1), 0.09); kiris(bm, P(*b_, z0), P(*a_, z1), 0.09)
        for (a_, b_) in (((-1.6, -1.3), (1.6, -1.3)), ((-1.6, 1.3), (1.6, 1.3)), ((-1.6, -1.3), (-1.6, 1.3)), ((1.6, -1.3), (1.6, 1.3))):
            kiris(bm, P(*a_, zg + 1.0), P(*b_, zg + 1.0), 0.06)
    mesh_nesne("KameraPlatformlari", bm, malzeme("Iskele", (0.14, 0.14, 0.15), 0.5), c)


def cati(c):
    """Çelik kafes çatı: sac (alt/üst), ön kenar bandı + ışık şeridi, 6 m'de bir radyal kiriş (üst/alt başlık, dikme, çapraz) + çevresel aşıklar + ön kenar kafesi."""
    zb = lambda d: Z_CATI + (d - D_CATI) * 4.0 / (D_ARKA - D_CATI)
    zk = lambda d: zb(d) - 0.9 - 0.12 * (d - D_CATI)
    zt = lambda d: zb(d) + 0.45 + 0.05 * (d - D_CATI)
    bm = bmesh.new()
    yuzey(bm, [(D_CATI, zb(D_CATI) + 0.05, D_ARKA, zb(D_ARKA) + 0.05, 0)], ters=True)
    yuzey(bm, [(D_CATI, zt(D_CATI), D_ARKA, zt(D_ARKA), 1), (D_CATI, zb(D_CATI) - 0.35, D_CATI, zt(D_CATI), 1)])
    o = mesh_nesne("CatiSac", bm, malzeme("CatiAlt", (0.05, 0.05, 0.055), 0.6), c)
    o.data.materials.append(malzeme("CatiUst", (0.045, 0.045, 0.05), 0.8)); o.visible_shadow = False
    bm = bmesh.new(); yuzey(bm, [(D_CATI - 0.04, zb(D_CATI) - 0.2, D_CATI - 0.04, zb(D_CATI) + 0.1, 0)])
    mesh_nesne("CatiIsik", bm, malzeme("CatiIsik", (1, 1, 1), 0.5, emis=(1.0, 0.96, 0.88), emis_guc=9.0), c)
    ds = [D_CATI + (D_ARKA - D_CATI) * j / 4 for j in range(5)]
    H = {d: halka(d, 6.0, 6) for d in ds}
    bm = bmesh.new(); n = len(H[ds[0]])
    T = lambda i, d: (H[d][i][0], H[d][i][1], zb(d) - 0.05); B = lambda i, d: (H[d][i][0], H[d][i][1], zk(d))
    for i in range(n):
        kiris(bm, T(i, ds[0]), T(i, ds[-1]), 0.2); kiris(bm, B(i, ds[0]), B(i, ds[-1]), 0.2)
        for j, d in enumerate(ds):
            kiris(bm, T(i, d), B(i, d), 0.1)
            if j < 4:
                kiris(bm, B(i, d), T(i, ds[j + 1]), 0.08)
        k = (i + 1) % n
        for d in ds[1:4]:
            kiris(bm, T(i, d), T(k, d), 0.14)
        kiris(bm, B(i, ds[0]), B(k, ds[0]), 0.18); kiris(bm, T(i, ds[0]), T(k, ds[0]), 0.18); kiris(bm, B(i, ds[0]), T(k, ds[0]), 0.07)
    mesh_nesne("CatiKafes", bm, malzeme("Celik", (0.16, 0.16, 0.17), 0.5, 0.3), c)
    bm = bmesh.new()  # dış cephe: 6 m'de bir dikey kanat + üst kenar ışık şeridi
    for x, y, a in halka(D_ARKA + 0.3, 6.0, 6):
        kutu(bm, (x, y, 15.5), (0.6, 0.5, 31.0), a)
    mesh_nesne("CepheKanat", bm, malzeme("Kanat", (0.07, 0.075, 0.09), 0.5), c)
    bm = bmesh.new(); yuzey(bm, [(D_ARKA + 0.04, 29.9, D_ARKA + 0.04, 30.4, 0)])
    mesh_nesne("CepheIsik", bm, malzeme("CepheIsik", (1, 1, 1), 0.5, emis=(1.0, 0.96, 0.88), emis_guc=6.0), c)


def tribun_isiklari(c):
    """8 gölgesiz alan ışığı (4 düz + 4 köşe parçası): kat ortasının önünden eğimli yüzeye bakar (çatı altı aydınlatması). Düz 106/66 m, yay ~35 m."""
    for si, (L, f, yay_mi) in enumerate(parcalar(12)):
        x, y, a = f(0.5); u = Vector((math.cos(a), math.sin(a), 0))
        P = Vector((x, y, 9.5)); pos = P + (-0.62 * u + Vector((0, 0, 0.79))) * 14.0
        isik = bpy.data.lights.new(f"TribunDolgu{si}", "AREA"); isik.shape = "RECTANGLE"; isik.size = L * 0.95; isik.size_y = 16.0
        isik.energy = TRIBUN_ISIK * L / 118.0; isik.spread = math.radians(90); isik.use_shadow = False; isik.color = (1.0, 0.93, 0.82)
        io = bpy.data.objects.new(f"TribunDolgu{si}", isik); c.objects.link(io)
        io.location = pos; io.rotation_euler = (P - pos).to_track_quat("-Z", "Y").to_euler()


TRIBUN_ISIK = 3500.0  # W, 118 m'lik parça için (parça uzunluğuyla orantılı)


def stadyum(col_saha, col_tribun, aydinlatma, kal_col, fps):
    c = col_tribun; rng = np.random.default_rng(11)
    bm = bmesh.new(); bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=400.0)
    mesh_nesne("DisZemin", bm, leke(malzeme("DisZemin", (0.03, 0.035, 0.035), 0.95), 0.25, 0.4), c).location.z = -0.03
    bm = bmesh.new(); bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=1.0); bmesh.ops.scale(bm, vec=(A0 + 1, B0 + 1, 1), verts=bm.verts)
    mesh_nesne("Apron", bm, leke(malzeme("Apron", (0.2, 0.055, 0.035), 0.9), 0.5, 0.25), c).location.z = -0.015  # koşu bandı rengi
    tribun_govde(c); merdiven_ve_vomitorya(c)
    kaynak = koleksiyon("_koltuk"); kaynak.hide_render = True
    kalkik = seyirci_kur(c, kal_col, kaynak, koltuklar(), rng)
    atki_bayrak(c, kalkik, rng)
    panolar(c, fps); kulubeler(c); kamera_platformlari(c); cati(c); tribun_isiklari(c)
    if aydinlatma == "gece":  # saha projektörleri: görünür direk yok; alan ışıkları (gölgeleri açık, çatı gölge atmaz) aynı konum/yönde
        for sx in (-1, 1):
            for sy in (-1, 1):
                isik = bpy.data.lights.new("Projektor", "AREA"); isik.shape = "RECTANGLE"; isik.size = 2.0; isik.size_y = 1.5  # küçük alan: net, keskin çoklu gölge
                isik.energy = 15000; isik.spread = math.radians(70)
                io = bpy.data.objects.new("Projektor", isik); c.objects.link(io)
                io.location = (sx * 72, sy * 58, 44)
                t = io.constraints.new("TRACK_TO"); t.target = pitch_hedef(c); t.track_axis = "TRACK_NEGATIVE_Z"; t.up_axis = "UP_Y"



_hedef = {}


def pitch_hedef(c):
    if "h" not in _hedef:
        e = bpy.data.objects.new("SahaMerkezi", None); c.objects.link(e); _hedef["h"] = e
    return _hedef["h"]


def dunya(aydinlatma):
    w = bpy.data.worlds.new("Dunya"); w.use_nodes = True
    nt = w.node_tree; N = nt.nodes; L = nt.links
    N.clear()
    env = N.new("ShaderNodeTexEnvironment")
    env.image = bpy.data.images.load(HDRI); env.image.pack()
    bg = N.new("ShaderNodeBackground"); bg.inputs["Strength"].default_value = 0.05 if aydinlatma == "gece" else 1.0
    L.new(env.outputs["Color"], bg.inputs["Color"])
    cikis = N.new("ShaderNodeOutputWorld")
    if aydinlatma == "gece":  # kamera ışınlarında koyu gece gökyüzü; yansıma/ortam ışığı HDRI'den
        lp = N.new("ShaderNodeLightPath"); gok = N.new("ShaderNodeBackground")
        # prosedürel gökyüzü: bakış yönünün yükselmesine (z) göre gradyan; ufukta stadyum ışığı halesi, yukarı doğru koyu lacivert
        tc = N.new("ShaderNodeTexCoord"); sz = N.new("ShaderNodeSeparateXYZ"); L.new(tc.outputs["Generated"], sz.inputs[0])
        rmp = N.new("ShaderNodeValToRGB"); L.new(sz.outputs["Z"], rmp.inputs["Fac"])
        el = rmp.color_ramp.elements
        el[0].position = 0.0; el[0].color = (0.045, 0.06, 0.12, 1)  # ufuk hale
        el[1].position = 0.55; el[1].color = (0.003, 0.006, 0.022, 1)  # zirve
        e = el.new(0.08); e.color = (0.032, 0.045, 0.09, 1)
        e = el.new(0.25); e.color = (0.011, 0.02, 0.05, 1)
        rmp.color_ramp.interpolation = "EASE"
        L.new(rmp.outputs["Color"], gok.inputs["Color"]); gok.inputs["Strength"].default_value = 1.0
        mx = N.new("ShaderNodeMixShader")
        L.new(lp.outputs["Is Camera Ray"], mx.inputs["Fac"]); L.new(bg.outputs[0], mx.inputs[1]); L.new(gok.outputs[0], mx.inputs[2])
        L.new(mx.outputs[0], cikis.inputs["Surface"])
    else:
        L.new(bg.outputs[0], cikis.inputs["Surface"])
    return w


# ------------------------------------------------------------------ oyuncular
def kuvaterniyon_yari_kure():
    """Tüm klip kuvaternionlarını w >= 0 yarı küresine çevirir (q ve -q aynı dönüş). Farklı klipler zıt yarı kürede olunca NLA karışımı (çoğunlukla olay klibi geçişi)
    kuvaternionları doğrusal karıştırıp uzvu 60-100 m/s ile savuruyordu (A10'dan beri var; ölçüm oyuncu 16, 18,64 sn). Dönüş değişmez."""
    for act in bpy.data.actions:
        cb = act.layers[0].strips[0].channelbag(act.slots[0]); k = {}
        for fc in cb.fcurves:
            if fc.data_path.endswith("rotation_quaternion"):
                k.setdefault(fc.data_path, {})[fc.array_index] = fc
        for c in k.values():
            for j in range(len(c[0].keyframe_points)):
                if c[0].keyframe_points[j].co[1] < 0:
                    for fc in c.values():
                        kp = fc.keyframe_points[j]; kp.co[1] = -kp.co[1]; kp.handle_left[1] = -kp.handle_left[1]; kp.handle_right[1] = -kp.handle_right[1]
            for fc in c.values():
                fc.update()


def sablon_yukle():
    onceki = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=GLB)
    yeni = [o for o in bpy.data.objects if o not in onceki]
    arm = next(o for o in yeni if o.type == "ARMATURE")
    meshler = [o for o in yeni if o.type == "MESH" and o.parent == arm]
    for o in yeni:
        if o not in meshler and o is not arm:
            bpy.data.objects.remove(o, do_unlink=True)  # Icosphere vb.
    # kök hareketini sil: Hips konum yatay bileşenleri (armatür yerelinde x,z; y düşey) bağ pozunda (=0) sabit
    for act in bpy.data.actions:
        cb = act.layers[0].strips[0].channelbag(act.slots[0])
        for fc in cb.fcurves:
            if fc.data_path.endswith('Hips"].location') and fc.array_index in (0, 2):
                for kp in fc.keyframe_points:
                    kp.co[1] = 0.0; kp.handle_left[1] = 0.0; kp.handle_right[1] = 0.0
                fc.update()
    klip_ekle.ek_klipler_yukle(arm)  # A10: çapraz / vuruş / karşılama klipleri (+ ek/ kancası)
    kuvaterniyon_yari_kure()
    return arm, meshler


def forma_malzemeleri(sablon_meshleri, ad, renk, short=(0.9, 0.9, 0.9)):
    """Takım rengi: forma malzemesi kopyaları (kit_shirt/shorts/socks Base Color beyaza çekilmişti)."""
    out = {}
    for o in sablon_meshleri:
        mat = o.active_material
        if mat and mat.name.startswith("kit_"):
            k = mat.copy(); k.name = f"{ad}_{mat.name}"
            pb = k.node_tree.nodes["Principled BSDF"]
            c = {"kit_shirt": renk, "kit_shorts": short, "kit_socks": tuple(0.6 * a + 0.4 for a in renk)}[mat.name]
            for l in list(pb.inputs["Base Color"].links):
                k.node_tree.links.remove(l)
            for ad_, v in (("Metallic", 0.0), ("Roughness", 0.75), ("Specular IOR Level", 0.25), ("Coat Weight", 0.0)):  # A9: kumaş mat (parlak/ıslak görünüyordu)
                for lk in list(pb.inputs[ad_].links):
                    k.node_tree.links.remove(lk)
                pb.inputs[ad_].default_value = v
            pb.inputs["Base Color"].default_value = (*c, 1)
            out[mat.name] = k
    return out


# A8: ten/saç çeşitliliği. Şablon dokuları açık tenli/koyu kahve saçlı olduğundan hedef rengi referansa bölüp doku ile çarparız (detay korunur).
TEN_SRGB = [((243, 207, 182), .16), ((234, 194, 163), .20), ((225, 178, 142), .18), ((201, 150, 112), .16),
            ((168, 116, 82), .13), ((130, 85, 58), .09), ((95, 61, 42), .05), ((65, 41, 29), .03)]
SAC_SRGB = [((18, 14, 12), .30), ((45, 30, 22), .28), ((80, 52, 34), .20), ((140, 100, 55), .09), ((190, 150, 85), .07), ((135, 55, 30), .04), ((110, 105, 100), .02)]
TEN_REF = (165, 125, 108); SAC_REF = (38, 31, 28)  # dokuların ortalama sRGB rengi (yüz ~173,128,110; gövde ~145,112,104; görünür saç pikselleri)


def _lin(c):
    return np.where(np.asarray(c, float) / 255 <= 0.04045, np.asarray(c, float) / 255 / 12.92, ((np.asarray(c, float) / 255 + 0.055) / 1.055) ** 2.4)


def ten_malzemeleri(sablon_meshleri, ad, i):
    """Oyuncu i için tohumlu ten + saç tonu (gerçek oyuncuyla eşleme yok). Gövde/saç malzemesi kopyalanır, doku çıkışına RGB çarpanı eklenir."""
    rng = np.random.default_rng(7000 + i)
    def sec(tab, jit):
        c = np.array([t[0] for t in tab], float); w = np.array([t[1] for t in tab]); c = c[rng.choice(len(tab), p=w / w.sum())]
        return np.clip(c * rng.uniform(1 - jit, 1 + jit), 0, 255)
    ten, sac = sec(TEN_SRGB, .05), sec(SAC_SRGB, .12)
    out = {}
    for o in sablon_meshleri:
        mat = o.active_material
        if not mat or mat.name in out or mat.name not in ("Ch38_body", "Ch38_hair"):
            continue
        hedef, ref = (ten, TEN_REF) if mat.name == "Ch38_body" else (sac, SAC_REF)
        k = mat.copy(); k.name = f"{ad}_{mat.name}"
        N, L = k.node_tree.nodes, k.node_tree.links
        pb = N["Principled BSDF"]; l = pb.inputs["Base Color"].links[0]
        mx = N.new("ShaderNodeMix"); mx.data_type = "RGBA"; mx.blend_type = "MULTIPLY"; mx.inputs["Factor"].default_value = 1.0
        oran = _lin(hedef) / _lin(ref)
        mx.inputs["B"].default_value = (*oran, 1)
        L.new(l.from_socket, mx.inputs["A"]); L.new(mx.outputs["Result"], pb.inputs["Base Color"])
        # A8: şablonun metal/speküler dokuları teni bronz plastik gösteriyordu -> sabit, doğal değerler
        for ad_, v in (("Metallic", 0.0), ("Roughness", 0.55 if mat.name == "Ch38_body" else 0.6), ("Specular IOR Level", 0.35 if mat.name == "Ch38_body" else 0.3)):
            for lk in list(pb.inputs[ad_].links):
                L.remove(lk)
            pb.inputs[ad_].default_value = v
        if mat.name == "Ch38_body":  # hafif deri saçılımı (ten rengine göre kırmızı yarıçap geniş)
            pb.inputs["Subsurface Weight"].default_value = 0.15; pb.inputs["Subsurface Radius"].default_value = (1.0, 0.35, 0.2)
        out[mat.name] = k
    return out


def hayalet_malzemesi():
    """Işıyan yarı saydam figür: iç çok saydam/koyu mavi, kenar (fresnel) parlak camgöbeği. Güç düşük tutulur: yüksek güç AgX'te beyaza patlıyordu."""
    m = bpy.data.materials.new("Hayalet"); nt = m.node_tree; N = nt.nodes; L = nt.links
    N.clear()
    cikis = N.new("ShaderNodeOutputMaterial")
    tr = N.new("ShaderNodeBsdfTransparent")
    fr = N.new("ShaderNodeLayerWeight"); fr.inputs["Blend"].default_value = 0.3
    kenar = N.new("ShaderNodeMapRange"); kenar.inputs["From Min"].default_value = 0.12; kenar.inputs["From Max"].default_value = 0.75  # 0 iç, 1 kenar
    L.new(fr.outputs["Fresnel"], kenar.inputs["Value"])
    renk = N.new("ShaderNodeMix"); renk.data_type = "RGBA"
    renk.inputs["A"].default_value = (0.01, 0.15, 0.9, 1); renk.inputs["B"].default_value = (0.15, 0.9, 1.0, 1); L.new(kenar.outputs["Result"], renk.inputs["Factor"])
    guc = N.new("ShaderNodeMapRange"); guc.inputs["To Min"].default_value = 0.3; guc.inputs["To Max"].default_value = 2.6; L.new(kenar.outputs["Result"], guc.inputs["Value"])
    em = N.new("ShaderNodeEmission"); L.new(renk.outputs["Result"], em.inputs["Color"]); L.new(guc.outputs["Result"], em.inputs["Strength"])
    alfa = N.new("ShaderNodeMapRange"); alfa.inputs["To Min"].default_value = 0.2; alfa.inputs["To Max"].default_value = 0.9; L.new(kenar.outputs["Result"], alfa.inputs["Value"])
    mx = N.new("ShaderNodeMixShader"); L.new(alfa.outputs["Result"], mx.inputs["Fac"]); L.new(tr.outputs[0], mx.inputs[1]); L.new(em.outputs[0], mx.inputs[2])
    L.new(mx.outputs[0], cikis.inputs["Surface"])
    m.surface_render_method = "DITHERED"
    return m


def hayalet_halka():
    """Hayaletin ayağının altında yumuşak parlayan zemin halkası (yer izdüşümü; gerçek oyuncudan ayrım)."""
    bm = bmesh.new(); bmesh.ops.create_circle(bm, cap_ends=True, cap_tris=False, segments=40, radius=0.8, matrix=Matrix.Translation((0, 0, 0.03)))
    m = bpy.data.materials.new("HayaletHalka"); nt = m.node_tree; N = nt.nodes; L = nt.links; N.clear()
    cikis = N.new("ShaderNodeOutputMaterial"); tc = N.new("ShaderNodeTexCoord"); ln = N.new("ShaderNodeVectorMath"); ln.operation = "LENGTH"
    L.new(tc.outputs["Object"], ln.inputs[0])
    halka = N.new("ShaderNodeMapRange"); halka.inputs["From Min"].default_value = 0.6; halka.inputs["From Max"].default_value = 0.8
    halka.inputs["To Min"].default_value = 0.04; halka.inputs["To Max"].default_value = 1.0; L.new(ln.outputs["Value"], halka.inputs["Value"])  # içte hafif dolgu, dışta parlak halka
    kes = N.new("ShaderNodeMath"); kes.operation = "LESS_THAN"; kes.inputs[1].default_value = 0.8; L.new(ln.outputs["Value"], kes.inputs[0])
    a = N.new("ShaderNodeMath"); a.operation = "MULTIPLY"; L.new(halka.outputs["Result"], a.inputs[0]); L.new(kes.outputs[0], a.inputs[1])
    a2 = N.new("ShaderNodeMath"); a2.operation = "MULTIPLY"; a2.inputs[1].default_value = 0.9; L.new(a.outputs[0], a2.inputs[0])
    em = N.new("ShaderNodeEmission"); em.inputs["Color"].default_value = (0.1, 0.7, 1.0, 1); em.inputs["Strength"].default_value = 1.3
    tr = N.new("ShaderNodeBsdfTransparent"); mx = N.new("ShaderNodeMixShader")
    L.new(a2.outputs[0], mx.inputs["Fac"]); L.new(tr.outputs[0], mx.inputs[1]); L.new(em.outputs[0], mx.inputs[2]); L.new(mx.outputs[0], cikis.inputs["Surface"])
    m.surface_render_method = "DITHERED"
    me = bpy.data.meshes.new("HayaletHalka"); bm.to_mesh(me); bm.free(); me.materials.append(m)
    return me


def oyuncu_kopyala(arm, meshler, ad, kol, mats=None, hayalet=None):
    """Kök boş + armatür kopyası + mesh kopyaları (mesh/eylem verisi paylaşılır). Dönüş: (kök, armatür)."""
    kok = bpy.data.objects.new(ad, None); kol.objects.link(kok)
    a = arm.copy(); a.name = ad + "_arm"; a.animation_data_clear(); kol.objects.link(a); a.parent = kok
    for o in meshler:
        if hayalet is not None and "Eyelashes" in o.name or hayalet is not None and "Hair" in o.name:
            continue
        c = o.copy(); c.name = f"{ad}_{o.name}"; kol.objects.link(c); c.parent = a
        c.modifiers["Armature"].object = a
        mat = c.active_material
        if hayalet is not None:
            c.material_slots[0].link = "OBJECT"; c.material_slots[0].material = hayalet
            c.visible_shadow = False
        elif mats and mat and mat.name in mats and "Shoes" not in o.name:  # kramponlar gövde dokusunu paylaşır, tenle boyanmaz
            c.material_slots[0].link = "OBJECT"; c.material_slots[0].material = mats[mat.name]
    return kok, a


def ayak_kaymasi(klip, hiz, oran):
    """Klip oynatma hızı sınırlandığı için yer hızı ile klibin doğal hızı arasındaki göreli fark (yürüyen/koşan kareler)."""
    k = np.array([c in HIZ and c != "gk_side" for c in klip]) & (hiz > 0.5)
    if not k.any():
        return 0.0, 0.0
    nat = np.array([HIZ.get(c, 1.0) for c in klip])
    g = np.abs(hiz - oran * nat)[k] / hiz[k]
    return float(g.mean()), float((g > 0.2).mean())


def klip_fazlari(arm):
    """SEYIR klipleri için sol ayağın temas başlangıç evresi (0-1, en uzun basışın başı; bilek z < min+3 cm). Karışan klipler bu evreyle hizalanır (A11)."""
    ad = arm.animation_data or arm.animation_data_create(); sol = _kemik(arm, "LeftFoot"); out = {}
    for c in SEYIR:
        if c not in bpy.data.actions:
            continue
        act = bpy.data.actions[c]; ad.action = act; ad.action_slot = act.slots[0]
        a0, a1 = act.frame_range; m = int(round(a1 - a0))
        z = []
        for i in range(m):
            bpy.context.scene.frame_set(int(a0) + i)
            ev = arm.evaluated_get(bpy.context.evaluated_depsgraph_get()); z.append((ev.matrix_world @ ev.pose.bones[sol].head).z)
        st = np.array(z) < min(z) + 0.03
        runs = []
        for j in range(m):
            if st[j] and not st[j - 1]:
                l = 0
                while l < m and st[(j + l) % m]:
                    l += 1
                runs.append((l, j))
        out[c] = max(runs)[1] / m if runs else 0.0
    ad.action = None
    return out


def zaman_serit(izi, ad, act, f0, f1, t, ofset):
    """Tek şerit, animasyonlu klip zamanı: kare f0..f1-1 için eylem karesi t (döngüde sarmada a1'e kısa ara anahtar: ara kareler sarmayı taramasın)."""
    a0, a1 = act.frame_range
    st = izi.strips.new(ad, f0 + 100000 * len(izi.strips) + 100000, act)
    if st.action_slot is None:
        st.action_slot = act.slots[0]
    st.action_frame_start = a0; st.action_frame_end = a1
    st.frame_start_ui = f0 + ofset; st.frame_end_ui = f1 + ofset
    st.use_animated_time = True
    fk = np.arange(f0, f1, dtype=float) + ofset; sar = np.where(np.diff(t) < -(a1 - a0) / 2)[0] + 1
    fk = np.insert(fk, sar, fk[sar] - 0.02); tv = np.insert(t, sar, a1)
    fc = st.fcurves.find("strip_time") or st.fcurves.new("strip_time")
    fc.keyframe_points.add(len(fk))
    fc.keyframe_points.foreach_set("co", np.stack([fk, tv], 1).astype(np.float32).ravel())
    for kp in fc.keyframe_points:
        kp.interpolation = "LINEAR"
    fc.update()
    return st


def nla_kur(a, klipler, poz, oran, fps, ofset, fazlar):
    """Klip seçimi -> NLA: ardışık klip segmentleri iki iz arasında karışır. Yürüyüş/koşu kliplerinde klip zamanı kat edilen MESAFEYE bağlı
    (evre += |Δkonum| / döngü_boyu, A11) ve tüm klipler aynı evreyi paylaşır (sol temas = evre 0); diğerlerinde zaman oran[] hızıyla akar."""
    FADE = round(FADE_SN * fps); FADE_O = round(FADE_OLAY_SN * fps)
    ad = a.animation_data or a.animation_data_create()
    ad.action = None
    izler = [ad.nla_tracks.new(), ad.nla_tracks.new()]
    N = len(klipler)
    d = np.r_[0.0, np.hypot(*np.diff(poz, axis=0).T)]
    segler = []
    i = 0
    while i < N:
        j = i
        while j < N and klipler[j] == klipler[i]:
            j += 1
        segler.append((klipler[i], i, j)); i = j
    def adim(klip):  # döngü başına kat edilen mesafe (m) = doğal yer hızı x döngü süresi
        a0, a1 = bpy.data.actions[klip].frame_range
        return HIZ[klip] * (a1 - a0) / fps
    faz = 0.0; onceki = None
    gecis = [FADE_O if (segler[k][0] in OLAY or (k > 0 and segler[k - 1][0] in OLAY)) else FADE for k in range(len(segler))]  # segmente GİRİŞ karışımı (olay klipleri kısa)
    for si, (klip, i0, i1) in enumerate(segler):
        act = bpy.data.actions[klip]; a0, a1 = act.frame_range; L = a1 - a0
        if not (onceki in SEYIR and klip in SEYIR):
            faz = 0.0  # evre yalnız yürüyüş/koşu klipleri arasında korunur
        onceki = klip
        izi = izler[si % 2]; odd = si % 2 == 1; son = si == len(segler) - 1
        fade_son = gecis[si + 1] if not son else FADE
        e_x = i1 + (fade_son if not son else 0)  # bir sonraki segmentle örtüşme
        idx = np.arange(i0, e_x); dd = d[np.minimum(idx, N - 1)] * (idx < N)
        if klip in SEYIR:
            r = dd / adim(klip)
            if not son and segler[si + 1][0] in SEYIR:
                r[idx >= i1] = dd[idx >= i1] / adim(segler[si + 1][0])  # örtüşmede eski klip yeni klibin hızıyla akar: evre kilitli kalır
            fz = faz + np.cumsum(r)
            t = a0 + ((fz + fazlar.get(klip, 0.0)) % 1.0) * L
            faz = float(fz[i1 - i0 - 1] % 1.0)
        else:
            tt = np.cumsum(oran[np.minimum(idx, N - 1)]) - oran[i0]
            t = np.minimum(a0 + tt, a1) if klip in OLAY else a0 + tt % L  # olay klibi döngülenmez
        st = zaman_serit(izi, f"{klip}_{i0}", act, i0, e_x, t, ofset)
        st.extrapolation = "HOLD" if si == 0 else "NOTHING"
        if odd:
            st.blend_in = gecis[si]
            if not son:
                st.blend_out = fade_son
    return len(segler)


def _kemik(a, ek):
    return next(b.name for b in a.pose.bones if b.name.endswith(ek))


# Gövde dinamiği: (omurga kemiği, öne eğim ağırlığı, yana yatış ağırlığı). Boyun/baş toplamı kısmen geri alır (bakış yatay kalsın).
DINAMIK = [("Spine", 0.30, 0.30), ("Spine1", 0.30, 0.30), ("Spine2", 0.25, 0.25), ("Neck", -0.15, -0.30), ("Head", -0.15, 0.0)]
G = 9.81
IK_DMAX = 0.20  # ayak kilidinin FK ayağından en fazla uzaklaşabileceği yatay mesafe (m)
VMAX = 3.0  # temas sayılan en yüksek bilek yatay hızı (m/s)
ERISIM = 0.985  # bacak boyunun en çok bu oranı (diz kutbu düz bacakta kararsızlaşmasın)
PELVIS_MAX = 0.05  # kilit için pelvisin en çok alçalacağı miktar (m)


def govde_dinamigi(poz, yaw, fps, k=0.7):
    """Ivmeden gövde eğimi: (öne eğim, sola yatış) rad [N]. İvme vektörü yönüne eğilir (hızlanırken öne, yavaşlarken arkaya, dönüşte iç yana)."""
    dt = 1.0 / fps
    v = yumusat(np.gradient(poz, dt, axis=0), fps, 0.12, 1)
    a = yumusat(np.gradient(v, dt, axis=0), fps, 0.15, 2)
    m = np.hypot(a[:, 0], a[:, 1]); a = a * np.minimum(1.0, 7.0 / np.maximum(m, 1e-9))[:, None]  # insan üst sınırı ~7 m/s²
    af = a[:, 0] * np.cos(yaw) + a[:, 1] * np.sin(yaw)
    al = -a[:, 0] * np.sin(yaw) + a[:, 1] * np.cos(yaw)
    return np.clip(k * np.arctan(af / G), -0.26, 0.26), np.clip(k * np.arctan(al / G), -0.30, 0.30)


def dinamik_katman(a, fps, pitch, roll_sol):
    """Armatürün NLA'sına en üstte COMBINE (toplamsal) bir iz ekler: omurga/boyun/baş dönüşleri. Eksenler armatür yerelinde: +X sol, +Y yukarı, +Z ileri."""
    n = len(pitch); adim = max(1, round(fps / 36)); kare = np.arange(0, n, adim); kare = np.unique(np.r_[kare, n - 1])
    act = bpy.data.actions.new(a.name + "_dinamik"); slot = act.slots.new("OBJECT", a.name)
    cb = act.layers.new("K").strips.new(type="KEYFRAME").channelbag(slot, ensure=True)
    for ek, wp, wr in DINAMIK:
        ad = _kemik(a, ek); R = a.data.bones[ad].matrix_local.to_quaternion()
        Q = np.empty((len(kare), 4))
        for j, i in enumerate(kare):
            q = Quaternion((0, 0, 1), -wr * roll_sol[i]) @ Quaternion((1, 0, 0), wp * pitch[i])
            Q[j] = R.inverted() @ q @ R
        for c in range(4):
            fc = cb.fcurves.new(f'pose.bones["{ad}"].rotation_quaternion', index=c)
            fc.keyframe_points.add(len(kare))
            fc.keyframe_points.foreach_set("co", np.stack([kare + 1.0, Q[:, c]], 1).astype(np.float32).ravel())
            for kp in fc.keyframe_points:
                kp.interpolation = "LINEAR"
            fc.update()
    ad = a.animation_data or a.animation_data_create()
    st = ad.nla_tracks.new().strips.new("dinamik", 1, act)
    st.action_slot = act.slots[0]; st.blend_type = "COMBINE"; st.extrapolation = "HOLD"


def bacak_kemik_boyu(arm):
    """glTF içe aktarımı bacak kemiklerinin kuyruğunu ~35 m uzağa koyuyor (yön doğru, boy yanlış) -> IK çözücüsü kemik boyunu kullandığı için ayağı hedefe getiremiyordu
    (A10 başarısızlığının kök nedeni). Kuyruk aynı yönde çocuk kemiğin başına çekilir; pozlama/deri etkilenmez (başlangıç ve yön aynı). Armatür verisi kopyalarla paylaşılır."""
    vl = bpy.context.view_layer
    for o in vl.objects:
        o.select_set(False)
    vl.objects.active = arm; arm.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm.data.edit_bones
    for k in ("Left", "Right"):
        for ust, alt in (("UpLeg", "Leg"), ("Leg", "Foot"), ("Foot", "ToeBase")):
            b = next(x for x in eb if x.name.endswith(k + ust)); c = next(x for x in eb if x.name.endswith(k + alt))
            b.tail = b.head + (b.tail - b.head).normalized() * (c.head - b.head).length
    bpy.ops.object.mode_set(mode="OBJECT")


def _tara(armler, n, kemik):
    """Her karede armatürlerin kemik başlarının dünya konumu [arm, kemik, n, 3] (yalnız oyuncu koleksiyonları görünür: hızlı) + kök görünür mü [arm, n]."""
    sc = bpy.context.scene; vl = sc.view_layers[0]
    onceki = [(lc, lc.exclude) for lc in vl.layer_collection.children]
    for lc in vl.layer_collection.children:
        lc.exclude = lc.name not in ("Oyuncular", "Hayalet")
    set_a = set(armler); gizli = [(o, o.hide_viewport) for o in bpy.data.objects if o.type == "MESH" and o.parent in set_a]
    for o, _ in gizli:
        o.hide_viewport = True
    P = np.zeros((len(armler), len(kemik[0]), n, 3)); gecerli = np.zeros((len(armler), n), bool)
    for f in range(1, n + 1):
        sc.frame_set(f); dg = bpy.context.evaluated_depsgraph_get()
        for i, a in enumerate(armler):
            ev = a.evaluated_get(dg); M = ev.matrix_world
            gecerli[i, f - 1] = abs(M.determinant()) > 1e-6  # kök ölçeği 0 = oyuncu görünmez
            for j, b in enumerate(kemik[i]):
                P[i, j, f - 1] = M @ ev.pose.bones[b].head
    for lc, ex in onceki:
        lc.exclude = ex
    for o, h in gizli:
        o.hide_viewport = h
    sc.frame_set(1)
    return P, gecerli


def _temas(Z, j, fps, gecerli, v):
    """Ayak (j) temas aralıkları [(s0, e0)]: bilek yerel en alçak yüksekliğin 3 cm içinde (±0,45 sn, iki ayak birlikte) ve yatay hız < VMAX (3 m/s); boşluk ≤3 kare birleşir.
    Z [2, n]: iki bileğin yüksekliği."""
    w = round(0.45 * fps); zk = np.pad(Z.min(0), w, mode="edge")
    zl = np.lib.stride_tricks.sliding_window_view(zk, 2 * w + 1).min(1)
    st = (Z[j] < zl + 0.03) & (Z[j] < 0.17) & gecerli & (v < VMAX)
    out = []; f = 0; n = len(st)
    while f < n:
        if st[f]:
            g = f
            while g < n and st[g]:
                g += 1
            if out and f - out[-1][1] <= 3:
                out[-1][1] = g
            else:
                out.append([f, g])
            f = g
        else:
            f += 1
    return [(s, e) for s, e in out if round(0.04 * fps) <= e - s <= round(0.8 * fps)]  # >0,8 sn = duran/dönen oyuncu: kilitlenmez


def _pole_acisi(a, bl, kare):
    """IK kutup açısını (rad) bacak FK pozunu en iyi yeniden üretecek şekilde seç: hedef = FK bilek, kutup = FK diz dışı (kemik roll'u rig'e bağlı)."""
    sc = bpy.context.scene; sc.frame_set(kare)
    ev = a.evaluated_get(bpy.context.evaluated_depsgraph_get())
    W = ev.matrix_world; hip = W @ ev.pose.bones[bl["up"]].head; diz = W @ ev.pose.bones[bl["leg"]].head; bil = W @ ev.pose.bones[bl["foot"]].head
    u = diz - (hip + bil) / 2; u.normalize()
    hed = bpy.data.objects.new("_cal_h", None); pol = bpy.data.objects.new("_cal_p", None)
    sc.collection.objects.link(hed); sc.collection.objects.link(pol); hed.location = bil; pol.location = diz + u * 0.5
    pb = a.pose.bones[bl["leg"]]; c = pb.constraints.new("IK"); c.target = hed; c.pole_target = pol; c.chain_count = 2; c.use_tail = True; c.use_stretch = False
    en = (1e9, 0.0)
    def hata(ang):
        c.pole_angle = ang; ev = a.evaluated_get(bpy.context.evaluated_depsgraph_get())
        return (ev.matrix_world @ ev.pose.bones[bl["leg"]].head - diz).length
    for k in range(36):
        e = hata(math.radians(10 * k - 180)); en = min(en, (e, math.radians(10 * k - 180)))
    for k in range(-9, 10):
        e = hata(en[1] + math.radians(k)); en = min(en, (e, en[1] + math.radians(k)))
    pb.constraints.remove(c); bpy.data.objects.remove(hed); bpy.data.objects.remove(pol)
    print(f"IK_KUTUP {bl['leg']} açı {math.degrees(en[1]):.0f}° diz hatası {en[0] * 100:.2f} cm")
    return en[1]


def pelvis_katman(a, fps, delta):
    """Armatürün NLA'sına COMBINE iz: Hips'i delta (m, [N]) kadar alçaltır (armatür yerelinde -Y; nesne ölçeği 0,01)."""
    n = len(delta); kare = np.unique(np.r_[np.arange(0, n, max(1, round(fps / 36))), n - 1])
    ad = _kemik(a, "Hips"); R = a.data.bones[ad].matrix_local.to_quaternion(); olc = 1.0 / a.matrix_basis.to_scale()[1]
    act = bpy.data.actions.new(a.name + "_pelvis"); slot = act.slots.new("OBJECT", a.name)
    cb = act.layers.new("K").strips.new(type="KEYFRAME").channelbag(slot, ensure=True)
    V = np.array([R.inverted() @ Vector((0, -delta[i] * olc, 0)) for i in kare])
    for c in range(3):
        fc = cb.fcurves.new(f'pose.bones["{ad}"].location', index=c)
        fc.keyframe_points.add(len(kare))
        fc.keyframe_points.foreach_set("co", np.stack([kare + 1.0, V[:, c]], 1).astype(np.float32).ravel())
        for kp in fc.keyframe_points:
            kp.interpolation = "LINEAR"
        fc.update()
    st = (a.animation_data or a.animation_data_create()).nla_tracks.new().strips.new("pelvis", 1, act)
    st.action_slot = act.slots[0]; st.blend_type = "COMBINE"; st.extrapolation = "HOLD"


def ayak_kilidi(armler, n, fps, kol, ik_acik=True):
    """Temas anında ayak kilidi (bacak IK, A11): FK pozdan bilek/diz/kalça yolu okunur, temas aralıkları bulunur; aralıkta bilek hedefi temas ortası FK konumuna
    sabitlenir (en çok IK_DMAX FK'dan sapar, bacak erişimini aşıyorsa kilit gevşer), diz kutbu FK diz yönünde, influence aralık uçlarında rampalı.
    Dönüş: kilitlenen aralık sayısı. Kök veriyi izler; yalnız bacak kemikleri değişir.
    shortcut: bilek yönü ayrıca düzeltilmiyor (ayak kemiği baldırla birlikte döner); gerekirse eklenir."""
    sc = bpy.context.scene
    bl = [{"up": _kemik(a, k + "UpLeg"), "leg": _kemik(a, k + "Leg"), "foot": _kemik(a, k + "Foot")} for a in armler for k in ("Left", "Right")]
    bl = [bl[2 * i:2 * i + 2] for i in range(len(armler))]
    P, gecerli = _tara(armler, n, [[b[k][e] for k in (0, 1) for e in ("up", "leg", "foot")] for b in bl])  # [arm, (up,leg,foot) x (sol,sağ), n, 3]
    ST = np.zeros((len(armler), 2, n), bool); SV = np.ones((len(armler), 2, n)); toplam = 0; sol_sayi = [0, 0]
    temas = {}
    for i in range(len(armler)):
        Z = np.stack([P[i, 2, :, 2], P[i, 5, :, 2]])
        for j in range(2):
            A = P[i, 3 * j + 2]; v = np.r_[0.0, np.hypot(*np.diff(A[:, :2], axis=0).T) * fps]
            temas[i, j] = _temas(Z, j, fps, gecerli[i], v)
            for s0, e0 in temas[i, j]:
                ST[i, j, s0:e0] = True
    if ik_acik:
        i0, j0 = next((k for k, t in temas.items() if t), (None, None))
        if i0 is None:
            return 0
        s0, e0 = temas[i0, j0][0]
        aci = [_pole_acisi(armler[i0], bl[i0][k], (s0 + e0) // 2 + 1) for k in range(2)]  # kutup açısı iki yan için ayrı, aynı rig
    ro = max(2, round(0.10 * fps))  # influence rampası (sn): ayak kilide sertçe çekilmesin
    for i, a in enumerate(armler):
        if not ik_acik or not any(temas[i, j] for j in range(2)):
            continue
        # 1) istenen hedefler (temas ortası FK konumu, FK'dan en çok IK_DMAX) ve pelvis alçaltma ihtiyacı
        Ll = [np.median(np.linalg.norm(P[i, 3 * j] - P[i, 3 * j + 1], axis=1) + np.linalg.norm(P[i, 3 * j + 1] - P[i, 3 * j + 2], axis=1)) for j in range(2)]
        win = np.zeros((2, n), bool); Td = np.zeros((2, n, 3)); need = np.zeros(n)
        for j in range(2):
            Hp, A = P[i, 3 * j], P[i, 3 * j + 2]; Td[j] = A
            for s0, e0 in temas[i, j]:
                lk = A[s0:e0, :2].mean(0)
                for f in range(max(0, s0 - ro), min(n, e0 + ro)):
                    d = lk - A[f, :2]; m = float(np.hypot(*d))
                    Td[j, f, :2] = A[f, :2] + (d * IK_DMAX / m if m > IK_DMAX else d); win[j, f] = True
                    dxy = np.hypot(*(Td[j, f, :2] - Hp[f, :2])); dz = Hp[f, 2] - A[f, 2]  # kalça dikey uzaklığı: alçaltınca bacak payı açılır
                    need[f] = max(need[f], dz - math.sqrt(max(0.0, (ERISIM * Ll[j]) ** 2 - dxy ** 2)) if dxy < ERISIM * Ll[j] else PELVIS_MAX)
        w = max(1, round(0.08 * fps)); delta = np.clip(np.convolve(np.clip(need, 0, PELVIS_MAX), np.ones(w) / w, mode="same"), 0, PELVIS_MAX)
        pelvis_katman(a, fps, delta)
        # 2) bacak başına IK: hedef alçalmış kalçadan ulaşılamıyorsa kilit gevşer
        for j in range(2):
            if not temas[i, j]:
                continue
            Hp, Kn, A = P[i, 3 * j], P[i, 3 * j + 1], P[i, 3 * j + 2]
            hed = bpy.data.objects.new(f"ik_{a.name}_{j}", None); pol = bpy.data.objects.new(f"kutup_{a.name}_{j}", None)
            for o in (hed, pol):
                kol.objects.link(o); o.empty_display_size = 0.05
            kf, T, Pk, ki = [], [], [], []; u_son = None
            for s0, e0 in temas[i, j]:
                for f in range(max(0, s0 - ro), min(n, e0 + ro)):
                    h = Hp[f] - np.array([0, 0, delta[f]])
                    for s in (1.0, 0.75, 0.5, 0.25, 0.0):  # bacak erişimi: ulaşılamıyorsa kilit gevşer (izin verilen kayma)
                        t = A[f] + s * (Td[j, f] - A[f])
                        if np.linalg.norm(h - t) <= ERISIM * Ll[j]:
                            break
                    sol_sayi[s < 1.0] += 1; SV[i, j, f] = s
                    mid = (h + A[f]) / 2; u = Kn[f] - np.array([0, 0, delta[f] / 2]) - mid; mu = np.linalg.norm(u)
                    u = u / mu if mu > 0.01 else (u_son if u_son is not None else np.array([0, 0, 1.0])); u_son = u
                    kf.append(f + 1.0); T.append(t); Pk.append(Kn[f] + u * 0.5)
                ki += [(s0 - ro + round(ro * q), 3 * q * q - 2 * q ** 3) for q in np.linspace(0, 1, 6)] + [(e0 - 1 + round(ro * q), 1 - 3 * q * q + 2 * q ** 3) for q in np.linspace(0, 1, 6)]  # smoothstep
            kf = np.array(kf); T = np.array(T); Pk = np.array(Pk)
            for o, X in ((hed, T), (pol, Pk)):
                for c in range(3):
                    kanal(o, "location", c, kf, X[:, c])
            pb = a.pose.bones[bl[i][j]["leg"]]
            c = pb.constraints.new("IK"); c.target = hed; c.pole_target = pol; c.pole_angle = aci[j]; c.chain_count = 2; c.use_tail = True; c.use_stretch = False; c.influence = 0.0
            ac = a.animation_data.action
            if ac is None:
                ac = bpy.data.actions.new(a.name + "_ik"); sl = ac.slots.new("OBJECT", a.name); a.animation_data.action = ac; a.animation_data.action_slot = sl
                _cb[a] = ac.layers.new("K").strips.new(type="KEYFRAME").channelbag(sl, ensure=True)
            fc = _cb[a].fcurves.new(f'pose.bones["{pb.name}"].constraints["{c.name}"].influence')
            fx = {}
            for f, vv in sorted(ki):
                f = min(max(f, 0), n - 1) + 1.0
                fx[f] = max(vv, fx.get(f, 0.0))  # çakışan anahtarda büyük olan
            fc.keyframe_points.add(len(fx))
            fc.keyframe_points.foreach_set("co", np.array(sorted(fx.items()), np.float32).ravel())
            for kp in fc.keyframe_points:
                kp.interpolation = "LINEAR"
            fc.update()
            toplam += len(temas[i, j])
    if toplam and ik_acik:  # IK'lı pozu AYNI (FK-tabanlı) temas karelerinde yeniden ölç: eşik tabanlı ölçü IK'da ayağı eşiğin dışına itip yanıltır
        Q, _ = _tara(armler, n, [[b[k]["foot"] for k in (0, 1)] for b in bl])
        FK = np.stack([P[:, 2], P[:, 5]], 1)
        ok = ST[:, :, 1:] & ST[:, :, :-1]
        def kay(X):
            return np.hypot(*np.moveaxis(np.diff(X[..., :2], axis=2), -1, 0))[ok] * fps
        print(f"AYAK_KILIDI_KAYMA FK-temas karelerinde (n={int(ok.sum())}): IK yok ort {kay(FK).mean():.3f} m/s -> IK ile {kay(Q).mean():.3f} m/s (p90 {np.percentile(kay(FK), 90):.2f} -> {np.percentile(kay(Q), 90):.2f}); "
              f"bacak erişimi: kilit tam {sol_sayi[0]} kare, gevşetilen {sol_sayi[1]} kare")
        tam = SV[:, :, 1:][ok] == 1.0
        print(f"AYAK_KILIDI_KAYMA kilit tam kareler ort {kay(Q)[tam].mean():.3f} (n={int(tam.sum())}), gevşeyen kareler ort {kay(Q)[~tam].mean():.3f} (n={int((~tam).sum())})")
    return toplam


# ------------------------------------------------------------------ kameralar
def yumusat(x, fps, tau, gecis=2):
    k = 1 - math.exp(-1 / (fps * tau)); y = x.copy()
    for _ in range(gecis):
        for i in range(1, len(y)):
            y[i] = y[i - 1] + (y[i] - y[i - 1]) * k
        x = y
    return y


def kameralar(col, kareler, top_xyz, fps, poz_hedef, aktif):
    # yayın: sabit tribün konumu, topu gecikmeli (iki geçişli üstel süzgeç, tau ~0,6 sn) izleyen pan + zoom
    hx = yumusat(top_xyz[:, 0], fps, 0.6); hy = yumusat(top_xyz[:, 1], fps, 0.6)
    hedef = bpy.data.objects.new("KameraHedef", None); col.objects.link(hedef)
    for i, d in enumerate((hx, hy)):
        kanal(hedef, "location", i, kareler, d)
    kanal(hedef, "location", 2, kareler, np.full(len(kareler), 1.0))
    cam = bpy.data.cameras.new("Yayin"); cam.sensor_width = 36
    cam.dof.use_dof = True; cam.dof.focus_object = hedef; cam.dof.aperture_fstop = 4.0
    o = bpy.data.objects.new("KameraYayin", cam); col.objects.link(o)
    o.location = (0, -52, 24)
    t = o.constraints.new("TRACK_TO"); t.target = hedef; t.track_axis = "TRACK_NEGATIVE_Z"; t.up_axis = "UP_Y"
    d = np.hypot(hx - o.location.x, hy - o.location.y)
    lens = np.clip(yumusat(36 * np.hypot(d, 23.0) / 42.0, fps, 1.0, 1), 50, 85)  # çerçeve genişliği ~42 m
    cam.lens = float(lens[0])
    _lens_kanal(cam, kareler, lens)
    # oyuncu gözü: kafa yönü gövdeden BAĞIMSIZ ve yumuşak: topa bakış (tau ~0,35 sn, açısal hız sınırı), hafif aşağı eğim; DOF kapalı.
    # Önceki sürüm kameyı gövde yönüne (klip yönelimi, hızlı dönen) bağlıyordu -> bulanık/sarsıntılı.
    dx, dy = top_xyz[:, 0] - poz_hedef[:, 0], top_xyz[:, 1] - poz_hedef[:, 1]
    dist = np.hypot(dx, dy); yaw_h = np.zeros(len(dx)); yaw_h[0] = math.atan2(dy[0], dx[0])
    for i in range(1, len(dx)):  # top çok yakınsa önceki yönü koru
        yaw_h[i] = math.atan2(dy[i], dx[i]) if dist[i] > 1.5 else yaw_h[i - 1]
    yaw_h = us(yaw_h)
    yaw_s = np.empty_like(yaw_h); yaw_s[0] = yaw_h[0]; k = 1 - math.exp(-1 / (fps * 0.35)); smax = math.radians(160) / fps
    for i in range(1, len(yaw_h)):
        yaw_s[i] = yaw_s[i - 1] + max(-smax, min(smax, (yaw_h[i] - yaw_s[i - 1]) * k))
    pitch_h = np.clip(0.6 * np.arctan2(1.65 - top_xyz[:, 2], np.maximum(dist, 4.0)), 0.0, 0.3)
    pitch_s = yumusat(pitch_h, fps, 0.5, 1)
    gk = bpy.data.objects.new("GozYon", None); col.objects.link(gk)
    kanal(gk, "location", 0, kareler, poz_hedef[:, 0]); kanal(gk, "location", 1, kareler, poz_hedef[:, 1]); kanal(gk, "location", 2, kareler, np.full(len(kareler), 1.66))
    kanal(gk, "rotation_euler", 1, kareler, pitch_s); kanal(gk, "rotation_euler", 2, kareler, yaw_s)  # Ry(+) aşağı eğer; Rz yön
    goz = bpy.data.cameras.new("Goz"); goz.lens = 24; goz.sensor_width = 36; goz.clip_start = 0.15; goz.dof.use_dof = False
    g = bpy.data.objects.new("KameraGoz", goz); col.objects.link(g)
    g.parent = gk; g.location = (0.14, 0, 0); g.rotation_euler = (math.radians(90), 0, -math.radians(90))  # yerel +x'e bakar
    # yakın plan (ayak kayması kontrolü): oyuncuyu yandan, ~16 m'den 75 mm ile izler; hedef 0,5 sn yumuşatılmış konum
    yx, yy = yumusat(poz_hedef[:, 0], fps, 0.5, 1), yumusat(poz_hedef[:, 1], fps, 0.5, 1)
    yh = bpy.data.objects.new("YakinHedef", None); col.objects.link(yh)
    kanal(yh, "location", 0, kareler, yx); kanal(yh, "location", 1, kareler, yy); kanal(yh, "location", 2, kareler, np.full(len(kareler), 0.9))
    yc = bpy.data.cameras.new("Yakin"); yc.lens = 75; yc.sensor_width = 36
    y = bpy.data.objects.new("KameraYakin", yc); col.objects.link(y); y.parent = yh; y.location = (0, -16, 0.7)
    t = y.constraints.new("TRACK_TO"); t.target = yh; t.track_axis = "TRACK_NEGATIVE_Z"; t.up_axis = "UP_Y"
    bpy.context.scene.camera = {"yayin": o, "goz": g, "yakin": y}[aktif]
    return o, g, hedef


def _lens_kanal(cam, kareler, lens):
    act = bpy.data.actions.new("lens"); slot = act.slots.new("CAMERA", cam.name)
    ad = cam.animation_data_create(); ad.action = act; ad.action_slot = slot
    cb = act.layers.new("K").strips.new(type="KEYFRAME").channelbag(slot, ensure=True)
    fc = cb.fcurves.new("lens")
    fc.keyframe_points.add(len(kareler))
    fc.keyframe_points.foreach_set("co", np.stack([kareler, lens], 1).astype(np.float32).ravel())
    for kp in fc.keyframe_points:
        kp.interpolation = "LINEAR"
    fc.update()


# ------------------------------------------------------------------ top ve bağlar
def top_kur(col, kareler, tp, fps):
    bm = bmesh.new(); bmesh.ops.create_uvsphere(bm, u_segments=32, v_segments=16, radius=0.11)
    for f in bm.faces:
        f.smooth = True
    m = bpy.data.materials.new("Top"); nt = m.node_tree; N = nt.nodes; L = nt.links
    vo = N.new("ShaderNodeTexVoronoi"); vo.feature = "DISTANCE_TO_EDGE"; vo.inputs["Scale"].default_value = 3.2
    tc = N.new("ShaderNodeTexCoord"); L.new(tc.outputs["Object"], vo.inputs["Vector"])
    cr = N.new("ShaderNodeMapRange"); cr.inputs["From Min"].default_value = 0.02; cr.inputs["From Max"].default_value = 0.09
    L.new(vo.outputs["Distance"], cr.inputs["Value"])
    mx = N.new("ShaderNodeMix"); mx.data_type = "RGBA"
    mx.inputs["A"].default_value = (0.02, 0.02, 0.02, 1); mx.inputs["B"].default_value = (0.9, 0.9, 0.9, 1)
    L.new(cr.outputs["Result"], mx.inputs["Factor"]); L.new(mx.outputs["Result"], N["Principled BSDF"].inputs["Base Color"])
    N["Principled BSDF"].inputs["Roughness"].default_value = 0.35
    o = mesh_nesne("Top", bm, m, col)
    x, y = tp[:, 0], tp[:, 1]; z = np.maximum(tp[:, 2], 0.11)  # shortcut: z topun merkezi varsayıldı (alt ≥ 0), IDSSE z kalibrasyonu ayrıca doğrulanmadı
    for i, v in enumerate((x, y, z)):
        kanal(o, "location", i, kareler, v)
    # yuvarlanma: yer hızından açısal ilerleme (ω = v × n / r), kareden kareye kuaterniyon çarpımı
    q = np.zeros((len(x), 4)); q[:, 0] = 1
    cur = Quaternion((1, 0, 0, 0))
    for i in range(1, len(x)):
        dv = Vector((x[i] - x[i - 1], y[i] - y[i - 1], z[i] - z[i - 1]))
        ax = Vector((-dv.y, dv.x, 0))  # yatay yer hareketi çevresinde dönüş ekseni (z yukarı)
        if ax.length > 1e-6:
            cur = Quaternion(ax.normalized(), math.hypot(dv.x, dv.y) / 0.11) @ cur
        q[i] = (cur.w, cur.x, cur.y, cur.z)
    o.rotation_mode = "QUATERNION"
    for i in range(4):
        kanal(o, "rotation_quaternion", i, kareler, q[:, i])
    return o


def bag_seritleri(col, kareler, gp, hp, goster):
    """gp, hp [N,11,2] Blender m; goster [N,11] bool. Birim şerit: yerel x 0..1, kök=gerçek, ölçek=uzaklık."""
    bm = bmesh.new(); v = [bm.verts.new(p) for p in [(0, -0.06, 0.03), (1, -0.06, 0.03), (1, 0.06, 0.03), (0, 0.06, 0.03)]]; bm.faces.new(v)
    me = bpy.data.meshes.new("BagSerit"); bm.to_mesh(me); bm.free()
    m = bpy.data.materials.new("Bag"); nt = m.node_tree; N = nt.nodes; L = nt.links; N.clear()
    out = N.new("ShaderNodeOutputMaterial"); oi = N.new("ShaderNodeObjectInfo")
    em = N.new("ShaderNodeEmission"); em.inputs["Strength"].default_value = 3.0
    tr = N.new("ShaderNodeBsdfTransparent"); mx = N.new("ShaderNodeMixShader")
    L.new(oi.outputs["Color"], em.inputs["Color"]); L.new(oi.outputs["Alpha"], mx.inputs["Fac"])
    L.new(tr.outputs[0], mx.inputs[1]); L.new(em.outputs[0], mx.inputs[2]); L.new(mx.outputs[0], out.inputs["Surface"])
    me.materials.append(m)
    yakin, uzak = np.array((0.25, 0.85, 1.0)), np.array((1.0, 0.55, 0.12))
    for i in range(11):
        o = bpy.data.objects.new(f"Bag{i}", me); col.objects.link(o); o.visible_shadow = False
        d = hp[:, i] - gp[:, i]; Lm = np.hypot(d[:, 0], d[:, 1]); ang = us(np.arctan2(d[:, 1], d[:, 0]))
        t = np.clip((Lm - 1.5) / 7.5, 0, 1)[:, None]
        renk = yakin * (1 - t) + uzak * t
        alfa = (0.15 + 0.75 * t[:, 0]) * (goster[:, i] & (Lm > 0.3))
        kanal(o, "location", 0, kareler, gp[:, i, 0]); kanal(o, "location", 1, kareler, gp[:, i, 1])
        kanal(o, "rotation_euler", 2, kareler, ang)
        kanal(o, "scale", 0, kareler, np.where(goster[:, i], Lm, 0.0))
        for k in range(3):
            kanal(o, "color", k, kareler, renk[:, k])
        kanal(o, "color", 3, kareler, alfa)


# ------------------------------------------------------------------ ana
def ana(a):
    t0 = time.time()
    v = veri_oku(a.sahne)
    fps = a.fps
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene; sc.render.fps = fps
    n_veri = len(v["xy"]); n = int((n_veri - 1) / v["hz"] * fps) + 1
    fidx = np.arange(n) * v["hz"] / fps
    kareler = np.arange(n) + 1.0
    sc.frame_start, sc.frame_end = 1, n
    sc.unit_settings.system = "METRIC"

    col_saha = koleksiyon("Saha"); col_tr = koleksiyon("Tribun"); col_oy = koleksiyon("Oyuncular"); col_hay = koleksiyon("Hayalet"); col_kam = koleksiyon("Kamera")
    # --- saha ---
    bm = bmesh.new(); bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=1.0)
    cim = mesh_nesne("Cim", bm, cim_malzemesi(), col_saha); cim.scale = (58, 38, 1)  # 116x76 m (çizgilerin dışı dahil)
    mesh_nesne("Cizgiler", cizgiler(), malzeme("Cizgi", (0.9, 0.9, 0.9), 0.7), col_saha)
    kale(col_saha, -1); kale(col_saha, 1)
    # --- top ve odak ---
    tp = np.stack([doldur(v["top"][:, k:k + 1], np.ones(n_veri, bool))[:, 0] for k in range(3)], 1)
    tp = catmull(tp, fidx); tp[:, 0] -= SX; tp[:, 1] -= SY
    top_kur(col_saha, kareler, tp, fps)
    # çim yaprakları: gerçek çim odağı top
    odak = bpy.data.objects.new("CimOdak", None); col_saha.objects.link(odak)
    for i in range(2):
        kanal(odak, "location", i, kareler, tp[:, i])
    yk = yaprak_nesnesi(col_saha)
    bm = bmesh.new(); bmesh.ops.create_grid(bm, x_segments=58, y_segments=38, size=1.0)
    bmesh.ops.scale(bm, vec=(58, 38, 1), verts=bm.verts)
    yo = mesh_nesne("CimYaprakZemin", bm, None, col_saha); yo.location.z = 0.0
    md = yo.modifiers.new("Yaprak", "NODES"); md.node_group = yaprak_gn(None, yk, odak)
    yo.hide_viewport = True
    # gündüz: güneş
    if a.aydinlatma == "gunduz":
        gs = bpy.data.lights.new("Gunes", "SUN"); gs.energy = 3.5; go = bpy.data.objects.new("Gunes", gs); col_tr.objects.link(go)
        go.rotation_euler = (math.radians(50), 0, math.radians(35))
    # --- oyuncular ---
    arm, meshler = sablon_yukle()
    bacak_kemik_boyu(arm)
    for o in [arm] + meshler:
        for k in list(o.users_collection):
            k.objects.unlink(o)
    sab_col = koleksiyon("_sablon"); sab_col.hide_render = True
    sab_col.objects.link(arm)
    for o in meshler:
        sab_col.objects.link(o)
    fazlar = klip_fazlari(arm); print("KLIP_FAZLARI", {k: round(v, 2) for k, v in sorted(fazlar.items())})
    kal_col = kalabalik_kaynaklari(arm, meshler, koleksiyon("_kalabalik")); kal_col.hide_render = True
    stadyum(col_saha, col_tr, a.aydinlatma, kal_col, fps)
    sc.world = dunya(a.aydinlatma)
    xy = np.stack([doldur(v["xy"][:, i], v["maske"][:, i]) for i in range(22)], 1)
    poz_hepsi = np.stack([catmull(xy[:, i], fidx) - np.array([SX, SY]) for i in range(22)], 1)
    olaylar = top_olaylari(poz_hepsi, tp, fps)
    print("TOP_OLAYLARI", {i: [(round(c / fps, 2), t) for c, t in e] for i, e in sorted(olaylar.items())})
    kok_objs, arm_objs, kayma, poz_oyuncu = [], [], [], []
    nseg = 0
    for i, o in enumerate(v["oyuncular"]):
        takim, kaleci = o["takim"], o["rol"] in ("TW", "GK")
        renk = RENK[("gk_" if kaleci else "") + takim]
        mats = forma_malzemeleri(meshler, f"{takim}{i}_{'gk' if kaleci else 'o'}", renk)
        mats.update(ten_malzemeleri(meshler, f"{takim}{i}", i))
        kok, ar = oyuncu_kopyala(arm, meshler, f"O{i:02d}_{takim}_{o['rol']}", col_oy, mats)
        p = catmull(xy[:, i], fidx); p[:, 0] -= SX; p[:, 1] -= SY
        yaw, klip, hiz, oran = klip_hareketi(p, tp, kaleci, fps, olaylar.get(i))
        gor = np.interp(fidx, np.arange(n_veri), v["maske"][:, i].astype(float)) > 0.999
        kanal(kok, "location", 0, kareler, p[:, 0]); kanal(kok, "location", 1, kareler, p[:, 1])
        kanal(kok, "rotation_euler", 2, kareler, yaw + math.pi / 2)  # model yerel -y'ye bakar
        kanal(kok, "scale", 0, kareler, gor.astype(float), True)
        kanal(kok, "scale", 1, kareler, gor.astype(float), True); kanal(kok, "scale", 2, kareler, gor.astype(float), True)
        nseg += nla_kur(ar, klip, p, oran, fps, 0, fazlar)
        dinamik_katman(ar, fps, *govde_dinamigi(p, yaw, fps))
        kayma.append(ayak_kaymasi(klip, hiz, oran))
        kok_objs.append(kok); arm_objs.append(ar); poz_oyuncu.append(p)
    print(f"AYAK_KAYMA oyuncu ortalama %{100 * np.mean([k[0] for k in kayma]):.1f}, kare payı >%20: %{100 * np.mean([k[1] for k in kayma]):.1f}")
    # --- hayalet ---
    hk = []
    if v["hayalet"] is not None:
        hm = hayalet_malzemesi(); halka_me = hayalet_halka()
        hp_all = np.zeros((n, 11, 2)); gp_all = np.zeros((n, 11, 2)); gor_all = np.zeros((n, 11), bool)
        for i in range(11):
            hp = catmull(doldur(v["hayalet"][:, i], v["maske"][:, 11 + i]), fidx); hp[:, 0] -= SX; hp[:, 1] -= SY
            kok, ar = oyuncu_kopyala(arm, meshler, f"H{i:02d}", col_hay, hayalet=hm)
            hl = bpy.data.objects.new(f"H{i:02d}_halka", halka_me); col_hay.objects.link(hl); hl.parent = kok; hl.visible_shadow = False
            yaw, klip, hiz, oran = klip_hareketi(hp, tp, False, fps, None, True)
            gor = np.interp(fidx, np.arange(n_veri), v["maske"][:, 11 + i].astype(float)) > 0.999
            kanal(kok, "location", 0, kareler, hp[:, 0]); kanal(kok, "location", 1, kareler, hp[:, 1])
            kanal(kok, "rotation_euler", 2, kareler, yaw + math.pi / 2)
            for k in range(3):
                kanal(kok, "scale", k, kareler, gor.astype(float), True)
            nla_kur(ar, klip, hp, oran, fps, 0, fazlar)
            dinamik_katman(ar, fps, *govde_dinamigi(hp, yaw, fps))
            hp_all[:, i] = hp; gp_all[:, i] = catmull(xy[:, 11 + i], fidx) - np.array([SX, SY]); gor_all[:, i] = gor
            hk.append(kok)
        bag_col = koleksiyon("Bag", col_hay)
        bag_seritleri(bag_col, kareler, gp_all, hp_all, gor_all)
    # --- ayak kilidi (tüm animasyon kurulduktan sonra; FK pozdan okur) ---
    t_ik = time.time()
    kilit = ayak_kilidi(arm_objs + [next(o for o in bpy.data.objects if o.name == f"H{i:02d}_arm") for i in range(len(hk))], n, fps, col_oy, a.ik)
    print(f"AYAK_KILIDI aralik={kilit} sure={time.time() - t_ik:.1f}s")
    # --- kameralar ---
    hedef_i = a.goz if a.goz is not None else 11 + 4
    if a.kamera == "goz":  # kendi saç/kirpikleri kameranın içinde kalır
        for ob in bpy.data.objects:
            if ob.name.startswith(kok_objs[hedef_i].name) and ("Hair" in ob.name or "Eyelashes" in ob.name):
                ob.hide_render = True
    cy, cg, kh = kameralar(col_kam, kareler, tp, fps, poz_oyuncu[hedef_i], a.kamera)
    # --- görüntü katmanları ---
    vl = sc.view_layers[0]; vl.name = "Ana"
    for ad, gizle in (("Gercek", ("Hayalet",)), ("Hayalet", ("Saha", "Tribun", "Oyuncular"))):
        nv = sc.view_layers.new(ad)
        for lc in nv.layer_collection.children:
            if lc.name in gizle:
                if ad == "Hayalet":
                    lc.holdout = True  # gerçek sahne hayaleti örter ama görünmez (alfa maskesi)
                else:
                    lc.exclude = True
        nv.use = False  # varsayılan render yalnız Ana; render.py --katmanlar ile açılır
    # --- render ayarları ---
    sc.render.engine = "CYCLES"; sc.cycles.device = "CPU"
    sc.cycles.samples = 128; sc.cycles.use_denoising = True; sc.cycles.denoiser = "OPENIMAGEDENOISE"
    sc.cycles.use_adaptive_sampling = True
    w, h = (int(x) for x in a.cozunurluk.split("x"))
    sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = 1920, 1080, 100
    sc.render.use_motion_blur = True; sc.render.motion_blur_shutter = 0.5
    try:
        sc.view_settings.view_transform = "AgX"
    except TypeError:
        pass
    try:
        sc.view_settings.look = "AgX - Medium High Contrast"
    except TypeError:
        pass
    sc.view_settings.exposure = 0.0  # motor başına pozlama render.py'de (POZLAMA)
    sc.eevee.light_threshold = 1e-5  # varsayılan 0,01 uzak projektörleri EEVEE'de tamamen kesiyordu
    sc.render.image_settings.file_format = "PNG"
    os.makedirs(os.path.dirname(os.path.abspath(a.cikis)), exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(a.cikis))
    print(f"SAHNE_KURULDU kare={n} segment_nla={nseg} sure={time.time() - t0:.1f}s")
    if a.kare is not None:
        sc.frame_set(a.kare)
        sc.render.resolution_x, sc.render.resolution_y = w, h
        sc.cycles.samples = a.ornek
        sc.render.filepath = os.path.abspath(a.kontrol_png)
        os.makedirs(os.path.dirname(sc.render.filepath), exist_ok=True)
        t1 = time.time()
        bpy.ops.render.render(write_still=True)
        print(f"KONTROL_RENDER kare={a.kare} {w}x{h} {a.ornek}spp sure={time.time() - t1:.1f}s -> {sc.render.filepath}")


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--sahne", required=True); p.add_argument("--cikis", required=True)
    p.add_argument("--fps", type=int, default=50); p.add_argument("--goz", type=int, default=None)
    p.add_argument("--aydinlatma", choices=["gece", "gunduz"], default="gece")
    p.add_argument("--cozunurluk", default="960x540"); p.add_argument("--ornek", type=int, default=24)
    p.add_argument("--kamera", choices=["yayin", "goz", "yakin"], default="yayin")
    p.add_argument("--ik", type=int, default=1, help="1: temas anında ayak kilidi (bacak IK, A11); 0: kapalı (yalnız FK + mesafe eşlemeli klip zamanı)")
    p.add_argument("--kare", type=int, default=None); p.add_argument("--kontrol-png", dest="kontrol_png", default=None)
    a = p.parse_args(argv)
    if a.kare is not None and not a.kontrol_png:
        p.error("--kare için --kontrol-png gerekli")
    ana(a)
