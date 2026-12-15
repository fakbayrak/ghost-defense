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

KOK = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
VARLIK = os.path.join(KOK, "web3d", "assets")
GLB = os.path.join(VARLIK, "oyuncu.glb")
HDRI = os.path.join(VARLIK, "doku", "stadium_01_2k.hdr")
DOKU = os.path.join(VARLIK, "doku", "grass_")
SX, SY = 52.5, 34.0  # JSON -> Blender kaydırma
FADE_SN, PARCA_SN = 0.24, 0.6  # klip geçiş karışımı ve oynatma hızı güncelleme parçası (saniye; kareye fps ile çevrilir)

# --- Oyuncu mantığı: web3d/oyuncular.js ile aynı eşikler (fikir portu) ---
# DOĞAL klip hızları: klip_hiz_olc.py ile ölçüldü (basan ayağın gövdeye göre geri hızı; köksüz klip). web3d/oyuncular.js tablosu run/sprint'te 5,0/7,5 idi
# -> Blender'da ayak ~%40 kayıyordu. Oynatma hızı = yer hızı / doğal hız (TS sınırı içinde).
HIZ = {"walk": 1.25, "jog": 1.9, "run": 2.9, "sprint": 4.7, "jog_back": 1.8, "strafe_l": 2.6, "strafe_r": 1.9, "gk_side": 1.9}
TS = {"walk": (0.6, 1.4), "jog": (0.7, 1.5), "run": (0.8, 1.45), "sprint": (0.8, 1.5), "jog_back": (0.6, 1.5),
      "strafe_l": (0.6, 1.5), "strafe_r": (0.6, 1.5), "gk_side": (0.6, 1.5)}
BAKAR = {"idle", "gk_idle", "jog_back", "strafe_l", "strafe_r", "gk_side"}
ESIK = [0.5, 1.6, 2.4, 3.8]  # idle|walk|jog|run|sprint sınırları (m/s), doğal hızlara göre
SEVIYE = {"idle": 0, "gk_idle": 0, "walk": 1, "jog": 2, "jog_back": 2, "strafe_l": 2, "strafe_r": 2, "gk_side": 2, "run": 3, "sprint": 4}
SEYIR = {"walk", "jog", "run", "sprint", "jog_back", "strafe_l", "strafe_r"}  # adım fazı eşlenebilen klipler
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


def klip_hareketi(poz, top, kaleci, fps):
    """poz [N,2] m (Blender), top [N,3] -> yaw [N] (rad, dünya), klip [N] ad, hiz [N], oran [N] (oynatma hızı)."""
    dt = 1.0 / fps
    v = np.gradient(poz, dt, axis=0)
    N = len(poz)
    k = 1 - math.exp(-dt / 0.12)
    vs = np.empty_like(v); vs[0] = v[0]
    for i in range(1, N):
        vs[i] = vs[i - 1] + (v[i] - vs[i - 1]) * k
    hiz = np.hypot(vs[:, 0], vs[:, 1])
    yaw = 0.0; gidis = 0.0; yavas = True; simdi = "gk_idle" if kaleci else "idle"; yon = "ileri"; durum_t = 1.0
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
        if klip != simdi and i > 0 and durum_t < MIN_DURUM:
            klip = simdi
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


def tribun(c, merkez, uzunluk, yon_z, satir, ad):
    """Basamaklı tribün (yerel +y dışarı, saha merkezine bakar). Koltuk yüzeyi (normal z) seyirci dağıtımı içindir."""
    bm = bmesh.new(); tr, rs = 0.85, 0.5
    prof = []
    d0, h = 0.0, 0.5
    prof.append((d0, 0.0))
    for k in range(satir):
        prof += [(d0 + k * tr, h + k * rs), (d0 + (k + 1) * tr, h + k * rs)]
    prof.append((d0 + satir * tr, 0.0))
    rows = [[bm.verts.new((u, p[0], p[1])) for p in prof] for u in (-uzunluk / 2, uzunluk / 2)]
    for i in range(len(prof) - 1):
        bm.faces.new((rows[0][i], rows[1][i], rows[1][i + 1], rows[0][i + 1]))
    bm.faces.new(rows[0][::-1]); bm.faces.new(rows[1])  # yan kapaklar
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    o = mesh_nesne(ad, bm, malzeme("Beton", (0.38, 0.38, 0.40), 0.9), c)
    o.location = (merkez[0], merkez[1], 0); o.rotation_euler = (0, 0, yon_z)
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


def kalabalik_gn(kal_col):
    ng = bpy.data.node_groups.new("Kalabalik", "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N = ng.nodes; L = ng.links
    gi = N.new("NodeGroupInput"); go = N.new("NodeGroupOutput")
    nz = N.new("GeometryNodeInputNormal"); sp = N.new("ShaderNodeSeparateXYZ"); L.new(nz.outputs[0], sp.inputs[0])
    yuz = N.new("FunctionNodeCompare"); yuz.data_type = "FLOAT"; yuz.operation = "GREATER_THAN"; yuz.inputs[1].default_value = 0.9
    L.new(sp.outputs["Z"], yuz.inputs[0])
    dag = N.new("GeometryNodeDistributePointsOnFaces"); dag.distribute_method = "RANDOM"; dag.inputs["Density"].default_value = 1.1
    L.new(gi.outputs[0], dag.inputs["Mesh"]); L.new(yuz.outputs["Result"], dag.inputs["Selection"])
    ci = N.new("GeometryNodeCollectionInfo"); ci.transform_space = "ORIGINAL"
    ci.inputs["Collection"].default_value = kal_col; ci.inputs["Separate Children"].default_value = True; ci.inputs["Reset Children"].default_value = True
    ol = N.new("GeometryNodeInstanceOnPoints")
    L.new(dag.outputs["Points"], ol.inputs["Points"]); L.new(ci.outputs["Instances"], ol.inputs["Instance"])
    ol.inputs["Pick Instance"].default_value = True
    ri = N.new("FunctionNodeRandomValue"); ri.data_type = "INT"; ri.inputs["Min"].default_value = 0; ri.inputs["Max"].default_value = 9
    L.new(ri.outputs[2] if False else next(o for o in ri.outputs if o.enabled), ol.inputs["Instance Index"])
    rot = N.new("FunctionNodeRandomValue"); rot.data_type = "FLOAT_VECTOR"
    rot.inputs["Min"].default_value = (0, 0, -0.45); rot.inputs["Max"].default_value = (0, 0, 0.45)  # sahaya (yerel -y) bakış ± 26°
    L.new(rot.outputs[0], ol.inputs["Rotation"])
    rs = N.new("FunctionNodeRandomValue"); rs.data_type = "FLOAT"; rs.inputs["Min"].default_value = 0.92; rs.inputs["Max"].default_value = 1.1; rs.inputs["Seed"].default_value = 3
    L.new(rs.outputs[1] if False else next(o for o in rs.outputs if o.enabled), ol.inputs["Scale"])
    L.new(ol.outputs["Instances"], go.inputs[0])
    return ng


TRIBUNLER = [((0, -(34 + 5)), 118, math.pi, 26), ((0, 34 + 5), 118, 0, 24), ((52.5 + 6, 0), 80, -math.pi / 2, 18), ((-52.5 - 6, 0), 80, math.pi / 2, 18)]
TRIBUN_ISIK = 6500.0  # W, 118 m'lik tribün için (kısa tribünlerde uzunlukla orantılı)


def stadyum(col_saha, col_tribun, aydinlatma, kal_col):
    # zemin (dış alan): koyu asfalt/çim
    bm = bmesh.new(); bmesh.ops.create_grid(bm, x_segments=2, y_segments=2, size=120)
    mesh_nesne("DisZemin", bm, malzeme("DisZemin", (0.03, 0.04, 0.03), 0.95), col_tribun).location.z = -0.02
    ng = kalabalik_gn(kal_col)
    tribun_nesne = {}
    for ad, (merkez, uz, yon, sat), k in zip(("TribunGuney", "TribunKuzey", "TribunDogu", "TribunBati"), TRIBUNLER, "GKDB"):
        o = tribun(col_tribun, merkez, uz, yon, sat, ad)
        m = o.modifiers.new("Kalabalik", "NODES"); m.node_group = ng
        tribun_nesne[k] = o
    # tribün dolgu ışıkları: her tribünün önünden eğimli yüzeye bakan, gölgesiz geniş alan ışığı (çatı altı aydınlatması); dar koni = saha etkilenmez
    n_ = Vector((0, -0.5, 0.866))  # eğim yüzeyi yerel normali (+y dışarı); satır eğimi atan(0,5/0,85)
    for (merkez, uz, yon, sat), ad in zip(TRIBUNLER, ("G", "K", "D", "B")):
        d = sat * 0.85; ort = Vector((0, 0.5 * d + 1.0, 0.25 * sat + 0.5))
        konum = ort + n_ * 13.0
        isik = bpy.data.lights.new("TribunDolgu" + ad, "AREA"); isik.shape = "RECTANGLE"; isik.size = uz * 0.9; isik.size_y = 10.0
        isik.energy = TRIBUN_ISIK * uz / 118.0; isik.spread = math.radians(90); isik.use_shadow = False
        isik.color = (1.0, 0.93, 0.82)
        io = bpy.data.objects.new("TribunDolgu" + ad, isik); col_tribun.objects.link(io)
        io.parent = tribun_nesne[ad]; io.location = konum
        # yerel -z (ışık yönü) = -normal olacak biçimde yerel x etrafında döndür: -z -> (0, 0.5, -0.866)
        io.rotation_euler = (math.radians(30), 0, 0)
    # reklam panoları (logosuz, soyut renk şeritli), çizginin 4 m dışında
    bm = bmesh.new()
    for (cx, cy, sx, sy) in [(0, -38.5, 114, 0.1), (0, 38.5, 114, 0.1), (-56.5, 0, 0.1, 76), (56.5, 0, 0.1, 76)]:
        bmesh.ops.create_cube(bm, size=1, matrix=Matrix.LocRotScale((cx, cy, 0.45), None, (sx, sy, 0.9)))
    mesh_nesne("Panolar", bm, malzeme("Pano", (0.02, 0.05, 0.12), 0.3, emis=(0.05, 0.25, 0.7), emis_guc=0.45), col_tribun)
    # projektör direkleri + alan ışıkları
    for sx in (-1, 1):
        for sy in (-1, 1):
            bm = bmesh.new()
            bmesh.ops.create_cone(bm, cap_ends=True, segments=8, radius1=0.5, radius2=0.35, depth=45, matrix=Matrix.Translation((0, 0, 22.5)))
            p = mesh_nesne("Direk", bm, malzeme("Direk2", (0.3, 0.3, 0.32), 0.7), col_tribun)
            p.location = (sx * 72, sy * 58, 0)
            if aydinlatma == "gece":
                isik = bpy.data.lights.new("Projektor", "AREA"); isik.shape = "RECTANGLE"; isik.size = 2.0; isik.size_y = 1.5  # küçük alan: net, keskin çoklu gölge
                isik.energy = 15000; isik.spread = math.radians(70)
                io = bpy.data.objects.new("Projektor", isik); col_tribun.objects.link(io)
                io.location = (sx * 72, sy * 58, 44)
                t = io.constraints.new("TRACK_TO"); t.target = pitch_hedef(col_tribun); t.track_axis = "TRACK_NEGATIVE_Z"; t.up_axis = "UP_Y"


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
            pb.inputs["Base Color"].default_value = (*c, 1)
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
        elif mats and mat and mat.name in mats:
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


def nla_kur(a, klipler, oran, fps, ofset):
    """Klip seçimi -> NLA: ardışık klip segmentleri iki iz arasında karışır; segment içinde ~0,6 sn parçalarla oynatma hızı güncellenir."""
    FADE, PARCA = round(FADE_SN * fps), round(PARCA_SN * fps)
    ad = a.animation_data or a.animation_data_create()
    ad.action = None
    izler = [ad.nla_tracks.new(), ad.nla_tracks.new()]
    N = len(klipler)
    segler = []
    i = 0
    while i < N:
        j = i
        while j < N and klipler[j] == klipler[i]:
            j += 1
        segler.append((klipler[i], i, j)); i = j
    faz = 0.0; onceki = None; uz = [100000]
    for si, (klip, i0, i1) in enumerate(segler):
        act = bpy.data.actions[klip]; a0, a1 = act.frame_range; L = a1 - a0
        if not (onceki in SEYIR and klip in SEYIR):
            faz = 0.0  # adım fazı yalnız yürüyüş/koşu klipleri arasında korunur
        onceki = klip
        izi = izler[si % 2]; odd = si % 2 == 1; son = si == len(segler) - 1
        # parçalar
        kesim = list(range(i0, i1, PARCA)) + [i1]
        if len(kesim) > 2 and kesim[-1] - kesim[-2] < PARCA // 2:
            kesim.pop(-2)
        for pi in range(len(kesim) - 1):
            s, e = kesim[pi], kesim[pi + 1]
            r = float(np.mean(oran[s:e])); sc = 1.0 / r  # glTF sahne fps'inde içe aktarılır (eylem kareleri zaten sahne karesi); ölçek yalnız oynatma hızı
            ilk, sonp = pi == 0, pi == len(kesim) - 2
            e_x = e + (FADE if (sonp and not son) else 0)  # bir sonraki segmentle örtüşme
            toplam = e_x - s
            aS = a0 + faz * L
            lenA = (a1 - aS) * sc
            if lenA >= toplam - 1e-6:
                parcalar = [(aS, aS + toplam / sc, 1.0, s)]
            else:
                rem = toplam - lenA
                parcalar = [(aS, a1, 1.0, s), (a0, a1, rem / (L * sc), s + lenA)]
            for k, (fs, fe, rep, bas) in enumerate(parcalar):
                uz[0] += 1000  # her şerit çakışmasız uzak bir yerde yaratılır, sonra frame_start ile taşınır
                st = izi.strips.new(f"{klip}_{s}_{k}", uz[0], act)
                if st.action_slot is None:
                    st.action_slot = act.slots[0]
                st.action_frame_start = fs; st.action_frame_end = fe
                st.scale = sc; st.repeat = rep
                st.frame_start_ui = bas + ofset  # Blender 5.3: frame_start yalnız başı oynatıp şeridi geriyor; frame_start_ui öteliyor
                st.extrapolation = "HOLD" if (si == 0 and pi == 0 and k == 0) else "NOTHING"
                if odd:
                    if ilk and k == 0:
                        st.blend_in = FADE
                    if sonp and not son and k == len(parcalar) - 1:
                        st.blend_out = FADE
            faz = (faz + (min(toplam, e - s)) / sc / L) % 1.0  # parça sonu fazı (örtüşme hariç)
    return len(segler)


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
    for o in [arm] + meshler:
        for k in list(o.users_collection):
            k.objects.unlink(o)
    sab_col = koleksiyon("_sablon"); sab_col.hide_render = True
    sab_col.objects.link(arm)
    for o in meshler:
        sab_col.objects.link(o)
    kal_col = kalabalik_kaynaklari(arm, meshler, koleksiyon("_kalabalik")); kal_col.hide_render = True
    stadyum(col_saha, col_tr, a.aydinlatma, kal_col)
    sc.world = dunya(a.aydinlatma)
    xy = np.stack([doldur(v["xy"][:, i], v["maske"][:, i]) for i in range(22)], 1)
    kok_objs, arm_objs, kayma, poz_oyuncu = [], [], [], []
    nseg = 0
    for i, o in enumerate(v["oyuncular"]):
        takim, kaleci = o["takim"], o["rol"] in ("TW", "GK")
        renk = RENK[("gk_" if kaleci else "") + takim]
        mats = forma_malzemeleri(meshler, f"{takim}{i}_{'gk' if kaleci else 'o'}", renk)
        kok, ar = oyuncu_kopyala(arm, meshler, f"O{i:02d}_{takim}_{o['rol']}", col_oy, mats)
        p = catmull(xy[:, i], fidx); p[:, 0] -= SX; p[:, 1] -= SY
        yaw, klip, hiz, oran = klip_hareketi(p, tp, kaleci, fps)
        gor = np.interp(fidx, np.arange(n_veri), v["maske"][:, i].astype(float)) > 0.999
        kanal(kok, "location", 0, kareler, p[:, 0]); kanal(kok, "location", 1, kareler, p[:, 1])
        kanal(kok, "rotation_euler", 2, kareler, yaw + math.pi / 2)  # model yerel -y'ye bakar
        kanal(kok, "scale", 0, kareler, gor.astype(float), True)
        kanal(kok, "scale", 1, kareler, gor.astype(float), True); kanal(kok, "scale", 2, kareler, gor.astype(float), True)
        nseg += nla_kur(ar, klip, oran, fps, 0)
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
            yaw, klip, hiz, oran = klip_hareketi(hp, tp, False, fps)
            gor = np.interp(fidx, np.arange(n_veri), v["maske"][:, 11 + i].astype(float)) > 0.999
            kanal(kok, "location", 0, kareler, hp[:, 0]); kanal(kok, "location", 1, kareler, hp[:, 1])
            kanal(kok, "rotation_euler", 2, kareler, yaw + math.pi / 2)
            for k in range(3):
                kanal(kok, "scale", k, kareler, gor.astype(float), True)
            nla_kur(ar, klip, oran, fps, 0)
            hp_all[:, i] = hp; gp_all[:, i] = catmull(xy[:, 11 + i], fidx) - np.array([SX, SY]); gor_all[:, i] = gor
            hk.append(kok)
        bag_col = koleksiyon("Bag", col_hay)
        bag_seritleri(bag_col, kareler, gp_all, hp_all, gor_all)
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
    p.add_argument("--kare", type=int, default=None); p.add_argument("--kontrol-png", dest="kontrol_png", default=None)
    a = p.parse_args(argv)
    if a.kare is not None and not a.kontrol_png:
        p.error("--kare için --kontrol-png gerekli")
    ana(a)
