"""Ek Mixamo klipleri (FBX) -> oyuncu.glb iskeletine aktarım (A10). mixamo_glb.py değişmez; dönüşüm sahne kurulurken yapılır.

Tek sözlük: KLIP_TABLO. Yeni klip eklemek = bir satır (ya da dosyayı web3d/assets/mixamo/animasyon/ek/ içine atıp tabloya adıyla bağlamak).
Dosya bulunamazsa o klip sessizce atlanır (ek/ klasörü yoksa/boşsa hiçbir şey kırılmaz).

Aktarım: aynı Mixamo iskeleti ama kemik yerel eksenleri glb ile farklı -> kemik başına DÜNYA uzayında "dinlenme pozuna göre dönüş farkı" kopyalanır
(iki iskeletin dinlenme pozu ≤4° farklı), kemik yerel baz dönüşüne çevrilir. Kalça yatay kök hareketi atılır (sablon_yukle ile aynı), düşey korunur.
"""
import math
import os

import bpy
from mathutils import Matrix, Quaternion

KOK = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
ANIM = os.path.join(KOK, "web3d", "assets", "mixamo", "animasyon")
PAKET = os.path.join(ANIM, "soccer_pack")
EK = os.path.join(ANIM, "ek")
FBX_FPS = 30.0

# ad: (klasör, dosya adı [.fbx'siz, küçük harf], döngü mü). Çapraz klipler paketten; "ek" satırları sonradan indirilecek klipler için kanca.
KLIP_TABLO = {
    "jog_fd_a": (PAKET, "jog forward diagonal", True),
    "jog_fd_b": (PAKET, "jog forward diagonal (2)", True),
    "jog_bd_a": (PAKET, "jog backward diagonal", True),
    "jog_bd_b": (PAKET, "jog backward diagonal (2)", True),
    "vur": (PAKET, "kick soccerball", False),
    "vur_kos": (PAKET, "strike foward jog", False),
    "karsila": (PAKET, "receive soccerball", False),
    "vur_b": (PAKET, "kick soccerball (2)", False), "penalti": (PAKET, "soccer penalty kick", False), "kafa": (PAKET, "header soccerball", False),
    # --- ek/ klipleri (dosya yoksa atlanır; kök hareketi atılır, gövde yönü (yaw) atılır -> dönüşü veri/kök yapar) ---
    "donus_sag": (EK, "running_right_turn", False), "donus_sol": (EK, "running_left_turn_mirror", False),
    "donus_180": (EK, "running_turn_180", False), "donus_180b": (EK, "running_to_turn", False), "donus_sprint": (EK, "sprint_turn", False),
    "kalkis": (EK, "turn_to_running", False), "durma_a": (EK, "run_to_stop", False), "durma_b": (EK, "run_to_stop_2", False),
}

# vuruş/karşılama klipleri: ad -> (klip içinde top temasının zamanı sn [klip_hiz_olc/ayak hızı tepe analizi], klibi kırpma süresi sn|None)
OLAY = {"vur": (0.54, None), "vur_kos": (0.50, None), "karsila": (0.58, 1.5)}
for _a in ("donus_sag", "donus_sol", "donus_180", "donus_180b", "donus_sprint", "kalkis", "durma_a", "durma_b"):
    OLAY[_a] = None  # zamanı klip yüklenince BILGI'den (olay_zaman)

EK_KLIPLERI = {a for a, (k, _, _) in KLIP_TABLO.items() if k == EK}
BILGI = {}  # ek klip -> {'donus': toplam yaw (rad, +sol), 't_donus': en hızlı dönüş anı (sn), 't_dur': hız <1,5 m/s anı, 't_kalk': hız >1 m/s anı, 'hiz0': ilk hız}


def olay_zaman(ad):
    """Olay klibinin temas/olay anı (sn) ve kırpma süresi. ek/ klipleri için BILGI'den: dönüş = en hızlı yaw anı, durma = hız<1,5 m/s anı, kalkış = hız>1 m/s anı."""
    if OLAY[ad] is not None:
        return OLAY[ad]
    b = BILGI[ad]
    t = b["t_dur"] if ad.startswith("durma") else b["t_kalk"] if ad == "kalkis" else b["t_donus"]
    return (t if t is not None else b["t_donus"]), None


def _fbx_bul(klasor, ad):
    if not os.path.isdir(klasor):
        return None
    for f in os.listdir(klasor):
        if f.lower() == ad + ".fbx":
            return os.path.join(klasor, f)
    return None


def _son(ad):
    return ad.split(":")[-1]


def _donguyu_kes(ks):
    """Mixamo döngülerinde son kare ilkiyle aynıysa at (çift kare takılma yapar). ks: kare başına {kemik: quat}."""
    fark = max(abs((ks[0][b].rotation_difference(ks[-1][b])).angle) for b in ks[0])
    return fark < math.radians(2.0)


def klip_aktar(arm, yol, ad, dongu):
    """FBX'i içe aktar, arm iskeletine ad adlı eylem olarak bake et; kaynağı sil. Dönüş: eylem."""
    sc = bpy.context.scene
    onceki = set(bpy.data.objects); onceki_ac = set(bpy.data.actions)
    fps0, base0 = sc.render.fps, sc.render.fps_base
    bpy.ops.import_scene.fbx(filepath=yol)
    sc.render.fps, sc.render.fps_base = fps0, base0  # FBX içe aktarma sahne fps'ini 30'a çeviriyor; glb klipleri sahne fps'inde, bozulmasın
    yeni = [o for o in bpy.data.objects if o not in onceki]
    src = next((o for o in yeni if o.type == "ARMATURE"), None)
    kaynak_ac = [a for a in bpy.data.actions if a not in onceki_ac]
    if src is None or not kaynak_ac:
        for o in yeni:
            bpy.data.objects.remove(o, do_unlink=True)
        return None
    src_act = kaynak_ac[0]
    src.animation_data_create().action = src_act
    if hasattr(src_act, "slots") and len(src_act.slots):
        src.animation_data.action_slot = src_act.slots[0]
    hedef = {_son(b.name): b for b in arm.pose.bones}
    kaynak = {_son(b.name): b for b in src.pose.bones}
    sira = [b for b in arm.pose.bones if _son(b.name) in kaynak]  # ebeveyn önce
    sira.sort(key=lambda b: len(b.parent_recursive))
    Wt, Ws = arm.matrix_world, src.matrix_world
    Wtq, Wsq = Wt.to_quaternion(), Ws.to_quaternion()
    rest_t = {b.name: arm.data.bones[b.name].matrix_local for b in arm.pose.bones}
    rest_s = {n: src.data.bones[b.name].matrix_local for n, b in kaynak.items()}
    s0, s1 = int(round(src_act.frame_range[0])), int(round(src_act.frame_range[1]))
    kareler = list(range(s0, s1 + 1))  # FBX karesi = 1/30 sn (Blender içe aktarırken sahne fps'ine çevirmiyor; ölçülerek doğrulandı)
    zaman = sc.render.fps / FBX_FPS  # eylem kareleri sahne karesi (glb klipleriyle aynı)
    hips_t = next(b for b in arm.pose.bones if _son(b.name) == "Hips")
    hips_s = kaynak["Hips"]
    z_s0 = (Ws @ src.data.bones[hips_s.name].head_local).z
    z_t0 = (Wt @ arm.data.bones[hips_t.name].head_local).z
    yerinde = ad in EK_KLIPLERI
    psi_hist, hips_xy = [], []
    veri = []  # kare başına {kemik adı: (quat, loc|None)}
    ks_q = []
    for f in kareler:
        sc.frame_set(f)
        ev = src.evaluated_get(bpy.context.evaluated_depsgraph_get())
        Mq = {}; kare = {}; dq = {}
        psi = None
        for b in sira:
            n = _son(b.name); sb = ev.pose.bones[kaynak[n].name]
            P_s = Wsq @ sb.matrix.to_quaternion(); R_s = Wsq @ rest_s[n].to_quaternion()
            D = P_s @ R_s.inverted()  # dünya uzayında dinlenmeye göre dönüş farkı
            if yerinde:
                if psi is None:  # kalça (ilk kemik) dünya düşey ekseni etrafındaki dönüşü: tüm kemiklerden çıkar
                    psi = 2 * math.atan2(D.z, D.w)
                    if psi_hist:
                        psi = psi_hist[-1] + (psi - psi_hist[-1] + math.pi) % (2 * math.pi) - math.pi
                    psi_hist.append(psi)
                    hp = Ws @ ev.pose.bones[hips_s.name].head; hips_xy.append((hp.x, hp.y))
                D = Quaternion((0, 0, 1), -(psi - psi_hist[0])) @ D
            dq[n] = sb.matrix.to_quaternion()
            Mq[b.name] = Wtq.inverted() @ D @ Wtq @ rest_t[b.name].to_quaternion()
            if b.parent is None or b.parent.name not in Mq:
                if n == "Hips":
                    z = (Ws @ ev.pose.bones[hips_s.name].head).z - z_s0 + z_t0
                    p_dunya = Wt @ arm.data.bones[hips_t.name].head_local
                    p_arm = Wt.inverted() @ type(p_dunya)((p_dunya.x, p_dunya.y, z))
                    pose = Matrix.Translation(p_arm) @ Mq[b.name].to_matrix().to_4x4()
                    bz = rest_t[b.name].inverted() @ pose
                    kare[b.name] = (bz.to_quaternion(), bz.to_translation())
                else:
                    kare[b.name] = ((rest_t[b.name].to_quaternion().inverted() @ Mq[b.name]), None)
            else:
                rel = rest_t[b.parent.name].to_quaternion().inverted() @ rest_t[b.name].to_quaternion()
                kare[b.name] = (rel.inverted() @ Mq[b.parent.name].inverted() @ Mq[b.name], None)
        veri.append(kare); ks_q.append(dq)
    if dongu and len(veri) > 3 and _donguyu_kes(ks_q):
        veri.pop(); kareler.pop()
    for b in sira:  # kuaterniyon süreklilik: işaret atlaması doğrusal ara değerde ayağı savuruyor
        for i in range(1, len(veri)):
            q, loc = veri[i][b.name]
            if q.dot(veri[i - 1][b.name][0]) < 0:
                veri[i][b.name] = (-q, loc)
    if yerinde and len(psi_hist) > 2:
        dt = 1.0 / FBX_FPS; ps = psi_hist; hx = hips_xy
        v = [math.hypot(hx[i + 1][0] - hx[i][0], hx[i + 1][1] - hx[i][1]) / dt for i in range(len(hx) - 1)]
        w = [abs(ps[i + 1] - ps[i]) / dt for i in range(len(ps) - 1)]
        k = max(1, int(0.1 * FBX_FPS)); vs = [sum(v[max(0, i - k):i + k + 1]) / len(v[max(0, i - k):i + k + 1]) for i in range(len(v))]
        ws = [sum(w[max(0, i - k):i + k + 1]) / len(w[max(0, i - k):i + k + 1]) for i in range(len(w))]
        t_dur = next((i * dt for i in range(len(vs)) if vs[i] < 1.5 and max(vs[:i + 1]) > 2.5), None)
        t_kalk = next((i * dt for i in range(len(vs)) if vs[i] > 1.0 and min(vs[:i + 1]) < 0.7), None)
        BILGI[ad] = dict(donus=ps[-1] - ps[0], t_donus=ws.index(max(ws)) * dt, t_dur=t_dur, t_kalk=t_kalk, hiz0=vs[0], sure=(len(ps) - 1) * dt)
    act = bpy.data.actions.new(ad)
    slot = act.slots.new("OBJECT", arm.name)
    cb = act.layers.new("K").strips.new(type="KEYFRAME").channelbag(slot, ensure=True)
    k0 = 0.8  # glb klipleriyle aynı başlangıç (eylem karesi; yalnız göreli önemli)
    for b in sira:
        for c in range(4):
            fc = cb.fcurves.new(f'pose.bones["{b.name}"].rotation_quaternion', index=c)
            fc.keyframe_points.add(len(kareler))
            fc.keyframe_points.foreach_set("co", [x for i, f in enumerate(kareler) for x in (k0 + (f - s0) * zaman, veri[i][b.name][0][c])])
            for kp in fc.keyframe_points:
                kp.interpolation = "LINEAR"
            fc.update()
        if veri[0][b.name][1] is not None:
            for c in range(3):
                fc = cb.fcurves.new(f'pose.bones["{b.name}"].location', index=c)
                fc.keyframe_points.add(len(kareler))
                fc.keyframe_points.foreach_set("co", [x for i, f in enumerate(kareler) for x in (k0 + (f - s0) * zaman, veri[i][b.name][1][c])])
                for kp in fc.keyframe_points:
                    kp.interpolation = "LINEAR"
                fc.update()
    for o in yeni:
        bpy.data.objects.remove(o, do_unlink=True)
    bpy.data.actions.remove(src_act)
    return act


def ek_klipler_yukle(arm):
    """KLIP_TABLO'daki bulunan klipleri aktar. Dönüş: yüklenen adlar. (Önce sablon_yukle; eylemler bpy.data.actions'a girer.)"""
    yuklenen = []
    sc = bpy.context.scene; f0 = sc.frame_current
    arm.animation_data_create()
    for ad, (klasor, dosya, dongu) in KLIP_TABLO.items():
        yol = _fbx_bul(klasor, dosya)
        if yol is None:
            continue
        try:
            if klip_aktar(arm, yol, ad, dongu):
                yuklenen.append(ad)
        except Exception as e:  # tek bozuk dosya sahneyi düşürmesin
            print(f"KLIP_EKLE atlandı {ad}: {e}")
    sc.frame_set(f0)
    return yuklenen
