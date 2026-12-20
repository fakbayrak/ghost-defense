"""Ayak kayması ölçümü (sayısal): temastaki ayağın dünya yatay hızı (m/s); 0 = kayma yok.

  "C:/Program Files/Blender Foundation/Blender 5.3/blender.exe" --background outputs/render/J03WOH_seg101.blend \
      --python scripts/blender/ayak_kayma_olc.py -- --oyuncu 15 [--bas 1 --son 506] [--adim 2]
Temas: ayak bileği başı z < 0,115 m. Kayma = ardışık iki karede temaslı ayağın yatay yer değiştirmesi x fps.
--esik Z: temas eşiği (m; varsayılan 0,115 = resmi kabul ölçüsü; 0,14 = bütün basış aralığını yakalar, A10 ek ölçüsü).
--adim N: her N. kareyi örnekle (50 fps sahnede --adim 2 = 25 fps örneklemesi; temas penceresi örnek sıklığına duyarlı, kıyas aynı örneklemeyle yapılmalı).
--maske-yaz F: temas maskesini (bu sahnenin pozundan, eşiğe göre) F.npz'ye yaz; --maske F: temas karelerini F.npz'den oku (eşiğe değil). Böylece FK sahnesinin temas
  kareleri sabit tutulup başka sahnede (IK'lı) kayma ölçülür: IK ayağı eşik dışına itip ölçüyü yanıltamaz (A11).
Rapor: ortalama / medyan / p90 (m/s) ve yer hızı > 1,5 m/s (jog/koşu) olan karelerde ayrı.
"""
import sys
import bpy
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
def arg(ad, v):
    return type(v)(argv[argv.index(ad) + 1]) if ad in argv else v
oy = arg("--oyuncu", 15); sc = bpy.context.scene
bas, son = arg("--bas", sc.frame_start), arg("--son", sc.frame_end); fps = sc.render.fps; adim = arg("--adim", 1); esik = arg("--esik", 0.115); maske_oku = arg("--maske", ""); maske_yaz = arg("--maske-yaz", ""); fps = fps / adim  # fps = örnekler arası etkin hız çarpanı
for o in bpy.data.objects:  # kalabalık düğümleri ölçümü yavaşlatmasın
    for m in o.modifiers:
        if m.type == "NODES":
            m.show_viewport = False
arm = next(o for o in bpy.data.objects if o.type == "ARMATURE" and o.name.startswith(f"O{oy:02d}_"))
kok = arm.parent
ayak = {k: next(b for b in arm.pose.bones if b.name.endswith(k + "Foot")) for k in ("Left", "Right")}
P = {k: [] for k in ayak}; R = []
for f in range(bas, son + 1, adim):
    sc.frame_set(f)
    ev = arm.evaluated_get(bpy.context.evaluated_depsgraph_get())  # poz matrisleri yalnız değerlendirilmiş kopyada güncel
    for k, b in ayak.items():
        P[k].append(tuple(ev.matrix_world @ ev.pose.bones[b.name].head))
    R.append(tuple(kok.matrix_world.translation))
R = np.array(R)
yer_hizi = np.r_[0, np.hypot(*np.diff(R[:, :2], axis=0).T) * fps]
tum, hizli = [], []; MASKE = {}
for k in ayak:
    p = np.array(P[k]); z = p[:, 2]
    temas = z < esik if not maske_oku else np.load(maske_oku)[k]  # ayak bileği başı ~0,09 m düz basışta; dar eşik = gerçekten yere basan kareler
    MASKE[k] = temas
    v = np.hypot(*np.diff(p[:, :2], axis=0).T) * fps
    ok = temas[1:] & temas[:-1]
    tum += list(v[ok]); hizli += list(v[ok & (yer_hizi[1:] > 1.5)])
if maske_yaz:
    np.savez(maske_yaz, **MASKE)
def ozet(a):
    a = np.array(a); return f"n={len(a)} ort {a.mean():.3f} medyan {np.median(a):.3f} p90 {np.percentile(a, 90):.3f} m/s" if len(a) else "n=0"
print(f"AYAK_KAYMA_OLC esik {esik} oyuncu {oy} kare {bas}-{son}: tüm temas {ozet(tum)} | yer hızı>1,5 m/s {ozet(hizli)}")
