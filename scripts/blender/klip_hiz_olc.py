"""Mixamo kliplerinin DOĞAL yer hızını ölçer (ayak kayması kalibrasyonu): köksüz klipte basan ayağın gövdeye göre geri hızı.

  "C:/Program Files/Blender Foundation/Blender 5.3/blender.exe" --background --python scripts/blender/klip_hiz_olc.py
Çıktı: KLIP_HIZ <klip> doğal hız m/s (basan ayak = düşük olan ayak, bileği < zmin+4 cm; ileri yön = model yerel -y) ve klip süresi.
Sonuç sahne_kur.HIZ tablosuyla karşılaştırılır; oynatma hızı = yer hızı / doğal hız.
"""
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import sahne_kur as sk

bpy.ops.wm.read_factory_settings(use_empty=True)
arm, _ = sk.sablon_yukle()
ad = arm.animation_data or arm.animation_data_create()
fps = 24.0
bn = {k: next(b.name for b in arm.pose.bones if b.name.endswith(k + "Foot")) for k in ("Left", "Right")}
hips = next(b.name for b in arm.pose.bones if b.name.endswith("Hips"))
for act in sorted(bpy.data.actions, key=lambda a: a.name):
    ad.action = act; ad.action_slot = act.slots[0]
    a0, a1 = act.frame_range
    n = int(a1 - a0) + 1
    P = {k: [] for k in bn}; Hp = []
    for i in range(n):
        bpy.context.scene.frame_set(int(a0) + i)
        ev = arm.evaluated_get(bpy.context.evaluated_depsgraph_get()); W = ev.matrix_world
        hp = W @ ev.pose.bones[hips].head; Hp.append((hp.x, hp.y))
        for k, b in bn.items():
            p = W @ ev.pose.bones[b].head; P[k].append((p.x - hp.x, p.y - hp.y, p.z))
    sonuc = []
    for esik in (0.03, 0.06, 0.1):  # duyarlılık: basış eşiği
        v = []
        for k in bn:
            p = np.array(P[k]); z = p[:, 2]; st = z < z.min() + esik
            d = np.hypot(*np.diff(p[:, :2], axis=0).T) * fps
            ok = st[1:] & st[:-1]
            v += list(d[ok])
        sonuc.append(f"{np.median(v) if v else float('nan'):.2f}(n={len(v)})")
    print(f"KLIP_HIZ {act.name} doğal [eşik 3/6/10 cm] {' '.join(sonuc)} m/s, {n / fps:.2f} sn")
