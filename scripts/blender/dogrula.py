"""sahne_kur.py çıktısını (.blend) sahne JSON'una karşı doğrular (assert tabanlı).

  "C:/Program Files/Blender Foundation/Blender 5.3/blender.exe" --background outputs/render/J03WOH_seg101.blend \
      --python scripts/blender/dogrula.py -- --sahne outputs/sahne3d/J03WOH_seg101.json
Kontroller: 22 oyuncu + 11 hayalet kökü var; veri düğümü olan karelerde (JSON indeksi tam sayı) kök konumu JSON xy ile < 0,1 m;
top xyz < 0,1 m; oyuncular saha çevresinde (+6 m); gerekli koleksiyon/görüntü katmanı/kameralar var.
"""
import json
import sys

import bpy
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:]
yol = argv[argv.index("--sahne") + 1]
d = json.load(open(yol, encoding="utf-8"))
n = len(d["t"]); hz = d["hz"]; fps = bpy.context.scene.render.fps
xy = np.array(d["xy"]).reshape(n, 22, 2); top = np.array(d["top"]); hay = np.array(d["hayalet"]).reshape(n, 11, 2); mk = np.array(d["maske"], bool)
sc = bpy.context.scene
oy = sorted([o for o in bpy.data.objects if o.name.startswith("O") and o.type == "EMPTY" and o.name[1:3].isdigit()], key=lambda o: o.name)
hy = sorted([o for o in bpy.data.objects if o.name.startswith("H") and o.type == "EMPTY" and o.name[1:3].isdigit()], key=lambda o: o.name)
assert len(oy) == 22 and len(hy) == 11, (len(oy), len(hy))
assert [c.name for c in sc.collection.children][:5] == ["Saha", "Tribun", "Oyuncular", "Hayalet", "Kamera"]
assert {v.name for v in sc.view_layers} >= {"Ana", "Gercek", "Hayalet"}
assert bpy.data.objects.get("KameraYayin") and bpy.data.objects.get("KameraGoz") and sc.camera
en = 0.0
for j in (0, 2, 7, 40, n - 1):  # JSON düğüm indeksleri
    f = 1 + int(round(j * fps / hz))
    if abs((f - 1) * hz / fps - j) > 1e-6:
        continue  # düğüme tam oturmayan kare
    sc.frame_set(f)
    for i, o in enumerate(oy):
        if mk[j, i]:
            p = o.matrix_world.translation
            e = np.hypot(p.x - (xy[j, i, 0] - 52.5), p.y - (xy[j, i, 1] - 34)); en = max(en, e)
            assert e < 0.1, (j, o.name, e)
            assert abs(p.x) < 58.5 and abs(p.y) < 40.0, (j, o.name, tuple(p))
    for i, o in enumerate(hy):
        if mk[j, 11 + i]:
            p = o.matrix_world.translation
            e = np.hypot(p.x - (hay[j, i, 0] - 52.5), p.y - (hay[j, i, 1] - 34)); en = max(en, e)
            assert e < 0.1, (j, o.name, e)
    b = bpy.data.objects["Top"].matrix_world.translation
    e = max(abs(b.x - (top[j, 0] - 52.5)), abs(b.y - (top[j, 1] - 34)), abs(b.z - max(top[j, 2], 0.11)))
    assert e < 0.1, (j, "top", e); en = max(en, e)
print(f"DOGRULA_TAMAM 22 oyuncu + 11 hayalet + top, en büyük konum farkı {en:.4f} m (< 0.1)")
