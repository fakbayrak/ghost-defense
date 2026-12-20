"""A10 görsel kontrol: seçili oyuncuyu yakından (EEVEE düşük örnek) kısa bir aralıkta render eder; kare numaraları 1'den başlamaz (ffmpeg -start_number).

  "C:/Program Files/Blender Foundation/Blender 5.3/blender.exe" --background <sahne.blend> --python scripts/blender/a10_render.py -- \
      --oyuncu 16 --t 18.1 --sure 0.7 --cikis outputs/render/a10/donus_sonra [--olcek 60 --ornek 8 --kamera-ofset 3.5,-6.5,1.3 --lens 50]
Kamera = KameraYakin; hedefi oyuncu kökünün xy'sine kilitlenir (COPY_LOCATION), böylece "önce/sonra" sürümlerde aynı çerçeve.
"""
import argparse
import os
import sys

import bpy

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
p = argparse.ArgumentParser()
p.add_argument("--oyuncu", type=int, required=True); p.add_argument("--t", type=float, required=True, help="başlangıç (sn, veri zamanı)")
p.add_argument("--sure", type=float, default=0.7); p.add_argument("--cikis", required=True)
p.add_argument("--olcek", type=int, default=60); p.add_argument("--ornek", type=int, default=8)
p.add_argument("--kamera-ofset", dest="ofset", default="3.5,-6.5,1.3"); p.add_argument("--lens", type=float, default=50)
a = p.parse_args(argv)
sc = bpy.context.scene; fps = sc.render.fps
kok = next(o for o in bpy.data.objects if o.type == "EMPTY" and o.name.startswith(f"O{a.oyuncu:02d}_") and o.parent is None)
yh = bpy.data.objects["YakinHedef"]; y = bpy.data.objects["KameraYakin"]
c = yh.constraints.new("COPY_LOCATION"); c.target = kok; c.use_z = False
y.location = tuple(float(x) for x in a.ofset.split(",")); y.data.lens = a.lens
sc.camera = y
sc.frame_start = 1 + round(a.t * fps); sc.frame_end = sc.frame_start + round(a.sure * fps) - 1
sc.render.engine = "BLENDER_EEVEE"; sc.eevee.taa_render_samples = a.ornek; sc.eevee.light_threshold = 1e-5
sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = 1280, 720, a.olcek
sc.render.use_motion_blur = True; sc.render.motion_blur_shutter = 0.5
sc.view_settings.exposure = 1.15  # render.py POZLAMA["eevee"]
sc.render.image_settings.file_format = "PNG"
sc.view_layers["Ana"].use = True
sc.render.filepath = os.path.join(os.path.abspath(a.cikis), "kare_")
bpy.ops.render.render(animation=True, layer="Ana")
print(f"A10_RENDER kare {sc.frame_start}-{sc.frame_end} -> {a.cikis}")
